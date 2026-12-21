"""Unsupported optional findings stay isolated while successful usage is kept."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from multimodal_memory.adapters.ocr import OCRResult
from multimodal_memory.runtime.retry import ServiceError
from test_subagents import setup


@pytest.mark.parametrize("text", ["unsupported invoice details", "x" * 2000, "\u0000" * 2000])
def test_uncited_findings_never_enter_reader_and_keep_usage(tmp_path: Path, text: str) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2, ocr_enabled=True)
    generator.ocr = SimpleNamespace(recognize=Mock(return_value=OCRResult(
        text="literal OCR", usage={"prompt_tokens": 8, "completion_tokens": 2},
    )))
    calls.side_effect = lambda *args, **kwargs: (
        {"text": text, "citations": []}, {"prompt_tokens": 10, "completion_tokens": 3},
    )
    result = generator.answer(query, evidence)
    merged = reader.call_args.args[1]
    assert merged == evidence.model_copy(update={"truncated": True})
    assert calls.call_count == reader.call_count == 1
    assert generator.ocr.recognize.call_count == 2
    trace = result.trace["delegation"]
    assert trace["worker_calls"] == 1 and trace["ocr_calls"] == 2
    assert trace["processed_images"] == 2 and trace["unprocessed_images"] == 0
    assert trace["notes_characters"] == 0 and trace["usage_complete"]
    assert trace["subagent_usage"] == {"prompt_tokens": 10, "completion_tokens": 3}
    assert trace["ocr_usage"] == {"prompt_tokens": 16, "completion_tokens": 4}
    assert result.usage == {"prompt_tokens": 46, "completion_tokens": 12}
    batch = trace["batches"][0]
    assert batch["image_ids"] == ["s-img-0", "s-img-1"] and batch["citations"] == []
    assert batch["summary_discarded"] and batch["summary_discard_reason"] == "missing_citations"
    assert not batch["summary_truncated"]
    assert trace["subagent_work_seconds"] >= 0 and trace["ocr_work_seconds"] >= 0


def test_parallel_batch_discard_preserves_other_batch_findings(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=4, subagent_batch_images=2)
    barrier = Barrier(2)

    def complete(messages: list[dict[str, Any]], model: str, **kwargs: Any) -> tuple[dict[str, Any], dict[str, int]]:
        data = json.loads(messages[1]["content"][0]["text"])
        source = data["memories"][0]["id"]
        barrier.wait(timeout=5)
        return ({"text": "unsupported content" if source == "s-o-0" else "valid findings",
                 "citations": [] if source == "s-o-0" else [source]},
                {"prompt_tokens": 10, "completion_tokens": 3})

    calls.side_effect = complete
    result = generator.answer(query, evidence)
    merged = reader.call_args.args[1]
    assert "unsupported content" not in merged.text and "valid findings" in merged.text
    assert merged.citations == (*evidence.citations, "s-o-2") and merged.truncated
    assert calls.call_count == 2 and reader.call_count == 1
    batches = result.trace["delegation"]["batches"]
    assert [batch["summary_discarded"] for batch in batches] == [True, False]
    assert batches[1]["summary_discard_reason"] is None
    assert result.usage == {"prompt_tokens": 40, "completion_tokens": 11}


def test_parallel_queries_never_share_discard_state(tmp_path: Path) -> None:
    generator, query, evidence, calls, _ = setup(tmp_path, count=2, subagent_concurrency=1)
    barrier = Barrier(2)

    def complete(messages: list[dict[str, Any]], model: str, **kwargs: Any) -> tuple[dict[str, Any], dict[str, int]]:
        data = json.loads(messages[1]["content"][0]["text"])
        question = data["question"]["question"]
        barrier.wait(timeout=5)
        return ({"text": question + " findings", "citations": [] if question == "unsupported" else ["s-o-0"]},
                {"prompt_tokens": 10, "completion_tokens": 3})

    calls.side_effect = complete
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda text: generator.answer(query.model_copy(update={"text": text}), evidence),
                                ("unsupported", "supported")))
    assert [r.trace["delegation"]["batches"][0]["summary_discarded"] for r in results] == [True, False]
    assert results[0].trace["delegation"]["notes_characters"] == 0
    assert results[1].trace["delegation"]["notes_characters"] > 0
    assert all(r.usage == {"prompt_tokens": 30, "completion_tokens": 8} for r in results)


@pytest.mark.parametrize("text", ["UNKNOWN", " \nUNKNOWN\t"])
def test_explicit_unknown_keeps_original_uncited_note(tmp_path: Path, text: str) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2)
    calls.side_effect = lambda *args, **kwargs: ({"text": text, "citations": []}, {})
    result = generator.answer(query, evidence)
    derived = json.loads(reader.call_args.args[1].text[len(evidence.text):].split(":\n", 1)[1])
    assert derived["text"] == "UNKNOWN" and derived["citations"] == []
    batch = result.trace["delegation"]["batches"][0]
    assert not batch["summary_discarded"] and batch["summary_discard_reason"] is None
    assert not reader.call_args.args[1].truncated


@pytest.mark.parametrize("payload", [
    {"text": "unsupported content", "citations": ["another-worker"]},
    {"text": "UNKNOWN", "citations": ["another-worker"]},
    {"text": "unsupported content", "citations": [False]},
    {"text": "", "citations": []},
    {"text": " \n\t", "citations": []},
    {"text": False, "citations": []},
    {"text": "unsupported content", "citations": [], "unexpected": True},
])
def test_invalid_original_summary_still_stops_reader(tmp_path: Path, payload: dict[str, Any]) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2)
    calls.side_effect = lambda *args, **kwargs: (payload, {})
    with pytest.raises(ServiceError):
        generator.answer(query, evidence)
    assert calls.call_count == 1 and not reader.called
