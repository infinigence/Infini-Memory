"""More than eight images, isolation, budgets, provenance and production wiring."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from PIL import Image
from pydantic import ValidationError

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.ocr import OCRResult
from multimodal_memory.adapters.openai import OpenAIClient
from multimodal_memory.models import AnswerResult, Evidence, MemoryQuery, MemoryScope, MemoryUnit, Observation
from multimodal_memory.runtime.application import create_service
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError, ServiceFailureDetails
from multimodal_memory.subagents import DelegatingAnswerGenerator
from multimodal_memory.service import MemoryService


def sources(root: Path, count: int, sample: str = "s") -> tuple[MemoryUnit, ...]:
    units = []
    for index in range(count):
        path = root / f"{sample}-{index}.png"
        Image.new("RGB", (64, 64), ((index * 13 + len(sample) * 23) % 256,
                                  index * 17 % 256, (index * 19 + 1) % 256)).save(path)
        image = media_ref(path, f"{sample}-img-{index}")
        observation = Observation(corpus_id="c", sample_id=sample, id=f"{sample}-o-{index}",
                                  session_id="history", sequence=index, timestamp="2026-11-05",
                                  speaker="user", text="Original public memory.", media=(image,))
        units.append(MemoryUnit(id=f"{sample}-u-{index}", observation=observation,
                                image=image, text=observation.text))
    return tuple(units)


def setup(root: Path, count: int = 13, **overrides: Any) -> tuple[DelegatingAnswerGenerator, MemoryQuery, Evidence, Mock, Mock]:
    settings = Settings(subagent_enabled=True, **overrides)
    units = sources(root, count)
    repository = SimpleNamespace(units=lambda _: units)
    query = MemoryQuery(text="Find the last bill", scope=MemoryScope(corpus_id="c", sample_id="s"))
    evidence = Evidence(text="Original evidence", images=tuple(u.image for u in units[:2]),
                        citations=tuple(u.observation.id for u in units[:2]), estimated_tokens=4200)

    def complete(messages: list[dict[str, Any]], model: str, **kwargs: Any) -> tuple[dict[str, Any], dict[str, int]]:
        data = json.loads(messages[1]["content"][0]["text"])
        assert kwargs["operation"] == "subagent" and model == settings.subagent_model
        return {"text": "Relevant bill facts.", "citations": [row["id"] for row in data["memories"]]}, {"prompt_tokens": 10, "completion_tokens": 3}

    call = Mock(side_effect=complete)
    client = SimpleNamespace(settings=settings, complete=call)
    reader_call = Mock(side_effect=lambda q, e: AnswerResult(text="final", citations=e.citations,
                                                           usage={"prompt_tokens": 20, "completion_tokens": 5}))
    generator = DelegatingAnswerGenerator(repository, client, settings, SimpleNamespace(answer=reader_call))
    return generator, query, evidence, call, reader_call


def test_thirteen_images_are_seen_across_isolated_workers_and_one_reader(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path)
    result = generator.answer(query, evidence)
    assert calls.call_count == 4 and reader.call_count == 1
    seen = []
    for call in calls.call_args_list:
        messages = call.args[0]
        assert len(messages) == 2
        data = json.loads(messages[1]["content"][0]["text"])
        seen.extend(row["image_id"] for row in data["memories"])
        assert sum(part["type"] == "image_url" for part in messages[1]["content"]) <= 4
        assert "Derived evidence" not in messages[1]["content"][0]["text"]
    assert len(seen) == len(set(seen)) == 13
    merged = reader.call_args.args[1]
    assert merged.images == evidence.images and len(merged.images) == 2
    assert "s-o-12" in merged.citations and evidence.text == "Original evidence"
    assert len(merged.text) - len(evidence.text) <= generator.settings.analysis_max_characters
    assert merged.estimated_tokens == evidence.estimated_tokens + len(merged.text) - len(evidence.text)
    assert result.usage == {"prompt_tokens": 60, "completion_tokens": 17}
    assert result.trace["delegation"]["processed_images"] == 13
    assert result.trace["delegation"]["usage_complete"]


def test_empty_retrieval_still_delegates_visible_images(tmp_path: Path) -> None:
    generator, query, _, calls, reader = setup(tmp_path, count=9, mode="lexical")
    service = MemoryService(generator.repository, generator, generator.settings)
    query = query.model_copy(update={"text": "unmatchedword"})
    result = service.query(query)
    assert result.status == "ok" and result.trace["hits"] == []
    assert result.trace["delegation"]["processed_images"] == 9
    assert calls.call_count == 3 and reader.call_count == 1


def test_empty_visible_image_pool_never_calls_reader(tmp_path: Path) -> None:
    generator, query, _, calls, reader = setup(tmp_path, count=2)
    generator.repository = SimpleNamespace(units=lambda _: ())
    result = generator.answer(query, Evidence())
    assert result.status == "insufficient_evidence" and not calls.called and not reader.called


def test_worker_context_counts_question_images_and_preserves_all_options(tmp_path: Path) -> None:
    generator, query, evidence, calls, _ = setup(tmp_path, count=9)
    images = tuple(u.image for u in sources(tmp_path, 2, "question"))
    query = query.model_copy(update={"images": images, "options": {"A": "red", "B": "blue"}})
    generator.answer(query, evidence)
    assert calls.call_count == 5
    for call in calls.call_args_list:
        parts = call.args[0][1]["content"]
        data = json.loads(parts[0]["text"])
        assert data["question"]["options"] == {"A": "red", "B": "blue"}
        assert data["question"]["question_image_ids"] == [i.id for i in images]
        assert sum(part["type"] == "image_url" for part in parts) <= 4


def test_scope_filters_future_sessions_and_other_samples(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=8)
    all_units = generator.repository.units(query.scope) + sources(tmp_path, 2, "private")
    generator.repository = SimpleNamespace(units=lambda _: all_units)
    query = query.model_copy(update={"scope": query.scope.model_copy(update={"max_sequence": 3, "allowed_session_ids": ("history",)})})
    result = generator.answer(query, evidence)
    assert result.trace["delegation"]["processed_images"] == 4
    data = json.loads(calls.call_args.args[0][1]["content"][0]["text"])
    assert {row["id"] for row in data["memories"]} == {f"s-o-{i}" for i in range(4)}
    assert "private" not in reader.call_args.args[1].text
    with pytest.raises(ServiceError, match="outside visible"):
        generator.answer(query.model_copy(update={"scope": query.scope.model_copy(update={"allowed_session_ids": ("other",)})}), evidence)


@pytest.mark.parametrize("payload", [
    {"text": "facts", "citations": ["another-worker"]},
    {"text": " ", "citations": []},
    {"text": 4, "citations": ["s-o-0"]},
    {"text": True, "citations": ["s-o-0"]},
])
def test_invalid_worker_output_never_reaches_reader(tmp_path: Path, payload: dict[str, Any]) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2)
    calls.side_effect = lambda *args, **kwargs: (payload, {})
    with pytest.raises(ServiceError):
        generator.answer(query, evidence)
    assert not reader.called


def test_image_work_cap_is_explicit_and_does_not_expand_root_images(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=13, subagent_max_calls=2)
    result = generator.answer(query, evidence)
    assert calls.call_count == 2 and result.trace["delegation"]["processed_images"] == 8
    assert result.trace["delegation"]["unprocessed_images"] == 5
    assert reader.call_args.args[1].truncated and reader.call_args.args[1].images == evidence.images


def test_too_many_query_images_and_small_byte_budget_stop_before_worker(tmp_path: Path) -> None:
    generator, query, evidence, calls, _ = setup(tmp_path, count=2)
    query = query.model_copy(update={"images": tuple(u.image for u in sources(tmp_path, 4, "question"))})
    with pytest.raises(ServiceError, match="capacity"):
        generator.answer(query, evidence)
    assert not calls.called
    generator.settings = generator.settings.model_copy(update={"subagent_max_image_bytes": 1})
    with pytest.raises(ServiceError, match="byte budget"):
        generator.answer(query.model_copy(update={"images": ()}), evidence)
    assert not calls.called


def test_no_final_note_budget_causes_no_extra_calls(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2)
    evidence = evidence.model_copy(update={"estimated_tokens": generator.settings.max_tokens + 10240})
    result = generator.answer(query, evidence)
    assert not calls.called and reader.called
    assert result.trace["delegation"]["unprocessed_images"] == 2


def test_derived_note_quota_keeps_a_priority_prefix_with_large_history(tmp_path: Path) -> None:
    generator, query, evidence, calls, _ = setup(tmp_path, count=32)
    question = sources(tmp_path, 1, "question")[0].image
    result = generator.answer(query.model_copy(update={"images": (question,)}), evidence)
    trace = result.trace["delegation"]
    assert trace["processed_images"] > 8 and trace["notes_characters"] <= 4096
    batches = [json.loads(call.args[0][1]["content"][0]["text"])["memories"]
               for call in calls.call_args_list]
    # Admission keeps a priority prefix; concurrent worker arrival order can differ.
    batches.sort(key=lambda rows: rows[0]["sequence"])
    assert [row["id"] for rows in batches for row in rows] == [
        f"s-o-{index}" for index in range(trace["processed_images"])
    ]


def test_worker_truncation_is_visible_in_result_trace(tmp_path: Path) -> None:
    generator, query, evidence, _, _ = setup(tmp_path, count=2, ocr_enabled=True)
    generator.ocr = SimpleNamespace(recognize=Mock(return_value=OCRResult(text="x" * 6000)))
    result = generator.answer(query, evidence)
    assert result.trace["delegation"]["batches"][0]["ocr_truncated"]
    assert result.trace["delegation"]["batches"][0]["context_truncated"]


def test_ocr_only_transport_failure_preserves_reader_and_records_omission(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2)
    generator.settings = Settings(ocr_enabled=True)
    generator.ocr = SimpleNamespace(recognize=Mock(side_effect=ServiceError(
        "failure", details=ServiceFailureDetails(category="transport"),
    )))
    result = generator.answer(query, evidence)
    assert not calls.called and reader.call_args.args[1].images == evidence.images
    assert result.trace["delegation"]["processed_images"] == 0
    assert result.trace["delegation"]["ocr_calls"] == 2
    assert reader.call_args.args[1].truncated


def test_ocr_only_extracts_cited_text_without_a_summary_model(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2)
    generator.settings = Settings(ocr_enabled=True)
    generator.ocr = SimpleNamespace(recognize=Mock(return_value=OCRResult(text="x" * 6000)))
    result = generator.answer(query, evidence)
    assert generator.ocr.recognize.call_count == 2 and not calls.called
    assert "[OCR truncated]" in reader.call_args.args[1].text
    assert result.trace["delegation"]["ocr_calls"] == 2
    assert not result.trace["delegation"]["usage_complete"]
    assert result.usage == {"prompt_tokens": 20, "completion_tokens": 5}


def test_ocr_and_worker_usage_are_counted_separately(tmp_path: Path) -> None:
    generator, query, evidence, _, _ = setup(tmp_path, count=2, ocr_enabled=True)
    generator.ocr = SimpleNamespace(recognize=Mock(return_value=OCRResult(
        text="invoice: 42", usage={"prompt_tokens": 8, "completion_tokens": 2},
    )))
    result = generator.answer(query, evidence)
    assert result.usage == {"prompt_tokens": 46, "completion_tokens": 12}
    assert result.trace["delegation"]["ocr_usage"] == {"prompt_tokens": 16, "completion_tokens": 4}


def test_transient_ocr_failure_keeps_original_images_and_reports_unknown_usage(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2, ocr_enabled=True)
    generator.ocr = SimpleNamespace(recognize=Mock(side_effect=ServiceError(
        "transport", details=ServiceFailureDetails(category="transport"),
    )))
    result = generator.answer(query, evidence)
    assert calls.call_count == 1 and reader.call_count == 1
    assert len(result.trace["delegation"]["ocr_failures"]) == 2
    assert not result.trace["delegation"]["usage_complete"]
    data = json.loads(calls.call_args.args[0][1]["content"][0]["text"])
    assert all(row["ocr_unavailable"] and not row["ocr"] for row in data["memories"])
    assert sum(p["type"] == "image_url" for p in calls.call_args.args[0][1]["content"]) == 2


@pytest.mark.parametrize("category", ["authentication", "content_filter", "invalid_request"])
def test_definitive_ocr_failures_do_not_fall_back(tmp_path: Path, category: str) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2, ocr_enabled=True)
    generator.ocr = SimpleNamespace(recognize=Mock(side_effect=ServiceError(
        "failure", details=ServiceFailureDetails(category=category),
    )))
    with pytest.raises(ServiceError):
        generator.answer(query, evidence)
    assert not calls.called and not reader.called


def test_explicit_ocr_error_policy_stops_on_transport_failure(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2, ocr_enabled=True, ocr_failure_policy="error")
    generator.ocr = SimpleNamespace(recognize=Mock(side_effect=ServiceError(
        "failure", details=ServiceFailureDetails(category="transport"),
    )))
    with pytest.raises(ServiceError):
        generator.answer(query, evidence)
    assert not calls.called and not reader.called


def test_concurrent_queries_do_not_share_context(tmp_path: Path) -> None:
    generator, query, evidence, calls, _ = setup(tmp_path, count=2, subagent_concurrency=1)
    barrier = Barrier(2)
    original = calls.side_effect

    def complete(*args: Any, **kwargs: Any) -> Any:
        data = json.loads(args[0][1]["content"][0]["text"])
        barrier.wait(timeout=5)
        assert data["question"]["question"] in {"question one", "question two"}
        return original(*args, **kwargs)

    calls.side_effect = complete
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda text: generator.answer(query.model_copy(update={"text": text}), evidence),
                                ["question one", "question two"]))
    assert len(results) == 2 and calls.call_count == 2


def test_factory_reserves_notes_and_preserves_disabled_composition(tmp_path: Path) -> None:
    units = sources(tmp_path, 2)
    repository = SimpleNamespace(units=lambda _: units)
    settings = Settings(subagent_enabled=True, ocr_enabled=True)
    client = SimpleNamespace(settings=settings)
    service = create_service(repository, client, settings)
    assert isinstance(service.generator, DelegatingAnswerGenerator)
    assert service.generator.reader.policy is service.evidence
    assert service.evidence.settings.max_tokens + settings.analysis_max_characters == settings.max_tokens
    assert service.evidence.settings.max_characters + settings.analysis_max_characters == settings.max_characters
    disabled = create_service(repository, SimpleNamespace(settings=Settings()), Settings())
    assert not isinstance(disabled.generator, DelegatingAnswerGenerator)


def test_subagent_json_uses_its_own_concurrency_and_output_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    call = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
        content='{"text":"facts","citations":["source"]}', refusal=None,
    ))], usage=None))
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=call)), close=Mock())
    monkeypatch.setattr("multimodal_memory.adapters.openai.get_secret", lambda _: "synthetic")
    monkeypatch.setattr("multimodal_memory.adapters.openai.OpenAI", lambda **_: sdk)
    client = OpenAIClient(Settings(subagent_max_completion_tokens=256))
    client.complete([], "worker", operation="subagent")
    assert call.call_args.kwargs["max_completion_tokens"] == 256
    assert client.subagent_controller.peak == 1 and client.reader_controller.peak == 0
    assert client.judge_controller.peak == 0
    client.close()


@pytest.mark.parametrize("overrides", [
    {"subagent_enabled": True, "max_tokens": 4000},
    {"ocr_enabled": True, "max_characters": 4000},
    {"subagent_batch_images": 9}, {"subagent_max_calls": 0}, {"ocr_timeout": 0},
])
def test_invalid_analysis_settings_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Settings(**overrides)
