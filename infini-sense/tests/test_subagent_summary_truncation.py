"""Legal summaries fit their preallocated quotas without another model call."""

import json
from pathlib import Path
from typing import Any

import pytest

from multimodal_memory.runtime.retry import ServiceError
from test_subagents import setup


@pytest.mark.parametrize("characters", [36, 37, 38, 40, 2000])
def test_summary_prefix_respects_fixed_quota_and_reports_truncation(
    tmp_path: Path, characters: int,
) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2, subagent_summary_characters=37)
    calls.side_effect = lambda *args, **kwargs: (
        {"text": "x" * characters, "citations": ["s-o-1", "s-o-0", "s-o-1"]},
        {"prompt_tokens": 10, "completion_tokens": 3},
    )
    result = generator.answer(query, evidence)
    merged = reader.call_args.args[1]
    derived = json.loads(merged.text[len(evidence.text):].split(":\n", 1)[1])
    assert derived["text"] == "x" * min(characters, 37)
    assert derived["citations"] == ["s-o-1", "s-o-0"]
    assert calls.call_count == reader.call_count == 1
    assert result.trace["delegation"]["batches"][0]["summary_truncated"] == (characters > 37)
    assert merged.truncated == (characters > 37)
    assert merged.images == evidence.images
    assert merged.estimated_tokens == evidence.estimated_tokens + len(merged.text) - len(evidence.text)
    assert len(merged.text) - len(evidence.text) <= generator.settings.analysis_max_characters
    assert result.usage == {"prompt_tokens": 30, "completion_tokens": 8}


@pytest.mark.parametrize("prefix", ["记忆🖼️", '"\\\n', "事实\t\u0000"])
def test_unicode_and_json_escaping_preserve_literal_prefix(tmp_path: Path, prefix: str) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2, subagent_summary_characters=37)
    original = prefix * 100
    calls.side_effect = lambda *args, **kwargs: ({"text": original, "citations": ["s-o-0"]}, {})
    result = generator.answer(query, evidence)
    merged = reader.call_args.args[1]
    derived = json.loads(merged.text[len(evidence.text):].split(":\n", 1)[1])
    assert derived["text"] == original.strip()[:37]
    assert result.trace["delegation"]["batches"][0]["summary_truncated"]
    assert merged.truncated and calls.call_count == reader.call_count == 1
    assert len(merged.text) - len(evidence.text) <= generator.settings.analysis_max_characters


@pytest.mark.parametrize("payload", [
    {"text": "x" * 2000, "citations": ["another-worker"]},
    {"text": "x" * 2000, "citations": ["s-o-0", "another-worker"]},
    {"text": "x" * 2000, "citations": [False]},
    {"text": "x" * 2000, "citations": [True]},
    {"text": " " * 2000, "citations": ["s-o-0"]},
    {"text": True, "citations": ["s-o-0"]},
    {"text": "facts", "citations": ["s-o-0"], "extra": "x" * 2000},
])
def test_truncation_does_not_admit_invalid_original_summary(
    tmp_path: Path, payload: dict[str, Any],
) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2, subagent_summary_characters=37)
    calls.side_effect = lambda *args, **kwargs: (payload, {})
    with pytest.raises(ServiceError):
        generator.answer(query, evidence)
    assert calls.call_count == 1 and not reader.called


def test_unknown_without_citations_and_whitespace_remain_legal(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2, subagent_summary_characters=37)
    calls.side_effect = lambda *args, **kwargs: ({"text": " " * 2000 + "UNKNOWN", "citations": []}, {})
    result = generator.answer(query, evidence)
    merged = reader.call_args.args[1]
    derived = json.loads(merged.text[len(evidence.text):].split(":\n", 1)[1])
    assert derived["text"] == "UNKNOWN" and derived["citations"] == []
    assert not result.trace["delegation"]["batches"][0]["summary_truncated"]
    assert calls.call_count == reader.call_count == 1


def test_escaped_text_that_cannot_fit_final_note_still_stops_reader(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=2, subagent_summary_characters=37)
    sources = generator._sources(query, evidence)
    minimal = len(generator._note(generator._tasks(query, sources, 4096)[0], "", ["s-o-0", "s-o-1"])) + 64
    evidence = evidence.model_copy(update={
        "estimated_tokens": generator.settings.max_tokens + 10240 - minimal,
    })
    # 32 control characters serialize as 192 characters inside a 64-character reserve.
    calls.side_effect = lambda *args, **kwargs: ({"text": "\u0000" * 2000, "citations": ["s-o-0", "s-o-1"]}, {})
    with pytest.raises(ServiceError, match="Derived note exceeds"):
        generator.answer(query, evidence)
    assert calls.call_count == 1 and not reader.called
