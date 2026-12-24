"""Malformed Reader fields and explicit refusals stay redacted and unscored."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from multimodal_memory.adapters.openai import OpenAIAnswerGenerator, OpenAIClient
from multimodal_memory.evaluation.artifacts import load_records
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.evaluation.runner import evaluate_samples
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.models import Evidence, MemoryQuery, MemoryScope, MemoryUnit, Observation
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError
from multimodal_memory.service import MemoryService


def response_client(
    monkeypatch: pytest.MonkeyPatch, payload: dict[str, object], refusal: str | None = None,
) -> tuple[OpenAIClient, Mock, Mock]:
    """Capture the real adapter's SDK calls without HTTP or credentials."""
    call = Mock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
            content=json.dumps(payload), refusal=refusal,
        ))], usage=None,
    ))
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=call)), close=Mock())
    sleep = Mock()
    monkeypatch.setattr("multimodal_memory.adapters.openai.get_secret", lambda _: "synthetic")
    monkeypatch.setattr("multimodal_memory.adapters.openai.OpenAI", lambda **_: sdk)
    monkeypatch.setattr("multimodal_memory.runtime.retry.time.sleep", sleep)
    return OpenAIClient(Settings(attempts=4, workers=1)), call, sleep


@pytest.mark.parametrize("payload,reason", [
    ({"private_unknown_key": "private"}, "text must be a string"),
    ({"text": None}, "text must be a string"),
    ({"text": 7}, "text must be a string"),
    ({"text": " \n"}, "text must be nonempty"),
    ({"text": "private", "citations": "private"}, "citations must be a list"),
    ({"text": "private", "citations": None}, "citations must be a list"),
    ({"text": "private", "citations": ["source", {"private": "private"}]},
     "citations must contain only strings"),
])
def test_invalid_fields_exhaust_the_original_retry_budget(
    monkeypatch: pytest.MonkeyPatch, payload: dict[str, object], reason: str,
) -> None:
    client, call, sleep = response_client(monkeypatch, payload)
    query = MemoryQuery(text="public", scope=MemoryScope(corpus_id="c", sample_id="s"))
    try:
        with pytest.raises(ServiceError, match=reason) as caught:
            OpenAIAnswerGenerator(client).answer(query, Evidence(text="public", citations=("source",)))
        assert str(caught.value) == "Invalid answer: " + reason
        assert caught.value.retryable and not caught.value.congested
        assert call.call_count == 4 and sleep.call_count == 3
    finally:
        client.close()


@pytest.mark.parametrize("citations,expected,invalid", [
    (None, (), []),
    (["source", "unknown", "source"], ("source", "source"), ["unknown"]),
])
def test_healthy_field_defaults_and_unknown_citation_filter_are_preserved(
    monkeypatch: pytest.MonkeyPatch, citations: list[str] | None,
    expected: tuple[str, ...], invalid: list[str],
) -> None:
    payload = {"text": " answer ", "extra": "ignored"}
    if citations is not None:
        payload["citations"] = citations
    client, call, _ = response_client(monkeypatch, payload)
    query = MemoryQuery(text="public", scope=MemoryScope(corpus_id="c", sample_id="s"))
    try:
        result = OpenAIAnswerGenerator(client).answer(query, Evidence(text="public", citations=("source",)))
        assert result.text == "answer" and result.citations == expected
        assert result.trace["invalid_citations"] == invalid
        assert call.call_args.kwargs["response_format"] == {"type": "json_object"}
    finally:
        client.close()


@pytest.mark.parametrize("operation", ["reader", "judge"])
def test_explicit_refusal_precedes_even_valid_json_without_retry(
    monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    client, call, sleep = response_client(monkeypatch, {"text": "private"}, "private refusal")
    try:
        with pytest.raises(ServiceError, match="completion refused") as caught:
            client.complete([], "deepseek-v4.1-flash-1017", operation=operation)
        assert call.call_count == 1 and not sleep.called
        assert caught.value.details.category == "content_filter"
        assert "private" not in str(caught.value) + caught.value.details.model_dump_json()
    finally:
        client.close()


def test_reader_shape_failure_persists_null_score_and_never_calls_judge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    client, call, sleep = response_client(monkeypatch, {"text": "private", "citations": {"private": "private"}})
    source = Observation(corpus_id="mem-gallery", sample_id="sample", id="source",
                         session_id="session", sequence=0, text="public history")
    unit = MemoryUnit(id="unit", observation=source, text=source.text)
    repo = SimpleNamespace(units=lambda _: (unit,), clear_views=lambda: None)
    service = MemoryService(repo, OpenAIAnswerGenerator(client), Settings(mode="lexical", workers=1))
    query = MemoryQuery(text="history", scope=MemoryScope(corpus_id="mem-gallery", sample_id="sample"))
    sample = EvaluationSample(id="sample", observations=(source,), cases=(EvaluationCase(id="case", query=query, answer="reference"),))
    try:
        metrics = evaluate_samples("mem-gallery", [sample], service, OfficialQAScorer(client), tmp_path, 1)
        score = load_records(tmp_path / "scores.jsonl")["case"]
        assert metrics["scored_count"] == 0 and score["score"] is None
        assert score["trace"] == {"error": "Invalid answer: citations must be a list", "failure_stage": "reader"}
        assert call.call_count == 4 and sleep.call_count == 3
        assert "private" not in (tmp_path / "scores.jsonl").read_text()
    finally:
        client.close()
