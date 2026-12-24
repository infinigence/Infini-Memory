"""Failure categories survive the service boundary without provider secrets."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import APIConnectionError, APIStatusError
from pydantic import ValidationError

from multimodal_memory.adapters.openai import OpenAIAnswerGenerator, OpenAIClient
from multimodal_memory.evaluation.artifacts import load_records
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.evaluation.runner import evaluate_samples
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.models import AnswerResult, MemoryQuery, MemoryScope, MemoryUnit, Observation
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError, ServiceFailureDetails
from multimodal_memory.service import MemoryService


def client_with_failure(
    monkeypatch: pytest.MonkeyPatch, status: int | None, body: object
) -> tuple[OpenAIClient, Mock]:
    """Use an isolated failing SDK with no network."""
    request = httpx.Request("POST", "https://example.invalid/v1", headers={"Authorization": "private"})
    error = (
        APIConnectionError(request=request) if status is None else APIStatusError(
            "private message and prompt", response=httpx.Response(status, request=request), body=body
        )
    )
    call = Mock(side_effect=error)
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=call)), close=Mock())
    monkeypatch.setattr("multimodal_memory.adapters.openai.get_secret", lambda _: "private-key")
    monkeypatch.setattr("multimodal_memory.adapters.openai.OpenAI", lambda **_: sdk)
    return OpenAIClient(Settings(attempts=1)), call


@pytest.mark.parametrize(
    "status,body,category,code",
    [
        (400, {"code": "content_filter", "type": "invalid_request_error"}, "content_filter", "content_filter"),
        (400, {"code": "InvalidParameter", "type": "InvalidParameter"}, "invalid_request", "invalid_parameter"),
        (400, {"type": "content_policy_violation"}, "content_filter", None),
        (400, {"error": {"code": "InvalidParameter", "type": "InvalidParameter"}}, "invalid_request", "invalid_parameter"),
        (400, {"error": {"code": "content_filter", "type": "invalid_request_error"}}, "content_filter", "content_filter"),
        (401, {"code": "invalid_api_key"}, "authentication", "invalid_api_key"),
        (403, {}, "authentication", None),
        (429, {"code": "rate_limit_exceeded"}, "rate_limit", "rate_limit_exceeded"),
        (500, {"type": "server_error"}, "server_error", None),
        (409, {}, "unknown", None),
        (None, None, "transport", None),
    ],
)
def test_provider_failure_categories(
    monkeypatch: pytest.MonkeyPatch, status: int | None, body: object, category: str, code: str | None
) -> None:
    client, call = client_with_failure(monkeypatch, status, body)
    try:
        with pytest.raises(ServiceError) as caught:
            client.complete([{"role": "user", "content": "public query"}], "deepseek-v4.1-flash-1017")
        failure = caught.value
        assert failure.details is not None
        assert failure.details.http_status == status and failure.details.category == category
        assert failure.details.provider_code == code
        assert failure.retryable == failure.congested == (status is None or status == 429 or status >= 500)
        assert str(failure) == f"LLM service failed; HTTP {status}"
        assert call.call_count == 1
        assert call.call_args.kwargs["model"] == "deepseek-v4.1-flash-1017"
        assert call.call_args.kwargs["response_format"] == {"type": "json_object"}
    finally:
        client.close()


@pytest.mark.parametrize("value", ["credential=secret\nquestion=private", {"private": "secret"}, ["secret"], 9])
def test_unknown_provider_metadata_is_redacted(monkeypatch: pytest.MonkeyPatch, value: object) -> None:
    client, _ = client_with_failure(monkeypatch, 400, {"code": value, "type": value, "param": "private"})
    try:
        with pytest.raises(ServiceError) as caught:
            client.complete([], "deepseek-v4.1-flash-1017")
        assert caught.value.details is not None
        assert caught.value.details.model_dump() == {
            "http_status": 400, "category": "invalid_request", "provider_code": "unknown", "provider_type": "unknown"
        }
        assert "secret" not in json.dumps(caught.value.details.model_dump())
    finally:
        client.close()


def test_transient_recovery_still_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    client, call = client_with_failure(monkeypatch, 503, {"type": "server_error"})
    client.settings = Settings(attempts=2)
    failed = call.side_effect
    call.side_effect = [failed, SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"text":"ok"}'))], usage=None)]
    try:
        assert client.complete([], "deepseek-v4.1-flash-1017") == ({"text": "ok"}, {})
        assert call.call_count == 2
    finally:
        client.close()


def test_nonretryable_failure_keeps_single_request(monkeypatch: pytest.MonkeyPatch) -> None:
    client, call = client_with_failure(monkeypatch, 400, {"code": "content_filter"})
    client.settings = Settings(attempts=4)
    try:
        with pytest.raises(ServiceError):
            client.complete([], "deepseek-v4.1-flash-1017")
        assert call.call_count == 1
    finally:
        client.close()


def test_memory_service_preserves_only_bounded_error_details(monkeypatch: pytest.MonkeyPatch) -> None:
    source = Observation(corpus_id="test", sample_id="sample", id="source", session_id="session", sequence=0, text="public history")
    unit = MemoryUnit(id="unit", observation=source, text=source.text)
    repository = SimpleNamespace(units=lambda _: (unit,))
    client, _ = client_with_failure(monkeypatch, 400, {"code": "InvalidParameter", "type": "private-token", "message": "private contents"})
    try:
        service = MemoryService(repository, OpenAIAnswerGenerator(client), Settings(mode="lexical"))
        result = service.query(MemoryQuery(text="history", scope=MemoryScope(corpus_id="test", sample_id="sample")))
        assert result.status == "service_error"
        assert result.trace == {
            "error": "LLM service failed; HTTP 400",
            "failure_stage": "reader",
            "service_failure": {"http_status": 400, "category": "invalid_request", "provider_code": "invalid_parameter", "provider_type": "unknown"},
        }
        assert "private" not in result.model_dump_json()
    finally:
        client.close()


def test_details_reject_unbounded_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ServiceFailureDetails(category="unknown", provider_code="private-token")
    with pytest.raises(ValidationError):
        ServiceFailureDetails(category="unknown", http_status=True)
    with pytest.raises(ValidationError):
        ServiceFailureDetails(category="unknown", http_status=999)
    with pytest.raises(ValidationError):
        ServiceFailureDetails(category="unknown", request="private")


def test_judge_details_persist_without_rewriting_reader_trace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Keep independent failure roles visible and retain null scores on service failure."""
    query = MemoryQuery(text="history", scope=MemoryScope(corpus_id="mem-gallery", sample_id="sample"))
    sample = EvaluationSample(id="sample", observations=(), cases=(EvaluationCase(id="case", query=query, answer="reference"),))
    repository = SimpleNamespace(units=lambda _: (), clear_views=lambda: None)
    service = SimpleNamespace(
        settings=Settings(workers=1), repository=repository, lexical_views={},
        query=lambda _: AnswerResult(text="successful answer", trace={"source": "original"}),
    )
    client, call = client_with_failure(monkeypatch, 400, {"error": {"code": "content_filter"}})
    try:
        metrics = evaluate_samples("mem-gallery", [sample], service, OfficialQAScorer(client), tmp_path, 1)
        assert metrics["scored_count"] == 0 and metrics["failure_count"] == 1
        prediction = load_records(tmp_path / "predictions.jsonl")["case"]
        score = load_records(tmp_path / "scores.jsonl")["case"]
        assert prediction["status"] == "ok" and prediction["trace"] == {"source": "original"}
        assert score["trace"] == prediction["trace"] and score["score"] is None
        assert score["judge_service_failure"]["category"] == "content_filter"
        assert score["error"] == "ServiceError" and call.call_count == 1
        assert "private" not in (tmp_path / "scores.jsonl").read_text()
    finally:
        client.close()
