"""Explicit HTTP filter metadata wins over otherwise transient status codes."""

import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from openai import APIConnectionError, APIStatusError
from openai.types.chat import ChatCompletion

from multimodal_memory.adapters.openai import OpenAIAnswerGenerator, OpenAIClient
from multimodal_memory.evaluation.artifacts import load_records
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.evaluation.runner import evaluate_samples
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.models import MemoryQuery, MemoryScope, MemoryUnit, Observation
from multimodal_memory.runtime import concurrency
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError
from multimodal_memory.service import MemoryService


def api_error(status: int | None, body: object) -> APIStatusError | APIConnectionError:
    """Construct a real SDK exception, keeping unbounded metadata synthetic."""
    request = httpx.Request("POST", "https://example.invalid", headers={"Authorization": "private"})
    if status is None:
        return APIConnectionError(request=request)
    return APIStatusError(
        "private upstream message", response=httpx.Response(status, request=request), body=body,
    )


def success(content: str = '{"text":"original answer","citations":[]}') -> ChatCompletion:
    """Use the SDK completion contract for an ordinary successful response."""
    return ChatCompletion.model_validate({
        "id": "synthetic", "created": 0, "model": "deepseek-v4.1-flash-1017", "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
    })


def fixture_client(
    monkeypatch: pytest.MonkeyPatch, responses: Any,
) -> tuple[OpenAIClient, Mock, Mock]:
    """Run actual AIMD logic with a virtual clock and no SDK/network calls."""
    call = Mock(side_effect=responses)
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=call)), close=Mock())
    monkeypatch.setattr("multimodal_memory.adapters.openai.get_secret", lambda _: "synthetic")
    monkeypatch.setattr("multimodal_memory.adapters.openai.OpenAI", lambda **_: sdk)
    monkeypatch.setattr(concurrency, "time", SimpleNamespace(monotonic=itertools.count(100, 30).__next__))
    sleep = Mock()
    monkeypatch.setattr("multimodal_memory.runtime.retry.time.sleep", sleep)
    return OpenAIClient(Settings(attempts=4)), call, sleep


@pytest.mark.parametrize("operation", ["reader", "judge"])
@pytest.mark.parametrize("status", [400, 429, 500, 503])
@pytest.mark.parametrize("body", [
    {"code": "content_filter"},
    {"type": "content_policy_violation"},
    {"error": {"code": "content_policy_violation", "message": "private"}},
    {"error": {"type": "content_filter"}},
])
def test_explicit_filter_never_retries_or_reduces_capacity(
    monkeypatch: pytest.MonkeyPatch, operation: str, status: int, body: dict[str, Any],
) -> None:
    client, call, sleep = fixture_client(monkeypatch, api_error(status, body))
    before = (client.reader_controller.snapshot(), client.judge_controller.snapshot())
    messages = [{"role": "user", "content": "unchanged public input"}]
    try:
        with pytest.raises(ServiceError) as caught:
            client.complete(messages, "deepseek-v4.1-flash-1017", operation=operation)
        error = caught.value
        assert call.call_count == 1 and not sleep.called
        assert not error.retryable and not error.congested
        assert error.details is not None
        assert error.details.category == "content_filter" and error.details.http_status == status
        assert "private" not in str(error) + error.details.model_dump_json()
        assert call.call_args.kwargs == {
            "model": "deepseek-v4.1-flash-1017", "messages": messages,
            "max_completion_tokens": 4096, "reasoning_effort": "low",
            "response_format": {"type": "json_object"},
        }
        for controller, previous in zip(
            (client.reader_controller, client.judge_controller), before, strict=True,
        ):
            assert controller.limit == previous["limit"]
            assert controller.snapshot()["inflight"] == 0
            assert controller.failures == 0 and controller.cooldown == 0
    finally:
        client.close()


@pytest.mark.parametrize("status,body", [
    (429, {"code": "rate_limit_exceeded"}),
    (503, {"type": "server_error"}),
    (500, {"code": "unknown-code", "type": "unknown-type"}),
    (500, {"message": "content_filter"}),
    (503, {"code": "not_content_filter"}),
    (None, None),
])
@pytest.mark.parametrize("operation", ["reader", "judge"])
def test_transient_failures_and_opaque_messages_keep_original_recovery(
    monkeypatch: pytest.MonkeyPatch, status: int | None, body: object, operation: str,
) -> None:
    client, call, sleep = fixture_client(monkeypatch, [api_error(status, body), success()])
    try:
        assert client.complete([], "deepseek-v4.1-flash-1017", operation=operation) == (
            {"text": "original answer", "citations": []},
            {"prompt_tokens": 10, "completion_tokens": 3},
        )
        assert call.call_count == 2 and call.call_args_list[0] == call.call_args_list[1]
        active = client.reader_controller if operation == "reader" else client.judge_controller
        other = client.judge_controller if operation == "reader" else client.reader_controller
        assert active.failures == 1 and active.limit == 2 and active.inflight == 0
        assert other.snapshot()["peak"] == 0 and not sleep.called
    finally:
        client.close()


@pytest.mark.parametrize("status", [400, 401, 403])
def test_existing_nontransient_http_errors_still_stop(
    monkeypatch: pytest.MonkeyPatch, status: int,
) -> None:
    client, call, sleep = fixture_client(monkeypatch, api_error(status, {}))
    try:
        with pytest.raises(ServiceError) as caught:
            client.complete([], "deepseek-v4.1-flash-1017")
        assert call.call_count == 1 and not sleep.called
        assert not caught.value.retryable and not caught.value.congested
        assert client.reader_controller.inflight == 0
    finally:
        client.close()


@pytest.mark.parametrize("failed_role", ["reader", "judge"])
def test_filter_category_survives_real_service_and_runner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failed_role: str,
) -> None:
    failure = api_error(503, {"error": {"code": "content_filter", "message": "private"}})
    responses = [success(), failure, failure, failure, failure] if failed_role == "judge" else failure
    client, call, _ = fixture_client(monkeypatch, responses)
    observation = Observation(corpus_id="mem-gallery", sample_id="sample", id="source",
                              session_id="session", sequence=0, text="public history")
    unit = MemoryUnit(id="unit", observation=observation, text=observation.text)
    repository = SimpleNamespace(units=lambda _: (unit,), clear_views=lambda: None)
    service = MemoryService(repository, OpenAIAnswerGenerator(client), Settings(mode="lexical", workers=1))
    sample = EvaluationSample(id="sample", observations=(observation,), cases=(EvaluationCase(
        id="case", answer="reference", query=MemoryQuery(text="history",
        scope=MemoryScope(corpus_id="mem-gallery", sample_id="sample")),
    ),))
    try:
        metrics = evaluate_samples("mem-gallery", [sample], service, OfficialQAScorer(client), tmp_path, 1)
        score = load_records(tmp_path / "scores.jsonl")["case"]
        prediction = load_records(tmp_path / "predictions.jsonl")["case"]
        assert metrics["scored_count"] == 0 and metrics["failure_count"] == 1
        assert metrics["micro_accuracy_bounds"] == {"lower": 0, "upper": 1}
        assert score["score"] is None and call.call_count == (2 if failed_role == "judge" else 1)
        if failed_role == "judge":
            assert prediction["status"] == "ok" and prediction["prediction"] == "original answer"
            assert score["trace"] == prediction["trace"]
            details = score["judge_service_failure"]
        else:
            assert prediction["status"] == "service_error" and prediction["prediction"] == ""
            details = prediction["trace"]["service_failure"]
        assert details["category"] == "content_filter" and details["http_status"] == 503
        assert "private" not in json.dumps(score)
        assert client.reader_controller.failures == client.judge_controller.failures == 0
    finally:
        client.close()
