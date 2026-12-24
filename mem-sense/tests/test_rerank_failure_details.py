"""Native reranker error provenance, retry boundaries and service propagation."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from dashscope.api_entities.dashscope_response import ReRankResponse

from multimodal_memory.adapters.rerank import DashScopeReranker
from multimodal_memory.models import MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError, call_with_retry
from multimodal_memory.service import MemoryService


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace the real native SDK; tests never send provider requests."""
    monkeypatch.setattr("multimodal_memory.adapters.rerank.get_secret", lambda _: "fake")
    call = Mock()
    monkeypatch.setattr("multimodal_memory.adapters.rerank.dashscope.TextReRank.call", call)
    return call


def inputs() -> tuple[MemoryQuery, list[SearchHit]]:
    """Use one generic source with no dataset or answer-specific fields."""
    query = MemoryQuery(text="public query", scope=MemoryScope(corpus_id="test", sample_id="a"))
    observation = Observation(corpus_id="test", sample_id="a", id="one", session_id="s",
                              sequence=0, text="public source")
    return query, [SearchHit(unit=MemoryUnit(id="one", observation=observation, text=observation.text), score=1.)]


@pytest.mark.parametrize("code,label,category,status", [
    ("DataInspectionFailed", "content_filter", "content_filter", 400),
    ("data_inspection_failed", "content_filter", "content_filter", 400),
    ("content_filter", "content_filter", "content_filter", 400),
    ("content_policy_violation", "content_policy_violation", "content_filter", 400),
    ("InvalidParameter", "invalid_parameter", "invalid_request", 400),
    ("InternalError.Algo.InvalidParameter", "invalid_parameter", "invalid_request", 400),
    ("InvalidParameter.DataInspection", "invalid_parameter", "invalid_request", 400),
    ("InternalError.DataInspection", "server_error", "server_error", 503),
    ("InvalidApiKey", "invalid_api_key", "authentication", 401),
    ("Throttling", "rate_limit_exceeded", "rate_limit", 429),
    ("Throttling.RateQuota", "rate_limit_exceeded", "rate_limit", 429),
    ("DataInspectionFailed.private", "unknown", "invalid_request", 400),
    ("private DataInspectionFailed", "unknown", "invalid_request", 400),
    (None, None, "invalid_request", 400),
    ({"secret": "private"}, "unknown", "invalid_request", 400),
    (["DataInspectionFailed"], "unknown", "invalid_request", 400),
    (True, "unknown", "invalid_request", 400),
])
def test_native_failure_metadata(code: object, label: str | None, category: str,
                                 status: int, provider: Mock) -> None:
    provider.return_value = ReRankResponse(status_code=status, code=code,
                                           message="private prompt and credentials")
    with pytest.raises(ServiceError) as error:
        DashScopeReranker(Settings(attempts=1)).rerank(*inputs())
    assert error.value.details.model_dump() == {
        "http_status": status, "category": category, "provider_code": label, "provider_type": None,
    }
    assert error.value.retryable == error.value.congested == (category in ("rate_limit", "server_error"))
    assert "private" not in str(error.value) + error.value.details.model_dump_json()
    assert provider.call_count == 1


@pytest.mark.parametrize("status", [400, 401, 429, 503])
def test_explicit_filter_never_retries(status: int, provider: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    provider.return_value = ReRankResponse(status_code=status, code="DataInspectionFailed")
    sleep = Mock(side_effect=AssertionError("Must not wait or retry explicit filtering"))
    monkeypatch.setattr("multimodal_memory.runtime.retry.time.sleep", sleep)
    ranker = DashScopeReranker(Settings(attempts=4))
    with pytest.raises(ServiceError) as error:
        ranker.rerank(*inputs())
    assert error.value.details.category == "content_filter"
    assert not error.value.retryable and not error.value.congested
    assert provider.call_count == 1
    sleep.assert_not_called()
    assert ranker.controller.inflight == 0


def test_provider_message_does_not_override_code(provider: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("multimodal_memory.adapters.rerank.call_with_retry",
                        lambda operation, attempts, controller: call_with_retry(operation, attempts))
    sleep = Mock()
    monkeypatch.setattr("multimodal_memory.runtime.retry.time.sleep", sleep)
    provider.side_effect = [
        ReRankResponse(status_code=503, code="InternalError.DataInspection", message="DataInspectionFailed private"),
        ReRankResponse(status_code=200, output={"results": [{"index": 0, "relevance_score": .7}]}),
    ]
    assert DashScopeReranker(Settings(attempts=2)).rerank(*inputs())[0].score == .7
    assert provider.call_count == 2
    assert provider.call_args_list[0] == provider.call_args_list[1]
    sleep.assert_called_once_with(.5)


def test_failure_reaches_service_without_generating_answer(provider: Mock) -> None:
    query, hits = inputs()
    provider.return_value = ReRankResponse(status_code=400, code="DataInspectionFailed", message="private")
    generator = Mock()
    service = MemoryService(SimpleNamespace(units=lambda _: tuple(h.unit for h in hits)), generator,
                            Settings(mode="lexical", rerank_enabled=True, attempts=4))
    service.lexical_views[query.scope.model_dump_json()] = SimpleNamespace(
        units=tuple(hit.unit for hit in hits), search=lambda *_: hits
    )
    answer = service.query(query)
    assert answer.status == "service_error" and answer.trace["failure_stage"] == "rerank"
    assert answer.trace["service_failure"]["category"] == "content_filter"
    assert answer.trace["service_failure"]["provider_code"] == "content_filter"
    assert "private" not in answer.model_dump_json()
    generator.answer.assert_not_called()
    assert provider.call_count == 1
