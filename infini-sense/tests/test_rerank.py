"""Reranker boundaries, multimodal scoring and retrieval integration."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image
from pydantic import ValidationError
from requests.exceptions import Timeout

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.rerank import DashScopeReranker
from multimodal_memory.models import (
    AnswerResult, MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit,
)
from multimodal_memory.runtime.config import Settings, load_settings
from multimodal_memory.runtime.retry import ServiceError, call_with_retry
from multimodal_memory.service import MemoryService

SCOPE = MemoryScope(corpus_id="test", sample_id="a")
QUERY = MemoryQuery(text="red square", scope=SCOPE)


def hit(identity: str) -> SearchHit:
    """Create a public candidate with independent channel provenance."""
    return SearchHit(
        unit=MemoryUnit(
            id=identity, text=identity,
            observation=Observation(
                corpus_id="test", sample_id="a", id=identity,
                session_id="s", sequence=0, text=identity,
            ),
        ),
        score=1, channels={"vector": {"score": 0.5, "rank": 1}},
    )


def response(scores: list[float]) -> SimpleNamespace:
    """Return native provider results deliberately in reverse index order."""
    return SimpleNamespace(status_code=200, output={"results": [
        {"index": i, "relevance_score": score, "document": None}
        for i, score in reversed(list(enumerate(scores)))
    ]})


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Intercept SDK and credential reads without a real network dependency."""
    monkeypatch.setattr("multimodal_memory.adapters.rerank.get_secret", lambda _: "fake")
    call = Mock(return_value=response([0.2, 0.8]))
    monkeypatch.setattr("multimodal_memory.adapters.rerank.dashscope.TextReRank.call", call)
    return call


def test_batch_order_ties_and_input_ownership(provider: Mock) -> None:
    provider.side_effect = [response([0.5, 0.9]), response([0.9])]
    inputs = [hit("c"), hit("b"), hit("a")]
    original = [item.model_dump() for item in inputs]
    ranked = DashScopeReranker(Settings(rerank_batch_size=2, rerank_concurrency=1)).rerank(QUERY, inputs)
    assert [item.unit.id for item in ranked] == ["a", "b", "c"]
    assert [item.score for item in ranked] == [0.9, 0.9, 0.5]
    assert [item.channels["rerank"]["rank"] for item in ranked] == [1, 2, 3]
    assert [len(call.kwargs["documents"]) for call in provider.call_args_list] == [2, 1]
    assert all(call.kwargs["top_n"] == len(call.kwargs["documents"]) for call in provider.call_args_list)
    assert provider.call_args.kwargs["api_key"] == "fake"
    assert provider.call_args.kwargs["model"] == "qwen3-vl-rerank"
    ranked[0].channels["vector"]["score"] = 999
    assert [item.model_dump() for item in inputs] == original


def test_images_and_multiple_query_image_mean(tmp_path: Path, provider: Mock) -> None:
    refs = []
    for color in ("red", "blue"):
        path = tmp_path / f"{color}.png"
        Image.new("RGB", (64, 64), color).save(path)
        refs.append(media_ref(path, color))
    query = QUERY.model_copy(update={"images": tuple(refs)})
    inputs = [hit("a"), hit("b")]
    inputs[0] = inputs[0].model_copy(update={"unit": inputs[0].unit.model_copy(update={"image": refs[0]})})
    provider.side_effect = [response([0.9, 0.1]), response([0.1, 0.7])]
    ranked = DashScopeReranker(Settings(rerank_concurrency=1)).rerank(query, inputs)
    assert [item.score for item in ranked] == pytest.approx([0.5, 0.4])
    calls = provider.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["query"]["image"] != calls[1].kwargs["query"]["image"]
    for call in calls:
        assert call.kwargs["query"]["image"].startswith("data:image/jpeg;base64,")
        assert call.kwargs["documents"][0]["image"].startswith("data:image/jpeg;base64,")
        assert "image" not in call.kwargs["documents"][1]


@pytest.mark.parametrize("entries", [
    [], [{"index": 0, "relevance_score": 0.1}],
    [{"index": 0, "relevance_score": 0.1}] * 2,
    [{"index": 0, "relevance_score": 0.1}, {"index": 2, "relevance_score": 0.2}],
    [{"index": True, "relevance_score": 0.1}, {"index": 1, "relevance_score": 0.2}],
    [{"index": "0", "relevance_score": 0.1}, {"index": 1, "relevance_score": 0.2}],
    *[[{"index": 0, "relevance_score": value}, {"index": 1, "relevance_score": 0.2}]
      for value in (float("nan"), float("inf"), -0.1, 1.1, True, "0.3")],
])
def test_invalid_responses_are_service_failures(entries: list[dict[str, object]], provider: Mock) -> None:
    provider.return_value = SimpleNamespace(status_code=200, output={"results": entries})
    with pytest.raises(ServiceError, match="Invalid reranker response"):
        DashScopeReranker(Settings(attempts=1)).rerank(QUERY, [hit("a"), hit("b")])


@pytest.mark.parametrize("status,retryable,category", [
    (400, False, "invalid_request"), (401, False, "authentication"),
    (403, False, "authentication"), (429, True, "rate_limit"), (503, True, "server_error"),
])
def test_http_failures_are_redacted(status: int, retryable: bool, category: str, provider: Mock) -> None:
    provider.return_value = SimpleNamespace(status_code=status, message="private request", code="private")
    with pytest.raises(ServiceError) as exc:
        DashScopeReranker(Settings(attempts=1)).rerank(QUERY, [hit("a")])
    assert exc.value.retryable is retryable
    assert exc.value.details.category == category
    assert exc.value.details.http_status == status
    assert "private" not in str(exc.value)
    assert provider.call_count == 1


def test_transient_retry_and_transport(provider: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("multimodal_memory.adapters.rerank.call_with_retry",
                        lambda operation, attempts, controller: call_with_retry(operation, attempts))
    monkeypatch.setattr("multimodal_memory.runtime.retry.time.sleep", lambda _: None)
    provider.side_effect = [Timeout("private"), response([0.8])]
    assert DashScopeReranker(Settings(attempts=2)).rerank(QUERY, [hit("a")])[0].score == 0.8
    assert provider.call_count == 2
    provider.side_effect = Timeout("private")
    with pytest.raises(ServiceError, match="transport") as exc:
        DashScopeReranker(Settings(attempts=1)).rerank(QUERY, [hit("a")])
    assert exc.value.details.category == "transport"
    assert "private" not in str(exc.value)


def test_empty_scope_duplicates_and_missing_key(provider: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    reranker = DashScopeReranker(Settings())
    assert reranker.rerank(QUERY, []) == []
    with pytest.raises(ValueError, match="scope"):
        reranker.rerank(QUERY.model_copy(update={"scope": SCOPE.model_copy(update={"sample_id": "other"})}), [hit("a")])
    with pytest.raises(ValueError, match="Duplicate"):
        reranker.rerank(QUERY, [hit("a"), hit("a")])
    monkeypatch.setattr("multimodal_memory.adapters.rerank.get_secret", lambda _: "")
    with pytest.raises(ServiceError, match="DASHSCOPE_API_KEY"):
        reranker.rerank(QUERY, [hit("a")])
    provider.assert_not_called()


def test_service_reranks_before_final_limit_and_evidence(provider: Mock) -> None:
    inputs = [hit("a"), hit("b")]
    repository = SimpleNamespace(units=lambda _: tuple(item.unit for item in inputs))
    generator = Mock()
    generator.answer.return_value = AnswerResult(text="answer")
    settings = Settings(mode="lexical", final_limit=1, rerank_candidates=2, rerank_enabled=True)
    service = MemoryService(repository, generator, settings)
    service.lexical_views[SCOPE.model_dump_json()] = SimpleNamespace(
        units=tuple(item.unit for item in inputs), search=lambda *_: inputs
    )
    result = service.query(QUERY)
    assert result.status == "ok"
    assert len(provider.call_args.kwargs["documents"]) == 2
    assert result.trace["rerank_candidates"] == 2
    assert result.trace["hits"][0]["unit_id"] == "b"
    assert result.trace["hits"][0]["channels"]["rerank"]["score"] == 0.8
    assert generator.answer.call_args.args[1].citations == ("b",)
    assert result.timing["rerank_seconds"] >= 0
    provider.return_value = SimpleNamespace(status_code=401)
    failed = service.query(QUERY)
    assert failed.status == "service_error"
    assert failed.trace["service_failure"]["category"] == "authentication"
    assert generator.answer.call_count == 1


def test_disabled_service_and_settings(tmp_path: Path, provider: Mock) -> None:
    service = MemoryService(SimpleNamespace(units=lambda _: (hit("a").unit,)), Mock(), Settings(mode="lexical"))
    assert service.reranker is None
    provider.assert_not_called()
    path = tmp_path / "settings.toml"
    path.write_text('rerank_enabled = true\nrerank_model = "qwen3-vl-rerank"\nrerank_batch_size = 3\n')
    assert load_settings(path).rerank_enabled
    for values in ({"rerank_batch_size": 0}, {"rerank_candidates": 501}, {"rerank_concurrency": 17}, {"rerank_model": ""}):
        with pytest.raises(ValidationError):
            Settings(**values)


def test_check_cli_without_dataset(tmp_path: Path, provider: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    from multimodal_memory.evaluation.cli import main

    output = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", ["multimodal-memory", "check-reranker", "--output", str(output)])
    monkeypatch.setattr("multimodal_memory.evaluation.cli.configure_logging", lambda _: None)
    main()
    report = json.loads(output.read_text())
    assert report["model"] == "qwen3-vl-rerank"
    assert [case["name"] for case in report["cases"]] == ["text", "image_documents", "mixed", "multiple_query_images"]
    assert provider.call_count == 5
    assert all("text" not in document for document in provider.call_args_list[1].kwargs["documents"])
    provider.return_value = SimpleNamespace(status_code=401)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
