"""Real thread overlap and shared API capacity across retrieval queries."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
from types import SimpleNamespace

import pytest

from multimodal_memory.adapters.rerank import DashScopeReranker
from multimodal_memory.models import MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError


def candidates() -> list[SearchHit]:
    """Create distinct scoped units with scores determined by input content."""
    return [SearchHit(unit=MemoryUnit(
        id=str(i), text=str(i), observation=Observation(
            corpus_id="test", sample_id="sample", id=str(i), session_id="s", sequence=i,
        )), score=0.5) for i in range(4)]


QUERY = MemoryQuery(text="query", scope=MemoryScope(corpus_id="test", sample_id="sample"))


def test_batches_overlap_and_results_follow_input_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("multimodal_memory.adapters.rerank.get_secret", lambda _: "fake")
    barrier = Barrier(2, timeout=5)
    second_finished = Event()

    def call(**kwargs: object) -> SimpleNamespace:
        documents = kwargs["documents"]
        barrier.wait()
        if documents[0]["text"] == "0":
            assert second_finished.wait(5)
        else:
            second_finished.set()
        return SimpleNamespace(status_code=200, output={"results": [
            {"index": i, "relevance_score": int(doc["text"]) / 4}
            for i, doc in reversed(list(enumerate(documents)))
        ]})

    monkeypatch.setattr("multimodal_memory.adapters.rerank.dashscope.TextReRank.call", call)
    reranker = DashScopeReranker(Settings(rerank_batch_size=2, rerank_concurrency=2))
    result = reranker.rerank(QUERY, candidates())
    assert [hit.unit.id for hit in result] == ["3", "2", "1", "0"]
    assert [hit.score for hit in result] == [0.75, 0.5, 0.25, 0]
    assert reranker.controller.snapshot()["peak"] == 2


def test_concurrent_queries_share_controller(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("multimodal_memory.adapters.rerank.get_secret", lambda _: "fake")
    barrier = Barrier(2, timeout=5)
    lock = Lock()
    active = peak = calls = 0

    def call(**kwargs: object) -> SimpleNamespace:
        nonlocal active, peak, calls
        with lock:
            active += 1
            peak = max(active, peak)
            calls += 1
        barrier.wait()
        with lock:
            active -= 1
        return SimpleNamespace(status_code=200, output={"results": [
            {"index": 0, "relevance_score": 0.5}
        ]})

    monkeypatch.setattr("multimodal_memory.adapters.rerank.dashscope.TextReRank.call", call)
    reranker = DashScopeReranker(Settings(rerank_batch_size=1, rerank_concurrency=2))
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: reranker.rerank(QUERY, candidates()), range(2)))
    assert results[0] == results[1]
    assert calls == 8 and peak == 2 and active == 0
    assert reranker.controller.snapshot()["inflight"] == 0


def test_parallel_failure_drains_inflight_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("multimodal_memory.adapters.rerank.get_secret", lambda _: "fake")
    barrier = Barrier(2, timeout=5)

    def call(**kwargs: object) -> SimpleNamespace:
        barrier.wait()
        if kwargs["documents"][0]["text"] == "0":
            return SimpleNamespace(status_code=401)
        return SimpleNamespace(status_code=200, output={"results": [
            {"index": i, "relevance_score": 0.5} for i in range(2)
        ]})

    monkeypatch.setattr("multimodal_memory.adapters.rerank.dashscope.TextReRank.call", call)
    reranker = DashScopeReranker(Settings(rerank_batch_size=2, rerank_concurrency=2, attempts=1))
    with pytest.raises(ServiceError, match="HTTP 401"):
        reranker.rerank(QUERY, candidates())
    assert reranker.controller.snapshot()["inflight"] == 0
