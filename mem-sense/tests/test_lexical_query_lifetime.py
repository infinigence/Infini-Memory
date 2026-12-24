"""Regression tests for current lexical sources and safe query-local cached view lifetime."""
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, Lock, RLock
from types import TracebackType
from typing import Any

import pytest
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.indexing.chunking import chunk_observations
from multimodal_memory.models import AnswerResult, EmbeddingInput, Evidence, MemoryQuery, MemoryScope, Observation
from multimodal_memory.runtime.config import Settings
from multimodal_memory.service import MemoryService

class ControlledEmbedder:
    """Finite deterministic synthetic vectors; no physical model requests."""
    dimension = 4
    identity = 's131-controlled-local-v1'

    def __init__(self) -> None:
        self.inputs = 0

    def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Count explicit local inputs and return a fixed valid synthetic space."""
        self.inputs += len(inputs)
        return [[1.0, 2.0, 1.0, 1.0] for _ in inputs]

class CaptureGenerator:
    """Capture literal Evidence without using a Reader or interpreting a benchmark answer."""

    def __init__(self) -> None:
        self.evidence: list[Evidence] = []

    def answer(self, query: MemoryQuery, evidence: Evidence) -> AnswerResult:
        """Retain exact current-source transport and return only a synthetic acknowledgement."""
        self.evidence.append(evidence)
        return AnswerResult(text='synthetic acknowledgement', citations=evidence.citations)

class AfterReleaseGate:
    """Synchronize one actual lexical lock exit after releasing its underlying RLock."""

    def __init__(self) -> None:
        self._lock = RLock()
        self.entered, self.resume = (Event(), Event())
        self.armed = True

    def __enter__(self) -> 'AfterReleaseGate':
        """Keep the original reentrant mutual exclusion while constructing a lexical view."""
        self._lock.acquire()
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None) -> None:
        """Release before blocking; another operation is free to clear the original cache."""
        block = self.armed
        self.armed = False
        self._lock.release()
        if block:
            self.entered.set()
            assert self.resume.wait(5), 'synthetic boundary synchronization timed out'

def scope(sample: str='main') -> MemoryScope:
    """Create an explicit synthetic isolated repository scope."""
    return MemoryScope(corpus_id='s131-control', sample_id=sample)

def observation(text: str, sample: str='main') -> Observation:
    """Keep the same raw source identifier across a literal content replacement."""
    return Observation(corpus_id='s131-control', sample_id=sample, id='observation', session_id='session', sequence=0, speaker='user', text=text)

@pytest.mark.parametrize('shared', [False, True])
def test_actual_republished_source_is_current(tmp_path: Path, shared: bool) -> None:
    """Discard stale source values even when unit IDs are identical and another service publishes."""
    settings = Settings(root=tmp_path, dimension=4, mode='lexical', rerank_enabled=False)
    capture = CaptureGenerator()
    with QdrantRepository(tmp_path / 'db', ControlledEmbedder()) as repository:
        service = MemoryService(repository, capture, settings)
        service.ingest(scope(), [observation('amber')])
        old_query = MemoryQuery(text='amber', scope=scope())
        service.query(old_query)
        key = old_query.scope.model_dump_json()
        old_index = service.lexical_views[key]
        if shared:
            other = MemoryService(repository, CaptureGenerator(), settings)
            other.ingest(scope(), [observation('birch')])
        else:
            repository.publish(scope(), chunk_observations([observation('birch')], settings))
        visible = repository.units(scope())
        assert [unit.id for unit in visible] == [unit.id for unit in old_index.units]
        assert service.query(old_query).status == 'insufficient_evidence'
        assert len(capture.evidence) == 1 and service.lexical_views[key] is not old_index
        assert service.lexical_views[key].units == visible
        assert service.query(MemoryQuery(text='birch', scope=scope())).status == 'ok'
        assert 'birch' in capture.evidence[-1].text and 'amber' not in capture.evidence[-1].text

@pytest.mark.parametrize('clear_method', ['ingest', 'external'])
def test_real_clear_after_unlock_preserves_query_reference(tmp_path: Path, clear_method: str) -> None:
    """Use the actual old failure boundary, with real ingest or external cache clearing."""
    settings = Settings(root=tmp_path, dimension=4, mode='lexical', rerank_enabled=False)
    capture = CaptureGenerator()
    with QdrantRepository(tmp_path / 'db', ControlledEmbedder()) as repository:
        service = MemoryService(repository, capture, settings)
        service.ingest(scope(), [observation('amber')])
        query = MemoryQuery(text='amber', scope=scope())
        service.query(query)
        original = capture.evidence[-1]
        gate = AfterReleaseGate()
        service.lexical_lock = gate
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(service.query, query)
            try:
                assert gate.entered.wait(5)
                if clear_method == 'ingest':
                    service.ingest(scope('other'), [observation('birch', 'other')])
                else:
                    service.lexical_views.clear()
                assert not service.lexical_views
            finally:
                gate.resume.set()
            assert future.result(timeout=5).status == 'ok'
        assert capture.evidence[-1] == original and len(capture.evidence) == 2
        assert service.query(query).status == 'ok' and capture.evidence[-1] == original

def candidate_module() -> Any:
    """Access the actual production service namespace for index construction counting."""
    import sys
    return sys.modules['multimodal_memory.service']

def test_unchanged_scope_cache_hit_does_not_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Idempotent and unrelated publications retain current values and the same cached index."""
    settings = Settings(root=tmp_path, dimension=4, mode='lexical', rerank_enabled=False)
    module = candidate_module()
    original_bm25 = module.BM25Index
    calls = []

    def build(units: Any) -> Any:
        calls.append(1)
        return original_bm25(units)
    monkeypatch.setattr(module, 'BM25Index', build)
    capture = CaptureGenerator()
    with QdrantRepository(tmp_path / 'db', ControlledEmbedder()) as repository:
        service = MemoryService(repository, capture, settings)
        service.ingest(scope(), [observation('amber')])
        query = MemoryQuery(text='amber', scope=scope())
        service.query(query)
        index = service.lexical_views[query.scope.model_dump_json()]
        expected = capture.evidence[-1]
        repository.publish(scope(), chunk_observations([observation('amber')], settings))
        service.query(query)
        repository.publish(scope('other'), chunk_observations([observation('birch', 'other')], settings))
        service.query(query)
        assert calls == [1] and service.lexical_views[query.scope.model_dump_json()] is index
        assert all((value == expected for value in capture.evidence))

def test_concurrent_cold_query_builds_one_original_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The existing lock still shares one index across eight concurrent cold queries."""
    settings = Settings(root=tmp_path, dimension=4, mode='lexical', rerank_enabled=False)
    module = candidate_module()
    original_bm25 = module.BM25Index
    counter = []
    lock, barrier = (Lock(), Barrier(8))

    def build(units: Any) -> Any:
        with lock:
            counter.append(1)
        return original_bm25(units)
    monkeypatch.setattr(module, 'BM25Index', build)
    capture = CaptureGenerator()
    with QdrantRepository(tmp_path / 'db', ControlledEmbedder()) as repository:
        service = MemoryService(repository, capture, settings)
        service.ingest(scope(), [observation('amber')])
        query = MemoryQuery(text='amber', scope=scope())

        def run() -> Any:
            barrier.wait(timeout=5)
            return service.query(query)
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(lambda _: run(), range(8)))
        assert counter == [1] and all((result.status == 'ok' for result in results))
        assert len(capture.evidence) == 8 and all((value == capture.evidence[0] for value in capture.evidence))

def test_future_and_session_visibility_remain_strict(tmp_path: Path) -> None:
    """Refresh only current visible sources, with separate scope keys and no future contribution."""
    settings = Settings(root=tmp_path, dimension=4, mode='lexical', rerank_enabled=False)
    past = observation('amber').model_copy(update={'session_id': 'past'})
    future = observation('birch').model_copy(update={'id': 'future', 'sequence': 1, 'session_id': 'future'})
    with QdrantRepository(tmp_path / 'db', ControlledEmbedder()) as repository:
        service = MemoryService(repository, CaptureGenerator(), settings)
        service.ingest(scope(), [past, future])
        restricted = scope().model_copy(update={'max_sequence': 0})
        sessions = scope().model_copy(update={'allowed_session_ids': ('past',)})
        assert service.query(MemoryQuery(text='birch', scope=restricted)).status == 'insufficient_evidence'
        assert service.query(MemoryQuery(text='birch', scope=sessions)).status == 'insufficient_evidence'
        assert service.query(MemoryQuery(text='birch', scope=scope())).status == 'ok'
        changed = future.model_copy(update={'text': 'cedar'})
        repository.publish(scope(), chunk_observations([past, changed], settings))
        assert service.query(MemoryQuery(text='birch', scope=scope())).status == 'insufficient_evidence'
        assert service.query(MemoryQuery(text='cedar', scope=scope())).status == 'ok'
        for visible_scope in (restricted, sessions):
            assert all((value.observation.sequence == 0 for value in service.lexical_views[visible_scope.model_dump_json()].units))
