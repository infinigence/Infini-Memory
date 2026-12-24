"""Concurrent local cosine queries must preserve normalized source vectors."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from qdrant_client import models
from qdrant_client.local import distances

from multimodal_memory.adapters.embedding_cache import point_id
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.models import EmbeddingInput, MemoryScope, MemoryUnit, Observation


class SyntheticEmbedder:
    """Provide local source vectors without any external model service."""

    identity = "cosine-search-concurrency"
    dimension = 2

    def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Return fixed finite vectors for a minimal local publication."""
        return [[1.0, 0.0] for _ in inputs]


def publish(repository: QdrantRepository) -> tuple[MemoryScope, models.ScoredPoint]:
    """Create authentic source identity for the library distance test double."""
    scope = MemoryScope(corpus_id="synthetic", sample_id="sample")
    observation = Observation(id="source", corpus_id=scope.corpus_id,
                              sample_id=scope.sample_id, session_id="s", sequence=0,
                              text="literal source")
    unit = MemoryUnit(id="unit", observation=observation, text=observation.text)
    version = repository.publish(scope, [unit])
    repository.units(scope)
    point = models.ScoredPoint(id=point_id(version + unit.id), version=0, score=1.0,
        payload={"corpus_id": scope.corpus_id, "sample_id": scope.sample_id,
                 "session_id": "s", "sequence": 0, "version": version,
                 "unit_id": unit.id})
    return scope, point


def test_shared_cosine_normalization_is_not_applied_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pause the first norm so a concurrent query can expose in-place double division."""
    first_norm, second_started, second_norm, release = (Event() for _ in range(4))
    counter_lock = Lock()
    norm_calls = 0
    original_norm = np.linalg.norm
    # Float32 unit vectors can have a slightly non-unit norm after rounding.
    shared_vectors = np.array([[1.000001, 0.0]], dtype=np.float32)

    def norm(value: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal norm_calls
        result = original_norm(value, *args, **kwargs)
        if getattr(value, "ndim", 0) == 2:
            with counter_lock:
                norm_calls += 1
                ordinal = norm_calls
            if ordinal == 1:
                first_norm.set()
                assert release.wait(timeout=5)
            elif ordinal == 2:
                second_norm.set()
        return result

    with QdrantRepository(tmp_path, SyntheticEmbedder()) as repository:
        scope, point = publish(repository)
        client = repository._sample_client(scope)

        def query_points(*args: Any, **kwargs: Any) -> Any:
            score = float(distances.cosine_similarity(np.array(kwargs["query"]), shared_vectors)[0])
            return SimpleNamespace(points=[point.model_copy(update={"score": score})])

        monkeypatch.setattr(client, "query_points", query_points)
        monkeypatch.setattr(distances.np.linalg, "norm", norm)

        def second() -> Any:
            second_started.set()
            return repository.search(scope, [[1.0, 0.0]], 1)

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(repository.search, scope, [[1.0, 0.0]], 1)
            try:
                assert first_norm.wait(timeout=5)
                other = pool.submit(second)
                assert second_started.wait(timeout=5)
                second_norm.wait(timeout=.2)
            finally:
                release.set()
            results = [first.result(timeout=5), other.result(timeout=5)]
        assert shared_vectors.tolist() == [[1.0, 0.0]]
        assert [hits[0].score for hits in results] == [1.0, 1.0]


def test_failed_query_releases_serialization_for_the_next_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A library failure must not block later source-validated queries."""
    with QdrantRepository(tmp_path, SyntheticEmbedder()) as repository:
        scope, point = publish(repository)
        client = repository._sample_client(scope)
        calls = 0

        def query_points(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("synthetic local cosine failure")
            return SimpleNamespace(points=[point])

        monkeypatch.setattr(client, "query_points", query_points)
        with pytest.raises(RuntimeError, match="synthetic local cosine failure"):
            repository.search(scope, [[1.0, 0.0]], 1)
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(repository.search, scope, [[1.0, 0.0]], 1).result(timeout=5)
        assert result[0].unit.observation.id == "source" and result[0].score == 1.0
