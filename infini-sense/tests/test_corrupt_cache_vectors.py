"""Existing invalid vectors must fail without implicit provider calls or repairs."""

import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient, models

from multimodal_memory.adapters.embedding_cache import EmbeddingCache
from multimodal_memory.models import EmbeddingInput


class OfflineEmbedder:
    """Observe provider work using deterministic synthetic vectors."""

    dimension = 4
    identity = "synthetic-corrupt-vector-test"

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Return finite vectors and count each provider boundary crossing."""
        self.calls += 1
        return [[1.0, 0.5, 0.25, 0.125] for _ in inputs]


def seed_missing_vector(path: Path, embedder: OfflineEmbedder) -> EmbeddingInput:
    """Leave a real persisted point with valid provenance but no dense vector."""
    item = EmbeddingInput(text="synthetic damaged entry")
    with closing(QdrantClient(path=str(path))) as client:
        cache = EmbeddingCache(client, embedder)
        key = cache.key(item)
        client.upsert(
            cache.collection,
            [models.PointStruct(
                id=key,
                vector=[1.0, 0.5, 0.25, 0.125],
                payload={"schema": 1, "model": embedder.identity},
            )],
        )
        client.delete_vectors(cache.collection, vectors=[""], points=[key])
    return item


def snapshot(client: QdrantClient, cache: EmbeddingCache, key: str) -> str:
    """Compare the entire surviving point, including vector and payload."""
    records = client.retrieve(cache.collection, ids=[key], with_vectors=True)
    return json.dumps([row.model_dump() for row in records], sort_keys=True)


@pytest.mark.parametrize("require_cached", [False, True])
@pytest.mark.parametrize("include_missing", [False, True])
def test_persisted_missing_vector_is_not_regenerated(
    tmp_path: Path, require_cached: bool, include_missing: bool
) -> None:
    embedder = OfflineEmbedder()
    item = seed_missing_vector(tmp_path, embedder)
    with closing(QdrantClient(path=str(tmp_path))) as client:
        cache = EmbeddingCache(client, embedder)
        key = cache.key(item)
        before = snapshot(client, cache, key)
        inputs = [EmbeddingInput(text="genuinely absent")] if include_missing else []
        inputs.extend([item, item])
        with pytest.raises(ValueError, match="Invalid embedding cache vector"):
            cache.embed(inputs, require_cached=require_cached)
        assert embedder.calls == cache.hits == cache.misses == 0
        assert cache.inflight == {}
        assert snapshot(client, cache, key) == before
        assert client.count(cache.collection).count == 1


@pytest.mark.parametrize("vector", [
    [], [1.0, 2.0], [1.0, float("nan"), 2.0, 3.0],
    [1.0, float("inf"), 2.0, 3.0], None,
])
@pytest.mark.parametrize("require_cached", [False, True])
def test_invalid_read_shapes_fail_before_any_provider_or_write(
    tmp_path: Path, vector: list[float] | None, require_cached: bool
) -> None:
    embedder = OfflineEmbedder()
    with closing(QdrantClient(path=str(tmp_path))) as client:
        cache = EmbeddingCache(client, embedder)
        item = EmbeddingInput(text="synthetic input")
        record = models.Record(
            id=cache.key(item), vector=vector,
            payload={"schema": 1, "model": embedder.identity},
        )
        # Malformed dimension/NaN records are injected at the SDK read boundary;
        # a persisted deleted vector is exercised separately without a stub.
        with patch.object(client, "retrieve", return_value=[record]):
            with pytest.raises(ValueError, match="Invalid embedding cache vector"):
                cache.embed([item], require_cached=require_cached)
        assert embedder.calls == cache.hits == cache.misses == 0
        assert cache.inflight == {}
        assert client.count(cache.collection).count == 0


def test_concurrent_invalid_reads_leave_no_inflight_and_explicit_repair_works(
    tmp_path: Path,
) -> None:
    embedder = OfflineEmbedder()
    item = seed_missing_vector(tmp_path, embedder)
    with closing(QdrantClient(path=str(tmp_path))) as client:
        cache = EmbeddingCache(client, embedder)
        key = cache.key(item)
        before = snapshot(client, cache, key)
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(cache.embed, [item]) for _ in range(8)]
            for future in futures:
                with pytest.raises(ValueError, match="Invalid embedding cache vector"):
                    future.result(timeout=5)
        assert embedder.calls == cache.hits == cache.misses == 0
        assert cache.inflight == {}
        assert snapshot(client, cache, key) == before

        # Recovery requires an explicit data repair rather than a read side effect.
        client.update_vectors(cache.collection, [models.PointVectors(
            id=key, vector=[1.0, 0.5, 0.25, 0.125],
        )])
        expected = client.retrieve(cache.collection, ids=[key], with_vectors=True)[0].vector
        repaired = snapshot(client, cache, key)
        assert cache.embed([item, item], require_cached=True) == [expected, expected]
        assert embedder.calls == cache.misses == 0 and cache.hits == 2
        assert snapshot(client, cache, key) == repaired


def test_true_miss_retains_existing_generation_and_frozen_contract(tmp_path: Path) -> None:
    embedder = OfflineEmbedder()
    with closing(QdrantClient(path=str(tmp_path))) as client:
        cache = EmbeddingCache(client, embedder)
        item = EmbeddingInput(text="absent input")
        with pytest.raises(ValueError, match="requires complete embedding cache"):
            cache.embed([item], require_cached=True)
        assert embedder.calls == 0 and cache.inflight == {}
        cache.embed([item, item])
        assert embedder.calls == cache.misses == 1
        assert client.count(cache.collection).count == 1
        expected = client.retrieve(
            cache.collection, ids=[cache.key(item)], with_vectors=True,
        )[0].vector
        assert cache.embed([item], require_cached=True) == [expected]
        assert embedder.calls == cache.misses == cache.hits == 1
