"""Cache hits must prove their model/schema identity before vector reuse."""
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models

from multimodal_memory.adapters.embedding_cache import EmbeddingCache
from multimodal_memory.models import EmbeddingInput


class OfflineEmbedder:
    """Synthetic finite vectors and an observable provider boundary."""
    dimension = 4
    identity = 'synthetic-model-v1'

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Count calls so corrupted cache cannot silently trigger regeneration."""
        self.calls += 1
        return [[1.0, 0.5, 0.25, 0.125] for _ in inputs]


@pytest.mark.parametrize('payload', [
    {'schema':1,'model':'other-model'},
    {'schema':2,'model':'synthetic-model-v1'},
    {'schema':True,'model':'synthetic-model-v1'},
    {'schema':'1','model':'synthetic-model-v1'},
    {'schema':1.0,'model':'synthetic-model-v1'},
    {'schema':1},
    {'model':'synthetic-model-v1'},
    {'schema':1,'model':'synthetic-model-v1','unrecognized':True},
])
@pytest.mark.parametrize('require_cached', [False, True])
def test_persisted_invalid_identity_is_rejected_without_mutation_or_provider_call(
    tmp_path: Path, payload: dict[str, object], require_cached: bool
) -> None:
    embedder = OfflineEmbedder()
    item = EmbeddingInput(text='public synthetic input')
    client = QdrantClient(path=str(tmp_path))
    cache = EmbeddingCache(client, embedder)
    key = cache.key(item)
    client.upsert(cache.collection, [models.PointStruct(id=key,vector=[1.,.5,.25,.125],payload=payload)])
    client.close()
    client = QdrantClient(path=str(tmp_path))
    try:
        cache = EmbeddingCache(client, embedder)
        with pytest.raises(ValueError, match='cache identity'):
            cache.embed([item], require_cached=require_cached)
        assert embedder.calls == 0 and cache.hits == 0 and cache.misses == 0
        assert cache.inflight == {}
        assert client.retrieve(cache.collection,ids=[key])[0].payload == payload
    finally:
        client.close()


def test_valid_persisted_identity_reuses_original_vectors(tmp_path: Path) -> None:
    embedder = OfflineEmbedder()
    item = EmbeddingInput(text='public synthetic input')
    client = QdrantClient(path=str(tmp_path))
    try:
        cache = EmbeddingCache(client, embedder)
        cache.embed([item])
    finally:
        client.close()
    client = QdrantClient(path=str(tmp_path))
    try:
        cache = EmbeddingCache(client, embedder)
        original = client.retrieve(cache.collection,ids=[cache.key(item)],with_vectors=True)[0].vector
        assert cache.embed([item],require_cached=True) == [original]
        assert embedder.calls == 1 and cache.hits == 1 and cache.misses == 0
    finally:
        client.close()


def test_concurrent_corrupt_cache_reads_fail_without_inflight_work(tmp_path: Path) -> None:
    embedder = OfflineEmbedder()
    client = QdrantClient(path=str(tmp_path))
    try:
        cache = EmbeddingCache(client, embedder)
        item = EmbeddingInput(text='public input')
        client.upsert(cache.collection,[models.PointStruct(id=cache.key(item),vector=[1.,.5,.25,.125],payload={'schema':1,'model':'wrong'})])
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(cache.embed,[item]) for _ in range(8)]
            for future in futures:
                with pytest.raises(ValueError, match='cache identity'):
                    future.result()
        assert embedder.calls == 0 and cache.inflight == {} and cache.hits == 0
    finally:
        client.close()
