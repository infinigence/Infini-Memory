"""Persistent numeric cache preserves strict writes and in-flight failure propagation."""
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient
from multimodal_memory.adapters.embedding_cache import EmbeddingCache
from multimodal_memory.models import EmbeddingInput

class FakeEmbedder:
    dimension=4
    identity='test-p12'
    def __init__(self) -> None:self.items=0
    def embed(self,inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        self.items+=len(inputs)
        return [[1,len(i.text),3,4] for i in inputs]

@pytest.mark.parametrize('vector',[[],[1,2],[1,float('nan'),2,3],[1,float('inf'),2,3]])
def test_invalid_output_rejected_before_upload(tmp_path: Path,vector: list[float]) -> None:
    fake=FakeEmbedder()
    with closing(QdrantClient(path=str(tmp_path))) as client:
        cache=EmbeddingCache(client,fake)
        with patch.object(fake,'embed',return_value=[vector]),patch.object(client,'upload_collection',side_effect=AssertionError('Invalid vector must not publish')):
            with pytest.raises(ValueError):cache.embed([EmbeddingInput(text='a')])
        assert cache.misses==0 and not cache.inflight
        assert client.count(cache.collection).count==0
        assert len(cache.embed([EmbeddingInput(text='a')]))==1

def test_reopen_duplicates_and_frozen_cache(tmp_path: Path) -> None:
    fake=FakeEmbedder();inputs=[EmbeddingInput(text='a'),EmbeddingInput(text='a'),EmbeddingInput(text='b')]
    with closing(QdrantClient(path=str(tmp_path))) as client:
        cache=EmbeddingCache(client,fake);values=cache.embed(inputs)
        assert fake.items==2 and cache.misses==2
    with closing(QdrantClient(path=str(tmp_path))) as client:
        cache=EmbeddingCache(client,fake);before=fake.items
        assert cache.embed(inputs,require_cached=True)==values and fake.items==before
        with pytest.raises(ValueError):cache.embed([EmbeddingInput(text='missing')],require_cached=True)
        assert fake.items==before

def test_failed_write_unblocks_same_key_waiter_and_retries(tmp_path: Path) -> None:
    entered=Event();release=Event();waiter_seen=Event()
    fake=FakeEmbedder()
    with closing(QdrantClient(path=str(tmp_path))) as client:
        cache=EmbeddingCache(client,fake);original_retrieve=client.retrieve
        def retrieve(*args,**kwargs):
            result=original_retrieve(*args,**kwargs)
            if entered.is_set():waiter_seen.set()
            return result
        def blocked(inputs):
            entered.set();assert release.wait(5);return fake.embed(inputs)
        original_embed=fake.embed
        def blocked_embed(inputs):
            entered.set();assert release.wait(5);return original_embed(inputs)
        with patch.object(fake,'embed',side_effect=blocked_embed),patch.object(client,'retrieve',side_effect=retrieve),patch.object(client,'upload_collection',side_effect=RuntimeError('write failed')):
            with ThreadPoolExecutor(max_workers=2) as pool:
                owner=pool.submit(cache.embed,[EmbeddingInput(text='x')]);assert entered.wait(5)
                waiter=pool.submit(cache.embed,[EmbeddingInput(text='x')]);assert waiter_seen.wait(5)
                release.set()
                for task in (owner,waiter):
                    with pytest.raises(RuntimeError,match='write failed'):task.result(timeout=5)
        assert not cache.inflight and cache.misses==0
        assert cache.embed([EmbeddingInput(text='x')])==[[1,1,3,4]]


def test_other_keys_work_while_network_owner_waits(tmp_path: Path) -> None:
    fake=FakeEmbedder();entered=Event();release=Event();original=fake.embed
    def block(inputs):
        if inputs[0].text=='slow':entered.set();assert release.wait(5)
        return original(inputs)
    with closing(QdrantClient(path=str(tmp_path))) as client:
        cache=EmbeddingCache(client,fake)
        with patch.object(fake,'embed',side_effect=block),ThreadPoolExecutor(max_workers=2) as pool:
            slow=pool.submit(cache.embed,[EmbeddingInput(text='slow')]);assert entered.wait(5)
            fast=pool.submit(cache.embed,[EmbeddingInput(text='fast')])
            try:assert len(fast.result(timeout=2))==1
            finally:release.set()
            assert len(slow.result(timeout=5))==1
