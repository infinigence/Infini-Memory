"""Derived view retirement must not invalidate an in-flight source-locked query."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Any
import numpy as np
import pytest
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.models import MemoryScope,MemoryUnit,Observation
from test_cosine_search_concurrency import SyntheticEmbedder


def publish_source(repository: QdrantRepository) -> MemoryScope:
    """Create an authentic local publication without external model requests."""
    scope=MemoryScope(corpus_id='synthetic',sample_id='sample')
    observation=Observation(corpus_id=scope.corpus_id,sample_id=scope.sample_id,id='source',session_id='s',sequence=0,text='literal source')
    repository.publish(scope,[MemoryUnit(id='unit',observation=observation,text=observation.text)])
    repository.units(scope)
    return scope


def test_clear_views_waits_for_source_locked_query(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold a real cosine operation while another worker retires derived views."""
    first_norm,clear_started,clear_done,release=(Event() for _ in range(4))
    original=np.linalg.norm;captured=[]
    with QdrantRepository(tmp_path,SyntheticEmbedder()) as repository:
        scope=publish_source(repository)
        def capture(value: Any,*args: Any,**kwargs: Any) -> Any:
            if getattr(value,'ndim',0)==2:captured.append(value)
            return original(value,*args,**kwargs)
        with monkeypatch.context() as context:
            context.setattr(np.linalg,'norm',capture)
            before=repository.search(scope,[[1.,0.]],1)
        assert len(captured)==1
        def norm(value: Any,*args: Any,**kwargs: Any) -> Any:
            result=original(value,*args,**kwargs)
            if getattr(value,'ndim',0)==2 and np.shares_memory(value,captured[0]):
                first_norm.set();assert release.wait(5)
            return result
        monkeypatch.setattr(np.linalg,'norm',norm)
        def clear() -> None:
            clear_started.set();repository.clear_views();clear_done.set()
        exception=None;result=None
        with ThreadPoolExecutor(max_workers=2) as executor:
            querying=executor.submit(repository.search,scope,[[1.,0.]],1)
            try:
                assert first_norm.wait(5)
                clearing=executor.submit(clear);assert clear_started.wait(5)
                completed_early=clear_done.wait(.15)
            finally:release.set()
            try:result=querying.result(5)
            except Exception as error:exception=type(error).__name__
            clearing.result(5)
        assert not completed_early
        assert exception is None and result==before
        assert not repository.search_clients and not repository.original_units and not repository.views


def test_clear_views_rebuilds_original_source(tmp_path: Path) -> None:
    """Cleanup changes derived object lifetime while preserving durable publication."""
    with QdrantRepository(tmp_path,SyntheticEmbedder()) as repository:
        scope=publish_source(repository);before=repository.search(scope,[[1.,0.]],1)
        client=repository._sample_client(scope);manifest=repository.manifest_path.read_bytes()
        with repository.lock:repository.clear_views()
        assert repository.search(scope,[[1.,0.]],1)==before
        assert repository._sample_client(scope) is not client
        assert repository.manifest_path.read_bytes()==manifest


def test_failed_retirement_releases_query_lock(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    """A propagated client close failure must release the cleanup serialization."""
    with QdrantRepository(tmp_path,SyntheticEmbedder()) as repository:
        scope=publish_source(repository);client=repository._sample_client(scope)
        def failure() -> None:raise RuntimeError('synthetic close failure')
        with monkeypatch.context() as context:
            context.setattr(client,'close',failure)
            with pytest.raises(RuntimeError,match='synthetic close failure'):repository.clear_views()
        def acquire_elsewhere() -> bool:
            acquired=repository.lock.acquire(timeout=2)
            if acquired:repository.lock.release()
            return acquired
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(acquire_elsewhere).result(3)
        repository.clear_views()
