"""Concurrent misses compute once while preserving errors and byte identity."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections.abc import Iterator
from threading import Barrier, Event

import pytest
from PIL import Image

from multimodal_memory.adapters import media as candidate


@pytest.fixture(autouse=True)
def clear_media_caches() -> Iterator[None]:
    """Keep tests independent of prior process cache state."""
    candidate._RESULTS.clear()
    candidate._RESULT_BYTES = 0
    yield
    candidate._RESULTS.clear()
    candidate._RESULT_BYTES = 0


def test_candidate_shares_concurrent_miss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path=tmp_path/'image.png'
    Image.new('RGB',(128,128),'red').save(path)
    source=candidate.media_ref(path,'image')
    barrier=Barrier(8)
    entered,release=Event(),Event()
    calls=[]
    pure=candidate._encode_bytes

    def counted(raw: bytes, edge: int, budget: int) -> tuple[str,int]:
        calls.append(1)
        entered.set()
        assert release.wait(5)
        return pure(raw,edge,budget)

    def call(_: int) -> tuple[str,int]:
        barrier.wait(timeout=5)
        return candidate.encode_media(source)

    monkeypatch.setattr(candidate,'_encode_bytes',counted)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(call,i) for i in range(8)]
        assert entered.wait(5)
        release.set()
        values=[f.result() for f in futures]
    assert len(calls)==1 and len(candidate._RESULTS)==1
    assert all(v==pure(Path(source.path).read_bytes(),1536,262144) for v in values)


def test_different_lock_keys_can_encode_concurrently(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sources=[]
    for i in range(64):
        path=tmp_path/f'{i}.png'
        Image.new('RGB',(64,64),(i,0,0)).save(path)
        source=candidate.media_ref(path,str(i))
        if not sources or int(source.sha256,16)%64 != int(sources[0].sha256,16)%64:
            sources.append(source)
        if len(sources)==2:
            break
    assert len(sources)==2
    barrier=Barrier(2)
    pure=candidate._encode_bytes

    def synchronized(raw: bytes, edge: int, budget: int) -> tuple[str,int]:
        barrier.wait(timeout=5)
        return pure(raw,edge,budget)

    monkeypatch.setattr(candidate,'_encode_bytes',synchronized)
    with ThreadPoolExecutor(max_workers=2) as pool:
        values=list(pool.map(candidate.encode_media,sources))
    assert values==[pure(Path(source.path).read_bytes(),1536,262144) for source in sources]


def test_failed_encoding_releases_lock_and_does_not_cache_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path=tmp_path/'image.png'
    Image.new('RGB',(64,64),'blue').save(path)
    source=candidate.media_ref(path,'image')
    pure=candidate._encode_bytes
    attempts=[]

    def transient(raw: bytes, edge: int, budget: int) -> tuple[str,int]:
        attempts.append(1)
        if len(attempts)==1:
            raise ValueError('synthetic codec failure')
        return pure(raw,edge,budget)

    monkeypatch.setattr(candidate,'_encode_bytes',transient)
    with pytest.raises(ValueError,match='synthetic codec'):
        candidate.encode_media(source)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(candidate.encode_media,source).result(timeout=5)==pure(Path(source.path).read_bytes(),1536,262144)
    assert len(attempts)==2


def test_original_identity_checks_and_fixed_bounds_survive(tmp_path: Path) -> None:
    candidate._RESULTS.clear()
    candidate._RESULT_BYTES = 0
    pure=candidate._encode_bytes
    path=tmp_path/'image.bmp'
    Image.new('RGB',(64,64),'red').save(path)
    source=candidate.media_ref(path,'image')
    assert candidate.encode_media(source)==pure(Path(source.path).read_bytes(),1536,262144)
    Image.new('RGB',(64,64),'blue').save(path)
    assert path.stat().st_size==source.byte_size
    with pytest.raises(ValueError,match='changed'):
        candidate.encode_media(source)
    assert len(candidate._ENCODING_LOCKS)==64
    assert len(candidate._RESULTS)<=candidate._MAX_RESULTS
    assert candidate._RESULT_BYTES<=candidate._MAX_RESULT_BYTES
    candidate._RESULTS.clear()
    candidate._RESULT_BYTES = 0
