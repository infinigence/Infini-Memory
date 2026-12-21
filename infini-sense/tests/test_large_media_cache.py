"""Bounded encoded results retain every original identity and failure check."""
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
import pytest
from PIL import Image
from multimodal_memory.adapters import media


@pytest.fixture(autouse=True)
def clear_caches() -> Iterator[None]:
    """Isolate result cache ownership between synthetic tests."""
    media._RESULTS.clear()
    media._RESULT_BYTES = 0
    yield
    media._RESULTS.clear()
    media._RESULT_BYTES = 0


def large_image(path: Path, color: str = 'red') -> media.MediaRef:
    """Create a valid large source without large compressed results."""
    Image.new('RGB', (1024, 1024), color).save(path)
    return media.media_ref(path, path.stem)


def test_large_results_reuse_identity_across_paths_and_separate_parameters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = large_image(tmp_path / 'first.bmp')
    copy = tmp_path / 'second.bmp'
    copy.write_bytes(Path(source.path).read_bytes())
    duplicate = media.media_ref(copy, 'different id')
    pure = media._encode_bytes
    calls = []
    def counted(raw: bytes, edge: int, budget: int) -> tuple[str, int]:
        calls.append((edge, budget))
        return pure(raw, edge, budget)
    monkeypatch.setattr(media, '_encode_bytes', counted)
    value = media.encode_media(source, 256, 16384)
    assert value == pure(Path(source.path).read_bytes(), 256, 16384)
    assert media.encode_media(duplicate, 256, 16384) == value
    assert len(calls) == 1
    assert media.encode_media(source, 128, 16384) != value
    media.encode_media(source, 256, 32768)
    assert calls == [(256, 16384), (128, 16384), (256, 32768)]
    assert len(media._RESULTS) == 3
    assert all(not isinstance(part, bytes) for key in media._RESULTS for part in key)


def test_cached_large_source_same_size_replacement_and_removal_still_fail(tmp_path: Path) -> None:
    path = tmp_path / 'source.bmp'
    source = large_image(path)
    media.encode_media(source, 128, 16384)
    large_image(path, 'blue')
    assert path.stat().st_size == source.byte_size
    with pytest.raises(ValueError, match='changed'):
        media.encode_media(source, 128, 16384)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        media.encode_media(source, 128, 16384)


def test_same_large_image_concurrent_miss_computes_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = large_image(tmp_path / 'source.bmp')
    pure = media._encode_bytes
    barrier = Barrier(8)
    entered, release = Event(), Event()
    calls = []
    def blocked(raw: bytes, edge: int, budget: int) -> tuple[str, int]:
        calls.append(1)
        entered.set()
        assert release.wait(5)
        return pure(raw, edge, budget)
    def call(_: int) -> tuple[str, int]:
        barrier.wait(timeout=5)
        return media.encode_media(source, 128, 16384)
    monkeypatch.setattr(media, '_encode_bytes', blocked)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(call, i) for i in range(8)]
        assert entered.wait(5)
        release.set()
        values = [future.result(timeout=5) for future in futures]
    assert len(calls) == 1 and len(media._RESULTS) == 1
    assert all(value == pure(Path(source.path).read_bytes(), 128, 16384) for value in values)


def test_large_cache_eviction_is_lru_and_budget_bypass_remains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(media, "_MAX_RESULTS", 16)
    source = large_image(tmp_path / 'source.bmp')
    for edge in range(64, 80):
        media.encode_media(source, edge, 16384)
    first = next(iter(media._RESULTS))
    media.encode_media(source, 64, 16384)
    second = next(iter(media._RESULTS))
    media.encode_media(source, 80, 16384)
    assert len(media._RESULTS) == 16
    assert first in media._RESULTS and second not in media._RESULTS
    frozen = dict(media._RESULTS)
    media.encode_media(source, 128, 2097152)
    assert dict(media._RESULTS) == frozen
    assert sum(len(v[0]) for v in media._RESULTS.values()) == media._RESULT_BYTES <= media._MAX_RESULT_BYTES


def test_large_codec_exception_is_not_cached_and_releases_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = large_image(tmp_path / 'source.bmp')
    pure = media._encode_bytes
    calls = []
    def transient(raw: bytes, edge: int, budget: int) -> tuple[str, int]:
        calls.append(1)
        if len(calls) == 1:
            raise ValueError('synthetic codec failure')
        return pure(raw, edge, budget)
    monkeypatch.setattr(media, '_encode_bytes', transient)
    with pytest.raises(ValueError, match='synthetic codec'):
        media.encode_media(source, 128, 16384)
    assert not media._RESULTS
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(media.encode_media, source, 128, 16384).result(timeout=5) == pure(Path(source.path).read_bytes(), 128, 16384)
    assert len(calls) == 2


def test_distinct_large_image_stripes_do_not_hold_global_lock_during_codec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sources = []
    for i in range(64):
        path = tmp_path / f'{i}.bmp'
        Image.new('RGB', (1024, 1024), (i, 0, 0)).save(path)
        source = media.media_ref(path, str(i))
        if not sources or int(source.sha256, 16) % 64 != int(sources[0].sha256, 16) % 64:
            sources.append(source)
        if len(sources) == 2:
            break
    barrier = Barrier(2)
    pure = media._encode_bytes
    def synchronized(raw: bytes, edge: int, budget: int) -> tuple[str, int]:
        barrier.wait(timeout=5)
        return pure(raw, edge, budget)
    monkeypatch.setattr(media, '_encode_bytes', synchronized)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(media.encode_media, source, 128, 16384) for source in sources]
        results = [f.result(timeout=5) for f in futures]
    assert results == [pure(Path(s.path).read_bytes(), 128, 16384) for s in sources]
