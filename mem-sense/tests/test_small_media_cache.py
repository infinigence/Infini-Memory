"""Result-only media caches preserve bytes, identity checks and concurrency."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

from PIL import Image
import pytest

from multimodal_memory.adapters import media


@pytest.fixture(autouse=True)
def reset() -> Iterator[None]:
    """Each test owns an initially empty bounded cache."""
    media._RESULTS.clear()
    media._RESULT_BYTES = 0
    yield
    media._RESULTS.clear()
    media._RESULT_BYTES = 0


def source(path: Path, *, large: bool = False, color: str = 'red') -> media.MediaRef:
    """Use real valid pixels with deterministic encoded and raw sizes."""
    Image.new('RGB', (1024, 1024) if large else (128, 128), color).save(path)
    return media.media_ref(path, path.stem)


@pytest.mark.parametrize('large', [False, True])
def test_same_content_reuses_output_without_raw_keys_and_separates_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, large: bool,
) -> None:
    first = source(tmp_path/'first.bmp', large=large)
    second_path = tmp_path/'second.bmp'
    second_path.write_bytes(Path(first.path).read_bytes())
    second = media.media_ref(second_path, 'another-id')
    pure = media._encode_bytes
    calls = []
    def counted(raw: bytes, edge: int, budget: int) -> tuple[str, int]:
        calls.append((edge, budget))
        return pure(raw, edge, budget)
    monkeypatch.setattr(media, '_encode_bytes', counted)
    result = media.encode_media(first, 128, 16384)
    assert result == pure(Path(first.path).read_bytes(), 128, 16384)
    assert media.encode_media(second, 128, 16384) == result
    assert calls == [(128, 16384)]
    media.encode_media(first, 64, 16384)
    media.encode_media(first, 128, 32768)
    assert calls == [(128, 16384), (64, 16384), (128, 32768)]
    cache = media._RESULTS
    assert len(cache) == 3
    assert all(not isinstance(part, bytes) for key in cache for part in key)
    assert all(type(value[0]) is str and type(value[1]) is int for value in cache.values())


@pytest.mark.parametrize('large', [False, True])
def test_cached_file_same_size_change_and_removal_still_fail(tmp_path: Path, large: bool) -> None:
    path = tmp_path/'image.bmp'
    ref = source(path, large=large)
    media.encode_media(ref, 128, 16384)
    source(path, large=large, color='blue')
    assert path.stat().st_size == ref.byte_size
    with pytest.raises(ValueError, match='changed'):
        media.encode_media(ref, 128, 16384)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        media.encode_media(ref, 128, 16384)


@pytest.mark.parametrize('large', [False, True])
def test_lru_capacity_and_large_budget_bypass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, large: bool) -> None:
    capacity = 3
    monkeypatch.setattr(media, "_MAX_RESULTS", capacity)
    ref = source(tmp_path/'image.bmp', large=large)
    cache = media._RESULTS
    for edge in range(64, 64+capacity):
        media.encode_media(ref, edge, 16384)
    first = next(iter(cache))
    media.encode_media(ref, 64, 16384)
    second = next(iter(cache))
    media.encode_media(ref, 64+capacity, 16384)
    assert len(cache) == capacity and first in cache and second not in cache
    snapshot = list(cache.items())
    media.encode_media(ref, 128, 2097152)
    assert list(cache.items()) == snapshot


def test_small_and_large_results_share_lru_capacity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(media, "_MAX_RESULTS", 3)
    small = source(tmp_path/'small.bmp')
    large = source(tmp_path/'large.bmp', large=True)
    media.encode_media(large, 128, 16384)
    large_key = next(iter(media._RESULTS))
    media.encode_media(small, 64, 16384)
    media.encode_media(small, 65, 16384)
    media.encode_media(large, 128, 16384)
    media.encode_media(small, 66, 16384)
    assert len(media._RESULTS) == 3 and large_key in media._RESULTS
    assert media._RESULT_BYTES == sum(len(v[0]) for v in media._RESULTS.values())


@pytest.mark.parametrize('large', [False, True])
def test_concurrent_miss_computes_once_and_failures_are_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, large: bool,
) -> None:
    ref = source(tmp_path/'image.bmp', large=large)
    pure = media._encode_bytes
    entered, release = Event(), Event()
    barrier = Barrier(8)
    calls = []
    def counted(raw: bytes, edge: int, budget: int) -> tuple[str, int]:
        calls.append(1)
        if len(calls) == 1:
            raise ValueError('synthetic failure')
        entered.set()
        assert release.wait(5)
        return pure(raw, edge, budget)
    monkeypatch.setattr(media, '_encode_bytes', counted)
    with pytest.raises(ValueError, match='synthetic failure'):
        media.encode_media(ref, 128, 16384)
    assert not media._RESULTS and media._RESULT_BYTES == 0
    def one(_: int) -> tuple[str, int]:
        barrier.wait(timeout=5)
        return media.encode_media(ref, 128, 16384)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(one, i) for i in range(8)]
        assert entered.wait(5)
        release.set()
        results = [f.result(timeout=5) for f in futures]
    assert len(calls) == 2 and all(value == results[0] for value in results)


def test_distinct_stripes_can_encode_without_holding_result_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    refs = []
    for i in range(64):
        path = tmp_path/f'{i}.bmp'
        Image.new('RGB', (64, 64), (i, 0, 0)).save(path)
        ref = media.media_ref(path, str(i))
        if not refs or int(ref.sha256,16)%64 != int(refs[0].sha256,16)%64:
            refs.append(ref)
        if len(refs) == 2:
            break
    assert len(refs) == 2
    barrier = Barrier(2)
    pure = media._encode_bytes
    def concurrent(raw: bytes, edge: int, budget: int) -> tuple[str, int]:
        barrier.wait(timeout=5)
        return pure(raw, edge, budget)
    monkeypatch.setattr(media,'_encode_bytes',concurrent)
    with ThreadPoolExecutor(max_workers=2) as pool:
        values=list(pool.map(media.encode_media,refs))
    assert values == [pure(Path(ref.path).read_bytes(),1536,262144) for ref in refs]
