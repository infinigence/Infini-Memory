"""Independent original crop bytes, source identity and retained-payload bounds."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
import hashlib, json
import pytest
from PIL import Image
from multimodal_memory.detail_crops import (
    CachedCropPreparer as PayloadCropPreparer,
    _StoredCrop as StoredCrop,
)
from multimodal_memory import detail_crops
from multimodal_memory.adapters.media import media_ref
from multimodal_memory.runtime.config import Settings
from multimodal_memory.models import MediaRef


def source(root: Path, index: int = 0, orientation: int = 1) -> MediaRef:
    """Create an eligible original with spatial pixels and optional EXIF orientation."""
    path = root / f"{index}-{orientation}.png"
    image = Image.new("RGB", (1005, 513), (index * 11 % 256, 70, 100))
    for x in range(0, 1005, 31):
        image.paste((x % 256, index * 19 % 256, 190), (x, 0, min(x + 13, 1005), 513))
    exif = Image.Exif()
    exif[274] = orientation
    image.save(path, exif=exif)
    return media_ref(path, f"original-{index}")


@pytest.mark.parametrize("orientation", [1, 2, 3, 4, 5, 6, 7, 8])
def test_miss_and_hit_equal_original_pixels_metadata_and_query_url(
    tmp_path: Path, orientation: int
) -> None:
    media = source(tmp_path, orientation=orientation)
    settings = Settings(image_max_edge=100)
    expected = detail_crops.prepare_crops((media,), settings)
    cache = PayloadCropPreparer()
    assert cache.prepare((media,), settings) == expected
    assert cache.prepare((media,), settings) == expected
    assert cache.info().hits == cache.info().misses == 1
    for values, _ in cache._cache.values():
        for value in values:
            assert "source_url" not in StoredCrop.model_fields
            assert (
                value.source_url_sha256
                == hashlib.sha256(expected[0].source_url.encode()).hexdigest()
            )
    assert cache.info().payload_bytes == sum(
        len(key.encode()) + sum(len(c.model_dump_json().encode()) for c in values)
        for key, (values, _) in cache._cache.items()
    )
    assert cache.info().payload_bytes < sum(
        len(c.model_dump_json().encode()) for c in expected
    ) + next(iter(len(k.encode()) for k in cache._cache))


def test_more_than_eight_sources_stay_bounded_and_key_identity_is_exact(
    tmp_path: Path,
) -> None:
    settings = Settings(image_max_edge=100)
    cache = PayloadCropPreparer()
    images = [source(tmp_path, i) for i in range(12)]
    for image in images:
        cache.prepare((image,), settings)
    assert cache.info().entries == 12 and cache.info().payload_bytes <= 8 * 1024 * 1024
    assert cache.prepare((images[0],), settings) == detail_crops.prepare_crops(
        (images[0],), settings
    )
    other = images[0].model_copy(update={"id": "other-source"})
    assert cache.prepare((other,), settings)[0].source_id == "other-source"
    assert cache.info().misses == 13
    cache.clear()
    assert cache.info().payload_bytes == cache.info().entries == cache.info().hits == 0


def test_original_file_change_and_corrupt_cached_source_cannot_restore(
    tmp_path: Path,
) -> None:
    image = source(tmp_path)
    settings = Settings(image_max_edge=100)
    cache = PayloadCropPreparer()
    cache.prepare((image,), settings)
    key = next(iter(cache._cache))
    values, size = cache._cache[key]
    cache._cache[key] = (
        (values[0].model_copy(update={"source_id": "wrong"}), values[1]),
        size,
    )
    with pytest.raises(ValueError):
        cache.prepare((image,), settings)
    cache._cache[key] = (values, size)
    Path(image.path).write_bytes(b"changed")
    with pytest.raises(ValueError):
        cache.prepare((image,), settings)


def test_entry_and_byte_eviction_oversized_and_failed_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(image_max_edge=100)
    images = [source(tmp_path, i) for i in range(3)]
    cache = PayloadCropPreparer()
    cache.max_entries = 2
    for image in images:
        cache.prepare((image,), settings)
    assert cache.info().entries == 2 and cache.info().evictions == 1
    cache.clear()
    cache.max_payload_bytes = 1
    assert cache.prepare((images[0],), settings)
    assert cache.info().entries == cache.info().payload_bytes == 0
    cache.max_payload_bytes = 8 * 1024 * 1024

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("synthetic encoder failure")

    monkeypatch.setattr(detail_crops, "prepare_crops", fail)
    with pytest.raises(RuntimeError):
        cache.prepare((images[0],), settings)
    assert cache.info().entries == 0


def test_parallel_misses_have_original_values_and_consistent_accounting(
    tmp_path: Path,
) -> None:
    image = source(tmp_path)
    settings = Settings(image_max_edge=100)
    cache = PayloadCropPreparer()
    expected = detail_crops.prepare_crops((image,), settings)
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert (
            list(executor.map(lambda _: cache.prepare((image,), settings), range(12)))
            == [expected] * 12
        )
    assert (
        cache.info().entries == 1
        and cache.info().payload_bytes == next(iter(cache._cache.values()))[1]
    )
    assert cache.info().hits + cache.info().misses == 12


def test_no_eligible_source_does_not_cache(tmp_path: Path) -> None:
    path = tmp_path / "small.png"
    Image.new("RGB", (100, 50)).save(path)
    image = media_ref(path, "small")
    cache = PayloadCropPreparer()
    assert cache.prepare((image,), Settings(image_max_edge=100)) == ()
    assert cache.info().entries == cache.info().misses == 0
