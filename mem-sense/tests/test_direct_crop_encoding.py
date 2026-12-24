"""Direct crop encoding preserves original JPEG bytes without a PNG intermediate."""

import io
import random
from pathlib import Path
from typing import Any

import pytest
import numpy as np
from PIL import Image, ImageCms, ImageOps

from multimodal_memory.adapters.media import _encode_bytes, _encode_image, encode_media, media_ref
from multimodal_memory.detail_crops import CachedCropPreparer, Crop, prepare_crops
from multimodal_memory.models import MediaRef
from multimodal_memory.runtime.config import Settings


def patterned(size: tuple[int, int]) -> Image.Image:
    """Construct deterministic nonuniform pixels to expose encoding differences."""
    return Image.frombytes("RGB", size, random.Random(36).randbytes(size[0] * size[1] * 3))


def png_views(source: MediaRef, settings: Settings) -> tuple[Crop, ...]:
    """Keep the lossless PNG encoder reference and select the registered seam independently."""
    source_url, _ = encode_media(source, settings.image_max_edge, settings.image_bytes)
    with Image.open(source.path) as original:
        image = ImageOps.exif_transpose(original)
        width, height = image.size
        length = max(width, height)
        lo, hi = max(1, 3 * length // 8), min(length - 1, 5 * length // 8)
        with image.convert("RGB") as rgb:
            pixels = np.asarray(rgb)
            strip = (pixels[:, lo - 1:hi + 1] if width >= height else pixels[lo - 1:hi + 1]).astype(np.int16)
            gradients = np.abs(np.diff(strip, axis=1 if width >= height else 0))
            energies = gradients.sum(axis=(0, 2) if width >= height else (1, 2), dtype=np.int64)
        seam = sorted((int(energy), abs(position - length // 2), position)
                      for position, energy in zip(range(lo, hi + 1), energies, strict=True))[0][2]
        boxes = ((0, 0, seam, height), (seam, 0, width, height)) if width >= height else (
            (0, 0, width, seam), (0, seam, width, height)
        )
        result = []
        for box in boxes:
            region = image.crop(box).convert("RGB")
            region.thumbnail((settings.image_max_edge, settings.image_max_edge), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            region.save(buffer, format="PNG")
            url, size = _encode_bytes(buffer.getvalue(), settings.image_max_edge, settings.image_bytes)
            result.append(Crop(
                source_id=source.id, source_sha256=source.sha256, source_url=source_url,
                source_size=(width, height), box=box, url=url, byte_size=size,
            ))
    return tuple(result)


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("shape", [(513, 259), (259, 513), (513, 513)])
def test_crop_metadata_keeps_original_bytes(tmp_path: Path, orientation: int, shape: tuple[int, int]) -> None:
    source = patterned(shape)
    exif = Image.Exif()
    exif[274] = orientation
    exif[270] = "Synthetic metadata"
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    path = tmp_path / "source.png"
    source.save(path, exif=exif, icc_profile=profile, dpi=(144, 144))
    before = path.read_bytes()
    reference = media_ref(path, "original")
    settings = Settings(image_max_edge=128, image_bytes=16384)
    assert prepare_crops([reference], settings) == png_views(reference, settings)
    assert path.read_bytes() == before


@pytest.mark.parametrize("budget", [100, 1024, 4096])
def test_shared_encoder_preserves_shrinking_and_errors(budget: int) -> None:
    image = patterned((257, 179))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    if budget == 100:
        with pytest.raises(ValueError, match="cannot fit"):
            _encode_bytes(buffer.getvalue(), 128, budget)
        with pytest.raises(ValueError, match="cannot fit"):
            _encode_image(image.copy(), 128, budget)
    else:
        assert _encode_image(image.copy(), 128, budget) == _encode_bytes(buffer.getvalue(), 128, budget)


def test_cold_crops_skip_png_and_cache_hits_skip_encoding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "source.png"
    patterned((513, 259)).save(path)
    reference = media_ref(path, "original")
    settings = Settings(image_max_edge=128)
    expected = png_views(reference, settings)
    formats = []
    save = Image.Image.save

    def counted(image: Image.Image, fp: Any, format: str | None = None, **params: Any) -> None:
        formats.append(format)
        save(image, fp, format, **params)

    monkeypatch.setattr(Image.Image, "save", counted)
    preparer = CachedCropPreparer()
    actual = preparer.prepare([reference], settings)
    again = preparer.prepare([reference], settings)
    assert actual == again == expected
    assert [crop.metadata() for crop in actual] == [crop.metadata() for crop in again]
    assert formats == ["JPEG", "JPEG"]
    assert preparer.info().hits == preparer.info().misses == 1
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source image content changed"):
        preparer.prepare([reference], settings)
