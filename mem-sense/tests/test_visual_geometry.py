"""Independently decode delivered pixels and compare full EXIF orientation."""

import base64
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageOps

from multimodal_memory.adapters import visual_geometry
from multimodal_memory.adapters.media import encode_media, media_ref
from multimodal_memory.adapters.visual_geometry import dimensions, inspect_resolution, source_dimensions


@pytest.mark.parametrize("format", ["JPEG", "PNG", "WEBP"])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_complete_oriented_source_and_transmitted_dimensions(tmp_path: Path, format: str, orientation: int) -> None:
    """Match full Pillow transformation and actual transmitted bytes independently."""
    path = tmp_path / ("source." + format.lower())
    exif = Image.Exif()
    exif[274] = orientation
    Image.new("RGB", (731, 419), (80, 30, 150)).save(path, format=format, exif=exif)
    with Image.open(path) as image:
        original_size = ImageOps.exif_transpose(image).size
    assert source_dimensions(path.read_bytes()) == original_size
    media = media_ref(path, "source")
    metric = inspect_resolution(media, 100, 262144)
    assert metric.original_size == original_size
    for edge, size, byte_size in [(100, metric.baseline_size, metric.baseline_encoded_byte_size),
                                 (200, metric.candidate_size, metric.candidate_encoded_byte_size)]:
        url, count = encode_media(media, edge, 262144)
        raw = base64.b64decode(url.split(",", 1)[1])
        with Image.open(BytesIO(raw)) as image:
            assert dimensions(url) == image.size == size
        assert len(raw) == count == byte_size
    assert metric.eligible and metric.resolution_increased


def test_xmp_header_without_pixel_decode_and_other_format_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve XMP orientation and Pillow's internal TIFF implementation."""
    buffer = BytesIO()
    Image.new("RGB", (731, 419)).save(buffer, format="JPEG", xmp=b'<x tiff:Orientation="6"/>')
    with monkeypatch.context() as patch:
        def deny(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("Unexpected header pixel decode")
        patch.setattr(Image.Image, "load", deny)
        assert source_dimensions(buffer.getvalue()) == (419, 731)
    buffer = BytesIO()
    Image.new("RGB", (731, 419)).save(buffer, format="TIFF")
    calls = []
    original = ImageOps.exif_transpose
    def transpose(image: Image.Image) -> Image.Image:
        calls.append(image.format)
        return original(image)
    monkeypatch.setattr(visual_geometry, "ImageOps", SimpleNamespace(exif_transpose=transpose))
    assert source_dimensions(buffer.getvalue()) == (731, 419) and calls == ["TIFF"]


def test_long_jpeg_header_falls_back_to_original_parser() -> None:
    """A SOF outside the bounded scan still yields the exact original size."""
    buffer = BytesIO()
    Image.new("RGB", (41, 27)).save(buffer, format="JPEG")
    raw = buffer.getvalue()
    raw = raw[:2] + b"\xff\xe1" + (4002).to_bytes(2, "big") + b"a" * 4000 + raw[2:]
    url = "data:image/jpeg;base64," + base64.b64encode(raw).decode()
    assert dimensions(url) == (41, 27)


def test_source_bytes_are_validated_before_cached_metadata(tmp_path: Path) -> None:
    """A warm result cannot hide a changed source or declared byte count."""
    path = tmp_path / "source.png"
    Image.new("RGB", (731, 419)).save(path)
    media = media_ref(path, "source")
    inspect_resolution(media, 100, 262144)
    with pytest.raises(ValueError):
        inspect_resolution(media.model_copy(update={"byte_size": media.byte_size + 1}), 100, 262144)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        inspect_resolution(media, 100, 262144)
