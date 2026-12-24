"""Image normalization must retain encoded bytes when redundant copies are removed."""

import base64
import io
from typing import Any

import pytest
from PIL import Image, ImageOps

from multimodal_memory.adapters.media import _encode_bytes


def legacy_encode(raw: bytes, edge: int, budget: int) -> tuple[str, int]:
    """Reference the previous copying pipeline for byte-level compatibility."""
    with Image.open(io.BytesIO(raw)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        while True:
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=90)
            encoded = output.getvalue()
            if len(encoded) <= budget:
                break
            if min(image.size) < 32:
                raise ValueError("Image cannot fit transport budget")
            image = image.resize((max(1, int(image.width * .8)), max(1, int(image.height * .8))))
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode(), len(encoded)


def pixels() -> Image.Image:
    """Asymmetric pixels expose incorrect rotation and color conversion."""
    image = Image.new("RGB", (137, 83))
    image.putdata([((x * 13 + y * 7) % 256, (x * 5 + y * 19) % 256, (x * 11 + y * 3) % 256)
                   for y in range(83) for x in range(137)])
    return image


def file_bytes(image: Image.Image, format: str, **kwargs: Any) -> bytes:
    """Encode a synthetic input independently of the transport adapter."""
    output = io.BytesIO()
    image.save(output, format=format, **kwargs)
    return output.getvalue()


@pytest.mark.parametrize("orientation", [None, *range(1, 9)])
@pytest.mark.parametrize("format", ["PNG", "JPEG", "TIFF"])
def test_exif_transform_keeps_exact_output(orientation: int | None, format: str) -> None:
    exif = Image.Exif()
    if orientation is not None:
        exif[274] = orientation
    exif[270] = "Synthetic metadata"
    raw = file_bytes(pixels(), format, exif=exif, dpi=(120, 120))
    assert _encode_bytes(raw, 64, 16384) == legacy_encode(raw, 64, 16384)


@pytest.mark.parametrize("mode,format", [
    ("RGB", "PNG"), ("RGBA", "PNG"), ("L", "PNG"), ("LA", "PNG"),
    ("P", "PNG"), ("CMYK", "JPEG"), ("1", "PNG"), ("I;16", "PNG"),
])
def test_color_modes_keep_exact_conversion(mode: str, format: str) -> None:
    image = pixels().convert(mode) if mode != "I;16" else Image.new(mode, (137, 83), 12291)
    raw = file_bytes(image, format, **({"transparency": 0} if mode == "P" else {}))
    assert _encode_bytes(raw, 64, 16384) == legacy_encode(raw, 64, 16384)


@pytest.mark.parametrize("format", ["GIF", "WEBP"])
def test_animated_image_keeps_original_first_frame(format: str) -> None:
    raw = file_bytes(pixels(), format, save_all=True,
                     append_images=[Image.new("RGB", (137, 83), "red")], duration=100, loop=0)
    assert _encode_bytes(raw, 64, 16384) == legacy_encode(raw, 64, 16384)


def test_successful_repeated_budget_shrinking_keeps_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = file_bytes(pixels(), "PNG")
    calls = []
    save = Image.Image.save

    def saved(image: Image.Image, *args: Any, **kwargs: Any) -> None:
        calls.append(image.size)
        save(image, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", saved)
    before = legacy_encode(raw, 1536, 4096)
    sizes = list(calls)
    assert len(sizes) > 1
    calls.clear()
    assert _encode_bytes(raw, 1536, 4096) == before
    assert calls == sizes


def test_private_rgb_image_no_longer_copies_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = file_bytes(pixels(), "PNG")
    calls = []
    copy = Image.Image.copy

    def copied(image: Image.Image) -> Image.Image:
        calls.append(image.mode)
        return copy(image)

    monkeypatch.setattr(Image.Image, "copy", copied)
    expected = legacy_encode(raw, 1536, 262144)
    assert len(calls) == 2
    calls.clear()
    assert _encode_bytes(raw, 1536, 262144) == expected
    assert calls == []


@pytest.mark.parametrize("raw,budget", [(b"", 16384), (b"not an image", 16384), (None, 1)])
def test_invalid_image_and_impossible_budget_preserve_error(raw: bytes | None, budget: int) -> None:
    if raw is None:
        raw = file_bytes(pixels(), "PNG")
    with pytest.raises((OSError, ValueError)) as before:
        legacy_encode(raw, 64, budget)
    with pytest.raises(type(before.value)) as after:
        _encode_bytes(raw, 64, budget)
    if isinstance(before.value, ValueError):
        assert str(after.value) == str(before.value)
