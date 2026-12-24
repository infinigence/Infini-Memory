"""Bounded image metadata with source validation before every cache lookup."""

import base64
import hashlib
import io
import json
from collections import OrderedDict
from pathlib import Path
from threading import RLock

from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, PositiveInt

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.models import MediaRef

_SOF = frozenset((0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                  0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF))
_LOCK = RLock()
_STRIPES = tuple(RLock() for _ in range(64))
_RESULTS: OrderedDict[tuple[str, int, int, int], "Resolution"] = OrderedDict()
_CAPACITY = 256


class Resolution(BaseModel):
    """Immutable original and delivered dimensions under the fixed byte limit."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    original_sha256: str
    original_size: tuple[PositiveInt, PositiveInt]
    baseline_size: tuple[PositiveInt, PositiveInt]
    candidate_size: tuple[PositiveInt, PositiveInt]
    baseline_encoded_byte_size: PositiveInt
    candidate_encoded_byte_size: PositiveInt
    baseline_url_sha256: str
    candidate_url_sha256: str
    eligible: bool
    resolution_increased: bool


def source_dimensions(raw: bytes) -> tuple[int, int]:
    """Read EXIF/XMP orientation without decoding supported source pixels."""
    with Image.open(io.BytesIO(raw)) as image:
        if image.format not in ("JPEG", "PNG", "WEBP"):
            return ImageOps.exif_transpose(image).size
        orientation = image.getexif().get(274, 1)
        width, height = image.size
        return (height, width) if orientation in (5, 6, 7, 8) else (width, height)


def dimensions(url: str) -> tuple[int, int]:
    """Read bounded JPEG SOF metadata, falling back to Pillow when needed."""
    prefix = "data:image/jpeg;base64,"
    if url.startswith(prefix):
        header = base64.b64decode(url[len(prefix):len(prefix) + 4096])
        cursor = 2
        if header[:2] == b"\xff\xd8":
            while cursor + 4 <= len(header):
                if header[cursor] != 0xFF:
                    break
                while cursor < len(header) and header[cursor] == 0xFF:
                    cursor += 1
                if cursor >= len(header):
                    break
                marker = header[cursor]
                cursor += 1
                if marker in (0xD8, 0xD9, 0xDA, 0x00):
                    break
                if marker == 0x01 or 0xD0 <= marker <= 0xD7:
                    continue
                if cursor + 2 > len(header):
                    break
                length = int.from_bytes(header[cursor:cursor + 2], "big")
                if length < 2 or cursor + length > len(header):
                    break
                if marker in _SOF and length >= 8:
                    height = int.from_bytes(header[cursor + 3:cursor + 5], "big")
                    width = int.from_bytes(header[cursor + 5:cursor + 7], "big")
                    components = header[cursor + 7]
                    if width > 0 and height > 0 and components in (1, 3, 4) and length == 8 + 3 * components:
                        return width, height
                    break
                cursor += length
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
        return image.size


def clear_cache() -> None:
    """Release retained immutable resolution metadata."""
    with _LOCK:
        _RESULTS.clear()


def inspect_resolution(media: MediaRef, max_edge: int, max_bytes: int) -> Resolution:
    """Validate actual source bytes, then inspect or reuse bounded metadata."""
    raw = Path(media.path).read_bytes()
    if len(raw) != media.byte_size or hashlib.sha256(raw).hexdigest() != media.sha256:
        raise ValueError("Source image content changed; rebuild the source manifest")
    key = (media.sha256, len(raw), max_edge, max_bytes)
    with _STRIPES[int(media.sha256, 16) % len(_STRIPES)]:
        with _LOCK:
            cached = _RESULTS.get(key)
            if cached is not None:
                _RESULTS.move_to_end(key)
                return cached
        original_size = source_dimensions(raw)
        baseline, baseline_bytes = encode_media(media, max_edge, max_bytes)
        baseline_size = dimensions(baseline)
        eligible = max(original_size) >= 2 * max(baseline_size)
        candidate, candidate_bytes = (
            encode_media(media, max_edge * 2, max_bytes)
            if eligible else (baseline, baseline_bytes)
        )
        candidate_size = dimensions(candidate)
        if baseline_bytes > max_bytes or candidate_bytes > max_bytes or max(candidate_size) > max(original_size):
            raise ValueError("Resolution encoding exceeded the original source or byte limit")
        result = Resolution(
            original_sha256=media.sha256, original_size=original_size,
            baseline_size=baseline_size, candidate_size=candidate_size,
            baseline_encoded_byte_size=baseline_bytes, candidate_encoded_byte_size=candidate_bytes,
            baseline_url_sha256=hashlib.sha256(json.dumps(baseline, ensure_ascii=False).encode()).hexdigest(),
            candidate_url_sha256=hashlib.sha256(json.dumps(candidate, ensure_ascii=False).encode()).hexdigest(),
            eligible=eligible, resolution_increased=eligible and max(candidate_size) > max(baseline_size),
        )
        with _LOCK:
            _RESULTS[key] = result
            _RESULTS.move_to_end(key)
            while len(_RESULTS) > _CAPACITY:
                _RESULTS.popitem(last=False)
        return result
