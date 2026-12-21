"""Content-addressed media with deterministic bounded request encoding."""

import base64
import hashlib
import io
from collections import OrderedDict
from pathlib import Path
from threading import RLock

from PIL import Image, ImageOps

from multimodal_memory.models import MediaRef


_ENCODING_LOCKS = tuple(RLock() for _ in range(64))
_RESULT_LOCK = RLock()
_RESULTS: OrderedDict[tuple[str, int, int, int], tuple[str, int]] = OrderedDict()
_RESULT_BYTES = 0
_MAX_RESULT_BYTES = 32 * 1024 * 1024
_MAX_RESULTS = 256


def media_ref(path: Path, source_id: str, caption: str = "") -> MediaRef:
    """Validate source pixels and hash actual bytes, independent of paths."""
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        image.verify()
        mime = Image.MIME.get(image.format, "image/jpeg")
    return MediaRef(
        id=source_id,
        path=str(path.resolve()),
        sha256=hashlib.sha256(raw).hexdigest(),
        byte_size=len(raw),
        mime=mime,
        caption=caption,
    )


def encode_media(
    media: MediaRef, max_edge: int = 1536, max_bytes: int = 262144
) -> tuple[str, int]:
    """Bound request bytes without modifying originals; reject stale identities."""
    global _RESULT_BYTES
    raw = Path(media.path).read_bytes()
    if len(raw) != media.byte_size or hashlib.sha256(raw).hexdigest() != media.sha256:
        raise ValueError("Source image content changed; rebuild the source manifest")
    if max_bytes > 1048576:
        return _encode_bytes(raw, max_edge, max_bytes)
    with _ENCODING_LOCKS[int(media.sha256, 16) % len(_ENCODING_LOCKS)]:
        key = (media.sha256, len(raw), max_edge, max_bytes)
        with _RESULT_LOCK:
            cached = _RESULTS.get(key)
            if cached is not None:
                _RESULTS.move_to_end(key)
                return cached
        result = _encode_bytes(raw, max_edge, max_bytes)
        with _RESULT_LOCK:
            _RESULTS[key] = result
            _RESULT_BYTES += len(result[0])
            while len(_RESULTS) > _MAX_RESULTS or _RESULT_BYTES > _MAX_RESULT_BYTES:
                _, removed = _RESULTS.popitem(last=False)
                _RESULT_BYTES -= len(removed[0])
        return result


def _encode_bytes(raw: bytes, max_edge: int, max_bytes: int) -> tuple[str, int]:
    """Encode validated bytes; bounded result caches belong to encode_media."""
    with Image.open(io.BytesIO(raw)) as image:
        return _encode_image(image, max_edge, max_bytes)


def _encode_image(image: Image.Image, max_edge: int, max_bytes: int) -> tuple[str, int]:
    """Normalize an owned image in place and encode bounded JPEG bytes."""
    ImageOps.exif_transpose(image, in_place=True)
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    while True:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        encoded = buffer.getvalue()
        if len(encoded) <= max_bytes:
            break
        if min(image.size) < 32:
            raise ValueError("Image cannot fit transport budget")
        image = image.resize(
            (max(1, int(image.width * 0.8)), max(1, int(image.height * 0.8)))
        )
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode(), len(encoded)
