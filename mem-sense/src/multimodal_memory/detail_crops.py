"""Append bounded, source-bound views of the first heavily reduced history image."""

import base64
import hashlib
import io
import json
from collections import OrderedDict
from collections.abc import Collection, Sequence
from copy import deepcopy
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated, Any, ClassVar

from PIL import Image, ImageOps
from multimodal_memory.crop_boundary import choose_boundary
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from multimodal_memory.adapters.media import _encode_image, encode_media
from multimodal_memory.adapters.openai import is_history_image_label
from multimodal_memory.models import Evidence, MediaRef, MemoryQuery, SearchHit
from multimodal_memory.ports import MemoryRepository, Reranker
from multimodal_memory.runtime.config import Settings
from multimodal_memory.referents import ReferentResolver
from multimodal_memory.timeline import TimelineNavigator
from multimodal_memory.text_supplement import TextSupplement
from multimodal_memory.zoom import RegionZoomer, ZoomView


class Crop(BaseModel):
    """A temporary literal pixel region, bound to a supplied source image."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    source_sha256: str
    source_url: str
    source_size: tuple[int, int]
    box: tuple[int, int, int, int]
    url: str
    byte_size: int = Field(gt=0)

    def metadata(self) -> dict[str, Any]:
        """Serialize provenance and payload digests without duplicating image bytes."""
        values = self.model_dump(mode="json", exclude={"url", "source_url"})
        values["url_sha256"] = hashlib.sha256(self.url.encode()).hexdigest()
        values["source_url_sha256"] = hashlib.sha256(
            self.source_url.encode()
        ).hexdigest()
        return values

    def label(self) -> str:
        """Bind each detail view to its original image ID."""
        return f"Detail of history image ID: {self.source_id}."


def prepare_crops(images: Sequence[MediaRef], settings: Settings) -> tuple[Crop, ...]:
    """Select two complementary views at the fixed low-difference boundary."""
    for media in images:
        source_url, _ = encode_media(
            media, settings.image_max_edge, settings.image_bytes
        )
        encoded_bytes = base64.b64decode(source_url.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(encoded_bytes)) as encoded:
            delivered_edge = max(encoded.size)
        raw = Path(media.path).read_bytes()
        if (
            len(raw) != media.byte_size
            or hashlib.sha256(raw).hexdigest() != media.sha256
        ):
            raise ValueError("Crop source image changed")
        with Image.open(io.BytesIO(raw)) as original:
            if max(original.size) < 2 * delivered_edge:
                continue
            image = ImageOps.exif_transpose(original)
            width, height = image.size
            if width >= height:
                middle = choose_boundary(image).selected
                boxes = ((0, 0, middle, height), (middle, 0, width, height))
            else:
                middle = choose_boundary(image).selected
                boxes = ((0, 0, width, middle), (0, middle, width, height))
            result: list[Crop] = []
            for box in boxes:
                region = image.crop(box)
                if region.mode != "RGB":
                    region = region.convert("RGB")
                # Resize the owned crop before the shared bounded JPEG encoder.
                region.thumbnail(
                    (settings.image_max_edge, settings.image_max_edge),
                    Image.Resampling.LANCZOS,
                )
                url, size = _encode_image(
                    region, settings.image_max_edge, settings.image_bytes
                )
                result.append(
                    Crop(
                        source_id=media.id,
                        source_sha256=media.sha256,
                        source_url=source_url,
                        source_size=(width, height),
                        box=box,
                        url=url,
                        byte_size=size,
                    )
                )
            return tuple(result)
    return ()


def apply_crops(
    messages: list[dict[str, Any]],
    crops: Sequence[Crop],
    *,
    low_detail_urls: Collection[str] = (),
) -> list[dict[str, Any]]:
    """Set original image detail and insert source-bound crops in one pass."""
    if not crops and not low_detail_urls:
        return messages
    if crops and (
        len(crops) != 2
        or len({(c.source_id, c.source_sha256, c.source_url) for c in crops}) != 1
    ):
        raise ValueError("Expected exactly two views of one source")
    source_occurrences = sum(
        1
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if crops and part.get("type") == "image_url"
        and part["image_url"].get("url") == crops[0].source_url
    )
    updated = deepcopy(messages)
    matches = 0
    for message in updated:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        parts = []
        for position, part in enumerate(content):
            if (
                part.get("type") == "image_url"
                and part["image_url"].get("url") in low_detail_urls
            ):
                part["image_url"]["detail"] = "low"
            parts.append(part)
            if (
                crops
                and part.get("type") == "image_url"
                and part["image_url"]["url"] == crops[0].source_url
                and (
                    source_occurrences == 1
                    or position > 0
                    and content[position - 1].get("type") == "text"
                    and is_history_image_label(
                        content[position - 1].get("text", ""), crops[0].source_id
                    )
                )
            ):
                matches += 1
                for crop in crops:
                    parts.extend(
                        [
                            {"type": "text", "text": crop.label()},
                            {
                                "type": "image_url",
                                "image_url": {"url": crop.url, "detail": "high"},
                            },
                        ]
                    )
        message["content"] = parts
    if crops and matches != 1:
        raise ValueError("Crop source must occur exactly once in Reader input")
    return updated


class CacheInfo(BaseModel):
    """Observed counts and conservative retained serialized payload bytes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hits: int
    misses: int
    evictions: int
    entries: int
    payload_bytes: int


_CropSha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _StoredCrop(BaseModel):
    """Frozen derived pixels and provenance, without retaining an original URL."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    source_id: str
    source_sha256: _CropSha256
    source_size: tuple[PositiveInt, PositiveInt]
    box: tuple[NonNegativeInt, NonNegativeInt, NonNegativeInt, NonNegativeInt]
    url: str
    byte_size: PositiveInt
    source_url_sha256: _CropSha256

    @model_validator(mode="after")
    def bounds(self) -> "_StoredCrop":
        """Require a nonempty literal rectangle inside the oriented source."""
        left, top, right, bottom = self.box
        if not (
            left < right <= self.source_size[0] and top < bottom <= self.source_size[1]
        ):
            raise ValueError("Stored crop outside original source")
        return self

    @classmethod
    def from_crop(cls, crop: Crop) -> "_StoredCrop":
        """Keep exact encoded crop values and the original URL digest only."""
        return cls.model_validate(
            {
                **crop.model_dump(exclude={"source_url"}),
                "source_url_sha256": hashlib.sha256(
                    crop.source_url.encode()
                ).hexdigest(),
            }
        )

    def restore(self, media: MediaRef, source_url: str) -> Crop:
        """Bind only the same current validated source and exact original encoding."""
        if (
            self.source_id != media.id
            or self.source_sha256 != media.sha256
            or self.source_url_sha256 != hashlib.sha256(source_url.encode()).hexdigest()
        ):
            raise ValueError("Stored crop source or original URL mismatch")
        return Crop.model_validate(
            {**self.model_dump(exclude={"source_url_sha256"}), "source_url": source_url}
        )


class CachedCropPreparer:
    """Bound retained derived serialization while validating each original query."""

    max_entries: ClassVar[int] = 256
    max_payload_bytes: ClassVar[int] = 8 * 1024 * 1024

    def __init__(self) -> None:
        self._cache: OrderedDict[str, tuple[tuple[_StoredCrop, ...], int]] = (
            OrderedDict()
        )
        self._lock = Lock()
        self._payload_bytes = self._hits = self._misses = self._evictions = 0

    def clear(self) -> None:
        """Release all retained derived values and reset accounting."""
        with self._lock:
            self._cache.clear()
            self._payload_bytes = self._hits = self._misses = self._evictions = 0

    def info(self) -> CacheInfo:
        """Snapshot actual serialized retained payload and key bytes."""
        with self._lock:
            return CacheInfo(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                entries=len(self._cache),
                payload_bytes=self._payload_bytes,
            )

    def prepare(
        self, images: Sequence[MediaRef], settings: Settings
    ) -> tuple[Crop, ...]:
        """Preserve original eligibility, source validation, order and crop encoder."""
        for media in images:
            source_url, _ = encode_media(
                media, settings.image_max_edge, settings.image_bytes
            )
            with Image.open(
                io.BytesIO(base64.b64decode(source_url.split(",", 1)[1], validate=True))
            ) as encoded:
                delivered_edge = max(encoded.size)
            raw = Path(media.path).read_bytes()
            if (
                len(raw) != media.byte_size
                or hashlib.sha256(raw).hexdigest() != media.sha256
            ):
                raise ValueError("Crop source image changed")
            with Image.open(io.BytesIO(raw)) as original:
                if max(original.size) < 2 * delivered_edge:
                    continue
            key = json.dumps(
                [
                    media.model_dump(mode="json"),
                    settings.image_max_edge,
                    settings.image_bytes,
                ],
                sort_keys=True,
                separators=(",", ":"),
            )
            with self._lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._hits += 1
                    self._cache.move_to_end(key)
                else:
                    self._misses += 1
            if cached is not None:
                return tuple(value.restore(media, source_url) for value in cached[0])
            # Original miss work remains outside the accounting lock.
            result = prepare_crops((media,), settings)
            stored = tuple(_StoredCrop.from_crop(crop) for crop in result)
            size = len(key.encode()) + sum(
                len(value.model_dump_json().encode()) for value in stored
            )
            if result and size <= self.max_payload_bytes:
                with self._lock:
                    previous = self._cache.pop(key, None)
                    if previous is not None:
                        self._payload_bytes -= previous[1]
                    while self._cache and (
                        len(self._cache) >= self.max_entries
                        or self._payload_bytes + size > self.max_payload_bytes
                    ):
                        _, (_, removed) = self._cache.popitem(last=False)
                        self._payload_bytes -= removed
                        self._evictions += 1
                    self._cache[key] = (stored, size)
                    self._payload_bytes += size
            return result
        return ()


class DetailEvidence(TextSupplement):
    """Keep original evidence intact and reuse bounded immutable pixel views."""

    def __init__(
        self,
        settings: Settings,
        repository: MemoryRepository,
        reranker: Reranker | None = None,
        curator: object | None = None,
        navigator: TimelineNavigator | None = None,
        resolver: ReferentResolver | None = None,
        zoomer: RegionZoomer | None = None,
    ) -> None:
        super().__init__(settings, repository, reranker, curator)
        self.crop_preparer = CachedCropPreparer()
        self.navigator = navigator
        self.resolver = resolver
        self.zoomer = zoomer

    @property
    def zoom_audit(self) -> dict[str, Any]:
        """Read only this worker's latest zoom record."""
        return getattr(self._current, "zoom_audit", {})

    @property
    def zoom_views(self) -> tuple[ZoomView, ...]:
        """Enlarged regions chosen for this worker's query."""
        return getattr(self._current, "zoom_views", ())

    @property
    def zoom_raised(self) -> frozenset[str]:
        """Source URLs of zoom targets that go at high detail instead of low."""
        return getattr(self._current, "zoom_raised", frozenset())

    @property
    def referent_audit(self) -> dict[str, Any]:
        """Read only this worker's latest referent resolution record."""
        return getattr(self._current, "referent_audit", {})

    @property
    def timeline_audit(self) -> dict[str, Any]:
        """Read only this worker's latest timeline navigation record."""
        return getattr(self._current, "timeline_audit", {})

    @property
    def crops(self) -> tuple[Crop, ...]:
        """Expose temporary views belonging to this worker and query."""
        return getattr(self._current, "crops", ())

    def assemble(self, query: MemoryQuery, hits: Sequence[SearchHit]) -> Evidence:
        """Clear state before original assembly, including all failure paths."""
        self._current.crops = ()
        self._current.timeline_audit = {}
        self._current.referent_audit = {}
        self._current.zoom_audit = {}
        self._current.zoom_views = ()
        self._current.zoom_raised = frozenset()
        evidence = super().assemble(query, hits)
        started = monotonic()
        self._current.crops = self.crop_preparer.prepare(evidence.images, self.settings)
        self._current.text_audit["crop_preparation_seconds"] = monotonic() - started
        if self.navigator is not None and self.settings.timeline_enabled:
            # Appended after crops are chosen: navigation never changes earlier evidence.
            evidence, self._current.timeline_audit = self.navigator.extend(
                query, hits, self.repository, evidence,
            )
        if self.resolver is not None and self.settings.referent_enabled:
            # Last step: only appends images for named items that are still missing.
            evidence, self._current.referent_audit = self.resolver.extend(
                query, hits, self.repository, evidence,
            )
        if self.zoomer is not None and self.settings.zoom_enabled:
            # After everything else: points into images already in the evidence and
            # only adds enlarged views of them; the evidence itself is unchanged.
            matches = self._current.referent_audit.get("matches") or []
            (self._current.zoom_views, self._current.zoom_raised,
             self._current.zoom_audit) = self.zoomer.select(query, evidence, matches, self.added_image_urls)
        return evidence
