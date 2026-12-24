"""Question-directed zoom: enlarge the region of a named image that the question needs.

Runs last, after referent resolution, and uses its matches as targets: the images the
question names that are in the final evidence (at most ``zoom_images``). A pointer-only
subagent sees each target and the question and returns, per image, one box or null.
The system crops that box from the original file, enlarges it (at most
``zoom_max_scale``, long edge at most ``image_max_edge``) and delivers it at high
detail right after its source image, labelled with the source ID. Targets that the
session supplement sent at low detail are raised to high detail. The subagent's text
never reaches the Reader; any failure leaves the evidence unchanged.
"""

import logging
from collections.abc import Sequence
from copy import deepcopy
from typing import Any, Literal, Protocol

from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, ValidationError

from multimodal_memory.adapters.media import _encode_image, encode_media
from multimodal_memory.adapters.openai import is_history_image_label
from multimodal_memory.models import Evidence, MediaRef, MemoryQuery
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError

LOGGER = logging.getLogger("multimodal_memory")

ZOOM_PROMPT = (
    "You decide where to look closely. Each image is preceded by its image ID. Boxes "
    "are [x0, y0, x1, y1] in coordinates normalised to 0-1000, origin at the top left.\n"
    "For each image: if answering the question needs reading small text or numbers, "
    "counting small items, or telling apart fine details in that image, give the one "
    "box that holds them, as small as possible while still containing everything "
    "needed; otherwise give null.\n"
    'Return JSON {"regions": [{"id": "<image ID>", "box": [x0, y0, x1, y1] or null}]}. '
    "Do not answer the question. No other text."
)
SCALE = 1000
PADDING = 0.03
MIN_SIDE = 48


class _Region(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    box: list[float] | None = None


class _Regions(BaseModel):
    model_config = ConfigDict(extra="ignore")
    regions: list[_Region] = []


class ZoomView(BaseModel):
    """One enlarged region of a delivered source image."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    source_url: str
    box: tuple[int, int, int, int]
    scale: float
    url: str

    def label(self) -> str:
        """Bind the view to its original image ID."""
        return f"Detail of history image ID: {self.source_id} (enlarged region)."

    def metadata(self) -> dict[str, Any]:
        """Provenance without image bytes."""
        return {"source_id": self.source_id, "box": list(self.box), "scale": round(self.scale, 3)}


class ZoomClient(Protocol):
    """The narrow completion surface the zoomer needs."""

    def complete(
        self, messages: list, model: str, *, operation: Literal["zoom"] = "zoom"
    ) -> tuple[dict, dict]:
        """Return a validated JSON object and usage."""
        ...


def _pixels(box: Sequence[float], size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Map a normalised box to padded pixel bounds; None if it is not a valid box."""
    if len(box) != 4:
        return None
    x0, y0, x1, y1 = box
    if not all(0 <= v <= SCALE for v in box) or x1 <= x0 or y1 <= y0:
        return None
    w, h = size
    px, py = PADDING * w, PADDING * h
    left, top = max(0, x0 / SCALE * w - px), max(0, y0 / SCALE * h - py)
    right, bottom = min(w, x1 / SCALE * w + px), min(h, y1 / SCALE * h + py)
    # Very small boxes keep a minimum side so the crop still shows some context.
    if right - left < MIN_SIDE:
        centre = (left + right) / 2
        left, right = max(0, centre - MIN_SIDE / 2), min(w, centre + MIN_SIDE / 2)
    if bottom - top < MIN_SIDE:
        centre = (top + bottom) / 2
        top, bottom = max(0, centre - MIN_SIDE / 2), min(h, centre + MIN_SIDE / 2)
    return round(left), round(top), round(right), round(bottom)


class RegionZoomer:
    """Ask for one region per target image and cut enlarged views from the originals."""

    def __init__(self, client: ZoomClient, settings: Settings) -> None:
        self.client, self.settings = client, settings

    def select(
        self, query: MemoryQuery, evidence: Evidence, matches: Sequence[str],
        low_detail_urls: frozenset[str] = frozenset(),
    ) -> tuple[tuple[ZoomView, ...], frozenset[str], dict[str, Any]]:
        """Return views, source URLs to raise to high detail, and an audit."""
        delivered = {image.id: image for image in evidence.images}
        targets = [delivered[m] for m in dict.fromkeys(matches) if m in delivered][: self.settings.zoom_images]
        audit: dict[str, Any] = {"targets": [t.id for t in targets]}
        if not targets:
            return (), frozenset(), audit
        sources = {t.id: encode_media(t, self.settings.image_max_edge, self.settings.image_bytes)[0] for t in targets}
        raised = (
            frozenset(u for u in sources.values() if u in low_detail_urls)
            if self.settings.zoom_raise_detail else frozenset()
        )
        audit["raised"] = [i for i, u in sources.items() if u in raised]
        if self.settings.zoom_box == "halves":
            # Control arm: no subagent, no question; each target is cut into two halves.
            views = [v for t in targets for v in self._halves(t, sources[t.id])]
            audit["box"] = "halves"
            return tuple(views), raised, audit
        try:
            regions, usage = self._ask(query, targets)
        except ServiceError as exc:
            LOGGER.info("Zoom failed: %s", exc)
            audit["failed"] = str(exc)[:200]
            return (), raised, audit
        views: list[ZoomView] = []
        audit.update({"usage": usage, "boxes": {}, "invalid": [], "too_large": []})
        for target in targets:
            box = regions.get(target.id)
            if box is None:
                continue
            view = self._view(target, box, sources[target.id], audit)
            if view is not None:
                views.append(view)
                audit["boxes"][target.id] = list(view.box)
        return tuple(views), raised, audit

    def _ask(
        self, query: MemoryQuery, targets: Sequence[MediaRef],
    ) -> tuple[dict[str, list[float] | None], dict[str, int]]:
        content: list[dict[str, Any]] = []
        for image in targets:
            content.append({"type": "text", "text": f"Image ID: {image.id}"})
            content.append({"type": "image_url", "image_url": {
                "url": encode_media(image, self.settings.zoom_max_edge, self.settings.image_bytes)[0],
                "detail": "high",
            }})
        content.append({"type": "text", "text": f"Question: {query.text}"})
        parsed, usage = self.client.complete(
            [{"role": "system", "content": ZOOM_PROMPT}, {"role": "user", "content": content}],
            self.settings.zoom_model,
            operation="zoom",
        )
        try:
            reply = _Regions.model_validate(parsed)
        except ValidationError as exc:
            raise ServiceError(f"Invalid zoom reply: {exc}", retryable=False) from None
        known = {image.id for image in targets}
        out: dict[str, list[float] | None] = {}
        for region in reply.regions:
            if region.id in known and region.id not in out:
                out[region.id] = region.box
        return out, usage

    def _halves(self, media: MediaRef, source_url: str) -> list[ZoomView]:
        with Image.open(media.path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        w, h = image.size
        boxes = ((0, 0, w // 2, h), (w // 2, 0, w, h)) if w >= h else ((0, 0, w, h // 2), (0, h // 2, w, h))
        views = []
        for box in boxes:
            url, scale = _enlarge(image.crop(box), self.settings)
            views.append(ZoomView(source_id=media.id, source_url=source_url, box=box, scale=scale, url=url))
        return views

    def _view(self, media: MediaRef, box: Sequence[float], source_url: str, audit: dict) -> ZoomView | None:
        with Image.open(media.path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        bounds = _pixels(box, image.size)
        if bounds is None:
            audit["invalid"].append(media.id)
            return None
        left, top, right, bottom = bounds
        area = (right - left) * (bottom - top) / (image.size[0] * image.size[1])
        if area > self.settings.zoom_max_area:
            # Nearly the whole image: nothing to enlarge.
            audit["too_large"].append(media.id)
            return None
        region = image.crop(bounds)
        scale = min(self.settings.zoom_max_scale, self.settings.image_max_edge / max(region.size))
        if scale != 1:
            region = region.resize(
                (max(1, round(region.width * scale)), max(1, round(region.height * scale))),
                Image.Resampling.LANCZOS,
            )
        url, _ = _encode_image(region, self.settings.image_max_edge, self.settings.image_bytes)
        return ZoomView(source_id=media.id, source_url=source_url, box=bounds, scale=scale, url=url)


def _enlarge(image: Image.Image, settings: Settings) -> tuple[str, float]:
    scale = min(settings.zoom_max_scale, settings.image_max_edge / max(image.size))
    if scale != 1:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                             Image.Resampling.LANCZOS)
    url, _ = _encode_image(image, settings.image_max_edge, settings.image_bytes)
    return url, scale


def apply_zoom(messages: list[dict[str, Any]], views: Sequence[ZoomView]) -> list[dict[str, Any]]:
    """Insert each view right after its source image; views without a source are dropped."""
    if not views:
        return messages
    updated = deepcopy(messages)
    pending: dict[str, list[ZoomView]] = {}
    for view in views:
        pending.setdefault(view.source_id, []).append(view)
    for message in updated:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        parts = []
        for position, part in enumerate(content):
            parts.append(part)
            if part.get("type") != "image_url" or position == 0:
                continue
            label = content[position - 1]
            if label.get("type") != "text":
                continue
            for source_id, group in list(pending.items()):
                if part["image_url"].get("url") == group[0].source_url and is_history_image_label(
                    label.get("text", ""), source_id,
                ):
                    for view in group:
                        parts.extend([
                            {"type": "text", "text": view.label()},
                            {"type": "image_url", "image_url": {"url": view.url, "detail": "high"}},
                        ])
                    del pending[source_id]
        message["content"] = parts
    return updated
