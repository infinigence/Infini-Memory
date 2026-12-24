"""Query-directed visual curation: a subagent that only points at pixels.

A curator reads a batch of low-detail thumbnails with the question and returns
only which images to deliver and, optionally, which region to crop. Whatever
text it writes is discarded: the reader still answers from original pixels, so
a wrong description can never replace evidence. Failures fall back to the
reranker's order.
"""

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import local
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.models import MediaRef, MemoryQuery, SearchHit
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError

LOGGER = logging.getLogger("multimodal_memory")

CURATOR_PROMPT = (
    "You choose which history images a reader should be shown for a question. "
    "Each candidate is preceded by its image ID, the turn it came from and that "
    "turn's text. Images are low-detail previews: judge which ones contain the "
    "needed evidence and, if a small part matters, which region to enlarge.\n"
    "Rules: select at most {limit} distinct candidate images; select only IDs "
    "listed below; never guess beyond what the previews show.\n"
    'Return JSON {{"select": [{{"id": "<candidate image ID>", '
    '"box": [x1, y1, x2, y2]}}]}}. "box" is optional, in that image\'s pixel '
    'coordinates, and may be omitted. Return {{"select": []}} when no candidate '
    "is relevant. No other text."
)

CONTEXT_CHARACTERS = 220


class _Pick(BaseModel):
    """One pointer: a candidate image ID and an optional focus box."""

    model_config = ConfigDict(strict=True, extra="ignore")
    id: str = Field(min_length=1)
    # JSON arrays arrive as lists; strict tuple fields would reject them outright.
    box: list[int] | None = None

    @field_validator("box")
    @classmethod
    def four_numbers(cls, value: list[int] | None) -> list[int] | None:
        """Accept only an x1, y1, x2, y2 box."""
        if value is not None and len(value) != 4:
            raise ValueError("box must have four coordinates")
        return value


class _Reply(BaseModel):
    """The only accepted curator output shape."""

    model_config = ConfigDict(strict=True, extra="ignore")
    select: list[_Pick]


class VisualCurator:
    """Batch the candidate pool and keep only validated pointers."""

    def __init__(self, client: "CuratorClient", settings: Settings) -> None:
        self.client, self.settings = client, settings
        self._current = local()

    @property
    def audit(self) -> dict[str, Any]:
        """Read only this worker's latest curation counts, cleared per query."""
        return getattr(self._current, "audit", {})

    def select(self, query: MemoryQuery, pool: Sequence[SearchHit]) -> list[SearchHit]:
        """Return at most curator_slots pool hits, in batch order, one per session."""
        limit = self.settings.curator_slots
        batch_size = self.settings.curator_batch_images
        batches = [
            tuple(pool[offset : offset + batch_size])
            for offset in range(0, len(pool), batch_size)
        ][: self.settings.curator_max_requests]
        self._current.audit = {
            "candidates": len(pool), "batches": len(batches),
            "requests": 0, "failed_batches": 0, "invalid_picks": 0,
            "selected": [], "boxes": {},
        }
        if not batches or limit <= 0:
            return []
        replies: dict[int, list[_Pick]] = {}
        failures = 0
        with ThreadPoolExecutor(
            max_workers=min(self.settings.curator_concurrency, len(batches))
        ) as workers:
            jobs = {
                workers.submit(self._ask, query, index, batch, limit): index
                for index, batch in enumerate(batches)
            }
            for job in as_completed(jobs):
                index = jobs[job]
                try:
                    replies[index] = job.result()
                except ServiceError as exc:
                    failures += 1
                    LOGGER.info("Curator batch %d failed: %s", index, exc)
        # Worker threads have no access to this thread-local audit; count here.
        self._current.audit["requests"] = len(batches)
        self._current.audit["failed_batches"] = failures
        chosen: list[SearchHit] = []
        sessions: set[str] = set()
        invalid = 0
        for index in range(len(batches)):
            by_id = {hit.unit.image.id: hit for hit in batches[index] if hit.unit.image}
            for pick in replies.get(index, []):
                hit = by_id.get(pick.id)
                if hit is None:
                    invalid += 1
                    continue
                session = hit.unit.observation.session_id
                if session in sessions or len(chosen) >= limit:
                    continue
                sessions.add(session)
                chosen.append(hit)
                self._current.audit["selected"].append(pick.id)
                if pick.box is not None:
                    self._current.audit["boxes"][pick.id] = list(pick.box)
        self._current.audit["invalid_picks"] = invalid
        return chosen

    def _ask(self, query: MemoryQuery, index: int, batch: Sequence[SearchHit], limit: int) -> list[_Pick]:
        """One bounded request per batch; only previews and turn text are sent."""
        content: list[dict[str, Any]] = []
        for hit in batch:
            image = hit.unit.image
            assert image is not None
            turn = hit.unit.observation
            content.append({
                "type": "text",
                "text": (
                    f"Candidate image ID: {image.id} (from turn {turn.id}, "
                    f"{turn.timestamp}, session {turn.session_id})\n"
                    f"Turn text: {turn.text[:CONTEXT_CHARACTERS]}"
                ),
            })
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": encode_media(
                        image, self.settings.curator_max_edge, self.settings.image_bytes
                    )[0],
                    "detail": "low",
                },
            })
        content.append({
            "type": "text",
            "text": f"Question: {query.text}\nSelect at most {limit} candidate images.",
        })
        parsed, _ = self.client.complete(
            [
                {"role": "system", "content": CURATOR_PROMPT.format(limit=limit)},
                {"role": "user", "content": content},
            ],
            self.settings.curator_model,
            operation="curator",
        )
        return _clamped(_validate(parsed), batch)


def _validate(parsed: dict[str, Any]) -> list[_Pick]:
    """Reject anything that is not the agreed pointer shape."""
    try:
        return _Reply.model_validate(parsed).select
    except ValidationError as exc:
        raise ServiceError(f"Invalid curator reply: {exc}", retryable=True) from None


def _clamped(picks: list[_Pick], batch: Sequence[SearchHit]) -> list[_Pick]:
    """Drop boxes that do not describe a region of the named candidate."""
    sizes = {
        hit.unit.image.id: _dimensions(hit.unit.image) for hit in batch if hit.unit.image
    }
    cleaned: list[_Pick] = []
    for pick in picks:
        size = sizes.get(pick.id)
        if size is None:
            cleaned.append(pick.model_copy(update={"box": None}))
            continue
        if pick.box is None:
            cleaned.append(pick)
            continue
        x1, y1, x2, y2 = pick.box
        width, height = size
        box = (max(0, min(x1, x2)), max(0, min(y1, y2)),
               min(width, max(x1, x2)), min(height, max(y1, y2)))
        inside = box[2] > box[0] and box[3] > box[1]
        cleaned.append(pick.model_copy(update={"box": box if inside else None}))
    return cleaned


def _dimensions(image: MediaRef) -> tuple[int, int]:
    """Read source pixels' size without altering them."""
    from PIL import Image

    with Image.open(image.path) as handle:
        return handle.size


class CuratorClient:
    """The narrow completion surface the curator needs."""

    def complete(
        self, messages: list, model: str, *, operation: Literal["curator"] = "curator"
    ) -> tuple[dict, dict]:
        """Return a validated JSON object and usage."""
        ...
