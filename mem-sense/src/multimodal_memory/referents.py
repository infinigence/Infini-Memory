"""Referent resolution: make sure every item a question names is actually delivered.

Questions name specific images by description ("the baseline overview", "the final
view of the elevated-road route"), while retrieval delivers look-alike siblings of
the same group. Two pointer-only subagents close that gap:

1. a text-only decomposer lists the items the question singles out, with how each
   is identified (appearance, order or set);
2. a matcher looks at low-detail previews of every image in the retrieved sessions,
   delivered ones included, and names the single image each appearance or order
   item refers to, or null.

Only matched images that were not delivered are appended, after all other evidence
is final; nothing already delivered changes, and any failure leaves it as it was.
"""

import hashlib
import logging
import random
from collections.abc import Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.models import Evidence, MemoryQuery, MemoryUnit, SearchHit
from multimodal_memory.ports import MemoryRepository
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError
from multimodal_memory.timeline import append_frames, visible_history

LOGGER = logging.getLogger("multimodal_memory")

DECOMPOSER_PROMPT = (
    "List the specific items (images, screens, scenes, moments) that this question "
    "singles out by description and that must be looked at to answer it. For each "
    "give a short self-contained description, and its kind: \"appearance\" when it is "
    "identified by its name or what it looks like, \"order\" when it is identified by "
    "time or position (first, last, final, right after something), \"set\" when the "
    "question needs every member of a group.\n"
    'Return JSON {"referents": [{"text": "...", "kind": "appearance|order|set"}]}, or '
    '{"referents": []} if the question does not single out specific items. '
    "Do not answer the question. No other text."
)

MATCHER_PROMPT = (
    "You match descriptions to history images. Each candidate image is preceded by "
    "its image ID, its session and date, and the start of the turn text it was shared "
    "with. Candidates are in history order. Images are low-detail previews.\n"
    "For each numbered description, give the ID of the single candidate image it refers "
    "to, or null if no candidate clearly matches. Different descriptions usually refer "
    "to different images.\n"
    'Return JSON {"matches": [{"n": 1, "id": "<image ID or null>"}, ...]}. '
    "Do not answer the question. No other text."
)


class _Referent(BaseModel):
    model_config = ConfigDict(extra="ignore")
    text: str
    kind: str = "appearance"


class _Decomposed(BaseModel):
    model_config = ConfigDict(extra="ignore")
    referents: list[_Referent] = []


class _Match(BaseModel):
    model_config = ConfigDict(extra="ignore")
    n: int | None = None
    id: str | None = None


class _Matched(BaseModel):
    model_config = ConfigDict(extra="ignore")
    matches: list[_Match] = []


class ReferentClient(Protocol):
    """The narrow completion surface the resolver needs."""

    def complete(
        self, messages: list, model: str, *,
        operation: Literal["referent", "referent_fallback"] = "referent",
    ) -> tuple[dict, dict]:
        """Return a validated JSON object and usage."""
        ...


class ReferentResolver:
    """Resolve named items to images and append the ones that are missing."""

    def __init__(self, client: ReferentClient, settings: Settings, reranker: object | None = None) -> None:
        self.client, self.settings, self.reranker = client, settings, reranker

    def extend(
        self, query: MemoryQuery, hits: Sequence[SearchHit],
        repository: MemoryRepository, evidence: Evidence,
    ) -> tuple[Evidence, dict[str, Any]]:
        """Return evidence with missing referent images appended, and an audit."""
        audit: dict[str, Any] = {}
        if not hits:
            return evidence, audit
        turns = visible_history(query, repository)
        sessions = {h.unit.observation.session_id for h in hits}
        candidates = [
            (image, turn) for turn in turns if turn.session_id in sessions for image in turn.media
        ][: self.settings.referent_candidates]
        audit["candidates"] = len(candidates)
        try:
            referents = self._decompose(query)
            audit["referents"] = [r.model_dump() for r in referents]
            targets = [r for r in referents if r.kind in ("appearance", "order")]
            matches, fallback = self._match(query, targets, candidates) if targets and candidates else ([], False)
            if fallback:
                audit["matcher_fallback"] = True
        except ServiceError as exc:
            LOGGER.info("Referent resolution failed: %s", exc)
            audit["failed"] = str(exc)[:200]
            return evidence, audit
        audit["matches"] = matches
        delivered = {image.id for image in evidence.images}
        missing = (
            [m for m in matches if m not in delivered][: self.settings.referent_slots]
            if self.settings.referent_append else []
        )
        if self.settings.referent_pick != "matcher" and missing:
            missing = self._control_picks(query, candidates, delivered, len(missing))
            audit["pick"] = self.settings.referent_pick
        extended, added = append_frames(evidence, missing, turns)
        audit["added"] = added
        return extended, audit

    def _control_picks(self, query: MemoryQuery, candidates: Sequence, delivered: set[str], count: int) -> list[str]:
        """Same number of images as the matcher wanted, chosen without the matcher."""
        pool = [(image, turn) for image, turn in candidates if image.id not in delivered]
        if self.settings.referent_pick == "random":
            seed = int(hashlib.sha256(query.text.encode()).hexdigest()[:8], 16)
            return [image.id for image, _ in random.Random(seed).sample(pool, min(count, len(pool)))]
        if self.reranker is None or not pool:
            return []
        # The reranker orders ties by integer unit IDs, so number the candidates.
        hits = [
            SearchHit(unit=MemoryUnit(id=str(k), observation=turn, text=turn.text, image=image), score=0)
            for k, (image, turn) in enumerate(pool)
        ]
        ranked = sorted(self.reranker.rerank(query, hits), key=lambda h: h.score, reverse=True)
        return [h.unit.image.id for h in ranked[:count]]

    def _decompose(self, query: MemoryQuery) -> list[_Referent]:
        parsed, _ = self.client.complete(
            [
                {"role": "system", "content": DECOMPOSER_PROMPT},
                {"role": "user", "content": f"Question: {query.text}"},
            ],
            self.settings.referent_model,
            operation="referent",
        )
        try:
            return _Decomposed.model_validate(parsed).referents
        except ValidationError as exc:
            raise ServiceError(f"Invalid decomposer reply: {exc}", retryable=False) from None

    def _match(
        self, query: MemoryQuery, targets: Sequence[_Referent], candidates: Sequence,
    ) -> tuple[list[str], bool]:
        limit = self.settings.referent_matcher_images
        windows = (
            [candidates[i:i + limit] for i in range(0, len(candidates), limit)]
            if limit and len(candidates) > limit
            else [list(candidates)]
        )
        # A description is resolved by the first window that finds a candidate for it; later
        # windows can still resolve the ones an earlier window left null.
        resolved: dict[int, str] = {}
        fallback = False
        for window in windows:
            reply, tried_fallback = self._ask_matcher(query, targets, window)
            fallback = fallback or tried_fallback
            for position, item in enumerate(reply.matches, 1):
                n = item.n if item.n else position
                if item.id and item.id not in resolved.values():
                    resolved.setdefault(n, item.id)
        known = {image.id for image, _ in candidates}
        return [i for i in resolved.values() if i in known], fallback

    def _ask_matcher(
        self, query: MemoryQuery, targets: Sequence[_Referent], candidates: Sequence,
    ) -> tuple[_Matched, bool]:
        content: list[dict[str, Any]] = []
        for image, turn in candidates:
            content.append({
                "type": "text",
                "text": f"Candidate image ID: {image.id} (session {turn.session_id}, date {turn.timestamp})\n"
                        f"Turn text: {turn.text.replace(chr(10), ' | ')[: self.settings.referent_turn_characters]}",
            })
            content.append({"type": "image_url", "image_url": {
                "url": encode_media(image, self.settings.referent_max_edge, self.settings.image_bytes)[0],
                "detail": "low",
            }})
        listing = "\n".join(f"{n}. {r.text}" for n, r in enumerate(targets, 1))
        content.append({"type": "text", "text": f"Question (for context): {query.text}\n\nDescriptions:\n{listing}"})
        messages = [
            {"role": "system", "content": MATCHER_PROMPT},
            {"role": "user", "content": content},
        ]
        for operation in ("referent", "referent_fallback"):
            # A reply cut off mid-reasoning or malformed is retried once with reasoning off.
            try:
                parsed, _ = self.client.complete(messages, self.settings.referent_model, operation=operation)
                return _Matched.model_validate(parsed), operation == "referent_fallback"
            except (ServiceError, ValidationError) as exc:
                if operation == "referent_fallback":
                    if isinstance(exc, ValidationError):
                        raise ServiceError(f"Invalid matcher reply: {exc}", retryable=False) from None
                    raise
                LOGGER.info("Matcher failed, retrying with reasoning off: %s", str(exc)[:120])
        raise AssertionError("unreachable")
