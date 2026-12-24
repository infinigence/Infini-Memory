"""Timeline navigation: two pointer-only subagents that find a moment's frame.

Retrieval ranks frames by similarity to the question, so for "right after event X"
it finds the frames describing X, not the frame showing the state after X; nothing
downstream knows which frame follows which. When a question carries a temporal
operator, a text-only locator reads the retrieved sessions' turns in order and
names the turns for that moment, and a verifier looks at low-detail previews of
nearby frames and names the image(s) that actually show the asked information.
Both return IDs only; the chosen frames are appended to evidence that is otherwise
unchanged, and any failure leaves the evidence as it was.
"""

import logging
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.models import Evidence, MemoryQuery, Observation, SearchHit
from multimodal_memory.ports import MemoryRepository
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError

LOGGER = logging.getLogger("multimodal_memory")

TEMPORAL = re.compile(
    r"\b(immediately (after|before)|right (after|before)|just (after|before)|"
    r"first time|by the time|at the moment|for the first time|"
    r"(after|before) (the|their|his|her) (first|next|last))\b",
    re.I,
)

LOCATOR_PROMPT = (
    "You locate moments in a conversation history. The turns are listed in order; "
    "each has an ID, its session and date, whether an image was shared in that turn, "
    "and its text. You cannot see the images.\n"
    "Task: find the turn where the event the question refers to happens, and the "
    "turn(s) whose image shows the state the question asks about (for example the "
    "state right after that event). Use only the text to reason about order and events.\n"
    'Return JSON {"event_turn": "<turn ID or null>", "target_turns": ["<turn ID>", ...]} '
    "with at most 2 target turns, each a listed turn that has an image. Return "
    '{"event_turn": null, "target_turns": []} if the text does not let you locate it. '
    "Do not answer the question. No other text.\n"
    "Notes: turn texts may overlap, so the same event can be described in several "
    "turns, including turns in different sessions. An image shows the state at the "
    "moment its turn ends, i.e. after everything in that turn's text. So the state "
    "right after an event is in the turn whose text ends with that event, and the "
    "state right before it is in the turn whose text ends just before it."
)

VERIFIER_PROMPT = (
    "You check which history images show the information a question needs. Each "
    "candidate image is preceded by its image ID and the text of the turn it was shared "
    "in. Images are low-detail previews.\n"
    "Pick the image(s) that show the state the question asks about, at the moment the "
    "question refers to. If the needed detail (for example a particular person's items) "
    "is only visible in some images, pick those. Select at most {limit} IDs that are listed.\n"
    'Return JSON {{"select": ["<image ID>", ...]}}, or {{"select": []}} if none shows it. '
    "Do not answer the question. No other text."
)


class _Located(BaseModel):
    model_config = ConfigDict(extra="ignore")
    event_turn: str | None = None
    target_turns: list[str] = []


class _Verified(BaseModel):
    model_config = ConfigDict(extra="ignore")
    select: list[str] = []


class TimelineClient(Protocol):
    """The narrow completion surface the navigator needs."""

    def complete(
        self, messages: list, model: str, *, operation: Literal["timeline"] = "timeline"
    ) -> tuple[dict, dict]:
        """Return a validated JSON object and usage."""
        ...


def triggered(query: MemoryQuery) -> bool:
    """Only questions that name a moment relative to an event are navigated."""
    return bool(TEMPORAL.search(query.text))


def _lines(text: str) -> set[str]:
    return {line.strip() for line in text.split("\n") if line.strip()}


def nearby(turns: Sequence[Observation], located: Sequence[str], limit: int) -> list[Observation]:
    """Turns recording the same events as a located turn, plus its session neighbours.

    Lines repeated across most turns (closing formulas, greetings) say nothing about
    events and are ignored. The result is in history order.
    """
    imaged = [o for o in turns if o.media]
    counts = Counter(line for o in imaged for line in _lines(o.text))
    common = {line for line, n in counts.items() if n > len(imaged) / 4}
    weight: dict[str, int] = {}
    for turn_id in located:
        anchor = next((o for o in imaged if o.id == turn_id), None)
        if anchor is None:
            continue
        own = _lines(anchor.text) - common
        weight[anchor.id] = 10**6
        session = [o for o in imaged if o.session_id == anchor.session_id]
        k = [o.id for o in session].index(anchor.id)
        for o in session[max(0, k - 1) : k + 2]:
            weight.setdefault(o.id, 10**5)
        for o in imaged:
            shared = len(own & _lines(o.text))
            if shared:
                weight[o.id] = max(weight.get(o.id, 0), shared)
    keep = set(sorted(weight, key=lambda t: -weight[t])[:limit])
    return [o for o in imaged if o.id in keep]


class TimelineNavigator:
    """Locate the asked moment from text, verify the frame from pixels, append it."""

    def __init__(self, client: TimelineClient, settings: Settings) -> None:
        self.client, self.settings = client, settings

    def extend(
        self, query: MemoryQuery, hits: Sequence[SearchHit],
        repository: MemoryRepository, evidence: Evidence,
    ) -> tuple[Evidence, dict[str, Any]]:
        """Return evidence with verified frames appended, and an audit of the step."""
        audit: dict[str, Any] = {"triggered": triggered(query)}
        if not audit["triggered"] or not hits:
            return evidence, audit
        turns = visible_history(query, repository)
        sessions = {h.unit.observation.session_id for h in hits}
        visible = [o for o in turns if o.session_id in sessions]
        try:
            located = self._locate(query, visible)
            audit["located"] = located
            candidates = nearby(turns, located, self.settings.timeline_candidates)
            audit["candidates"] = [o.id for o in candidates]
            picks = self._verify(query, candidates) if candidates else []
        except ServiceError as exc:
            LOGGER.info("Timeline navigation failed: %s", exc)
            audit["failed"] = str(exc)[:200]
            return evidence, audit
        audit["verified"] = picks
        extended, added = append_frames(evidence, picks, turns)
        audit["added"] = added
        return extended, audit

    def _locate(self, query: MemoryQuery, turns: Sequence[Observation]) -> list[str]:
        limit = self.settings.timeline_turn_characters
        listing = "\n\n".join(
            f"[{o.id}] session={o.session_id}; date={o.timestamp}; "
            f"{'image' if o.media else 'no image'}\n{o.text.replace(chr(10), ' | ')[:limit]}"
            for o in turns
        )
        parsed, _ = self.client.complete(
            [
                {"role": "system", "content": LOCATOR_PROMPT},
                {"role": "user", "content": f"Conversation turns:\n\n{listing}\n\nQuestion: {query.text}"},
            ],
            self.settings.timeline_model,
            operation="timeline",
        )
        try:
            reply = _Located.model_validate(parsed)
        except ValidationError as exc:
            raise ServiceError(f"Invalid locator reply: {exc}", retryable=False) from None
        known = {o.id for o in turns if o.media}
        return [t for t in reply.target_turns if t in known][: self.settings.timeline_slots]

    def _verify(self, query: MemoryQuery, candidates: Sequence[Observation]) -> list[str]:
        content: list[dict[str, Any]] = []
        ids = []
        for o in candidates:
            image = o.media[0]
            ids.append(image.id)
            content.append({
                "type": "text",
                "text": f"Candidate image ID: {image.id} (turn {o.id})\n"
                        f"Turn text: {o.text[: self.settings.timeline_verify_characters]}",
            })
            content.append({"type": "image_url", "image_url": {
                "url": encode_media(image, self.settings.timeline_max_edge, self.settings.image_bytes)[0],
                "detail": "low",
            }})
        content.append({"type": "text", "text": f"Question: {query.text}"})
        limit = self.settings.timeline_slots
        parsed, _ = self.client.complete(
            [
                {"role": "system", "content": VERIFIER_PROMPT.format(limit=limit)},
                {"role": "user", "content": content},
            ],
            self.settings.timeline_model,
            operation="timeline",
        )
        try:
            reply = _Verified.model_validate(parsed)
        except ValidationError as exc:
            raise ServiceError(f"Invalid verifier reply: {exc}", retryable=False) from None
        allowed = set(ids)
        picks: list[str] = []
        for pick in reply.select:
            if pick in allowed and pick not in picks:
                picks.append(pick)
        return picks[:limit]


def visible_history(query: MemoryQuery, repository: MemoryRepository) -> list[Observation]:
    """Every visible turn of the sample once, in history order."""
    seen: dict[str, Observation] = {}
    for unit in repository.units(query.scope):
        source = unit.observation
        if not query.scope.allows(source):
            raise ValueError("Timeline scope violation")
        if source.id in seen and seen[source.id] != source:
            raise ValueError("Conflicting timeline source")
        seen.setdefault(source.id, source)
    return sorted(seen.values(), key=lambda o: (o.sequence, o.id))


def append_frames(evidence: Evidence, picks: Sequence[str], turns: Sequence[Observation]) -> tuple[Evidence, list[str]]:
    """Append picked frames bound to their turns; delivered evidence is never changed."""
    by_image = {m.id: (m, o) for o in turns for m in o.media}
    have = {i.sha256 for i in evidence.images}
    images, sources = list(evidence.images), dict(evidence.image_sources)
    text, citations = evidence.text, list(evidence.citations)
    added: list[str] = []
    for pick in picks:
        if pick not in by_image:
            continue
        image, source = by_image[pick]
        if image.sha256 in have:
            continue
        images.append(image)
        sources[image.id] = source.id
        have.add(image.sha256)
        added.append(image.id)
        if source.id not in citations:
            body = source.text[:512] + ("\n[source text truncated]" if len(source.text) > 512 else "")
            text += (f"\n[{source.id}] role={source.speaker}; date={source.timestamp}; "
                     f"session={source.session_id}; sequence={source.sequence}\n{body}\n")
            citations.append(source.id)
    if not added:
        return evidence, added
    return evidence.model_copy(update={
        "images": tuple(images), "image_sources": sources, "text": text,
        "citations": tuple(citations),
        "omitted_images": tuple(i for i in evidence.omitted_images if i not in added),
    }), added
