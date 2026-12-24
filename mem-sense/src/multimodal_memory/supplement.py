"""Supplement retrieved sessions with bounded, source-bound visual evidence."""

from collections.abc import Sequence
from threading import local

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.curation import VisualCurator
from multimodal_memory.models import (
    Evidence, MediaRef, MemoryQuery, MemoryUnit, Observation, SearchHit,
)
from multimodal_memory.ports import MemoryRepository, Reranker
from multimodal_memory.runtime.config import Settings

# Images the reranker pass may add; the original supplement used exactly two.
SUPPLEMENT_IMAGES = 2
# Per curated image: room for its turn block (header plus 512 characters).
CURATOR_BLOCK_ALLOWANCE = 768


def candidate_pool(
    query: MemoryQuery,
    hits: Sequence[SearchHit],
    repository: MemoryRepository,
    delivered: Sequence[MediaRef],
) -> list[SearchHit]:
    """Unretrieved history images from hit sessions, in sequence-then-ID order.

    Scope is validated for the whole visible store, not only the retrieved part,
    so a foreign or conflicting source cannot hide behind an unretrieved session.
    """
    sessions = {h.unit.observation.session_id for h in hits}
    seen = {image.sha256 for image in (*query.images, *delivered)}
    sources: dict[str, Observation] = {}
    for unit in repository.units(query.scope):
        source = unit.observation
        if source.id in sources and sources[source.id] != source:
            raise ValueError("Conflicting visual source")
        sources[source.id] = source
    eligible: list[Observation] = []
    for source in sources.values():
        if not query.scope.allows(source):
            raise ValueError("Visual supplement scope violation")
        if source.session_id in sessions:
            eligible.append(source)
    pool: list[SearchHit] = []
    for source in sorted(eligible, key=lambda o: (o.sequence, o.id)):
        for image in source.media:
            if image.sha256 in seen:
                continue
            seen.add(image.sha256)
            pool.append(SearchHit(
                unit=MemoryUnit(id=str(len(pool)), observation=source, text=source.text, image=image),
                score=0,
            ))
    return pool


class VisualSupplement(BudgetedEvidence):
    """Keep original delivery and add at most one image per retrieved session."""

    def __init__(
        self, settings: Settings, repository: MemoryRepository,
        reranker: Reranker | None = None,
        curator: VisualCurator | None = None,
    ) -> None:
        super().__init__(settings)
        self.reserved_image_slots = settings.supplement_image_slots
        self.curator = curator
        self.repository = repository
        if reranker is None:
            from multimodal_memory.adapters.rerank import DashScopeReranker

            reranker = DashScopeReranker(settings)
        self.reranker = reranker
        self._current = local()

    @property
    def curator_audit(self) -> dict:
        """Read only this worker's latest curation counts."""
        return getattr(self._current, "curator_audit", {})

    @property
    def added_image_urls(self) -> frozenset[str]:
        """Read only this worker's current supplement, cleared before assembly."""
        return getattr(self._current, "urls", frozenset())

    def assemble(self, query: MemoryQuery, hits: Sequence[SearchHit]) -> Evidence:
        """Preserve original content and rank images from visible hit sessions."""
        self._current.urls = frozenset()
        self._current.curator_audit = {}
        original = super().assemble(query, hits)
        if not hits or len(original.images) + len(query.images) >= self.settings.max_images:
            return original
        pool = candidate_pool(query, hits, self.repository, original.images)
        if not pool:
            return original
        ranked = self.reranker.rerank(query, pool)
        originals = {h.unit.id: h.unit for h in pool}
        if len(ranked) != len(pool) or {h.unit.id for h in ranked} != set(originals):
            raise ValueError("Invalid visual pool membership")
        if any(h.unit != originals[h.unit.id] for h in ranked):
            raise ValueError("Modified visual source")
        ranked.sort(key=lambda h: (-h.score, int(h.unit.id)))
        curated: list[SearchHit] = []
        if (
            self.curator is not None
            and self.settings.curator_enabled
            and (not self.settings.curator_samples
                 or query.scope.sample_id in self.settings.curator_samples)
        ):
            curated = self.curator.select(query, pool)
            self._current.curator_audit = self.curator.audit
        appending = self.settings.curator_mode == "add"
        if curated and not appending:
            # Pointers first; any remaining slots keep the reranker order.
            chosen = {hit.unit.id for hit in curated}
            ranked = curated + [hit for hit in ranked if hit.unit.id not in chosen]
        images, citations = list(original.images), list(original.citations)
        text = original.text
        size = sum(encode_media(i, self.settings.image_max_edge, self.settings.image_bytes)[1] for i in (*query.images, *images))
        added_tokens = 0
        truncated = original.truncated
        # Default 2048 keeps the original 2048-per-image cost and 6144 cap.
        per_image = self.settings.image_token_estimate
        image_sources = dict(original.image_sources)

        def take(candidates: Sequence[SearchHit], limit: int, token_cap: int, within_max: bool) -> list[str]:
            """Append up to limit images, one per session, under this pass's budget."""
            nonlocal text, size, truncated, added_tokens
            taken: list[str] = []
            spent = 0
            sessions: set[str] = set()
            for hit in candidates:
                if len(taken) >= limit or (
                    within_max and len(query.images) + len(images) >= self.settings.max_images
                ):
                    break
                source, image = hit.unit.observation, hit.unit.image
                assert image is not None and image in source.media
                if source.session_id in sessions or any(i.sha256 == image.sha256 for i in images):
                    continue
                nbytes = encode_media(image, self.settings.image_max_edge, self.settings.image_bytes)[1]
                block = ""
                if source.id not in citations:
                    body = source.text[:512]
                    if len(source.text) > 512:
                        body += "\n[source text truncated]"
                    block = f"\n[{source.id}] role={source.speaker}; date={source.timestamp}; session={source.session_id}; sequence={source.sequence}\n{body}\n"
                cost = len(block) + per_image
                if (
                    size + nbytes > self.settings.max_image_bytes
                    or spent + cost > token_cap
                    or len(text) + len(block) > self.settings.max_characters + 2048
                ):
                    continue
                images.append(image)
                image_sources[image.id] = source.id
                size += nbytes
                spent += cost
                text += block
                sessions.add(source.session_id)
                taken.append(image.id)
                if block:
                    citations.append(source.id)
                    truncated = truncated or len(source.text) > 512
            added_tokens += spent
            return taken

        # The reranker pass is exactly the original supplement.
        take(ranked, SUPPLEMENT_IMAGES if appending else self.settings.curator_slots,
             3 * per_image, within_max=True)
        if curated and appending:
            # Curated pointers only add on top: they never displace a reranker pick.
            extra = take(curated, self.settings.curator_slots,
                         self.settings.curator_slots * (per_image + CURATOR_BLOCK_ALLOWANCE),
                         within_max=False)
            self._current.curator_audit = {**self._current.curator_audit, "added": extra}
        result = original.model_copy(update={
            "text": text, "images": tuple(images), "citations": tuple(citations),
            "truncated": truncated,
            "omitted_images": tuple(i for i in original.omitted_images if i not in {x.id for x in images}),
            "estimated_tokens": original.estimated_tokens + added_tokens,
            "image_sources": image_sources,
        })
        self._current.urls = frozenset(
            encode_media(i, self.settings.image_max_edge, self.settings.image_bytes)[0]
            for i in result.images[len(original.images):]
        )
        return result
