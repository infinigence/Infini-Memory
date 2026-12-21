"""Supplement retrieved sessions with bounded, source-bound visual evidence."""

from collections.abc import Sequence
from threading import local

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.models import Evidence, MemoryQuery, MemoryUnit, Observation, SearchHit
from multimodal_memory.ports import MemoryRepository, Reranker
from multimodal_memory.runtime.config import Settings


class VisualSupplement(BudgetedEvidence):
    """Keep original delivery and add at most one image per retrieved session."""

    def __init__(
        self, settings: Settings, repository: MemoryRepository,
        reranker: Reranker | None = None,
    ) -> None:
        super().__init__(settings)
        self.reserved_image_slots = settings.supplement_image_slots
        self.repository = repository
        if reranker is None:
            from multimodal_memory.adapters.rerank import DashScopeReranker

            reranker = DashScopeReranker(settings)
        self.reranker = reranker
        self._current = local()

    @property
    def added_image_urls(self) -> frozenset[str]:
        """Read only this worker's current supplement, cleared before assembly."""
        return getattr(self._current, "urls", frozenset())

    def assemble(self, query: MemoryQuery, hits: Sequence[SearchHit]) -> Evidence:
        """Preserve original content and rank images from visible hit sessions."""
        self._current.urls = frozenset()
        original = super().assemble(query, hits)
        if not hits or len(original.images) + len(query.images) >= self.settings.max_images:
            return original
        sessions = {h.unit.observation.session_id for h in hits}
        seen = {image.sha256 for image in (*query.images, *original.images)}
        sources: dict[str, Observation] = {}
        for unit in self.repository.units(query.scope):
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
        if not pool:
            return original
        ranked = self.reranker.rerank(query, pool)
        originals = {h.unit.id: h.unit for h in pool}
        if len(ranked) != len(pool) or {h.unit.id for h in ranked} != set(originals):
            raise ValueError("Invalid visual pool membership")
        if any(h.unit != originals[h.unit.id] for h in ranked):
            raise ValueError("Modified visual source")
        ranked.sort(key=lambda h: (-h.score, int(h.unit.id)))
        images, citations = list(original.images), list(original.citations)
        text = original.text
        size = sum(encode_media(i, self.settings.image_max_edge, self.settings.image_bytes)[1] for i in (*query.images, *images))
        added, added_tokens = 0, 0
        truncated = original.truncated
        added_sessions: set[str] = set()
        # Default 2048 keeps the original 2048-per-image cost and 6144 cap.
        per_image = self.settings.image_token_estimate
        image_sources = dict(original.image_sources)
        for hit in ranked:
            if added == 2 or len(query.images) + len(images) >= self.settings.max_images:
                break
            source, image = hit.unit.observation, hit.unit.image
            if source.session_id in added_sessions:
                continue
            assert image is not None and image in source.media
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
                or added_tokens + cost > 3 * per_image
                or len(text) + len(block) > self.settings.max_characters + 2048
            ):
                continue
            images.append(image)
            image_sources[image.id] = source.id
            size += nbytes
            added += 1
            added_tokens += cost
            text += block
            added_sessions.add(source.session_id)
            if block:
                citations.append(source.id)
                truncated = truncated or len(source.text) > 512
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
