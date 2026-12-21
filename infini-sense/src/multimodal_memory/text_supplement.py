"""Keep production visual evidence and append bounded whole missing text sources."""

from collections.abc import Sequence
from time import monotonic
from typing import Any

from multimodal_memory.models import Evidence, MemoryQuery, MemoryUnit, Observation, SearchHit
from multimodal_memory.supplement import VisualSupplement


class TextSupplement(VisualSupplement):
    """Select unserved original hit text using the same fixed reranker."""

    @property
    def text_audit(self) -> dict[str, Any]:
        """Expose only this worker's current supplemental selection counters."""
        return getattr(self._current, 'text_audit', {})

    def assemble(self, query: MemoryQuery, hits: Sequence[SearchHit]) -> Evidence:
        """Finish S10 first, then append original whole blocks without replacing it."""
        self._current.text_audit = {}
        original = super().assemble(query, hits)
        return self.append_text(query, hits, original)

    def append_text(self, query: MemoryQuery, hits: Sequence[SearchHit], original: Evidence) -> Evidence:
        """Apply one ranked selection over missing source text within 4096 chars."""
        start = monotonic()
        self._current.text_audit = {'candidate_sources': 0, 'added_sources': [], 'added_characters': 0}
        sources: dict[str, Observation] = {}
        for hit in hits:
            source = hit.unit.observation
            if not query.scope.allows(source):
                raise ValueError('Text supplement scope violation')
            if source.id in sources and sources[source.id] != source:
                raise ValueError('Conflicting text source')
            sources.setdefault(source.id, source)
        cited = set(original.citations)
        pool: list[SearchHit] = []
        blocks: dict[str, str] = {}
        for key, source in sources.items():
            if key in cited or not source.text.strip():
                continue
            block = f'\n[{key}] role={source.speaker}; date={source.timestamp}; session={source.session_id}; sequence={source.sequence}\n{source.text}\n'
            if len(block) > 4096:
                continue
            blocks[key] = block
            pool.append(SearchHit(unit=MemoryUnit(id=key, observation=source, text=block), score=0))
        self._current.text_audit['candidate_sources'] = len(pool)
        if not pool:
            self._current.text_audit['text_supplement_seconds'] = monotonic() - start
            return original
        rank_start = monotonic()
        ranked = self.reranker.rerank(query, pool) if len(pool) > 1 else pool
        self._current.text_audit['text_rerank_seconds'] = monotonic() - rank_start
        expected = {hit.unit.id: hit.unit for hit in pool}
        if len(ranked) != len(pool) or {h.unit.id for h in ranked} != set(expected):
            raise ValueError('Invalid text pool membership')
        if any(hit.unit != expected[hit.unit.id] for hit in ranked):
            raise ValueError('Modified text source')
        positions = {hit.unit.id: index for index, hit in enumerate(pool)}
        ranked.sort(key=lambda h: (-h.score, positions[h.unit.id]))
        text = original.text
        citations = list(original.citations)
        added_sessions: set[str] = set()
        added_sources: list[str] = []
        characters = 0
        for hit in ranked:
            if len(added_sources) == 4:
                break
            key, source = hit.unit.id, hit.unit.observation
            block = blocks[key]
            if (source.session_id in added_sessions or characters + len(block) > 4096
                or len(text) + len(block) > self.settings.max_characters + 2048 + 4096):
                continue
            text += block
            citations.append(key)
            characters += len(block)
            added_sessions.add(source.session_id)
            added_sources.append(key)
        self._current.text_audit.update({'added_sources': added_sources, 'added_characters': characters,
                                        'text_supplement_seconds': monotonic() - start})
        if not added_sources:
            return original
        return original.model_copy(update={'text': text, 'citations': tuple(citations),
                                           'estimated_tokens': original.estimated_tokens + characters})
