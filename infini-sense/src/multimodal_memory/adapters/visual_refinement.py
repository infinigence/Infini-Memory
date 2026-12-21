"""Refine one original visual prefix under a fixed additional pixel bound."""

from collections.abc import Sequence
from copy import deepcopy
from threading import local

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.adapters.rerank import DashScopeReranker, RerankDocument
from multimodal_memory.models import MediaRef, MemoryQuery, SearchHit
from multimodal_memory.runtime.config import Settings

from .visual_geometry import dimensions, inspect_resolution
from .refinement_plan import RefinementPlan, plan_refinement


def visual_order(hits: Sequence[SearchHit]) -> list[SearchHit]:
    """Keep the visual supplement's numeric pool-index tie order."""
    return sorted(hits, key=lambda hit: (-hit.score, int(hit.unit.id)))


def combine_prefix(
    coarse: Sequence[SearchHit], refined: Sequence[SearchHit], prefix: Sequence[SearchHit],
) -> list[SearchHit]:
    """Keep original units and coarse scores while expressing the refined order."""
    originals = {hit.unit.id: hit for hit in coarse}
    expected = {hit.unit.id for hit in prefix}
    if len(expected) != len(prefix) or len(refined) != len(prefix) or {hit.unit.id for hit in refined} != expected:
        raise ValueError("Fine native result changed original prefix membership")
    if any(hit.unit != originals[hit.unit.id].unit for hit in refined):
        raise ValueError("Fine native result changed source pixels or text")
    fine = visual_order(refined)
    if [hit.unit.id for hit in fine] == [hit.unit.id for hit in prefix]:
        return list(coarse)
    ordered = [*fine, *(hit for hit in visual_order(coarse) if hit.unit.id not in expected)]
    fine_by_id = {hit.unit.id: (rank, hit) for rank, hit in enumerate(fine, 1)}
    result = []
    for rank, hit in enumerate(ordered, 1):
        original = originals[hit.unit.id]
        channels = deepcopy(original.channels)
        priority = (len(ordered) + 1 - rank) / (len(ordered) + 1)
        channels["coarse_fine_order"] = {"rank": float(rank), "priority": priority}
        if hit.unit.id in fine_by_id:
            fine_rank, fine_hit = fine_by_id[hit.unit.id]
            channels["fine_rerank"] = {"rank": float(fine_rank), "score": fine_hit.score}
        result.append(original.model_copy(update={"score": priority, "channels": channels}))
    return result


class _FineReranker(DashScopeReranker):
    """Encode only historical documents at the qualified higher resolution."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._current = local()

    def rerank(self, query: MemoryQuery, hits: Sequence[SearchHit]) -> list[SearchHit]:
        """Preserve original query encodings while refining historical documents."""
        self._current.remaining = len(hits)
        try:
            return super().rerank(query, hits)
        finally:
            self._current.remaining = 0

    def _document(self, text: str, image: MediaRef | None) -> RerankDocument:
        remaining = getattr(self._current, "remaining", 0)
        if remaining:
            self._current.remaining = remaining - 1
            if image is not None:
                metric = inspect_resolution(image, self.settings.image_max_edge, self.settings.image_bytes)
                edge = self.settings.image_max_edge * (2 if metric.resolution_increased else 1)
                return RerankDocument(text=text, image=encode_media(image, edge, self.settings.image_bytes)[0])
        return super()._document(text, image)


class BoundedVisualReranker(DashScopeReranker):
    """Keep coarse requests unchanged and refine at most eight original images."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._current = local()
        self._fine = _FineReranker(settings)
        self._fine.controller = self.controller

    @property
    def last_plan(self) -> RefinementPlan | None:
        """Read only this worker's latest immutable workload qualification."""
        return getattr(self._current, "plan", None)

    def _document(self, text: str, image: MediaRef | None) -> RerankDocument:
        document = super()._document(text, image)
        width, height = (0, 0) if document.image is None else dimensions(document.image)
        self._current.areas.append(width * height)
        return document

    def rerank(self, query: MemoryQuery, hits: Sequence[SearchHit]) -> list[SearchHit]:
        """Preserve scope and sources, sharing native concurrency across both stages."""
        self._current.plan = None
        self._current.areas = []
        if any(not query.scope.allows(hit.unit.observation) or
               (hit.unit.image is not None and hit.unit.image not in hit.unit.observation.media)
               for hit in hits):
            raise ValueError("Native coarse-fine source or scope violation")
        coarse = super().rerank(query, hits)
        if not hits or self.settings.rerank_batch_size < 8 or any(hit.unit.image is None for hit in hits):
            return coarse
        areas: list[int] = self._current.areas
        query_count = max(1, len(query.images))
        if len(areas) != len(hits) + query_count:
            raise ValueError("Incomplete current native geometry")
        by_id = {hit.unit.id: i for i, hit in enumerate(hits)}
        if len(by_id) != len(hits) or {hit.unit.id for hit in coarse} != set(by_id):
            raise ValueError("Coarse visual membership changed")
        if any(hit.unit != hits[by_id[hit.unit.id]].unit for hit in coarse):
            raise ValueError("Coarse visual source changed")
        ordered = visual_order(coarse)
        ordinals = [by_id[hit.unit.id] for hit in ordered]
        metrics = []
        for hit in ordered[:8]:
            assert hit.unit.image is not None
            metrics.append(inspect_resolution(hit.unit.image, self.settings.image_max_edge, self.settings.image_bytes))
        plan = plan_refinement(areas[:len(hits)], ordinals, metrics, sum(areas[len(hits):]),
                               self.settings.rerank_batch_size, query_count)
        self._current.plan = plan
        if not plan.triggered:
            return coarse
        prefix = ordered[:len(plan.prefix_ordinals)]
        self._fine.controller = self.controller
        return combine_prefix(coarse, self._fine.rerank(query, prefix), prefix)
