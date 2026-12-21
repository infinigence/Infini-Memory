"""Simple ingest and hybrid-query application, independent of evaluation."""

import time
from collections.abc import Sequence
from threading import RLock
from typing import Literal

from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.indexing.chunking import chunk_observations
from multimodal_memory.indexing.retrieval_keys import KeyExtractor
from multimodal_memory.models import (
    AnswerResult,
    EmbeddingInput,
    MemoryQuery,
    MemoryScope,
    Observation,
)
from multimodal_memory.ports import (
    AnswerGenerator,
    EvidencePolicy,
    FusionPolicy,
    MemoryRepository,
    Reranker,
)
from multimodal_memory.retrieval.fusion import ReciprocalRankFusion
from multimodal_memory.retrieval.lexical import BM25Index
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError


class MemoryService:
    """Replaceable retrieval/evidence/generation policies on a stable public API."""

    def __init__(
        self,
        repository: MemoryRepository,
        generator: AnswerGenerator,
        settings: Settings,
        *,
        fusion: FusionPolicy | None = None,
        evidence: EvidencePolicy | None = None,
        reranker: Reranker | None = None,
        keys: KeyExtractor | None = None,
    ) -> None:
        self.repository, self.generator, self.settings = repository, generator, settings
        self.keys = keys
        if reranker is None and settings.rerank_enabled:
            from multimodal_memory.adapters.rerank import DashScopeReranker

            reranker = DashScopeReranker(settings)
        self.reranker = reranker
        fusion_settings = (
            settings.model_copy(update={"final_limit": settings.rerank_candidates})
            if reranker is not None else settings
        )
        self.fusion = fusion or ReciprocalRankFusion(fusion_settings)
        self.evidence = evidence or BudgetedEvidence(settings)
        self.lexical_lock = RLock()
        self.lexical_views: dict[str, BM25Index] = {}

    def ingest(self, scope: MemoryScope, observations: Sequence[Observation]) -> str:
        """Publish a complete scoped batch; cache enables incremental reuse."""
        if any(not scope.allows(observation) for observation in observations):
            raise ValueError("Invalid ingestion observation scope")
        keys: dict[str, str] | None = None
        if self.settings.retrieval_keys != "off":
            if self.keys is None:
                raise ValueError("retrieval_keys requires a key extractor at ingestion")
            images = [image for o in observations for image in o.media]
            keys = {
                image.sha256: key
                for image, key in zip(images, self.keys.extract(images), strict=True)
            }
        units = (
            chunk_observations(observations, self.settings)
            if keys is None
            else chunk_observations(observations, self.settings, keys)
        )
        version = self.repository.publish(scope, units)
        self.lexical_views.clear()
        return version

    def query(self, query: MemoryQuery) -> AnswerResult:
        """Vector + BM25 → RRF → optional rerank → evidence → one answer."""
        start = time.monotonic()
        timing: dict[str, float] = {}
        stage: Literal["visible", "vector", "lexical", "fusion", "rerank", "evidence", "reader", "trace"] = "visible"
        stage_start = start
        try:
            vector = []
            lexical = []
            visible = self.repository.units(query.scope)
            timing["visible_seconds"] = time.monotonic() - stage_start
            if not visible:
                return AnswerResult(
                    status="insufficient_evidence", text="UNKNOWN",
                    timing={**timing, "total_seconds": time.monotonic() - start},
                )
            stage = "vector"
            vector_start = stage_start = time.monotonic()
            if self.settings.mode != "lexical":
                inputs = [
                    EmbeddingInput(text=query.text, image=i) for i in query.images
                ] or [EmbeddingInput(text=query.text)]
                vectors = self.repository.embed_query(inputs)
                vector = self.repository.search(
                    query.scope, vectors, self.settings.vector_limit
                )
            timing["vector_seconds"] = time.monotonic() - vector_start
            stage = "lexical"
            lexical_start = stage_start = time.monotonic()
            if self.settings.mode != "vector":
                key = query.scope.model_dump_json()
                with self.lexical_lock:
                    index = self.lexical_views.get(key)
                    if index is None or index.units != visible:
                        index = BM25Index(visible)
                        self.lexical_views[key] = index
                lexical = index.search(
                    query.text, self.settings.lexical_limit
                )
            timing["lexical_seconds"] = time.monotonic() - lexical_start
            stage = "fusion"
            stage_start = time.monotonic()
            hits = self.fusion.merge(vector, lexical)
            timing["fusion_seconds"] = time.monotonic() - stage_start
            stage = "rerank"
            rerank_start = stage_start = time.monotonic()
            rerank_candidates = len(hits)
            if self.reranker is not None:
                hits = self.reranker.rerank(query, hits)[:self.settings.final_limit]
            timing["rerank_seconds"] = time.monotonic() - rerank_start
            stage = "evidence"
            stage_start = time.monotonic()
            evidence = self.evidence.assemble(query, hits)
            timing["evidence_seconds"] = time.monotonic() - stage_start
            stage = "reader"
            generation_start = stage_start = time.monotonic()
            answer = (
                self.generator.answer(query, evidence)
                if evidence.citations or getattr(self.generator, "supports_empty_evidence", False) is True
                else AnswerResult(status="insufficient_evidence", text="UNKNOWN")
            )
            timing["reader_seconds"] = time.monotonic() - generation_start
            stage = "trace"
            stage_start = time.monotonic()
            trace = {
                "strategy_version": self.settings.strategy_version,
                "scope": query.scope.model_dump(),
                "vector_candidates": len(vector),
                "lexical_candidates": len(lexical),
                **(
                    {"rerank_model": self.settings.rerank_model,
                     "rerank_candidates": rerank_candidates}
                    if self.reranker is not None else {}
                ),
                "hits": [
                    {
                        "unit_id": h.unit.id,
                        "observation_id": h.unit.observation.id,
                        "channels": h.channels,
                        "score": h.score,
                    }
                    for h in hits
                ],
                **answer.trace,
            }
            timing["trace_seconds"] = time.monotonic() - stage_start
            return answer.model_copy(
                update={
                    "trace": trace,
                    "timing": {
                        **timing,
                        "generation_seconds": time.monotonic() - generation_start,
                        "total_seconds": time.monotonic() - start,
                    },
                }
            )
        except ServiceError as exc:
            timing[stage + "_seconds"] = time.monotonic() - stage_start
            return AnswerResult(
                status="service_error",
                trace={
                    "error": str(exc),
                    "failure_stage": stage,
                    **(
                        {"service_failure": exc.details.model_dump(mode="json")}
                        if exc.details is not None else {}
                    ),
                },
                timing={**timing, "total_seconds": time.monotonic() - start},
            )
