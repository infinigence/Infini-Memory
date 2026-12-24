"""Small replaceable interfaces used by the application."""

from collections.abc import Sequence
from typing import Protocol

from multimodal_memory.models import (
    AnswerResult,
    EmbeddingInput,
    Evidence,
    MemoryQuery,
    MemoryScope,
    MemoryUnit,
    SearchHit,
)


class Embedder(Protocol):
    """Provider-independent embeddings and stable model identity."""

    dimension: int
    identity: str

    def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Return validated vectors in input order."""
        ...


class MemoryRepository(Protocol):
    """Published memory versions and sample-filtered vector search."""

    def publish(self, scope: MemoryScope, units: Sequence[MemoryUnit]) -> str:
        """Atomically select a complete index version."""
        ...

    def units(self, scope: MemoryScope) -> tuple[MemoryUnit, ...]:
        """Read public units from the active version."""
        ...

    def search(
        self, scope: MemoryScope, vectors: Sequence[Sequence[float]], limit: int
    ) -> list[SearchHit]:
        """Search only eligible points."""
        ...

    def embed_query(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Use the repository's embedding space and media cache."""
        ...


class TextIndex(Protocol):
    """Lexical retrieval over a visible source view."""

    def search(self, text: str, limit: int) -> list[SearchHit]:
        """Return ranked text matches."""
        ...


class FusionPolicy(Protocol):
    """Combine rankings without mixing incompatible raw score scales."""

    def merge(
        self, vector: Sequence[SearchHit], lexical: Sequence[SearchHit]
    ) -> list[SearchHit]:
        """Return deterministic candidates."""
        ...


class Reranker(Protocol):
    """Score eligible query/document pairs after retrieval fusion."""

    def rerank(self, query: MemoryQuery, hits: Sequence[SearchHit]) -> list[SearchHit]:
        """Return scored candidates in deterministic relevance order."""
        ...


class EvidencePolicy(Protocol):
    """Expand and budget eligible source content."""

    def assemble(self, query: MemoryQuery, hits: Sequence[SearchHit]) -> Evidence:
        """Prepare evidence without private labels."""
        ...


class AnswerGenerator(Protocol):
    """One generation call over public evidence."""

    def answer(self, query: MemoryQuery, evidence: Evidence) -> AnswerResult:
        """Return a prediction and validated source citations."""
        ...
