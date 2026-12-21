"""Production composition for source supplementation and one Reader call."""

from collections.abc import Sequence
from copy import deepcopy

from multimodal_memory.adapters.openai import (
    OpenAIClient, build_reader_messages, parse_reader_answer,
)
from multimodal_memory.adapters.visual_refinement import BoundedVisualReranker
from multimodal_memory.detail_crops import Crop, DetailEvidence, apply_crops
from multimodal_memory.generation import reader_prompt
from multimodal_memory.indexing.retrieval_keys import CachedKeyStore, key_store
from multimodal_memory.models import AnswerResult, Evidence, MemoryQuery
from multimodal_memory.ports import AnswerGenerator, MemoryRepository
from multimodal_memory.runtime.config import Settings
from multimodal_memory.service import MemoryService
from multimodal_memory.supplement import VisualSupplement


_CROP_SOURCE_COUNT_INSTRUCTION: str = ' Detail views with the same history image ID belong to one original image; do not count them as separate source images.'


class SupplementedAnswerGenerator:
    """Apply low detail only to the current worker's supplementary image URLs."""

    def __init__(self, client: OpenAIClient, policy: VisualSupplement) -> None:
        self.client, self.policy = client, policy

    def answer(self, query: MemoryQuery, evidence: Evidence) -> AnswerResult:
        """Preserve the original transport, messages and single generation call."""
        return self._answer_with_views(query, evidence, ())

    def _answer_with_views(self, query: MemoryQuery, evidence: Evidence, crops: Sequence[Crop]) -> AnswerResult:
        """Apply only the explicit views selected by the current generator."""
        client, urls = (self.client, self.policy.added_image_urls)
        reader_settings = client.settings
        messages = build_reader_messages(query, evidence, reader_settings)
        model = reader_settings.reader_model
        updated = apply_crops(messages, crops, low_detail_urls=urls)
        if crops:
            assert updated[0] == {'role': 'system', 'content': reader_prompt(reader_settings.reader_prompt_variant)}
            updated[0]['content'] += _CROP_SOURCE_COUNT_INSTRUCTION
        parsed, usage = client.complete(updated, model)
        return parse_reader_answer(parsed, usage, evidence)


class DetailAnswerGenerator(SupplementedAnswerGenerator):
    """Append this worker's source-bound crops after original detail selection."""

    def __init__(self, client: OpenAIClient, policy: DetailEvidence) -> None:
        super().__init__(client, policy)
        self.policy = policy

    def answer(self, query: MemoryQuery, evidence: Evidence) -> AnswerResult:
        """Send one Reader request and expose bounded extra transport provenance."""
        crops = self.policy.crops
        result = self._answer_with_views(query, evidence, crops)
        return result.model_copy(update={"trace": {
            **result.trace,
            "text_supplement": deepcopy(self.policy.text_audit),
            "detail_crops": [crop.metadata() for crop in crops],
        }})


class KeyEvidenceGenerator:
    """Contrast arm: deliver each image's derived key beside the same pixels."""

    def __init__(self, inner: AnswerGenerator, store: CachedKeyStore) -> None:
        self.inner, self.store = inner, store

    @property
    def supports_empty_evidence(self) -> bool:
        """Keep the wrapped generator's empty-evidence contract."""
        return getattr(self.inner, "supports_empty_evidence", False) is True

    def answer(self, query: MemoryQuery, evidence: Evidence) -> AnswerResult:
        """Add cached keys only; retrieval, budget and pixels stay identical."""
        keys = {
            image.id: key
            for image in evidence.images
            if (key := self.store.get(image.sha256))
        }
        result = self.inner.answer(query, evidence.model_copy(update={"image_keys": keys}))
        return result.model_copy(update={"trace": {**result.trace, "delivered_keys": len(keys)}})


def create_service(
    repository: MemoryRepository, client: OpenAIClient, settings: Settings,
) -> MemoryService:
    """Pair production evidence and Reader policies on the shared client."""
    evidence_settings = settings
    if settings.ocr_enabled or settings.subagent_enabled:
        evidence_settings = settings.model_copy(update={
            "max_characters": settings.max_characters - settings.analysis_max_characters,
            "max_tokens": settings.max_tokens - settings.analysis_max_characters,
        })
    evidence = DetailEvidence(evidence_settings, repository, BoundedVisualReranker(settings))
    generator: AnswerGenerator = DetailAnswerGenerator(client, evidence)
    if settings.retrieval_keys == "evidence":
        generator = KeyEvidenceGenerator(generator, key_store(settings))
    if settings.ocr_enabled or settings.subagent_enabled:
        from multimodal_memory.subagents import DelegatingAnswerGenerator

        generator = DelegatingAnswerGenerator(repository, client, settings, generator)
    return MemoryService(
        repository, generator, settings,
        evidence=evidence,
    )
