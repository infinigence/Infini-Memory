"""Qwen3-VL-Reranker via DashScope's native qwen3-vl-rerank API."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from os import getenv as get_secret
from statistics import fmean
from typing import Self

import dashscope
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from requests.exceptions import RequestException

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.models import MediaRef, MemoryQuery, SearchHit
from multimodal_memory.runtime.concurrency import FairNativeAdmission
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import (
    ProviderFailureLabel, ServiceError, ServiceFailureDetails, call_with_retry,
)


_PROVIDER_CODES: dict[str, ProviderFailureLabel] = {
    "DataInspectionFailed": "content_filter",
    "data_inspection_failed": "content_filter",
    "content_filter": "content_filter",
    "content_policy_violation": "content_policy_violation",
    "InvalidParameter": "invalid_parameter",
    "invalid_parameter": "invalid_parameter",
    "InternalError.Algo.InvalidParameter": "invalid_parameter",
    "InvalidParameter.DataInspection": "invalid_parameter",
    "InvalidApiKey": "invalid_api_key",
    "invalid_api_key": "invalid_api_key",
    "Throttling": "rate_limit_exceeded",
    "Throttling.RateQuota": "rate_limit_exceeded",
    "InternalError": "server_error",
    "InternalError.DataInspection": "server_error",
}


def _failure_details(status: int, code: object) -> ServiceFailureDetails:
    # Exact provider codes only: messages may contain input text, and a shared
    # DataInspection suffix also occurs in download and server failures.
    label = None if code is None else (
        _PROVIDER_CODES.get(code, "unknown") if isinstance(code, str) else "unknown"
    )
    category = (
        "content_filter" if label in ("content_filter", "content_policy_violation") else
        "authentication" if status in (401, 403) else
        "rate_limit" if status == 429 else
        "server_error" if status >= 500 else "invalid_request"
    )
    return ServiceFailureDetails(http_status=status, category=category, provider_code=label)


class RerankDocument(BaseModel):
    """Native API accepts text, one image, or a text/image pair."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    text: str = ""
    image: str | None = None

    @model_validator(mode="after")
    def nonempty(self) -> Self:
        """Reject empty documents before calling the provider."""
        if not self.text.strip() and self.image is None:
            raise ValueError("rerank document is empty")
        return self


class RerankResult(BaseModel):
    """Only finite probability scores and integer indices are accepted."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")
    index: int = Field(ge=0)
    relevance_score: float = Field(ge=0, le=1, allow_inf_nan=False)


class RerankOutput(BaseModel):
    """Validate the provider response without exposing raw content."""

    model_config = ConfigDict(frozen=True, extra="ignore")
    results: list[RerankResult]


class DashScopeReranker:
    """Bound and retry multimodal relevance calls while preserving provenance."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.controller = FairNativeAdmission(settings.rerank_concurrency)

    def rerank(self, query: MemoryQuery, hits: Sequence[SearchHit]) -> list[SearchHit]:
        """Score all candidates; average pair scores for multi-image queries."""
        if not hits:
            return []
        if any(not query.scope.allows(hit.unit.observation) for hit in hits):
            raise ValueError("Rerank scope violation")
        if len({hit.unit.id for hit in hits}) != len(hits):
            raise ValueError("Duplicate rerank unit IDs")
        key = get_secret("DASHSCOPE_API_KEY")
        if not key:
            raise ServiceError("DASHSCOPE_API_KEY environment variable is missing")
        documents = [self._document(hit.unit.text, hit.unit.image) for hit in hits]
        # The hosted API rejects image lists. Score each query image separately
        # so none of the query's images are silently discarded.
        queries = [self._document(query.text, image) for image in query.images]
        if not queries:
            queries = [self._document(query.text, None)]
        size = self.settings.rerank_batch_size
        jobs = [(query_document, offset) for query_document in queries
                for offset in range(0, len(documents), size)]

        def score_batch(job: tuple[RerankDocument, int]) -> list[float]:
            query_document, offset = job
            return self._request(query_document, documents[offset:offset + size], key)

        if len(jobs) == 1 or self.settings.rerank_concurrency == 1:
            batches = [score_batch(job) for job in jobs]
        else:
            # map retains input order even when requests finish out of order.
            # The shared controller also bounds calls from concurrent queries.
            with ThreadPoolExecutor(max_workers=min(len(jobs), self.settings.rerank_concurrency)) as executor:
                batches = list(executor.map(score_batch, jobs))
        batches_per_query = (len(documents) + size - 1) // size
        rows = [
            [score for batch in batches[start:start + batches_per_query] for score in batch]
            for start in range(0, len(batches), batches_per_query)
        ]
        means = [fmean(row[i] for row in rows) for i in range(len(hits))]
        order = sorted(range(len(hits)), key=lambda i: (-means[i], hits[i].unit.id))
        return [
            hits[i].model_copy(update={
                "score": means[i],
                "channels": {
                    **{name: dict(data) for name, data in hits[i].channels.items()},
                    "rerank": {"rank": float(rank), "score": means[i]},
                },
            })
            for rank, i in enumerate(order, 1)
        ]

    def _document(self, text: str, image: MediaRef | None) -> RerankDocument:
        return RerankDocument(
            text=text,
            image=(encode_media(image, self.settings.image_max_edge, self.settings.image_bytes)[0]
                   if image is not None else None),
        )

    def _request(
        self, query: RerankDocument, documents: Sequence[RerankDocument], key: str,
    ) -> list[float]:
        def request() -> list[float]:
            try:
                response = dashscope.TextReRank.call(
                    model=self.settings.rerank_model,
                    query=query.model_dump(exclude_none=True, exclude_defaults=True),
                    documents=[document.model_dump(exclude_none=True, exclude_defaults=True) for document in documents],
                    top_n=len(documents), return_documents=False, api_key=key,
                    timeout=self.settings.timeout,
                )
            except (RequestException, OSError, TimeoutError):
                raise ServiceError(
                    "Reranker transport failed", retryable=True, congested=True,
                    details=ServiceFailureDetails(category="transport"),
                ) from None
            status = response.status_code
            if status != 200:
                details = _failure_details(status, getattr(response, "code", None))
                transient = details.category in ("rate_limit", "server_error")
                raise ServiceError(
                    f"Reranker HTTP {status}", retryable=transient, congested=transient,
                    details=details,
                )
            try:
                output = RerankOutput.model_validate(response.output)
                if (len(output.results) != len(documents)
                    or {entry.index for entry in output.results} != set(range(len(documents)))):
                    raise ValueError("incomplete indices")
                return [entry.relevance_score for entry in sorted(output.results, key=lambda entry: entry.index)]
            except (ValidationError, TypeError, ValueError):
                raise ServiceError("Invalid reranker response", retryable=True) from None

        return call_with_retry(request, self.settings.attempts, self.controller)
