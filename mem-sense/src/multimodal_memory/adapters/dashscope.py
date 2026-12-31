"""SDK adapter for ordered text and direct visual embeddings."""

import json
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from os import getenv as get_secret

import dashscope
from requests.exceptions import RequestException

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.models import EmbeddingInput
from multimodal_memory.runtime.concurrency import AdaptiveConcurrency
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError, call_with_retry


class DashScopeEmbedder:
    """Bound requests to documented field/image limits and validate responses."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dimension = settings.dimension
        self.identity = json.dumps(
            {
                "provider": "dashscope",
                "endpoint": "sdk-native",
                "model": settings.embedding_model,
                "namespace": settings.model_namespace,
                "dimension": self.dimension,
                "preprocessing": [
                    "jpeg90-exif-v1",
                    settings.image_max_edge,
                    settings.image_bytes,
                ],
            },
            sort_keys=True,
        )
        self.calls = 0
        self.controller = AdaptiveConcurrency(settings.embedding_concurrency)

    def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Embed one vector per input using the DashScope environment key."""
        key = get_secret("DASHSCOPE_API_KEY")
        if not key:
            raise ServiceError("DASHSCOPE_API_KEY environment variable is missing")
        payloads: list[dict[str, str]] = []
        for item in inputs:
            payload = {"text": item.text} if item.text.strip() else {}
            if item.image:
                payload["image"] = encode_media(
                    item.image, self.settings.image_max_edge, self.settings.image_bytes
                )[0]
            payloads.append(payload)
        batches: list[list[dict[str, str]]] = []
        batch: list[dict[str, str]] = []
        fields = images = 0
        for payload in payloads:
            if batch and (
                fields + len(payload) > 20 or images + int("image" in payload) > 5
            ):
                batches.append(batch)
                batch, fields, images = [], 0, 0
            batch.append(payload)
            fields += len(payload)
            images += int("image" in payload)
        if batch:
            batches.append(batch)
        with ThreadPoolExecutor(
            max_workers=self.settings.embedding_concurrency
        ) as executor:
            results = executor.map(lambda batch: self._request(batch, key), batches)
            return [vector for vectors in results for vector in vectors]

    def _request(self, batch: list[dict[str, str]], key: str) -> list[list[float]]:
        def request() -> list[list[float]]:
            self.calls += 1
            try:
                response = dashscope.MultiModalEmbedding.call(
                    model=self.settings.embedding_model,
                    input=batch,
                    api_key=key,
                    dimension=self.dimension,
                    timeout=self.settings.timeout,
                )
            except (RequestException, OSError, TimeoutError):
                raise ServiceError(
                    "Embedding transport failed", retryable=True, congested=True
                ) from None
            if response.status_code != 200:
                status = response.status_code
                raise ServiceError(
                    f"Embedding HTTP {status}; code={response.code}",
                    retryable=status == 429 or status >= 500,
                    congested=status == 429 or status >= 500,
                )
            try:
                entries = response.output["embeddings"]
                if len(entries) != len(batch):
                    raise ValueError("count")
                if any("index" in e for e in entries):
                    if {e.get("index") for e in entries} != set(range(len(batch))):
                        raise ValueError("indices")
                    entries = sorted(entries, key=lambda e: e["index"])
                vectors = [[float(v) for v in e["embedding"]] for e in entries]
                if any(
                    len(v) != self.dimension or not all(math.isfinite(x) for x in v)
                    for v in vectors
                ):
                    raise ValueError("dimensions")
                return vectors
            except (KeyError, TypeError, ValueError):
                raise ServiceError(
                    "Invalid embedding response", retryable=True
                ) from None

        return call_with_retry(request, self.settings.attempts, self.controller)
