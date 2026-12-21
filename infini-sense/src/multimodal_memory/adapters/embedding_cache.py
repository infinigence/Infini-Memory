"""Durable Qdrant embedding cache with content and complete input identity."""

import hashlib
import json
import math
from collections.abc import Sequence
from concurrent.futures import Future
from threading import RLock
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from qdrant_client import QdrantClient, models

from multimodal_memory.models import EmbeddingInput
from multimodal_memory.ports import Embedder


def point_id(key: str) -> str:
    """Deterministic UUID accepted by local Qdrant."""
    return str(UUID(hashlib.sha256(key.encode()).hexdigest()[:32]))


class CacheIdentity(BaseModel):
    """Strict provenance for the existing embedding cache record format."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    schema_version: int = Field(alias="schema", ge=1, le=1)
    model: str


class EmbeddingCache:
    """Cache image and text vectors; only validated successes are published."""

    def __init__(self, client: QdrantClient, embedder: Embedder) -> None:
        self.client, self.embedder = client, embedder
        self.collection = (
            "embedding_cache_"
            + hashlib.sha256(embedder.identity.encode()).hexdigest()[:16]
        )
        self.lock = RLock()
        self.inflight: dict[str, Future[list[float]]] = {}
        self.hits = self.misses = 0
        if not client.collection_exists(self.collection):
            client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(
                    size=embedder.dimension, distance=models.Distance.COSINE
                ),
            )

    def key(self, item: EmbeddingInput) -> str:
        """Ignore location; include original pixels, text and model preprocessing."""
        return point_id(
            json.dumps(
                {
                    "schema": 1,
                    "model": self.embedder.identity,
                    "text": item.text,
                    "image": None
                    if item.image is None
                    else [item.image.sha256, item.image.byte_size],
                },
                sort_keys=True,
            )
        )

    def embed(
        self, inputs: Sequence[EmbeddingInput], *, require_cached: bool = False
    ) -> list[list[float]]:
        """Share same-key work while independent network requests run concurrently."""
        keys = [self.key(item) for item in inputs]
        values: dict[str, list[float]] = {}
        owned: dict[str, EmbeddingInput] = {}
        waiting: dict[str, Future[list[float]]] = {}
        with self.lock:
            for offset in range(0, len(keys), 128):
                for point in self.client.retrieve(
                    self.collection,
                    ids=list(dict.fromkeys(keys[offset : offset + 128])),
                    with_vectors=True,
                ):
                    try:
                        identity = CacheIdentity.model_validate(point.payload)
                    except ValidationError:
                        raise ValueError("Embedding cache identity mismatch") from None
                    if identity.model != self.embedder.identity:
                        raise ValueError("Embedding cache identity mismatch")
                    vector = point.vector
                    if (
                        isinstance(vector, list)
                        and len(vector) == self.embedder.dimension
                        and all(math.isfinite(x) for x in vector)
                    ):
                        values[str(point.id)] = vector
                    else:
                        raise ValueError("Invalid embedding cache vector")
            self.hits += sum(k in values for k in keys)
            pending = {
                k: item for k, item in zip(keys, inputs, strict=True) if k not in values
            }
            if require_cached and pending:
                raise ValueError("Frozen index requires complete embedding cache")
            for key, item in pending.items():
                if key not in self.inflight:
                    self.inflight[key] = Future()
                    owned[key] = item
                waiting[key] = self.inflight[key]
        try:
            items = list(owned.items())
            for offset in range(0, len(items), 64):
                batch = items[offset : offset + 64]
                vectors = self.embedder.embed([item for _, item in batch])
                if len(vectors) != len(batch) or any(
                    len(v) != self.embedder.dimension
                    or not all(math.isfinite(x) for x in v)
                    for v in vectors
                ):
                    raise ValueError("Invalid embedding output")
                points = [
                    models.PointStruct(
                        id=key,
                        vector=vector,
                        payload={"schema": 1, "model": self.embedder.identity},
                    )
                    for (key, _), vector in zip(batch, vectors, strict=True)
                ]
                with self.lock:
                    self.client.upload_collection(
                        self.collection,
                        vectors=(point.vector for point in points),
                        payload=(point.payload for point in points),
                        ids=(point.id for point in points),
                        parallel=1,
                        wait=True,
                    )
                    self.misses += len(batch)
                    for (key, _), vector in zip(batch, vectors, strict=True):
                        self.inflight.pop(key).set_result(vector)
        except BaseException as exc:
            with self.lock:
                for key in owned:
                    future = self.inflight.pop(key, None)
                    if future is not None:
                        future.set_exception(exc)
            raise
        values.update({key: future.result() for key, future in waiting.items()})
        return [values[k] for k in keys]
