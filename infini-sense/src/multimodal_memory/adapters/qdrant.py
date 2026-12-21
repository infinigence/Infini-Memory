"""Local Qdrant repository with atomically published sample generations."""

import hashlib
import json
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from threading import RLock
from typing import Any, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator
from qdrant_client import QdrantClient, models
from threadpoolctl import threadpool_limits

from multimodal_memory.adapters.embedding_cache import EmbeddingCache, point_id
from multimodal_memory.models import EmbeddingInput, MemoryScope, MemoryUnit, SearchHit
from multimodal_memory.ports import Embedder


class PublishedPoints(BaseModel):
    """Strict identity list for a complete, durable sample generation."""

    model_config = ConfigDict(strict=True, extra="forbid")
    count: int = Field(ge=0)
    model: str
    point_ids: list[str]

    @field_validator("point_ids")
    @classmethod
    def validate_ids(cls, values: list[str]) -> list[str]:
        """Reject duplicated or malformed Qdrant UUIDs before retrieval."""
        if len(set(values)) != len(values):
            raise ValueError("Duplicate publication point IDs")
        for value in values:
            if str(UUID(value)) != value:
                raise ValueError("Publication IDs must be canonical UUIDs")
        return values


class QdrantRepository:
    """One process owns the directory; all query filters execute in Qdrant."""

    def __init__(self, path: Path, embedder: Embedder) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.path, self.embedder = path, embedder
        with ExitStack() as cleanup:
            self.client = QdrantClient(path=str(path))
            cleanup.callback(self.client.close)
            self.numeric_threads = threadpool_limits(limits=1, user_api="blas")
            cleanup.callback(self.numeric_threads.restore_original_limits)
            self.lock = RLock()
            self.collection = (
                "memory_" + hashlib.sha256(embedder.identity.encode()).hexdigest()[:16]
            )
            self.manifest_path = path / (self.collection + "_active.json")
            self.active = (
                json.loads(self.manifest_path.read_text())
                if self.manifest_path.exists()
                else {}
            )
            self.cache = EmbeddingCache(self.client, embedder)
            self.views: dict[str, tuple[MemoryUnit, ...]] = {}
            self.search_clients: dict[str, QdrantClient] = {}
            self.original_units: dict[str, dict[str, MemoryUnit]] = {}
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    self.collection,
                    vectors_config=models.VectorParams(
                        size=embedder.dimension, distance=models.Distance.COSINE
                    ),
                )
            # Only fully constructed repositories transfer ownership to close().
            cleanup.pop_all()

    def close(self) -> None:
        """Flush persistent data and release local directory ownership."""
        self.clear_views()
        self.client.close()
        self.numeric_threads.restore_original_limits()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def clear_image_cache(self) -> None:
        """Explicit cache maintenance; memory vectors remain available."""
        with self.lock:
            self.client.delete(
                self.cache.collection,
                points_selector=models.FilterSelector(filter=models.Filter()),
            )

    def scope_key(self, scope: MemoryScope) -> str:
        """Identify an isolated corpus/sample publication."""
        return json.dumps([scope.corpus_id, scope.sample_id])

    def publish(self, scope: MemoryScope, units: Sequence[MemoryUnit]) -> str:
        """Write staging vectors before selecting a complete content generation."""
        if any(not scope.allows(u.observation) for u in units) or len(
            {u.id for u in units}
        ) != len(units):
            raise ValueError("Invalid publication scope or duplicate unit IDs")
        serialized = [u.model_dump(mode="json") for u in units]
        version = hashlib.sha256(
            json.dumps([self.embedder.identity, serialized], sort_keys=True).encode()
        ).hexdigest()
        key = self.scope_key(scope)
        with self.lock:
            if self.active.get(key, {}).get("version") == version:
                if self.active[key].get("schema") != 2:
                    upgraded = {
                        **self.active[key],
                        "schema": 2,
                        "point_ids": [point_id(version + u.id) for u in units],
                    }
                    self._published_points(scope, publication=upgraded, with_vectors=False)
                    self._save_publication(key, upgraded)
                else:
                    validated: dict[str, MemoryUnit] = {}
                    points = self._published_points(
                        scope, validated_units=validated, with_vectors=False
                    )
                    if (
                        len(points) != len(units)
                        or len(validated) != len(points)
                        or any(not scope.allows(unit.observation) for unit in validated.values())
                    ):
                        raise ValueError("Published index count or scope mismatch")
                return version
            for offset in range(0, len(units), 64):
                batch = units[offset : offset + 64]
                vectors = self.cache.embed(
                    [
                        EmbeddingInput(
                            text=u.text,
                            image=u.image if u.kind == "source" else None,
                        )
                        for u in batch
                    ]
                )
                points = [
                    models.PointStruct(
                        id=point_id(version + u.id),
                        vector=v,
                        payload={
                            "corpus_id": scope.corpus_id,
                            "sample_id": scope.sample_id,
                            "session_id": u.observation.session_id,
                            "sequence": u.observation.sequence,
                            "version": version,
                            "unit": serialized_unit,
                        },
                    )
                    for u, v, serialized_unit in zip(
                        batch, vectors, serialized[offset : offset + 64], strict=True
                    )
                ]
                if any(
                    not isinstance(point.vector, list) or not point.vector
                    for point in points
                ):
                    raise ValueError("Published dense vectors must be nonempty lists")
                self.client.upload_collection(
                    self.collection,
                    vectors=(point.vector for point in points),
                    payload=(point.payload for point in points),
                    ids=(point.id for point in points),
                    batch_size=64,
                    parallel=1,
                    wait=True,
                )
            count = self.client.count(
                self.collection, count_filter=self._filter(scope, version), exact=True
            ).count
            if count != len(units):
                raise ValueError("Staging index count mismatch")
            self._save_publication(
                key,
                {
                    "version": version,
                    "count": len(units),
                    "schema": 2,
                    "model": self.embedder.identity,
                    "point_ids": [point_id(version + u.id) for u in units],
                },
            )
            self.clear_views()
            return version

    def _save_publication(self, key: str, entry: dict[str, Any]) -> None:
        """Atomically select a validated complete generation manifest."""
        updated = {**self.active, key: entry}
        temporary = self.manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(updated, sort_keys=True))
        temporary.replace(self.manifest_path)
        self.active = updated

    def version(self, scope: MemoryScope) -> str:
        """Return the active generation or fail for an unbuilt sample."""
        entry = self.active.get(self.scope_key(scope))
        if entry is None:
            raise ValueError("Sample index is not published")
        return entry["version"]

    def _filter(self, scope: MemoryScope, version: str) -> models.Filter:
        conditions = [
            models.FieldCondition(key=k, match=models.MatchValue(value=v))
            for k, v in [
                ("corpus_id", scope.corpus_id),
                ("sample_id", scope.sample_id),
                ("version", version),
            ]
        ]
        if scope.max_sequence is not None:
            conditions.append(
                models.FieldCondition(
                    key="sequence", range=models.Range(lte=scope.max_sequence)
                )
            )
        if scope.allowed_session_ids is not None:
            conditions.append(
                models.FieldCondition(
                    key="session_id",
                    match=models.MatchAny(any=list(scope.allowed_session_ids)),
                )
            )
        return models.Filter(must=conditions)

    def clear_views(self) -> None:
        """Release derived sample views; durable Qdrant remains authoritative."""
        with self.lock:
            self.views.clear()
            for client in self.search_clients.values():
                client.close()
            self.search_clients.clear()
            self.original_units.clear()

    def _published_points(
        self,
        scope: MemoryScope,
        *,
        publication: dict[str, Any] | None = None,
        validated_units: dict[str, MemoryUnit] | None = None,
        with_vectors: bool = True,
    ) -> list[models.Record]:
        """Load a complete generation and validate IDs before building a view."""
        version = self.version(scope)
        entry = (
            publication
            if publication is not None
            else self.active[self.scope_key(scope)]
        )
        records: list[models.Record] = []
        if entry.get("schema") == 2:
            manifest = PublishedPoints.model_validate(
                {
                    "point_ids": entry.get("point_ids"),
                    "count": entry.get("count"),
                    "model": entry.get("model"),
                }
            )
            identifiers = manifest.point_ids
            if (
                len(identifiers) != manifest.count
                or manifest.model != self.embedder.identity
            ):
                raise ValueError("Invalid publication point manifest")
            for offset in range(0, len(identifiers), 256):
                records.extend(
                    self.client.retrieve(
                        self.collection,
                        ids=identifiers[offset : offset + 256],
                        with_vectors=with_vectors,
                    )
                )
        else:
            full_scope = MemoryScope(
                corpus_id=scope.corpus_id, sample_id=scope.sample_id
            )
            offset = None
            while True:
                points, offset = self.client.scroll(
                    self.collection,
                    scroll_filter=self._filter(full_scope, version),
                    limit=256,
                    offset=offset,
                    with_vectors=with_vectors,
                )
                records.extend(points)
                if offset is None:
                    break
        if len(records) != entry["count"]:
            raise ValueError("Published index count mismatch")
        unit_ids: set[str] = set()
        originals: dict[str, MemoryUnit] = {}
        full_scope = MemoryScope(corpus_id=scope.corpus_id, sample_id=scope.sample_id)
        for record in records:
            payload = record.payload or {}
            if any(
                payload.get(k) != v
                for k, v in (
                    ("corpus_id", scope.corpus_id),
                    ("sample_id", scope.sample_id),
                    ("version", version),
                )
            ):
                raise ValueError("Published point scope or version mismatch")
            unit = MemoryUnit.model_validate(payload["unit"])
            if (
                not full_scope.allows(unit.observation)
                or unit.id in unit_ids
                or str(record.id) != point_id(version + unit.id)
                or payload.get("sequence") != unit.observation.sequence
                or payload.get("session_id") != unit.observation.session_id
            ):
                raise ValueError("Invalid published point identity")
            unit_ids.add(unit.id)
            originals[unit.id] = unit
        if validated_units is not None:
            validated_units.update(originals)
        return sorted(records, key=lambda record: str(record.id))

    def _sample_client(self, scope: MemoryScope) -> QdrantClient:
        key = self.scope_key(scope) + self.version(scope)
        with self.lock:
            if key not in self.search_clients:
                client = QdrantClient(location=":memory:")
                try:
                    client.create_collection(
                        self.collection,
                        vectors_config=models.VectorParams(
                            size=self.embedder.dimension, distance=models.Distance.COSINE
                        ),
                    )
                    originals: dict[str, MemoryUnit] = {}
                    points = self._published_points(scope, validated_units=originals)
                    if any(
                        not isinstance(point.vector, list) or not point.vector
                        for point in points
                    ):
                        raise ValueError("Published dense vectors must be nonempty lists")
                    if len(originals) != len(points):
                        raise ValueError("Validated original unit count mismatch")
                    payloads = [
                        {
                            **{
                                field: point.payload[field]
                                for field in (
                                    "corpus_id", "sample_id", "session_id", "sequence", "version"
                                )
                            },
                            "unit_id": point.payload["unit"]["id"],
                        }
                        for point in points
                    ]
                    for offset in range(0, len(points), 256):
                        batch = points[offset : offset + 256]
                        client.upload_collection(
                            self.collection,
                            vectors=(point.vector for point in batch),
                            payload=payloads[offset : offset + 256],
                            ids=(point.id for point in batch),
                            batch_size=256,
                            parallel=1,
                            wait=True,
                        )
                except BaseException:
                    client.close()
                    raise
                full_scope = MemoryScope(
                    corpus_id=scope.corpus_id, sample_id=scope.sample_id
                )
                self.views[full_scope.model_dump_json() + self.version(scope)] = tuple(
                    sorted(
                        originals.values(),
                        key=lambda unit: (unit.observation.sequence, unit.id),
                    )
                )
                self.original_units[key] = originals
                self.search_clients[key] = client
            return self.search_clients[key]

    def units(self, scope: MemoryScope) -> tuple[MemoryUnit, ...]:
        """Load and validate a visible lexical view without future statistics."""
        version = self.version(scope)
        key = scope.model_dump_json() + version
        with self.lock:
            if key not in self.views:
                self._sample_client(scope)
                full_scope = MemoryScope(
                    corpus_id=scope.corpus_id, sample_id=scope.sample_id
                )
                complete = self.views[full_scope.model_dump_json() + version]
                self.views[key] = tuple(
                    unit for unit in complete if scope.allows(unit.observation)
                )
            return self.views[key]

    def embed_query(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        return self.cache.embed(inputs)

    def search(
        self, scope: MemoryScope, vectors: Sequence[Sequence[float]], limit: int
    ) -> list[SearchHit]:
        """Pre-filter every query; multi-image queries keep each unit's best rank."""
        version = self.version(scope)
        found: dict[str, SearchHit] = {}
        for vector in vectors:
            # Local cosine search normalizes its stored matrix in place.
            # Keep concurrent searches from dividing the same vectors twice.
            with self.lock:
                points = self._sample_client(scope).query_points(
                    self.collection,
                    query=list(vector),
                    query_filter=self._filter(scope, version),
                    limit=limit,
                ).points
                if points:
                    originals = self.original_units[self.scope_key(scope) + version]
            for rank, point in enumerate(points, 1):
                payload = point.payload or {}
                identifier = payload.get("unit_id")
                unit = originals.get(identifier)
                if unit is None or not scope.allows(unit.observation):
                    raise ValueError("Vector source reference or scope violation")
                expected = {
                    "corpus_id": scope.corpus_id,
                    "sample_id": scope.sample_id,
                    "session_id": unit.observation.session_id,
                    "sequence": unit.observation.sequence,
                    "version": version,
                    "unit_id": unit.id,
                }
                if str(point.id) != point_id(version + unit.id) or payload != expected:
                    raise ValueError("Vector source reference identity mismatch")
                hit = SearchHit(
                    unit=unit,
                    score=point.score,
                    channels={"vector": {"rank": float(rank), "score": point.score}},
                )
                if (
                    unit.id not in found
                    or rank < found[unit.id].channels["vector"]["rank"]
                ):
                    found[unit.id] = hit
        return sorted(
            found.values(),
            key=lambda h: (h.channels["vector"]["rank"], -h.score, h.unit.id),
        )[:limit]
