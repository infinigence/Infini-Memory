"""Transient references must retain durable source and generation boundaries."""

from pathlib import Path
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient, models

from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.models import MemoryScope
from test_numeric_upload import Embedder, units


@pytest.mark.parametrize(
    "corruption",
    ["missing", "duplicate", "foreign", "generation", "model", "metadata", "malformed", "count"],
)
def test_durable_corruption_prevents_reference_publication(
    tmp_path: Path, corruption: str
) -> None:
    """Validate the durable generation before creating any derived state."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    other = scope.model_copy(update={"sample_id": "b"})
    with QdrantRepository(tmp_path, Embedder()) as repository:
        repository.publish(scope, units())
        repository.publish(other, units("b"))
        entry = repository.active[repository.scope_key(scope)]
        if corruption == "missing":
            repository.client.delete(
                repository.collection,
                points_selector=models.PointIdsList(points=entry["point_ids"][:1]),
            )
        elif corruption == "duplicate":
            entry["point_ids"][1] = entry["point_ids"][0]
        elif corruption == "foreign":
            entry["point_ids"][0] = repository.active[repository.scope_key(other)]["point_ids"][0]
        elif corruption == "model":
            entry["model"] = "wrong"
        elif corruption == "malformed":
            entry["point_ids"][0] = "wrong"
        elif corruption == "count":
            entry["count"] = "5"
        else:
            repository.client.set_payload(
                repository.collection,
                payload={"version": "wrong"} if corruption == "generation" else {"sequence": 999},
                points=entry["point_ids"][:1],
            )
        with pytest.raises(ValueError):
            repository.units(scope)
        assert not repository.search_clients
        assert not repository.views
        assert not repository.original_units


def test_failed_upload_and_clear_release_original_references(tmp_path: Path) -> None:
    """A failed or discarded view cannot retain a half-published lookup."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repository:
        repository.publish(scope, units())
        with patch.object(QdrantClient, "upload_collection", side_effect=RuntimeError("failed upload")):
            with pytest.raises(RuntimeError, match="failed upload"):
                repository.units(scope)
        assert not repository.views
        assert not repository.search_clients
        assert not repository.original_units
        assert repository.units(scope) == tuple(units())
        repository.clear_views()
        assert not repository.original_units
        assert repository.units(scope) == tuple(units())
    assert not repository.original_units


@pytest.mark.parametrize("known", [False, True])
def test_unknown_or_reassigned_reference_is_rejected(tmp_path: Path, known: bool) -> None:
    """Even an existing unit cannot replace the source of another point's vector."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repository:
        repository.publish(scope, units())
        client = repository._sample_client(scope)
        points = client.scroll(repository.collection, limit=2)[0]
        identifier = points[1].payload["unit_id"] if known else "unknown"
        client.set_payload(repository.collection, payload={"unit_id": identifier}, points=[points[0].id])
        with pytest.raises(ValueError, match="reference"):
            repository.search(scope, [[1, 2, 3, 4]], 10)


@pytest.mark.parametrize(
    "mutation",
    [{"sequence": 999}, {"session_id": "wrong"}, {"unit_id": 123}, {"extra": "not original"}],
)
def test_reference_metadata_corruption_is_rejected(
    tmp_path: Path, mutation: dict[str, str | int]
) -> None:
    """Validate each returned point against its canonical ID and source metadata."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repository:
        repository.publish(scope, units())
        client = repository._sample_client(scope)
        point = client.scroll(repository.collection, limit=1)[0][0]
        client.set_payload(repository.collection, payload=mutation, points=[point.id])
        with pytest.raises(ValueError, match="reference"):
            repository.search(scope, [[1, 2, 3, 4]], 10)


def test_legacy_generation_bounds_empty_republish_and_reopen(tmp_path: Path) -> None:
    """References preserve session visibility and disappear at generation changes."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repository:
        repository.publish(scope, units())
        entry = repository.active[repository.scope_key(scope)]
        repository._save_publication(
            repository.scope_key(scope),
            {key: value for key, value in entry.items() if key not in ("schema", "point_ids")},
        )
        visible = scope.model_copy(update={"max_sequence": 3, "allowed_session_ids": ("s1",)})
        assert len(repository.units(visible)) == 2
        assert all(visible.allows(hit.unit.observation) for hit in repository.search(visible, [[1, 2, 3, 4]], 10))
        repository.publish(scope, [])
        assert not repository.original_units
        assert repository.units(scope) == ()
        assert repository.search(scope, [[1, 2, 3, 4]], 10) == []
    with QdrantRepository(tmp_path, Embedder()) as repository:
        assert repository.units(scope) == ()
