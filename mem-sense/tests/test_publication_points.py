"""Manifest corruption, old-generation compatibility and visible ranking."""

from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

import pytest
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.models import EmbeddingInput, MemoryScope, MemoryUnit, Observation
from qdrant_client import models


class Embedder:
    dimension = 4
    identity = "test-publication-v1"

    def embed(self, items: Sequence[EmbeddingInput]) -> list[list[float]]:
        return [[1, len(item.text), 2, 1] for item in items]


def units(sample: str = "a") -> list[MemoryUnit]:
    return [MemoryUnit(id=f"u{n}", text=f"word {n}", observation=Observation(
        corpus_id="test", sample_id=sample, id=f"o{n}", session_id="s1" if n == 0 else "s2",
        sequence=n, text=f"word {n}")) for n in range(3)]


def test_direct_points_preserve_future_session_filters_and_old_schema(tmp_path: Path) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repo:
        repo.publish(scope, units())
        repo.publish(MemoryScope(corpus_id="test", sample_id="b"), units("b"))
        restricted = scope.model_copy(update={"max_sequence": 0, "allowed_session_ids": ("s1",)})
        with patch.object(repo.client, "scroll", side_effect=AssertionError("direct path must not scroll")):
            selected = repo.units(restricted)
            hits = repo.search(restricted, [[1, 1, 2, 1]], 10)
        assert len(selected) == len(hits) == 1
        assert hits[0].unit.observation.id == "o0"
        repo.clear_views()
        entry = repo.active[repo.scope_key(scope)]
        entry["schema"] = 1
        entry.pop("point_ids")
        assert repo.units(restricted) == selected
        assert repo.search(restricted, [[1, 1, 2, 1]], 10) == hits


@pytest.mark.parametrize("kind", ["missing", "duplicate", "foreign", "generation", "model", "metadata", "malformed", "count"])
def test_corrupt_point_manifest_or_payload_never_builds_view(tmp_path: Path, kind: str) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repo:
        repo.publish(scope, units())
        repo.publish(MemoryScope(corpus_id="test", sample_id="b"), units("b"))
        entry = repo.active[repo.scope_key(scope)]
        if kind == "missing":
            repo.client.delete(repo.collection, points_selector=models.PointIdsList(points=[entry["point_ids"][0]]))
        elif kind == "duplicate":
            entry["point_ids"][1] = entry["point_ids"][0]
        elif kind == "foreign":
            entry["point_ids"][0] = repo.active[repo.scope_key(MemoryScope(corpus_id="test", sample_id="b"))]["point_ids"][0]
        elif kind == "model":
            entry["model"] = "other-model"
        elif kind == "malformed":
            entry["point_ids"][0] = "invalid"
        elif kind == "count":
            entry["count"] = "3"
        else:
            payload = {"version": "wrong"} if kind == "generation" else {"sequence": 500}
            repo.client.set_payload(repo.collection, payload=payload, points=[entry["point_ids"][0]])
        with pytest.raises(ValueError):
            repo.units(scope)
        assert not repo.search_clients and not repo.views


def test_point_manifest_reopen_empty_and_republish_generations(tmp_path: Path) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repo:
        old = repo.publish(scope, units())
    with QdrantRepository(tmp_path, Embedder()) as repo:
        assert len(repo.units(scope)) == 3
        changed = [unit.model_copy(update={"text": unit.text + " changed"}) for unit in units()]
        assert repo.publish(scope, changed) != old
        assert repo.units(scope) == tuple(changed)
        repo.publish(scope, [])
        assert repo.units(scope) == ()


def test_idempotent_publication_upgrades_old_manifest_without_embedding(tmp_path: Path) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repo:
        version = repo.publish(scope, units())
        entry = repo.active[repo.scope_key(scope)]
        entry["schema"] = 1
        entry.pop("point_ids")
        repo.clear_views()
        with patch.object(repo.embedder, "embed", side_effect=AssertionError("no reembedding")):
            assert repo.publish(scope, units()) == version
        assert repo.active[repo.scope_key(scope)]["schema"] == 2
        repo.clear_views()
        with patch.object(repo.client, "scroll", side_effect=AssertionError("no scroll")):
            assert repo.units(scope) == tuple(units())


def test_same_generation_validates_points_without_building_query_views(tmp_path: Path) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repo:
        items = units()
        version = repo.publish(scope, items)
        with (
            patch.object(repo.embedder, "embed", side_effect=AssertionError("no reembedding")),
            patch.object(repo, "_sample_client", side_effect=AssertionError("build needs no search view")),
        ):
            assert repo.publish(scope, items) == version
        assert not repo.search_clients and not repo.views
        assert repo.units(scope) == tuple(items)


@pytest.mark.parametrize("kind", ["missing", "duplicate", "foreign", "generation", "model", "metadata", "malformed", "count"])
def test_same_generation_rejects_corruption_before_reusing_publication(tmp_path: Path, kind: str) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repo:
        items = units()
        repo.publish(scope, items)
        repo.publish(MemoryScope(corpus_id="test", sample_id="b"), units("b"))
        entry = repo.active[repo.scope_key(scope)]
        if kind == "missing":
            repo.client.delete(repo.collection, points_selector=models.PointIdsList(points=[entry["point_ids"][0]]))
        elif kind == "duplicate":
            entry["point_ids"][1] = entry["point_ids"][0]
        elif kind == "foreign":
            entry["point_ids"][0] = repo.active[repo.scope_key(MemoryScope(corpus_id="test", sample_id="b"))]["point_ids"][0]
        elif kind == "model":
            entry["model"] = "wrong-model"
        elif kind == "malformed":
            entry["point_ids"][0] = "invalid"
        elif kind == "count":
            entry["count"] = "3"
        else:
            payload = {"version": "wrong"} if kind == "generation" else {"sequence": 500}
            repo.client.set_payload(repo.collection, payload=payload, points=[entry["point_ids"][0]])
        with pytest.raises(ValueError):
            repo.publish(scope, items)
        assert not repo.search_clients and not repo.views


def test_same_generation_accepts_only_matching_restricted_scope(tmp_path: Path) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repo:
        items = units()[:1]
        version = repo.publish(scope, items)
        restricted = scope.model_copy(update={"max_sequence": 0, "allowed_session_ids": ("s1",)})
        assert repo.publish(restricted, items) == version
        with pytest.raises(ValueError, match="scope"):
            repo.publish(restricted.model_copy(update={"allowed_session_ids": ("other",)}), items)
        assert not repo.search_clients and not repo.views
