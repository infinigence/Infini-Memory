"""Metadata-only validation keeps durable identities and later vector retrieval."""

from pathlib import Path
from unittest.mock import patch

import pytest
from qdrant_client import models

from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.models import MemoryScope, MemoryUnit
from test_publication_points import Embedder, units


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_republish_then_reopen_preserves_vectors(
    tmp_path: Path, legacy: bool, empty: bool
) -> None:
    """Both repeat paths omit unused vectors without changing durable search."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    items = [] if empty else units()
    with QdrantRepository(tmp_path, Embedder()) as repo:
        version = repo.publish(scope, items)
    with QdrantRepository(tmp_path, Embedder()) as repo:
        before = repo._published_points(scope)
        hits = repo.search(scope, [[1, 1, 2, 1]], 10)
        repo.clear_views()
        if legacy:
            entry = {**repo.active[repo.scope_key(scope)], "schema": 1}
            entry.pop("point_ids")
            repo._save_publication(repo.scope_key(scope), entry)
        with (
            patch.object(repo.client, "retrieve", wraps=repo.client.retrieve) as read,
            patch.object(repo.embedder, "embed", side_effect=AssertionError("no embedding")),
        ):
            assert repo.publish(scope, items) == version
        assert len(read.call_args_list) == (0 if empty else 1)
        assert all(call.kwargs["with_vectors"] is False for call in read.call_args_list)
        assert not repo.search_clients and not repo.views
        assert repo._published_points(scope) == before
    with QdrantRepository(tmp_path, Embedder()) as repo:
        assert repo._published_points(scope) == before
        assert repo.units(scope) == tuple(items)
        assert repo.search(scope, [[1, 1, 2, 1]], 10) == hits


@pytest.mark.parametrize("legacy", [False, True])
def test_republish_corruption_preserves_manifest(tmp_path: Path, legacy: bool) -> None:
    """A missing durable point still rejects reuse and legacy migration."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repo:
        repo.publish(scope, units())
        entry = dict(repo.active[repo.scope_key(scope)])
        repo.client.delete(repo.collection, models.PointIdsList(points=entry["point_ids"][:1]))
        if legacy:
            entry["schema"] = 1
            entry.pop("point_ids")
            repo._save_publication(repo.scope_key(scope), entry)
        before = repo.manifest_path.read_bytes()
        with pytest.raises(ValueError, match="count mismatch"):
            repo.publish(scope, units())
        assert repo.manifest_path.read_bytes() == before
        assert repo.active[repo.scope_key(scope)] == entry
        assert not repo.search_clients and not repo.views


def test_payload_only_legacy_scroll_checks_all_sources(tmp_path: Path) -> None:
    """Old-schema metadata reads keep full-generation source validation atomic."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repo:
        repo.publish(scope, units())
        before = repo._published_points(scope)
        entry = repo.active[repo.scope_key(scope)]
        entry["schema"] = 1
        entry.pop("point_ids")
        parsed: dict[str, MemoryUnit] = {}
        with patch.object(repo.client, "scroll", wraps=repo.client.scroll) as read:
            points = repo._published_points(scope, validated_units=parsed, with_vectors=False)
        assert read.call_args.kwargs["with_vectors"] is False
        assert all(point.vector is None for point in points)
        assert [point.payload for point in points] == [point.payload for point in before]
        assert parsed == {unit.id: unit for unit in units()}
        repo.client.set_payload(repo.collection, {"session_id": "wrong"}, points=[before[-1].id])
        parsed.clear()
        with pytest.raises(ValueError):
            repo._published_points(scope, validated_units=parsed, with_vectors=False)
        assert not parsed


def test_metadata_validation_checks_later_batches(tmp_path: Path) -> None:
    """Corruption beyond the first retrieve batch cannot produce partial success."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    source = units()[0]
    items = [
        source.model_copy(update={
            "id": f"unit-{index}",
            "observation": source.observation.model_copy(update={"id": f"obs-{index}", "sequence": index}),
        })
        for index in range(257)
    ]
    with QdrantRepository(tmp_path, Embedder()) as repo:
        version = repo.publish(scope, items)
        manifest = repo.manifest_path.read_bytes()
        with patch.object(repo.client, "retrieve", wraps=repo.client.retrieve) as read:
            assert repo.publish(scope, items) == version
        assert [len(call.kwargs["ids"]) for call in read.call_args_list] == [256, 1]
        assert all(call.kwargs["with_vectors"] is False for call in read.call_args_list)
        identifier = repo.active[repo.scope_key(scope)]["point_ids"][-1]
        repo.client.set_payload(repo.collection, {"sequence": -1}, points=[identifier])
        parsed: dict[str, MemoryUnit] = {}
        with pytest.raises(ValueError):
            repo._published_points(scope, validated_units=parsed, with_vectors=False)
        assert not parsed
        with pytest.raises(ValueError):
            repo.publish(scope, items)
        assert repo.manifest_path.read_bytes() == manifest
        assert not repo.views and not repo.search_clients
