"""Lexical views match Qdrant scope filters and validated publication lifecycle."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.models import MemoryScope, MemoryUnit
from qdrant_client import QdrantClient
from test_publication_points import Embedder, units


def scroll_units(repo: QdrantRepository, scope: MemoryScope) -> tuple[MemoryUnit, ...]:
    """Independent reference using durable Qdrant's original visible-payload path."""
    points, offset = repo.client.scroll(
        repo.collection, scroll_filter=repo._filter(scope, repo.version(scope)), limit=100
    )
    assert offset is None
    return tuple(sorted(
        (MemoryUnit.model_validate(point.payload["unit"]) for point in points),
        key=lambda unit: (unit.observation.sequence, unit.id),
    ))


def test_interleaved_visible_views_equal_original_qdrant_filters(tmp_path: Path) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repo:
        repo.publish(scope, units())
        other = scope.model_copy(update={"sample_id": "b"})
        repo.publish(other, units("b"))
        scopes = [
            scope.model_copy(update={"max_sequence": 0, "allowed_session_ids": ("s1",)}),
            scope.model_copy(update={"allowed_session_ids": ("unavailable",)}),
            scope.model_copy(update={"max_sequence": 1, "allowed_session_ids": ("s2",)}),
            other, scope,
        ]
        expected = [scroll_units(repo, item) for item in scopes]
        repo.clear_views()
        with patch.object(QdrantClient, "scroll", side_effect=AssertionError("no second payload scan")):
            with ThreadPoolExecutor(max_workers=5) as executor:
                actual = list(executor.map(repo.units, scopes * 3))
        assert actual == expected * 3
        assert len(repo.search_clients) == 2
        assert expected[1] == ()


def test_failed_view_copy_leaves_no_visible_data(tmp_path: Path) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repo:
        repo.publish(scope, units())
        with patch.object(QdrantClient, "upload_collection", side_effect=RuntimeError("copy failed")):
            with pytest.raises(RuntimeError, match="copy failed"):
                repo.units(scope)
        assert not repo.views and not repo.search_clients
        assert repo.units(scope) == tuple(units())


def test_generation_clear_and_empty_scope_never_reuse_stale_sources(tmp_path: Path) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    restricted = scope.model_copy(update={"max_sequence": 1})
    with QdrantRepository(tmp_path, Embedder()) as repo:
        repo.publish(scope, units())
        assert repo.units(restricted) == tuple(units()[:2])
        repo.clear_views()
        assert not repo.views and not repo.search_clients
        changed = [unit.model_copy(update={"text": "updated"}) for unit in units()]
        repo.publish(scope, changed)
        assert repo.units(restricted) == tuple(changed[:2])
        repo.publish(scope, [])
        assert repo.units(restricted) == repo.units(scope) == ()
