"""Batch-local lookup preserves every point identity and best-rank rule."""

from copy import deepcopy
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from threading import RLock
from typing import Any
from unittest.mock import Mock

import pytest
from qdrant_client import models

from multimodal_memory.adapters.qdrant import QdrantRepository as Repository
from multimodal_memory.adapters.embedding_cache import point_id
from multimodal_memory.models import EmbeddingInput, MemoryScope, MemoryUnit, Observation


def fixture() -> tuple[Any, MemoryScope, list[models.ScoredPoint]]:
    """Use authentic public models and point metadata with controlled rankings."""
    scope = MemoryScope(corpus_id="test", sample_id="sample")
    units = [MemoryUnit(id=str(i), text=f"body {i}", observation=Observation(
        id=f"source-{i}", corpus_id="test", sample_id="sample", session_id="s",
        sequence=i, text=f"body {i}",
    )) for i in range(3)]
    points = [models.ScoredPoint(id=point_id("generation" + u.id), version=0,
              score=1.0 - i / 10, payload={
                  "corpus_id": "test", "sample_id": "sample", "session_id": "s",
                  "sequence": i, "version": "generation", "unit_id": u.id,
              }) for i, u in enumerate(units)]
    repo = object.__new__(Repository)
    repo.lock = RLock()
    repo.collection = "memory"
    repo.version = Mock(return_value="generation")
    repo.scope_key = Mock(return_value="scope")
    repo.original_units = {"scopegeneration": {u.id: u for u in units}}
    repo._sample_client = Mock(return_value=SimpleNamespace(query_points=Mock()))
    return repo, scope, points


def responses(repo: Any, batches: list[list[models.ScoredPoint]]) -> None:
    """Provide fixed batches without reading or modifying any model service."""
    repo._sample_client.return_value.query_points.side_effect = [
        SimpleNamespace(points=batch) for batch in batches
    ]


def test_source_lookup_once_per_nonempty_batch_and_empty_batch_is_lazy() -> None:
    repo, scope, points = fixture()
    responses(repo, [points, [], points])
    assert len(repo.search(scope, [[1.0]] * 3, 3)) == 3
    assert repo.scope_key.call_count == 2
    assert repo._sample_client.return_value.query_points.call_count == 3


@pytest.mark.parametrize("vectors", [[], [[1.0]]])
def test_no_results_do_not_require_a_source_table(vectors: list[list[float]]) -> None:
    repo, scope, _ = fixture()
    repo.original_units.clear()
    responses(repo, [[]] * len(vectors))
    assert repo.search(scope, vectors, 3) == []
    repo.scope_key.assert_not_called()


def test_same_rank_keeps_first_score_better_rank_replaces_whole_hit() -> None:
    repo, scope, points = fixture()
    first, second = deepcopy(points), deepcopy(points)
    second[0].score = 0.1  # same rank must retain original 1.0
    second[1], second[2] = second[2], second[1]
    second[1].score = 0.7  # unit 2 improves from rank 3 to 2
    responses(repo, [first, second])
    found = {h.unit.id: h for h in repo.search(scope, [[1.0], [2.0]], 3)}
    assert found["0"].score == 1.0
    assert found["2"].score == 0.7
    assert found["2"].channels == {"vector": {"rank": 2.0, "score": 0.7}}
    assert found["1"].score == 0.9


@pytest.mark.parametrize("mutation", [
    {"unit_id": "unknown"}, {"unit_id": "1"}, {"session_id": "wrong"},
    {"sequence": 99}, {"extra": "untrusted"}, {"version": "other"},
    {"corpus_id": "foreign"}, {"sample_id": "foreign"},
])
def test_later_equal_rank_duplicate_still_validates_metadata(mutation: dict[str, Any]) -> None:
    repo, scope, points = fixture()
    bad = deepcopy(points)
    bad[0].payload.update(mutation)
    responses(repo, [points, bad])
    with pytest.raises(ValueError, match="reference"):
        repo.search(scope, [[1.0], [2.0]], 3)


def test_later_duplicate_with_wrong_point_id_is_not_skipped() -> None:
    repo, scope, points = fixture()
    bad = deepcopy(points)
    bad[0].id = point_id("wrong")
    responses(repo, [points, bad])
    with pytest.raises(ValueError, match="reference identity"):
        repo.search(scope, [[1.0], [2.0]], 3)


def test_every_batch_checks_scope_before_returning_results() -> None:
    repo, scope, points = fixture()
    responses(repo, [points[:1], points])
    with pytest.raises(ValueError, match="scope violation"):
        repo.search(scope.model_copy(update={"max_sequence": 0}), [[1.0], [2.0]], 3)


def test_source_table_is_reloaded_for_each_batch() -> None:
    repo, scope, points = fixture()
    calls = 0

    def query_points(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            repo.original_units["scopegeneration"] = {}
        return SimpleNamespace(points=points)

    repo._sample_client.return_value.query_points.side_effect = query_points
    with pytest.raises(ValueError, match="reference"):
        repo.search(scope, [[1.0], [2.0]], 3)


def test_original_unit_identity_scores_ties_limit_and_arguments_are_preserved() -> None:
    repo, scope, points = fixture()
    responses(repo, [points])
    hits = repo.search(scope, [[1.0, 2.0]], 2)
    assert [h.unit.id for h in hits] == ["0", "1"]
    assert [h.score for h in hits] == [1.0, 0.9]
    assert all(h.unit is repo.original_units["scopegeneration"][h.unit.id] for h in hits)
    kwargs = repo._sample_client.return_value.query_points.call_args.kwargs
    assert kwargs["query"] == [1.0, 2.0] and kwargs["limit"] == 2
    assert kwargs["query_filter"] == repo._filter(scope, "generation")


def test_real_queries_keep_sample_and_generation_local(tmp_path: Path) -> None:
    """Concurrent samples, visibility changes and republishing retain identity."""
    class Embedder:
        """Provide deterministic synthetic vectors without a model service."""
        identity = "test-source-lookup"
        dimension = 2

        def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
            """Return finite fixed-dimension vectors for local isolation tests."""
            return [[1.0, float(len(item.text))] for item in inputs]

    def source(sample: str, identifier: str, sequence: int) -> MemoryUnit:
        return MemoryUnit(id=identifier, text=identifier, observation=Observation(
            id=identifier, text=identifier, corpus_id="test", sample_id=sample,
            session_id="early" if sequence == 0 else "later", sequence=sequence,
        ))

    scopes = [MemoryScope(corpus_id="test", sample_id=name) for name in ("a", "b")]
    with Repository(tmp_path, Embedder()) as repo:
        for scope in scopes:
            repo.publish(scope, [source(scope.sample_id, name, i) for i, name in enumerate(("old", "future"))])
        restricted = [s.model_copy(update={"max_sequence": 0, "allowed_session_ids": ("early",)}) for s in scopes]
        # Warm the canonical views before concurrent read-only queries.
        for scope in restricted:
            repo.units(scope)

        def search(scope: MemoryScope) -> str:
            hits = repo.search(scope, [[1.0, 2.0], [2.0, 1.0]], 2)
            assert [h.unit.id for h in hits] == ["old"]
            assert all(scope.allows(h.unit.observation) for h in hits)
            return hits[0].unit.observation.sample_id

        with ThreadPoolExecutor(max_workers=4) as pool:
            assert list(pool.map(search, restricted * 8)) == ["a", "b"] * 8
        old_version = repo.version(scopes[0])
        repo.publish(scopes[0], [source("a", "replacement", 0)])
        assert repo.version(scopes[0]) != old_version
        assert [h.unit.id for h in repo.search(scopes[0], [[1.0, 2.0]], 2)] == ["replacement"]
        repo.publish(scopes[0], [])
        assert repo.search(scopes[0], [[1.0, 2.0]], 2) == []
    with Repository(tmp_path, Embedder()) as repo:
        assert repo.search(scopes[0], [[1.0, 2.0]], 2) == []
        assert [h.unit.id for h in repo.search(restricted[1], [[1.0, 2.0]], 2)] == ["old"]
