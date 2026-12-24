"""Local validation output is complete and only published after source checks."""

from pathlib import Path

import pytest

from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.models import MemoryScope, MemoryUnit
from test_numeric_upload import Embedder, units


def test_validated_output_matches_independent_original_units(tmp_path: Path) -> None:
    """Reuse parsed originals while preserving the independent source oracle."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repository:
        repository.publish(scope, units())
        validated: dict[str, MemoryUnit] = {}
        points = repository._published_points(scope, validated_units=validated)
        assert validated == {unit.id: unit for unit in units()}
        assert len(points) == len(validated)
        repository.units(scope)
        key = repository.scope_key(scope) + repository.version(scope)
        assert repository.original_units[key] == validated


def test_failed_last_record_keeps_local_output_unchanged(tmp_path: Path) -> None:
    """A corrupted final point cannot expose partially validated source units."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repository:
        repository.publish(scope, units())
        points = repository._published_points(scope)
        repository.client.set_payload(
            repository.collection,
            payload={"session_id": "wrong"},
            points=[points[-1].id],
        )
        sentinel = units()[0]
        validated = {sentinel.id: sentinel}
        with pytest.raises(ValueError):
            repository._published_points(scope, validated_units=validated)
        assert validated == {sentinel.id: sentinel}
        with pytest.raises(ValueError):
            repository.units(scope)
        assert not repository.original_units
        assert not repository.views
        assert not repository.search_clients
