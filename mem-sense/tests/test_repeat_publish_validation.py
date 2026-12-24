"""Repeated publication reuses complete parsed-unit validation output."""

from pathlib import Path
from typing import Any

import pytest

from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.models import MemoryScope, MemoryUnit
from test_numeric_upload import Embedder, units


def test_repeat_publish_parses_each_unit_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Avoid reparsing payloads after every original unit was fully checked."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repository:
        version = repository.publish(scope, units())
        original = MemoryUnit.model_validate
        calls: list[Any] = []

        def validate(value: Any, *args: Any, **kwargs: Any) -> MemoryUnit:
            calls.append(value)
            return original(value, *args, **kwargs)

        monkeypatch.setattr(MemoryUnit, "model_validate", validate)
        assert repository.publish(scope, units()) == version
        assert len(calls) == len(units())
        assert not repository.views and not repository.search_clients


@pytest.mark.parametrize("corruption", ["foreign_source", "missing_unit"])
def test_repeat_publish_rejects_invalid_validated_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corruption: str
) -> None:
    """Missing or out-of-scope parsed originals cannot pass repeat publication."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, Embedder()) as repository:
        repository.publish(scope, units())
        original = repository._published_points

        def damaged(scope: MemoryScope, **kwargs: Any) -> Any:
            points = original(scope, **kwargs)
            validated = kwargs["validated_units"]
            key = next(iter(validated))
            if corruption == "missing_unit":
                validated.pop(key)
            else:
                unit = validated[key]
                validated[key] = unit.model_copy(
                    update={
                        "observation": unit.observation.model_copy(
                            update={"sample_id": "foreign"}
                        )
                    }
                )
            return points

        monkeypatch.setattr(repository, "_published_points", damaged)
        with pytest.raises(ValueError, match="count or scope"):
            repository.publish(scope, units())
