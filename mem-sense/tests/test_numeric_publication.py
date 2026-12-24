"""Numeric publication keeps durable generation selection atomic on failure."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.models import EmbeddingInput, MemoryScope, MemoryUnit, Observation


class PublicationEmbedder:
    """Finite synthetic vectors; no model or network dependency."""

    dimension = 4
    identity = "numeric-publication-test"

    def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Generate one valid vector per original input."""
        return [[1, len(item.text) + 1, 2, 3] for item in inputs]


def publication_units(sample: str = "a", text: str = "original") -> list[MemoryUnit]:
    """Create more than one publication batch with visible session boundaries."""
    return [
        MemoryUnit(
            id=f"{sample}-u{number}",
            text=f"{text} {number}",
            observation=Observation(
                corpus_id="test",
                sample_id=sample,
                id=f"o{number}",
                session_id="first" if number % 2 == 0 else "later",
                sequence=number,
                text=f"{text} {number}",
            ),
        )
        for number in range(70)
    ]


def test_second_batch_failure_preserves_old_generation_and_retry(tmp_path: Path) -> None:
    """A partial staging write must never select a new durable generation."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    original = publication_units()
    with QdrantRepository(tmp_path, PublicationEmbedder()) as repository:
        version = repository.publish(scope, original)
        manifest = repository.manifest_path.read_bytes()
        before = repository.units(scope)
        changed = [
            unit.model_copy(
                update={
                    "observation": unit.observation.model_copy(
                        update={"timestamp": "later date"}
                    )
                }
            )
            for unit in original
        ]
        upload = repository.client.upload_collection
        staging_batches = []

        def fail_second(collection_name: str, **kwargs: Any) -> Any:
            if collection_name == repository.collection:
                staging_batches.append(collection_name)
                if len(staging_batches) == 2:
                    raise RuntimeError("Second staging batch failed")
            return upload(collection_name, **kwargs)

        with patch.object(repository.client, "upload_collection", side_effect=fail_second):
            with pytest.raises(RuntimeError, match="Second staging"):
                repository.publish(scope, changed)
        assert len(staging_batches) == 2
        assert repository.version(scope) == version
        assert repository.manifest_path.read_bytes() == manifest
        assert repository.units(scope) == before
        repository.clear_views()
        assert repository.units(scope) == before
        new_version = repository.publish(scope, changed)
        assert new_version != version
        assert repository.units(scope) == tuple(changed)


def test_first_staging_failure_never_publishes_manifest(tmp_path: Path) -> None:
    """Initial upload failure leaves the sample unpublished and retryable."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, PublicationEmbedder()) as repository:
        upload = repository.client.upload_collection

        def fail_staging(collection_name: str, **kwargs: Any) -> Any:
            if collection_name == repository.collection:
                raise RuntimeError("Staging failed")
            return upload(collection_name, **kwargs)

        with patch.object(repository.client, "upload_collection", side_effect=fail_staging):
            with pytest.raises(RuntimeError, match="Staging failed"):
                repository.publish(scope, publication_units())
        assert repository.scope_key(scope) not in repository.active
        assert not repository.manifest_path.exists()
        assert repository.publish(scope, publication_units()) == repository.version(scope)


@pytest.mark.parametrize(
    "vector", [[], [1, 2], [1, float("nan"), 2, 3], [1, float("inf"), 2, 3]]
)
def test_invalid_embeddings_rejected_before_staging(
    tmp_path: Path, vector: list[float]
) -> None:
    """The cache must validate all new model vectors before publication."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    embedder = PublicationEmbedder()
    with QdrantRepository(tmp_path, embedder) as repository:
        version = repository.publish(scope, publication_units())
        manifest = repository.manifest_path.read_bytes()
        with (
            patch.object(embedder, "embed", return_value=[vector] * 64),
            patch.object(
                repository.client,
                "upload_collection",
                side_effect=AssertionError("Invalid vectors must not write"),
            ),
        ):
            with pytest.raises(ValueError, match="Invalid embedding output"):
                repository.publish(scope, publication_units(text="changed"))
        assert repository.version(scope) == version
        assert repository.manifest_path.read_bytes() == manifest


def test_publication_validates_scope_duplicates_and_empty_generation(tmp_path: Path) -> None:
    """Source isolation and an explicitly empty generation remain supported."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path, PublicationEmbedder()) as repository:
        with pytest.raises(ValueError):
            repository.publish(scope, publication_units("foreign"))
        with pytest.raises(ValueError):
            repository.publish(scope, [publication_units()[0]] * 2)
        repository.publish(scope, publication_units())
        visible = scope.model_copy(
            update={"max_sequence": 4, "allowed_session_ids": ("first",)}
        )
        found = repository.units(visible)
        assert len(found) == 3
        assert all(visible.allows(unit.observation) for unit in found)
        repository.publish(scope, [])
        assert repository.units(scope) == ()


def test_reopen_and_repeated_publication_keep_manifest(tmp_path: Path) -> None:
    """An unchanged generation must not write again after numeric publication."""
    scope = MemoryScope(corpus_id="test", sample_id="a")
    original = publication_units()
    with QdrantRepository(tmp_path, PublicationEmbedder()) as repository:
        version = repository.publish(scope, original)
        manifest = repository.manifest_path.read_bytes()
        with patch.object(
            repository.client,
            "upload_collection",
            side_effect=AssertionError("Same version must not write"),
        ):
            assert repository.publish(scope, original) == version
        assert repository.manifest_path.read_bytes() == manifest
    with QdrantRepository(tmp_path, PublicationEmbedder()) as repository:
        assert repository.version(scope) == version
        assert repository.units(scope) == tuple(original)
