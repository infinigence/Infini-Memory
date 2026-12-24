"""Failed repository construction must release owned process resources."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from multimodal_memory.adapters import qdrant
from multimodal_memory.models import EmbeddingInput, MemoryScope, MemoryUnit, Observation


class OfflineEmbedder:
    """Local synthetic vectors, independent of service configuration."""

    dimension = 4
    identity = "init-cleanup-test"

    def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Return one finite synthetic vector for each public input."""
        return [[1.0, 0.5, 0.25, 0.125] for _ in inputs]


class ThreadLimitRecorder:
    """Observe balanced process-wide thread setting changes."""

    def __init__(self) -> None:
        self.active = 0

    def __call__(self, *, limits: int, user_api: str) -> "ThreadLimitRecorder":
        """Emulate acquiring a thread limit context."""
        assert limits == 1 and user_api == "blas"
        self.active += 1
        return self

    def restore_original_limits(self) -> None:
        """Record restoration without mutating the test runner's BLAS state."""
        self.active -= 1


def test_corrupt_manifest_releases_lock_while_exception_is_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limits = ThreadLimitRecorder()
    monkeypatch.setattr(qdrant, "threadpool_limits", limits)
    with qdrant.QdrantRepository(tmp_path, OfflineEmbedder()) as repo:
        manifest = repo.manifest_path
    assert limits.active == 0
    manifest.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError) as retained:
        qdrant.QdrantRepository(tmp_path, OfflineEmbedder())
    assert retained.value.__traceback__ is not None
    assert limits.active == 0
    manifest.write_text("{}", encoding="utf-8")
    with qdrant.QdrantRepository(tmp_path, OfflineEmbedder()) as recovered:
        assert recovered.active == {}
        assert limits.active == 1
    assert limits.active == 0


@pytest.mark.parametrize("stage", ["thread_limit", "cache", "collection", "interrupt"])
def test_initialization_failure_releases_prior_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    failure = KeyboardInterrupt("synthetic") if stage == "interrupt" else RuntimeError("synthetic")
    limits = ThreadLimitRecorder()

    def fail(*args: object, **kwargs: object) -> None:
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(qdrant, "threadpool_limits", fail if stage == "thread_limit" else limits)
        if stage in {"cache", "interrupt"}:
            patch.setattr(qdrant, "EmbeddingCache", fail)
        if stage == "collection":
            create = qdrant.QdrantClient.create_collection

            def create_collection(client: qdrant.QdrantClient, collection_name: str, *args: object, **kwargs: object) -> bool:
                if collection_name.startswith("memory_"):
                    raise failure
                return create(client, collection_name, *args, **kwargs)

            patch.setattr(qdrant.QdrantClient, "create_collection", create_collection)
        with pytest.raises(type(failure)) as retained:
            qdrant.QdrantRepository(tmp_path, OfflineEmbedder())
        assert retained.value is failure
        assert limits.active == 0
    # Retaining the exception and traceback must not retain directory ownership.
    with qdrant.QdrantRepository(tmp_path, OfflineEmbedder()) as recovered:
        assert recovered.client.collection_exists(recovered.collection)


def test_successful_construction_keeps_resources_until_explicit_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limits = ThreadLimitRecorder()
    monkeypatch.setattr(qdrant, "threadpool_limits", limits)
    scope = MemoryScope(corpus_id="synthetic", sample_id="a")
    source = Observation(corpus_id="synthetic", sample_id="a", id="original", session_id="session", sequence=0)
    unit = MemoryUnit(id="unit", observation=source, text="local evidence")
    with qdrant.QdrantRepository(tmp_path, OfflineEmbedder()) as repository:
        assert limits.active == 1
        version = repository.publish(scope, [unit])
        assert repository.units(scope) == (unit,)
        assert repository.search(scope, [[1.0, 0.5, 0.25, 0.125]], 1)[0].unit == unit
        assert limits.active == 1
    assert limits.active == 0
    with qdrant.QdrantRepository(tmp_path, OfflineEmbedder()) as reopened:
        assert reopened.version(scope) == version
        assert reopened.units(scope) == (unit,)
    assert limits.active == 0
