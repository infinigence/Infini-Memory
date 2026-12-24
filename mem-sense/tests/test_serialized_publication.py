"""Payload and version preserve complete original fields across batch boundaries."""
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.models import EmbeddingInput, MediaRef, MemoryScope, MemoryUnit, Observation


class OfflineEmbedder:
    """No source file reading or model calls for payload contract tests."""
    dimension = 4
    identity = "synthetic-serialized-payload"

    def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Return known nonzero vectors for each public input."""
        return [[1.0, 2.0, 3.0, 4.0] for _ in inputs]


def test_complete_payload_and_version_survive_batches_and_reopen(tmp_path: Path) -> None:
    scope = MemoryScope(corpus_id="synthetic", sample_id="payload")
    image = MediaRef(id="图片\"\\", path="/synthetic/image", sha256="a" * 64,
                     byte_size=123, mime="image/png", caption="图注\nsecond line")
    units = tuple(MemoryUnit(
        id=f"unit-{index}", text=f"索引 {index}\n\"quoted\"\\tail",
        image=image if index % 2 else None,
        observation=Observation(
            corpus_id=scope.corpus_id, sample_id=scope.sample_id,
            id=f"source-{index}", session_id="会话", sequence=index,
            timestamp="" if index % 2 else "2026-10-30",
            speaker="user", text=f"原始文本 {index}",
            media=(image, image.model_copy(update={"id": "second attachment"})),
        ),
    ) for index in range(65))
    expected = [unit.model_dump(mode="json") for unit in units]
    version = hashlib.sha256(json.dumps([OfflineEmbedder.identity, expected], sort_keys=True).encode()).hexdigest()
    with QdrantRepository(tmp_path, OfflineEmbedder()) as repository:
        assert repository.publish(scope, units) == version
        manifest = repository.manifest_path.read_bytes()
    with QdrantRepository(tmp_path, OfflineEmbedder()) as repository:
        points = repository._published_points(scope)
        assert len(points) == 65
        expected_by_id = {row["id"]: row for row in expected}
        for point in points:
            unit = expected_by_id[point.payload["unit"]["id"]]
            assert point.payload == {
                "corpus_id": scope.corpus_id, "sample_id": scope.sample_id,
                "session_id": unit["observation"]["session_id"],
                "sequence": unit["observation"]["sequence"],
                "version": version, "unit": unit,
            }
        assert repository.units(scope) == units
        assert repository.manifest_path.read_bytes() == manifest
    assert [unit.model_dump(mode="json") for unit in units] == expected
