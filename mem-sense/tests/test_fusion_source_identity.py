"""Fusion refuses conflicting source payloads while preserving healthy scoped queries."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.indexing.chunking import chunk_observations
from multimodal_memory.models import MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.retrieval.fusion import ReciprocalRankFusion
from multimodal_memory.runtime.application import create_service
from multimodal_memory.runtime.config import Settings
from test_publication_points import Embedder


def _unit() -> MemoryUnit:
    source = Observation(
        corpus_id="synthetic", sample_id="sample", id="source",
        session_id="session", sequence=0, text="amber baseline",
    )
    return MemoryUnit(id="same", observation=source, text=source.text)


def _hit(unit: MemoryUnit, channel: str, rank: float = 1) -> SearchHit:
    return SearchHit(
        unit=unit, score=.5, channels={channel: {"rank": rank, "score": .5}},
    )


@pytest.mark.parametrize("kind", ["body", "role", "linked", "parent", "image"])
@pytest.mark.parametrize("same_channel", [False, True])
def test_same_id_requires_complete_original_unit(
    kind: str, same_channel: bool, tmp_path: Path,
) -> None:
    left = _unit()
    if kind == "linked":
        right = left.model_copy(update={"text": "changed linked text"})
    elif kind == "image":
        path = tmp_path / "image.png"
        Image.new("RGB", (32, 32), "red").save(path)
        image = media_ref(path, "image")
        right = left.model_copy(update={
            "observation": left.observation.model_copy(update={"media": (image,)}),
            "image": image,
        })
    else:
        field = {"body": "text", "role": "speaker", "parent": "id"}[kind]
        right = left.model_copy(update={
            "observation": left.observation.model_copy(update={field: "changed"}),
        })
    if same_channel:
        vector, lexical = [_hit(left, "vector"), _hit(right, "vector")], []
    else:
        vector, lexical = [_hit(left, "vector")], [_hit(right, "lexical")]
    with pytest.raises(ValueError, match="Conflicting fusion unit identity"):
        ReciprocalRankFusion(Settings()).merge(vector, lexical)


def test_unselected_conflicting_unit_is_rejected() -> None:
    unit = _unit()
    vector = [_hit(unit.model_copy(update={"id": "a"}), "vector"), _hit(unit, "vector", 40)]
    lexical = [_hit(unit.model_copy(update={"text": "changed"}), "lexical", 40)]
    with pytest.raises(ValueError, match="Conflicting fusion unit identity"):
        ReciprocalRankFusion(Settings(final_limit=1)).merge(vector, lexical)


class CapturingReaderClient:
    """Local complete-operation boundary; no SDK, provider or native request."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.calls = 0

    def complete(
        self, messages: list[dict[str, object]], model: str,
    ) -> tuple[dict[str, object], dict[str, int]]:
        self.calls += 1
        return {"text": "synthetic response", "citations": []}, {}


@pytest.mark.parametrize("publish_before_vector", [True, False])
def test_publication_boundary_refuses_mixed_unit_before_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, publish_before_vector: bool,
) -> None:
    settings = Settings(mode="hybrid", rerank_enabled=False)
    scope = MemoryScope(corpus_id="synthetic", sample_id="sample")
    query = MemoryQuery(text="amber", scope=scope)
    original = _unit().observation
    changed = original.model_copy(update={"text": "amber revised"})
    old, new = [chunk_observations((source,), settings) for source in (original, changed)]
    assert old[0].id == new[0].id and old[0] != new[0]
    client = CapturingReaderClient(settings)
    with QdrantRepository(tmp_path, Embedder()) as repository:
        repository.publish(scope, old)
        service = create_service(repository, client, settings)
        original_search = repository.search

        def search(
            current_scope: MemoryScope, vectors: Sequence[Sequence[float]], limit: int,
        ) -> list[SearchHit]:
            if publish_before_vector:
                repository.publish(current_scope, new)
            hits = original_search(current_scope, vectors, limit)
            if not publish_before_vector:
                repository.publish(current_scope, new)
            return hits

        monkeypatch.setattr(repository, "search", search)
        if publish_before_vector:
            with pytest.raises(ValueError, match="Conflicting fusion unit identity"):
                service.query(query)
        else:
            assert service.query(query).status == "ok"
        assert client.calls == (0 if publish_before_vector else 1)


def test_shared_fusion_rejection_does_not_change_other_calls() -> None:
    fusion = ReciprocalRankFusion(Settings())
    unit = _unit()

    def query(index: int) -> list[SearchHit]:
        if index % 2:
            return fusion.merge([_hit(unit, "vector")], [_hit(unit.model_copy(deep=True), "lexical")])
        with pytest.raises(ValueError, match="Conflicting fusion unit identity"):
            fusion.merge([_hit(unit, "vector")], [_hit(unit.model_copy(update={"text": "changed"}), "lexical")])
        return []

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(query, range(64)))
    assert sum(bool(rows) for rows in results) == 32
    assert len({id(rows[0].channels) for rows in results if rows}) == 32
