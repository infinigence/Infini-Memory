"""Independent original-text recall preserves visual identity and scope."""

import hashlib
from pathlib import Path

import pytest
from PIL import Image

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.indexing.chunking import chunk_observations
from multimodal_memory.models import EmbeddingInput, MemoryQuery, MemoryScope, Observation
from multimodal_memory.retrieval.lexical import BM25Index
from multimodal_memory.runtime.config import Settings


@pytest.mark.parametrize("count", [1, 2])
def test_short_image_message_adds_one_text_unit_without_changing_visual_ids(
    tmp_path: Path, count: int,
) -> None:
    images = []
    for index in range(count):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (32, 32), "red" if index == 0 else "blue").save(path)
        images.append(media_ref(path, f"image{index}"))
    observation = Observation(
        corpus_id="test", sample_id="a", id="o", session_id="s", sequence=1,
        timestamp="2026-01-01", speaker="user", text="  amber workshop  ",
        media=tuple(images),
    )
    units = chunk_observations((observation,), Settings())
    assert len(units) == count + 1
    assert len({unit.id for unit in units}) == count + 1
    for index, image in enumerate(images):
        visual = units[index]
        assert visual.id == hashlib.sha256(f"test/a/o/{index}".encode()).hexdigest()
        assert visual.observation == observation and visual.image == image
        assert visual.text == "user date=2026-01-01\n  amber workshop  "
    text = units[-1]
    assert text.image is None and text.observation == observation
    assert text.text == "user date=2026-01-01\namber workshop"
    assert chunk_observations((observation,), Settings()) == units


@pytest.mark.parametrize("body", ["", "  ", "word " * 200, "short text"])
@pytest.mark.parametrize("with_image", [False, True])
def test_empty_long_and_unattached_text_keep_only_required_representations(
    tmp_path: Path, body: str, with_image: bool,
) -> None:
    path = tmp_path / "image.png"
    Image.new("RGB", (32, 32), "red").save(path)
    observation = Observation(
        corpus_id="test", sample_id="a", id="o", session_id="s", sequence=0,
        text=body, media=(media_ref(path, "image"),) if with_image else (),
    )
    units = chunk_observations((observation,), Settings(chunk_characters=100))
    text = [unit for unit in units if unit.image is None]
    assert bool(text) == bool(body.strip())
    assert len([unit for unit in units if unit.image is not None]) == int(with_image)
    if len(body) > 100:
        assert len(text) > 1
        assert all("independent-original-text" not in unit.text for unit in text)
        assert units[-1].image is not None if with_image else units[-1].image is None
    elif body.strip():
        assert len(text) == 1


def test_original_text_recalls_image_message_and_future_scope_remains_hidden(tmp_path: Path) -> None:
    """Original words beyond visual embedding budget remain searchable as text."""
    path = tmp_path / "image.png"
    Image.new("RGB", (32, 32), "red").save(path)
    observation = Observation(
        corpus_id="test", sample_id="a", id="o", session_id="s", sequence=2,
        speaker="user", text="irrelevant preamble amber_identifier",
        media=(media_ref(path, "image"),),
    )
    settings = Settings(root=tmp_path, dimension=4, image_text_characters=4)

    class Embedder:
        dimension = 4
        identity = "text-image-test"

        def embed(self, inputs: list[EmbeddingInput]) -> list[list[float]]:
            return [[1., 0., 0., 0.] if item.image else [0., 1., 0., 0.] for item in inputs]

    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path / "db", Embedder()) as repository:
        repository.publish(scope, chunk_observations((observation,), settings))
        hits = repository.search(scope, [[0., 1., 0., 0.]], 1)
        assert len(hits) == 1 and hits[0].unit.image is None
        assert "amber_identifier" in hits[0].unit.text
        lexical = BM25Index(repository.units(scope))
        assert any(hit.unit.image is None for hit in lexical.search("amber_identifier", 10))
        evidence = BudgetedEvidence(settings).assemble(
            MemoryQuery(text="amber_identifier", scope=scope), hits,
        )
        assert evidence.citations == ("o",) and observation.text in evidence.text
        for restricted in (
            scope.model_copy(update={"max_sequence": 1}),
            scope.model_copy(update={"allowed_session_ids": ("other",)}),
        ):
            assert repository.units(restricted) == ()
            assert repository.search(restricted, [[0., 1., 0., 0.]], 10) == []
