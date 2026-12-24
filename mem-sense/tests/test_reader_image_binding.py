"""Optional image-to-observation labels leave the default Reader input unchanged."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from PIL import Image

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.openai import (
    OpenAIAnswerGenerator,
    build_reader_messages,
    is_history_image_label,
)
from multimodal_memory.detail_crops import apply_crops, prepare_crops
from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.models import (
    Evidence,
    MediaRef,
    MemoryQuery,
    MemoryScope,
    MemoryUnit,
    Observation,
    SearchHit,
)
from multimodal_memory.runtime.application import DetailAnswerGenerator
from multimodal_memory.runtime.config import Settings
from multimodal_memory.supplement import VisualSupplement

QUERY = MemoryQuery(text="public question", scope=MemoryScope(corpus_id="c", sample_id="s"))


def hits(root: Path, sessions: list[str]) -> list[SearchHit]:
    """One real image per synthetic observation, each in the given session."""
    result = []
    for index, session in enumerate(sessions):
        path = root / f"{index}.png"
        Image.new("RGB", (64, 64), (index * 40, 90, 160)).save(path)
        image = media_ref(path, f"IMG_{index}")
        source = Observation(
            corpus_id="c", sample_id="s", id=f"{session}:{index}", session_id=session,
            sequence=index, text=f"public {index}", media=(image,),
        )
        result.append(SearchHit(
            unit=MemoryUnit(id=str(index), observation=source, text=source.text, image=image),
            score=1,
        ))
    return result


def labels(messages: list[dict[str, Any]]) -> list[str]:
    """Text parts that introduce history images."""
    return [
        part["text"] for part in messages[1]["content"]
        if part["type"] == "text" and part["text"].startswith("History image ID: ")
    ]


def test_assembly_records_each_delivered_image_source(tmp_path: Path) -> None:
    rows = hits(tmp_path, ["a", "b"])
    evidence = BudgetedEvidence(Settings()).assemble(QUERY, rows)
    assert evidence.image_sources == {"IMG_0": "a:0", "IMG_1": "b:1"}


def test_visual_supplement_records_added_image_sources(tmp_path: Path) -> None:
    rows = hits(tmp_path, ["a", "b", "b", "a", "a"])
    policy = VisualSupplement(Settings(), SimpleNamespace(units=lambda _: [h.unit for h in rows]))
    policy.reranker.rerank = Mock(side_effect=lambda q, pool: [
        h.model_copy(update={"score": float(i)}) for i, h in enumerate(pool)
    ])
    evidence = policy.assemble(QUERY, rows[:2])
    assert [i.id for i in evidence.images] == ["IMG_0", "IMG_1", "IMG_4", "IMG_2"]
    assert evidence.image_sources == {
        "IMG_0": "a:0", "IMG_1": "b:1", "IMG_4": "a:4", "IMG_2": "b:2",
    }


def test_binding_is_default_and_off_restores_old_labels(tmp_path: Path) -> None:
    evidence = BudgetedEvidence(Settings()).assemble(QUERY, hits(tmp_path, ["a", "b"]))
    messages = build_reader_messages(QUERY, evidence, Settings())
    assert labels(messages) == [
        "History image ID: IMG_0 (attached to observation [a:0])",
        "History image ID: IMG_1 (attached to observation [b:1])",
    ]
    plain = build_reader_messages(QUERY, evidence, Settings(reader_image_binding=False))
    assert labels(plain) == ["History image ID: IMG_0", "History image ID: IMG_1"]
    assert plain[1]["content"][0] == messages[1]["content"][0]


def test_evidence_without_sources_keeps_plain_labels(tmp_path: Path) -> None:
    settings = Settings(reader_image_binding=True)
    evidence = BudgetedEvidence(settings).assemble(QUERY, hits(tmp_path, ["a", "b"]))
    unbound = Evidence(images=evidence.images)
    assert labels(build_reader_messages(QUERY, unbound, settings)) == [
        "History image ID: IMG_0", "History image ID: IMG_1",
    ]


@pytest.mark.parametrize("text,expected", [
    ("History image ID: IMG_1", True),
    ("History image ID: IMG_1 (attached to observation [a:1])", True),
    ("History image ID: IMG_10", False),
    ("History image ID: IMG_10 (attached to observation [a:1])", False),
])
def test_label_matching_is_exact_per_image(text: str, expected: bool) -> None:
    assert is_history_image_label(text, "IMG_1") is expected


class Client:
    """Capture the Reader request without provider calls."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.requests: list[dict[str, Any]] = []

    def complete(self, messages: list[dict[str, Any]], model: str, **kwargs: Any) -> Any:
        self.requests.append(deepcopy(messages))
        return {"text": "synthetic", "citations": []}, {}


def large_pair(root: Path) -> tuple[MediaRef, MediaRef]:
    """Two sources that encode to the same delivered pixels."""
    pair = []
    for name, size in [("first", (1200, 600)), ("second", (2400, 1200))]:
        path = root / f"{name}.png"
        Image.new("RGB", size, "red").save(path)
        pair.append(media_ref(path, name))
    return pair[0], pair[1]


def test_crops_follow_bound_label_when_pixels_collide(tmp_path: Path) -> None:
    first, second = large_pair(tmp_path)
    settings = Settings(image_max_edge=512, reader_image_binding=True)
    query = QUERY.model_copy(update={"images": (second,)})
    evidence = Evidence(images=(first,), image_sources={"first": "a:0"})
    crops = prepare_crops(evidence.images, settings)
    base = Client(settings)
    OpenAIAnswerGenerator(base).answer(query, evidence)
    content = base.requests[0][1]["content"]
    anchor = content.index(
        {"type": "text", "text": "History image ID: first (attached to observation [a:0])"}
    ) + 1
    client = Client(settings)
    policy = SimpleNamespace(crops=crops, added_image_urls=frozenset(), text_audit={})
    DetailAnswerGenerator(client, policy).answer(query, evidence)
    delivered = client.requests[0][1]["content"]
    assert delivered[anchor + 1] == {"type": "text", "text": "Detail of history image ID: first."}
    assert delivered[anchor + 3]["text"] == "Detail of history image ID: first."
    messages = [{"role": "user", "content": content}]
    assert apply_crops(messages, crops)[0]["content"][anchor + 1] == delivered[anchor + 1]
