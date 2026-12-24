"""Dataset visibility and native aggregation contract tests."""

import ast
import json
from pathlib import Path

import pytest
from multimodal_memory.evaluation.artifacts import load_records
from multimodal_memory.evaluation.datasets import mem_gallery, worldmemarena
from multimodal_memory.evaluation.metrics import aggregate
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from PIL import Image


def test_world_noncontiguous_checkpoint_and_gold_isolation(tmp_path: Path) -> None:
    root = tmp_path / "agent"
    root.mkdir()
    raw = {
        "sample_id": "a",
        "sessions": [
            {"_v2_session_id": s, "dialogue": [{"role": "user", "content": s}]}
            for s in ("s1", "s2", "s3")
        ],
        "memory_points": [
            {"memory_points": [{"memory_id": "gold", "memory_content": "PRIVATE GOLD"}]}
        ],
        "qa_checkpoints": [
            {
                "checkpoint_id": "c",
                "covered_sessions": ["s1", "s3"],
                "questions": [
                    {
                        "question": "where",
                        "answer": "SECRET",
                        "question_type": "private",
                        "evidence": [{"memory_id": "gold"}],
                    }
                ],
            }
        ],
    }
    (root / "sample.json").write_text(json.dumps(raw))
    sample = next(worldmemarena.load_samples(tmp_path))
    assert sample.cases[0].query.scope.allowed_session_ids == ("s1", "s3")
    assert not sample.cases[0].query.scope.allows(sample.observations[1])
    assert "SECRET" not in json.dumps([o.model_dump() for o in sample.observations])
    assert "PRIVATE GOLD" not in sample.cases[0].query.model_dump_json()
    assert sample.cases[0].evidence_text == ("PRIVATE GOLD",)


def test_gallery_annotations_do_not_enter_index(tmp_path: Path) -> None:
    directory = tmp_path / "dialog"
    directory.mkdir()
    images = tmp_path / "image"
    images.mkdir()
    Image.new("RGB", (64, 64), "red").save(images / "a.png")
    raw = {
        "multi_session_dialogues": [
            {
                "session_id": "s",
                "date": "now",
                "dialogues": [
                    {
                        "round": "r",
                        "user": "hello",
                        "assistant": "advice",
                        "input_image": ["../image/a.png"],
                        "image_caption": ["private caption"],
                    }
                ],
            }
        ],
        "human-annotated QAs": [
            {"question": "what", "answer": "SECRET", "clue": ["GOLD"]}
        ],
    }
    (directory / "a.json").write_text(json.dumps(raw))
    sample = next(mem_gallery.load_samples(tmp_path))
    assert sample.observations[0].media[0].caption == ""
    assert "SECRET" not in sample.cases[0].query.model_dump_json()
    assert "private caption" not in sample.observations[0].model_dump_json()


def test_world_uses_sample_macro_and_failures_are_explicit() -> None:
    records = [
        {"sample_id": "a", "score": 1, "raw_score": 1, "label": "Correct"},
        {"sample_id": "a", "score": 1, "raw_score": 1, "label": "Correct"},
        {"sample_id": "b", "score": 0, "raw_score": 0, "label": "Omission"},
    ]
    metrics = aggregate("worldmemarena", records, 3)
    assert metrics["overall_accuracy"] == 0.5
    assert metrics["micro_overall_accuracy"] == pytest.approx(2 / 3)
    metrics = aggregate(
        "worldmemarena",
        records + [{"sample_id": "b", "status": "service_error", "score": None}],
        4,
    )
    assert metrics["failure_count"] == 1
    assert metrics["score_denominator"] == "successfully_scored_inputs"


def test_checkpoint_torn_tail_is_repaired(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.jsonl"
    path.write_text('{"id":"a"}\n{"id":')
    assert set(load_records(path)) == {"a"}
    assert path.read_text() == '{"id":"a"}\n'


def test_core_does_not_import_evaluation_or_archive() -> None:
    root = Path(__file__).parents[1] / "src/multimodal_memory"
    for path in root.rglob("*.py"):
        if "evaluation" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(
                    ("multimodal_memory.evaluation", "archived")
                )


def test_grouped_partitions_are_disjoint_and_repeatable() -> None:
    from multimodal_memory.evaluation.experiments import grouped_partitions

    groups = grouped_partitions([f"s{i}" for i in range(20)])
    assert groups == grouped_partitions([f"s{i}" for i in reversed(range(20))])
    assert len({sample for group in groups.values() for sample in group}) == 20
    assert all(groups.values())


def test_gallery_official_five_bands_are_folded_consistently() -> None:
    from multimodal_memory.evaluation.models import EvaluationCase
    from multimodal_memory.models import MemoryQuery, MemoryScope
    from multimodal_memory.runtime.config import Settings

    class Client:
        settings = Settings()
        value = 0

        def complete(self, messages: list, model: str, **kwargs: object) -> tuple:
            return {"score": self.value, "reasoning": "fixture"}, {}

    client = Client()
    scorer = OfficialQAScorer(client)
    case = EvaluationCase(
        id="a",
        query=MemoryQuery(text="q", scope=MemoryScope(corpus_id="a", sample_id="a")),
        answer="gold",
    )
    for raw, effective in [(0, 0), (0.25, 0), (0.5, 0.5), (0.75, 1), (1, 1)]:
        client.value = raw
        score = scorer.score("mem-gallery", case, "prediction")
        assert (score.raw_score, score.score) == (raw, effective)
