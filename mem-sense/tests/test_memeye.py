"""MemEye native loading, private labels, rotated MCQ and judge-band scoring."""

import json
from pathlib import Path

import pytest
from PIL import Image

from multimodal_memory.evaluation.datasets import memeye
from multimodal_memory.evaluation.memeye_scoring import extract_choice
from multimodal_memory.evaluation.metrics import aggregate
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError

ROTATIONS = [
    {"A": "red", "B": "blue", "C": "green", "D": "black", "answer": "A"},
    {"A": "blue", "B": "red", "C": "green", "D": "black", "answer": "B"},
    {"A": "blue", "B": "green", "C": "red", "D": "black", "answer": "C"},
    {"A": "blue", "B": "green", "C": "black", "D": "red", "answer": "D"},
]


def task(open_ended: bool, user: str = "Here is my can.") -> dict:
    """One native task file; private fields carry SECRET markers."""
    qa = {
        "question_id": "Q1",
        "question": "What colour was the can?",
        "answer": "red SECRET" if open_ended else "D",
        "point": [["X4"], ["Y2"]],
        "session_id": ["S1"],
        "clue": ["S1:R1"],
        "explanation": "SECRET explanation",
        "question_image": "Brand_Memory_Test/q.png",
    }
    if not open_ended:
        qa["options"] = [dict(r) for r in ROTATIONS]
    return {
        "character_profile": {"name": "SECRET profile"},
        "multi_session_dialogues": [{
            "session_id": "S1",
            "date": "2026-03-01",
            "dialogues": [
                {"round": "S1:R1", "user": user, "assistant": "Noted.",
                 "input_image": ["Brand_Memory_Test/can.png"],
                 "image_caption": ["SECRET caption"]},
                {"round": "S1:R2", "user": "Thanks", "assistant": "Sure.",
                 "input_image": None},
            ],
        }],
        "human-annotated QAs": [qa],
    }


def release(root: Path) -> None:
    """Write all eight tasks in both forms plus an ignored concatenation file."""
    dialog = root / "data/dialog"
    images = root / "data/image/Brand_Memory_Test"
    dialog.mkdir(parents=True)
    images.mkdir(parents=True)
    Image.new("RGB", (32, 32), "red").save(images / "can.png")
    Image.new("RGB", (32, 32), "blue").save(images / "q.png")
    for name in memeye.TASKS:
        (dialog / f"{name}.json").write_text(json.dumps(task(False)), encoding="utf-8")
        (dialog / f"{name}_Open.json").write_text(
            json.dumps(task(True, "Here is the can.")), encoding="utf-8"
        )
    (dialog / "concat_quad_a.json").write_text("not json")


def test_open_split_keeps_labels_private_and_reads_own_history(tmp_path: Path) -> None:
    release(tmp_path)
    samples = list(memeye.load_samples(tmp_path, "open"))
    assert [s.id for s in samples] == [f"{t}_Open" for t in memeye.TASKS]
    sample = samples[0]
    case = sample.cases[0]
    assert case.id == "Brand_Memory_Test_Open/Q1" and case.answer == "red SECRET"
    assert case.category == "X4/Y2" and case.evidence_ids == ("S1:R1",)
    assert not case.query.options and case.query.images[0].id == "q"
    public = case.query.model_dump_json() + "".join(o.model_dump_json() for o in sample.observations)
    assert "SECRET" not in public
    first = sample.observations[0]
    assert first.text.startswith("User: Here is the can.") and first.timestamp == "2026-03-01"
    assert first.media[0].id == "can" and first.media[0].caption == ""
    assert sample.observations[1].media == ()
    assert case.query.scope.allows(first)


def test_mcq_split_makes_one_case_per_rotation_with_hidden_key(tmp_path: Path) -> None:
    release(tmp_path)
    sample = next(memeye.load_samples(tmp_path, "mcq", sample_ids={"Brand_Memory_Test"}))
    assert sample.id == "Brand_Memory_Test"
    assert [c.id for c in sample.cases] == [f"Brand_Memory_Test/Q1/r{i}" for i in range(4)]
    assert [c.answer for c in sample.cases] == ["A", "B", "C", "D"]
    for case, rotation in zip(sample.cases, ROTATIONS, strict=True):
        assert case.query.options == {k: v for k, v in rotation.items() if k != "answer"}
        assert case.query.options[case.answer] == "red"
        assert '"answer"' not in case.query.model_dump_json()
    assert sample.observations[0].text.startswith("User: Here is my can.")


def test_selection_split_and_point_validation(tmp_path: Path) -> None:
    release(tmp_path)
    with pytest.raises(ValueError, match="mcq or open"):
        list(memeye.load_samples(tmp_path, "32k"))
    with pytest.raises(ValueError, match="unavailable"):
        list(memeye.load_samples(tmp_path, "open", sample_ids={"Brand_Memory_Test"}))
    assert list(memeye.load_samples(tmp_path, "mcq", sample_ids=set())) == []
    raw = task(False)
    raw["human-annotated QAs"][0]["options"][0]["answer"] = "E"
    (tmp_path / "data/dialog/Brand_Memory_Test.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="not an option"):
        list(memeye.load_samples(tmp_path, "mcq", sample_ids={"Brand_Memory_Test"}))
    for point in ([["X1"]], [["X1"], []], "X1"):
        with pytest.raises(ValueError, match="point"):
            memeye.point_label(point)
    assert memeye.point_label([["X1", "X3"], ["Y1"]]) == "X1+X3/Y1"


@pytest.mark.parametrize("text,choice", [
    ("D", "D"), (" d ", "D"), ("B. blue", "B"), ("C) green", "C"),
    ("The answer is C", "C"),
    # Upstream uppercases before its lowercase "answer is" pattern, so the
    # first standalone letter wins; the port must keep that behaviour.
    ("I pick D, answer: B", "D"),
    ("none of these", "INVALID"), ("", "INVALID"),
])
def test_extract_choice_matches_upstream(text: str, choice: str) -> None:
    assert extract_choice(text, {"A", "B", "C", "D"}) == choice


class Client:
    settings = Settings()
    value: object = 1

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, messages: list, model: str, *, operation: str = "reader") -> tuple:
        assert operation == "judge" and model == "deepseek-v4.1-flash-1017"
        self.prompts.append(messages[0]["content"])
        return {"score": self.value, "reasoning": "ok"}, {}


def test_mcq_scoring_is_local_letter_match(tmp_path: Path) -> None:
    release(tmp_path)
    cases = next(memeye.load_samples(tmp_path, "mcq", sample_ids={"Brand_Memory_Test"})).cases
    client = Client()
    scorer = OfficialQAScorer(client)
    assert scorer.score("memeye", cases[3], "D").score == 1
    assert scorer.score("memeye", cases[0], "D").score == 0
    invalid = scorer.score("memeye", cases[0], "UNKNOWN")
    assert invalid.score == 0 and invalid.label == "INVALID"
    assert client.prompts == []


@pytest.mark.parametrize("raw,effective", [(0, 0), (0.25, 0.5), (0.5, 0.5), (0.75, 1), (1, 1)])
def test_open_judge_uses_upstream_bands(tmp_path: Path, raw: float, effective: float) -> None:
    release(tmp_path)
    case = next(memeye.load_samples(tmp_path, "open", sample_ids={"Brand_Memory_Test_Open"})).cases[0]
    client = Client()
    client.value = raw
    result = OfficialQAScorer(client).score("memeye", case, "it was red")
    assert result.score == effective and result.raw_score == raw
    prompt = client.prompts[0]
    assert "What colour was the can?" in prompt and "red SECRET" in prompt and "it was red" in prompt
    assert "{{" not in prompt


@pytest.mark.parametrize("value", [True, None, "1", 0.6, 2, -1])
def test_open_judge_rejects_invalid_scores(tmp_path: Path, value: object) -> None:
    release(tmp_path)
    case = next(memeye.load_samples(tmp_path, "open", sample_ids={"Brand_Memory_Test_Open"})).cases[0]
    client = Client()
    client.value = value
    with pytest.raises(ServiceError, match="MemEye"):
        OfficialQAScorer(client).score("memeye", case, "red")


def test_metrics_name_memeye_protocol() -> None:
    records = [{"sample_id": "s", "score": 1.0, "raw_score": 1.0, "status": "ok"},
               {"sample_id": "s", "score": 0.0, "raw_score": 0.0, "status": "ok"}]
    metrics = aggregate("memeye", records, 2)
    assert metrics["primary_metric"] == "memeye_official"
    assert metrics["overall_accuracy"] == 0.5
