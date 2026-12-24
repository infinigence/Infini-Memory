"""MEMLENS raw-pixel isolation, subset integrity and binary judge tests."""

import json
from pathlib import Path

import pytest
from PIL import Image

from multimodal_memory.evaluation.datasets.memlens import load_samples
from multimodal_memory.evaluation.memlens_scoring import judge_prompt, prepare_memlens_prediction
from multimodal_memory.evaluation.metrics import aggregate
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError


def release(root: Path) -> None:
    """Write a native single-question release without requiring network access."""
    image_dir = root / "release_images/needle_images"
    image_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), "red").save(image_dir / "a.png")
    raw = {
        "question_id": "q", "question": "What changed?", "answer": "SECRET",
        "question_type": "knowledge_update", "question_subtype": "private subtype",
        "old_answer": "OLD SECRET", "answer_session_ids": ["private gold"],
        "question_date": "2026-03-01", "haystack_session_ids": ["s"],
        "haystack_dates": ["2026-02-01"],
        "haystack_sessions": [[{"role": "user", "content": "public text",
            "images": [{"file": "needle_images/a.png", "blip_caption": "OTHER MODEL SECRET"}]}]],
    }
    (root / "dataset_32k.json").write_text(json.dumps([raw]))


def test_public_inputs_exclude_labels_and_blip_captions(tmp_path: Path) -> None:
    release(tmp_path)
    sample = next(load_samples(tmp_path))
    public = sample.cases[0].query.model_dump_json() + sample.observations[0].model_dump_json()
    assert all(label not in public for label in ("SECRET", "private subtype", "private gold"))
    assert sample.observations[0].media[0].caption == ""
    assert sample.observations[0].timestamp == "2026-02-01"
    assert sample.cases[0].query.timestamp == "2026-03-01"
    assert sample.cases[0].query.scope.allows(sample.observations[0])
    assert "<Old (Outdated) Answer>: OLD SECRET" in judge_prompt(sample.cases[0], "new")


def test_subset_and_aligned_sessions_are_validated(tmp_path: Path) -> None:
    release(tmp_path)
    (tmp_path / "agent_subset_195.json").write_text('{"question_ids":["missing"]}')
    with pytest.raises(ValueError, match="unavailable"):
        list(load_samples(tmp_path, "agent-195"))
    raw = json.loads((tmp_path / "dataset_32k.json").read_text())
    raw[0]["haystack_dates"] = []
    (tmp_path / "dataset_32k.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        list(load_samples(tmp_path))


def test_binary_judge_and_official_word_guard(tmp_path: Path) -> None:
    release(tmp_path)
    case = next(load_samples(tmp_path)).cases[0]

    class Client:
        settings = Settings()
        value: object = 1
        calls = 0

        def complete(self, messages: list, model: str, **kwargs: object) -> tuple:
            self.calls += 1
            assert model == "deepseek-v4.1-flash-1017"
            return {"score": self.value}, {}

    client = Client()
    scorer = OfficialQAScorer(client)
    assert scorer.score("memlens", case, "new").score == 1
    for value in (0.5, "1", True, None):
        client.value = value
        with pytest.raises(ServiceError, match="binary"):
            scorer.score("memlens", case, "new")
    calls = client.calls
    assert scorer.score("memlens", case, "word " * 501).score == 0
    assert client.calls == calls
    assert prepare_memlens_prediction("reason</think><|final|>new") == ("new", False)
    assert aggregate("memlens", [{"sample_id": "q", "score": 1, "raw_score": 1}], 1)["primary_metric"] == "binary_llm_judge"
