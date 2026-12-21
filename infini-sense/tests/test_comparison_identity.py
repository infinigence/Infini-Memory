"""Same-sized summaries still need the identity of their own frozen runs."""

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import pytest

from multimodal_memory.evaluation.experiments import compare_runs
from multimodal_memory.evaluation.metrics import aggregate
from multimodal_memory.runtime.config import Settings


def run_config(dataset: str = "memlens", target: int = 2) -> dict[str, Any]:
    """Build a synthetic protocol independent of credentials and real answers."""
    return {
        "dataset": dataset, "split": "all", "protocol": "visual-hybrid-v1",
        "cases_sha256": "cases", "public_sha256": "public",
        "scoring_sha256": "scoring", "partition": "development",
        "target_questions": target, "settings": Settings().model_dump(mode="json"),
    }


def metrics(dataset: str, scores: list[float], target: int = 2) -> dict[str, Any]:
    """Use actual aggregation to retain every native metric and count."""
    return aggregate(dataset, [
        {"sample_id": str(i), "status": "ok", "score": score, "raw_score": score}
        for i, score in enumerate(scores)
    ], target)


@pytest.mark.parametrize("side", ["baseline", "candidate", "both"])
@pytest.mark.parametrize("field,value", [
    ("dataset", "mem-gallery"), ("protocol", "different-protocol"),
    ("primary_metric", "sample_macro_qa_correct"),
])
def test_metric_identity_must_match_each_run(
    side: str, field: str, value: str,
) -> None:
    before, after = metrics("memlens", [0.0, 0.0]), metrics("memlens", [1.0, 1.0])
    for name, row in (("baseline", before), ("candidate", after)):
        if side in (name, "both"):
            row[field] = value
    original = deepcopy((before, after))
    with pytest.raises(ValueError, match="Comparison metric"):
        compare_runs(run_config(), run_config(), before, after)
    assert (before, after) == original


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize("field", ["dataset", "protocol", "primary_metric"])
@pytest.mark.parametrize("value", [None, 1, True, [], {}])
def test_metric_identity_types_are_strict(
    side: str, field: str, value: Any,
) -> None:
    before, after = metrics("memlens", [0.0, 0.0]), metrics("memlens", [1.0, 1.0])
    (before if side == "baseline" else after)[field] = value
    with pytest.raises(ValueError):
        compare_runs(run_config(), run_config(), before, after)


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize("field", ["dataset", "protocol", "primary_metric"])
def test_missing_metric_identity_is_not_inferred(side: str, field: str) -> None:
    before, after = metrics("memlens", [0.0, 0.0]), metrics("memlens", [1.0, 1.0])
    del (before if side == "baseline" else after)[field]
    with pytest.raises(ValueError):
        compare_runs(run_config(), run_config(), before, after)


@pytest.mark.parametrize("dataset", ["mem-gallery", "memlens", "worldmemarena"])
@pytest.mark.parametrize("scores,target", [([1.0, 1.0], 2), ([1.0], 2), ([], 0)])
def test_healthy_comparisons_keep_original_outputs(
    dataset: str, scores: list[float], target: int,
) -> None:
    config = run_config(dataset, target)
    before, after = metrics(dataset, [0.0] * target, target), metrics(dataset, scores, target)
    original = deepcopy((config, before, after))
    complete = target > 0 and len(scores) == target
    assert compare_runs(config, config, before, after) == {
        "quality_delta": 1.0 if scores else 0.0,
        "candidate_failures": 0, "baseline_failures": 0,
        "baseline_complete": target > 0, "candidate_complete": complete,
        "quality_delta_denominator": "all_inputs" if complete else "successfully_scored_inputs",
        "latency_p95_delta": 0, "adoptable": complete,
        "decision": "manual validation on frozen validation split required",
    }
    assert (config, before, after) == original


def test_same_sized_native_summary_from_another_dataset_is_rejected() -> None:
    with pytest.raises(ValueError, match="Comparison metric"):
        compare_runs(run_config(), run_config(), metrics("memlens", [0.0, 0.0]),
                     metrics("mem-gallery", [1.0, 1.0]))


def test_unknown_dataset_is_not_treated_as_world() -> None:
    config = run_config("unknown")
    wrong = metrics("unknown", [1.0, 1.0])
    with pytest.raises(ValueError, match="Comparison metric"):
        compare_runs(config, config, wrong, wrong)


def test_cli_rejects_misplaced_summary_without_writing_or_model_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from multimodal_memory.evaluation import cli

    originals: dict[Path, bytes] = {}
    for name, dataset, scores in (("baseline", "memlens", [0.0, 0.0]),
                                   ("candidate", "mem-gallery", [1.0, 1.0])):
        directory = tmp_path / name
        directory.mkdir()
        for filename, value in (("run_config.json", run_config()),
                                ("metrics.json", metrics(dataset, scores))):
            path = directory / filename
            path.write_text(json.dumps(value))
            originals[path] = path.read_bytes()

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Comparison must not write artifacts or construct model clients")

    monkeypatch.setattr(cli, "OpenAIClient", forbidden)
    monkeypatch.setattr(cli, "write_json", forbidden)
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings(root=tmp_path))
    monkeypatch.setattr(cli, "configure_logging", lambda _: None)
    monkeypatch.setattr("sys.argv", ["multimodal-memory", "compare", "--output",
                                    str(tmp_path / "baseline"), "--candidate", str(tmp_path / "candidate")])
    with pytest.raises(ValueError, match="Comparison metric"):
        cli.main()
    assert all(path.read_bytes() == contents for path, contents in originals.items())
