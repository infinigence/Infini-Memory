"""Candidate comparison requires complete, consistent target coverage."""

from copy import deepcopy
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from multimodal_memory.evaluation.experiments import compare_runs
from multimodal_memory.evaluation.metrics import aggregate
from multimodal_memory.runtime.config import Settings


def run_config(target: int = 4) -> dict[str, Any]:
    """Use a matching frozen protocol without any service configuration."""
    return {
        "dataset": "memlens", "split": "32k", "protocol": "visual-hybrid-v1",
        "cases_sha256": "cases", "public_sha256": "public",
        "scoring_sha256": "scoring", "partition": "development",
        "target_questions": target, "settings": Settings().model_dump(mode="json"),
    }


def metrics(scores: list[float | None], target: int = 4) -> dict[str, Any]:
    """Generate real native metrics including failed and unattempted inputs."""
    return aggregate("memlens", [
        {"sample_id": str(i), "score": score, "raw_score": score,
         "status": "ok" if score is not None else "service_error"}
        for i, score in enumerate(scores)
    ], target)


@pytest.mark.parametrize("baseline,candidate", [
    ([0.0] * 4, [1.0]),
    ([0.0], [1.0] * 4),
    ([0.0], [1.0]),
    ([0.0] * 4, [1.0, None]),
    ([], [1.0] * 4),
])
def test_partial_results_never_become_adoptable(
    baseline: list[float | None], candidate: list[float | None],
) -> None:
    before, after = metrics(baseline), metrics(candidate)
    original = deepcopy((before, after))
    result = compare_runs(run_config(), run_config(), before, after)
    assert result["adoptable"] is False
    assert result["baseline_complete"] == (len(baseline) == 4 and None not in baseline)
    assert result["candidate_complete"] == (len(candidate) == 4 and None not in candidate)
    assert result["quality_delta_denominator"] == "successfully_scored_inputs"
    assert (before, after) == original


@pytest.mark.parametrize("candidate,adoptable", [([1.0] * 4, True), ([0.0] * 4, False)])
def test_complete_runs_preserve_existing_comparison(
    candidate: list[float], adoptable: bool,
) -> None:
    before, after = metrics([0.0] * 4), metrics(candidate)
    result = compare_runs(run_config(), run_config(), before, after)
    assert result["adoptable"] is adoptable
    assert result["quality_delta"] == after["overall_accuracy"] - before["overall_accuracy"]
    assert result["baseline_failures"] == result["candidate_failures"] == 0
    assert result["latency_p95_delta"] == 0
    assert result["baseline_complete"] is result["candidate_complete"] is True
    assert result["quality_delta_denominator"] == "all_inputs"
    assert result["decision"] == "manual validation on frozen validation split required"


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize("patch", [
    {"count": 1}, {"scored_count": 1}, {"failure_count": 1},
    {"target_questions": 5}, {"score_denominator": "successfully_scored_inputs"},
    {"scored_count": True}, {"count": 4.0}, {"failure_count": -1},
])
def test_inconsistent_or_invalid_counts_are_rejected(
    side: str, patch: dict[str, Any],
) -> None:
    rows = {"baseline": metrics([0.0] * 4), "candidate": metrics([1.0] * 4)}
    rows[side].update(patch)
    with pytest.raises(ValueError):
        compare_runs(run_config(), run_config(), rows["baseline"], rows["candidate"])


@pytest.mark.parametrize("key", ["count", "scored_count", "target_questions",
                                  "failure_count", "score_denominator"])
def test_missing_required_counts_are_not_inferred(key: str) -> None:
    after = metrics([1.0] * 4)
    del after[key]
    with pytest.raises(ValueError):
        compare_runs(run_config(), run_config(), metrics([0.0] * 4), after)


@pytest.mark.parametrize("target", [3, True, 4.0, "4", None])
def test_config_target_must_match_metrics_and_other_run(target: Any) -> None:
    candidate = run_config()
    candidate["target_questions"] = target
    with pytest.raises(ValueError):
        compare_runs(run_config(), candidate, metrics([0.0] * 4), metrics([1.0] * 4))


def test_empty_target_is_not_a_complete_quality_evaluation() -> None:
    result = compare_runs(run_config(0), run_config(0), metrics([], 0), metrics([], 0))
    assert result["baseline_complete"] is result["candidate_complete"] is False
    assert result["adoptable"] is False


def test_different_complete_targets_cannot_be_compared() -> None:
    with pytest.raises(ValueError, match="Incompatible comparison: target_questions"):
        compare_runs(run_config(), run_config(3), metrics([0.0] * 4), metrics([1.0] * 3, 3))


def test_pre_coverage_metrics_remain_usable_without_rewriting() -> None:
    before, after = metrics([0.0] * 4), metrics([1.0] * 4)
    for row in (before, after):
        for key in ("coverage", "unscored_questions", "pending_questions", "micro_accuracy_bounds"):
            del row[key]
    assert compare_runs(run_config(), run_config(), before, after)["adoptable"] is True


def test_cli_compare_reports_partial_coverage_without_model_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    from multimodal_memory.evaluation import cli

    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    originals: dict[Path, bytes] = {}
    for directory, scores in ((baseline, [0.0] * 4), (candidate, [1.0])):
        directory.mkdir()
        for name, value in (("run_config.json", run_config()), ("metrics.json", metrics(scores))):
            path = directory / name
            path.write_text(json.dumps(value))
            originals[path] = path.read_bytes()

    def forbidden_client(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Comparison must not construct a model client")

    monkeypatch.setattr(cli, "OpenAIClient", forbidden_client)
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings(root=tmp_path))
    monkeypatch.setattr(cli, "configure_logging", lambda _: None)
    monkeypatch.setattr("sys.argv", ["multimodal-memory", "compare", "--output", str(baseline),
                                     "--candidate", str(candidate)])
    with caplog.at_level(logging.INFO, logger="multimodal_memory"):
        cli.main()
    message = next(r.message for r in caplog.records if r.message.startswith("Comparison: "))
    result = json.loads(message.removeprefix("Comparison: "))
    assert result["candidate_failures"] == 0
    assert result["candidate_complete"] is result["adoptable"] is False
    assert result["quality_delta_denominator"] == "successfully_scored_inputs"
    assert all(path.read_bytes() == contents for path, contents in originals.items())
