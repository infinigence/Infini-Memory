"""Invalid summary numbers must not produce an adoption recommendation."""

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import pytest

from multimodal_memory.evaluation.experiments import compare_runs
from multimodal_memory.evaluation.metrics import aggregate
from multimodal_memory.runtime.config import Settings


def run_config(dataset: str = "memlens") -> dict[str, Any]:
    """Use a synthetic frozen protocol without model or data dependencies."""
    return {
        "dataset": dataset, "split": "all", "protocol": "visual-hybrid-v1",
        "cases_sha256": "cases", "public_sha256": "public",
        "scoring_sha256": "scoring", "partition": "development",
        "target_questions": 2, "settings": Settings().model_dump(mode="json"),
    }


def metrics(dataset: str = "memlens") -> dict[str, Any]:
    """Build native metrics with valid integral accuracy and latency values."""
    return aggregate(dataset, [
        {"sample_id": "sample", "status": "ok", "score": 0, "raw_score": 0,
         "timing": {"total_seconds": 1}}
        for _ in range(2)
    ], 2)


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize("field,value", [
    ("overall_accuracy", True), ("overall_accuracy", False),
    ("overall_accuracy", "0.5"), ("overall_accuracy", None),
    ("overall_accuracy", float("nan")), ("overall_accuracy", float("inf")),
    ("overall_accuracy", -float("inf")), ("overall_accuracy", -0.01),
    ("overall_accuracy", 1.01),
    ("p95", True), ("p95", False), ("p95", "1.0"), ("p95", None),
    ("p95", float("nan")), ("p95", float("inf")), ("p95", -float("inf")),
    ("p95", -0.01),
])
def test_invalid_comparison_numbers_fail_without_mutation(
    side: str, field: str, value: Any,
) -> None:
    before, after = metrics(), metrics()
    selected = before if side == "baseline" else after
    selected["latency" if field == "p95" else field] = (
        {"p50": 0, "p95": value} if field == "p95" else value
    )
    snapshot = json.dumps([before, after], sort_keys=True)
    with pytest.raises(ValueError):
        compare_runs(run_config(), run_config(), before, after)
    assert json.dumps([before, after], sort_keys=True) == snapshot


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize("field", ["overall_accuracy", "latency", "p95"])
def test_missing_comparison_numbers_are_not_inferred(side: str, field: str) -> None:
    before, after = metrics(), metrics()
    selected = before if side == "baseline" else after
    del (selected["latency"] if field == "p95" else selected)[field]
    with pytest.raises(ValueError):
        compare_runs(run_config(), run_config(), before, after)


@pytest.mark.parametrize("dataset", ["mem-gallery", "memlens", "worldmemarena"])
def test_valid_native_numbers_preserve_fractional_scores_and_negative_deltas(
    dataset: str,
) -> None:
    before = aggregate(dataset, [
        {"sample_id": "sample", "status": "ok", "score": 1, "raw_score": 1,
         "timing": {"total_seconds": 2}}
        for _ in range(2)
    ], 2)
    after = aggregate(dataset, [
        {"sample_id": "sample", "status": "ok", "score": value, "raw_score": value,
         "timing": {"total_seconds": 0.5}}
        for value in ((0.5, 1) if dataset == "mem-gallery" else (0, 1))
    ], 2)
    snapshot = deepcopy((before, after))
    result = compare_runs(run_config(dataset), run_config(dataset), before, after)
    assert result["quality_delta"] == (-0.25 if dataset == "mem-gallery" else -0.5)
    assert result["latency_p95_delta"] == -1.5
    assert result["baseline_complete"] is result["candidate_complete"] is True
    assert result["adoptable"] is False
    reverse = compare_runs(run_config(dataset), run_config(dataset), after, before)
    assert reverse["adoptable"] is True
    assert reverse["quality_delta"] == -result["quality_delta"]
    assert (before, after) == snapshot


def test_cli_rejects_nonfinite_summary_without_writes_or_model_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from multimodal_memory.evaluation import cli

    originals: dict[Path, bytes] = {}
    for name in ("baseline", "candidate"):
        directory = tmp_path / name
        directory.mkdir()
        summary = metrics()
        if name == "candidate":
            summary["overall_accuracy"] = float("inf")
        for filename, value in (("run_config.json", run_config()), ("metrics.json", summary)):
            path = directory / filename
            path.write_text(json.dumps(value))
            originals[path] = path.read_bytes()

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Comparison must not write artifacts or request a model")

    monkeypatch.setattr(cli, "OpenAIClient", forbidden)
    monkeypatch.setattr(cli, "write_json", forbidden)
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings(root=tmp_path))
    monkeypatch.setattr(cli, "configure_logging", lambda _: None)
    monkeypatch.setattr("sys.argv", ["multimodal-memory", "compare", "--output",
                                    str(tmp_path / "baseline"), "--candidate", str(tmp_path / "candidate")])
    with pytest.raises(ValueError):
        cli.main()
    assert all(path.read_bytes() == value for path, value in originals.items())
