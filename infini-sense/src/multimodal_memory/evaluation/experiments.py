"""Deterministic grouped splits and protocol-guarded candidate comparison."""

from collections.abc import Sequence
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from multimodal_memory.evaluation.artifacts import digest
from multimodal_memory.evaluation.metrics import PRIMARY_METRICS


class _ComparisonLatency(BaseModel):
    """Validate the duration used in comparisons without coercing bool or text."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    p95: float = Field(ge=0, allow_inf_nan=False)


class _ComparisonMetrics(BaseModel):
    """Validate native identity, coverage and numbers used in comparisons."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    dataset: str
    protocol: str
    primary_metric: str
    overall_accuracy: float = Field(ge=0, le=1, allow_inf_nan=False)
    latency: _ComparisonLatency
    target_questions: int = Field(ge=0)
    count: int = Field(ge=0)
    scored_count: int = Field(ge=0)
    failure_count: int = Field(ge=0)
    score_denominator: Literal["all_inputs", "successfully_scored_inputs"]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Reject contradictory counts instead of inferring missing results."""
        if not self.scored_count <= self.count <= self.target_questions:
            raise ValueError("Comparison counts must satisfy scored <= count <= target")
        if self.failure_count != self.count - self.scored_count:
            raise ValueError("Comparison failure count does not match scored count")
        expected = (
            "all_inputs" if self.scored_count == self.target_questions
            else "successfully_scored_inputs"
        )
        if self.score_denominator != expected:
            raise ValueError("Comparison score denominator does not match coverage")
        return self

    @property
    def complete(self) -> bool:
        """Empty or partially scored targets cannot qualify for adoption."""
        return self.target_questions > 0 and self.scored_count == self.target_questions


def grouped_partitions(
    sample_ids: Sequence[str], seed: int = 42
) -> dict[str, list[str]]:
    """All checkpoints of a sample share one frozen partition."""
    ids = sorted(set(sample_ids), key=lambda i: digest([seed, i]))
    if len(ids) < 3:
        raise ValueError("At least three samples required for independent partitions")
    dev = max(1, int(len(ids) * 0.6))
    validation = max(1, int(len(ids) * 0.2))
    return {
        "development": ids[:dev],
        "validation": ids[dev : dev + validation],
        "final": ids[dev + validation :],
    }


def compare_runs(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    baseline_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Compare compatible runs; require complete coverage for adoption eligibility."""
    baseline_coverage = _ComparisonMetrics.model_validate(baseline_metrics)
    candidate_coverage = _ComparisonMetrics.model_validate(candidate_metrics)
    for config, coverage in (
        (baseline, baseline_coverage), (candidate, candidate_coverage),
    ):
        for key in ("dataset", "protocol"):
            if getattr(coverage, key) != config.get(key):
                raise ValueError(f"Comparison metric {key} does not match run configuration")
        expected_metric = PRIMARY_METRICS.get(coverage.dataset)
        if expected_metric is None or coverage.primary_metric != expected_metric:
            raise ValueError("Comparison metric primary_metric does not match dataset")
        target = config.get("target_questions")
        if type(target) is not int or target != coverage.target_questions:
            raise ValueError("Comparison target does not match run configuration")
    for key in (
        "dataset",
        "split",
        "protocol",
        "cases_sha256",
        "public_sha256",
        "scoring_sha256",
        "partition",
        "target_questions",
    ):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Incompatible comparison: {key}")
    for key in (
        "reader_model",
        "judge_model",
        "embedding_model",
        "dimension",
        "max_tokens",
        "max_images",
        "max_completion_tokens",
    ):
        if baseline["settings"][key] != candidate["settings"][key]:
            raise ValueError(f"Comparison changes fixed model: {key}")
    complete = baseline_coverage.complete and candidate_coverage.complete
    return {
        "quality_delta": candidate_metrics["overall_accuracy"]
        - baseline_metrics["overall_accuracy"],
        "candidate_failures": candidate_metrics["failure_count"],
        "baseline_failures": baseline_metrics["failure_count"],
        "baseline_complete": baseline_coverage.complete,
        "candidate_complete": candidate_coverage.complete,
        "quality_delta_denominator": "all_inputs" if complete else "successfully_scored_inputs",
        "latency_p95_delta": candidate_metrics["latency"]["p95"]
        - baseline_metrics["latency"]["p95"],
        "adoptable": complete
        and candidate_metrics["overall_accuracy"]
        > baseline_metrics["overall_accuracy"],
        "decision": "manual validation on frozen validation split required",
    }
