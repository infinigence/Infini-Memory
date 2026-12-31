"""Native metrics, explicit failures and sample-level World QA averaging."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from math import fsum
from statistics import mean
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MicroAccuracyBounds(BaseModel):
    """Full-target equal-weight bounds; not a confidence or macro interval."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    lower: float = Field(ge=0, le=1)
    upper: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        """Reject an impossible range instead of publishing misleading metrics."""
        if self.lower > self.upper:
            raise ValueError("Accuracy bounds must be ordered")
        return self


PRIMARY_METRICS = {
    "mem-gallery": "gallery_effective_judge",
    "memlens": "binary_llm_judge",
    "worldmemarena": "sample_macro_qa_correct",
    # Open-ended judge bands, or MCQ exact match averaged over every rotation.
    "memeye": "memeye_official",
}


def aggregate(
    dataset: str, records: Sequence[dict[str, Any]], target: int
) -> dict[str, Any]:
    """Never convert service failures into correct omissions or rubric scores."""
    if type(target) is not int or target < len(records):
        raise ValueError("Target questions must be an integer covering all records")
    successful = [
        r
        for r in records
        if r.get("score") is not None and r.get("status") != "service_error"
    ]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in successful:
        grouped[record["sample_id"]].append(record)
    score = mean(r["score"] for r in successful) if successful else 0
    if dataset == "worldmemarena" and grouped:
        score = mean(mean(r["score"] for r in group) for group in grouped.values())
    unscored = target - len(successful)
    score_sum = fsum(r["score"] for r in successful)
    bounds = (
        MicroAccuracyBounds(
            lower=score_sum / target, upper=(score_sum + unscored) / target
        ).model_dump()
        if target else None
    )
    seconds = sorted(r.get("timing", {}).get("total_seconds", 0) for r in records)
    return {
        "dataset": dataset,
        "count": len(records),
        "scored_count": len(successful),
        "target_questions": target,
        "coverage": len(successful) / target if target else None,
        "unscored_questions": unscored,
        "pending_questions": target - len(records),
        "micro_accuracy_bounds": bounds,
        "failure_count": len(records) - len(successful),
        "failure_rate": (len(records) - len(successful)) / max(1, len(records)),
        "overall_accuracy": score,
        # MEMLENS uses all target questions for the paper, including failed calls.
        **({"accuracy_pct_missing_as_zero": 100 * score_sum / target if target else None}
           if dataset == "memlens" else {}),
        "primary_metric": PRIMARY_METRICS.get(dataset, "sample_macro_qa_correct"),
        "score_denominator": "successfully_scored_inputs"
        if len(successful) != target
        else "all_inputs",
        "micro_overall_accuracy": mean(r["score"] for r in successful)
        if successful
        else 0,
        "raw_mean_score": mean(r["raw_score"] for r in successful) if successful else 0,
        "labels": dict(Counter(r.get("label", "") for r in successful)),
        "sample_scores": {
            s: mean(r["score"] for r in group) for s, group in grouped.items()
        },
        "latency": {
            "p50": seconds[len(seconds) // 2] if seconds else 0,
            "p95": seconds[min(len(seconds) - 1, int(len(seconds) * 0.95))]
            if seconds
            else 0,
        },
        "protocol": "visual-hybrid-v1",
    }
