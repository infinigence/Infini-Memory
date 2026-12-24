"""Resumable evaluation against frozen public memory generations."""

import logging
import time
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import chain, islice
from pathlib import Path
from threading import Lock
from typing import Any

from multimodal_memory.evaluation.artifacts import (
    append_json,
    digest,
    load_records,
    write_json,
)
from multimodal_memory.evaluation.metrics import aggregate
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.models import MemoryScope
from multimodal_memory.runtime.retry import ServiceError
from multimodal_memory.service import MemoryService

LOGGER = logging.getLogger("multimodal_memory")


def prepare_samples(
    samples: Iterable[EvaluationSample], service: MemoryService, manifest_path: Path
) -> None:
    """Build and bind all checkpoint scopes without using their private labels."""
    published = {}
    start = time.monotonic()
    for number, sample in enumerate(samples, 1):
        # Publish the complete public sample once. Query filters and visible BM25
        # views expose exactly each checkpoint, including non-contiguous sessions.
        scope = MemoryScope(
            corpus_id=sample.observations[0].corpus_id, sample_id=sample.id
        )
        version = service.ingest(scope, sample.observations)
        published[sample.id] = {
            "version": version,
            "public_sha256": digest(
                [o.model_dump(mode="json") for o in sample.observations]
            ),
            "observations": len(sample.observations),
            "questions": len(sample.cases),
        }
        write_json(manifest_path, {"complete": False, "samples": published})
        LOGGER.info(
            "Build sample %d: %s; observations=%d; cache hits=%d misses=%d",
            number,
            sample.id,
            len(sample.observations),
            service.repository.cache.hits,
            service.repository.cache.misses,
        )
    write_json(
        manifest_path,
        {
            "complete": True,
            "samples": published,
            "build_seconds": time.monotonic() - start,
        },
    )


def evaluate_samples(
    dataset: str,
    samples: Iterable[EvaluationSample],
    service: MemoryService,
    scorer: OfficialQAScorer,
    output: Path,
    target: int,
) -> dict[str, Any]:
    """Read frozen index generations, save predictions before private scoring."""

    start = time.monotonic()
    write_json(output / "run_status.json", {"status": "in_progress"})
    predictions = load_records(output / "predictions.jsonl")
    records = load_records(output / "scores.jsonl")
    initially_scored = sum(r.get("score") is not None for r in records.values())
    prediction_lock = Lock()
    pending_cases = (
        (sample.id, case)
        for sample in samples
        for case in sample.cases
        if case.id not in records or records[case.id].get("score") is None
    )

    def requires_query(case: EvaluationCase) -> bool:
        existing = predictions.get(case.id)
        return existing is None or existing["status"] == "service_error"

    previous_scopes: frozenset[str] | None = None
    # Retain at most one worker-sized set of source views. Refill available
    # workers only from that set; new scopes wait until all current tasks join.
    while batch := tuple(islice(pending_cases, service.settings.workers)):

        def evaluate_case(
            case: EvaluationCase, sample_id: str
        ) -> dict[str, Any]:
            existing = predictions.get(case.id)
            if existing is not None and existing["status"] != "service_error":
                prediction = existing
            else:
                answer = service.query(case.query)
                prediction = {
                    "id": case.id,
                    "sample_id": sample_id,
                    "status": answer.status,
                    "prediction": answer.text,
                    "citations": list(answer.citations),
                    "usage": answer.usage,
                    "timing": answer.timing,
                    "trace": answer.trace,
                }
            if existing is None or existing.get("status") == "service_error":
                with prediction_lock:
                    predictions[case.id] = prediction
                    append_json(output / "predictions.jsonl", prediction)
                    append_json(
                        output / "retrieval_trace.jsonl",
                        {"id": case.id, "trace": prediction.get("trace", {})},
                    )
            if prediction["status"] == "service_error":
                return {
                    **prediction,
                    "score": None,
                    "raw_score": None,
                    "error": prediction["trace"].get("error", "service failure"),
                }
            try:
                judged = scorer.score(dataset, case, prediction["prediction"])
                return {**prediction, **judged.model_dump()}
            except Exception as exc:  # noqa: BLE001 - persist batch failures without exposing service payloads
                LOGGER.error("Judge failed: %s (%s)", case.id, type(exc).__name__)
                return {
                    **prediction,
                    "score": None,
                    "raw_score": None,
                    "error": type(exc).__name__,
                    **(
                        {"judge_service_failure": exc.details.model_dump(mode="json")}
                        if isinstance(exc, ServiceError) and exc.details is not None
                        else {}
                    ),
                }

        current_scopes = frozenset(case.query.scope.model_dump_json() for _, case in batch)
        if current_scopes != previous_scopes:
            service.lexical_views.clear()
            service.repository.clear_views()
        previous_scopes = current_scopes
        # Only readers need source views; frozen answers go straight to scoring.
        primed_scopes: set[str] = set()
        for _, case in batch:
            if requires_query(case):
                service.repository.units(case.query.scope)
                primed_scopes.add(case.query.scope.model_dump_json())
        with ThreadPoolExecutor(max_workers=service.settings.workers) as executor:
            futures = {
                executor.submit(evaluate_case, case, sample_id): (sample_id, case)
                for sample_id, case in batch
            }
            next_case: tuple[str, EvaluationCase] | None = None
            while futures:
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                future = next(iter(completed))
                sample_id, case = futures.pop(future)
                try:
                    record = future.result()
                except Exception as exc:  # noqa: BLE001 - persist batch failures without exposing service payloads
                    record = {
                        "id": case.id,
                        "sample_id": sample_id,
                        "status": "service_error",
                        "prediction": "",
                        "score": None,
                        "raw_score": None,
                        "error": type(exc).__name__,
                    }
                    LOGGER.error("Query failed: %s (%s)", case.id, type(exc).__name__)
                    # Returned predictions were saved by the worker before
                    # scoring. Only exceptions need a checkpoint here.
                    if (
                        case.id not in predictions
                        or predictions[case.id].get("status") == "service_error"
                    ):
                        prediction = {
                            k: v
                            for k, v in record.items()
                            if k
                            not in ("score", "raw_score", "label", "reasoning", "error")
                        }
                        predictions[case.id] = prediction
                        append_json(output / "predictions.jsonl", prediction)
                        append_json(
                            output / "retrieval_trace.jsonl",
                            {"id": case.id, "trace": record.get("trace", {})},
                        )
                records[case.id] = record
                append_json(output / "scores.jsonl", record)
                if record.get("score") is None:
                    append_json(output / "errors.jsonl", record)
                LOGGER.info(
                    "Evaluation %s %d/%d: %s score=%s",
                    dataset,
                    len(records),
                    target,
                    case.id,
                    record.get("score"),
                )
                write_json(
                    output / "metrics.json",
                    aggregate(dataset, list(records.values()), target),
                )
                if next_case is None:
                    next_case = next(pending_cases, None)
                if (
                    next_case is not None
                    and next_case[1].query.scope.model_dump_json() in current_scopes
                    and (
                        not requires_query(next_case[1])
                        or next_case[1].query.scope.model_dump_json() in primed_scopes
                    )
                ):
                    next_sample_id, next_evaluation = next_case
                    submitted = executor.submit(
                        evaluate_case, next_evaluation, next_sample_id
                    )
                    futures[submitted] = next_case
                    next_case = None
            if next_case is not None:
                pending_cases = chain((next_case,), pending_cases)
    metrics = aggregate(dataset, list(records.values()), target)
    metrics["wall_time_seconds"] = time.monotonic() - start
    metrics["newly_scored_questions"] = metrics["scored_count"] - initially_scored
    metrics["throughput_questions_per_minute"] = (
        metrics["newly_scored_questions"] * 60 / metrics["wall_time_seconds"]
        if metrics["wall_time_seconds"] else 0
    )
    write_json(output / "metrics.json", metrics)
    write_json(
        output / "run_status.json",
        {
            "status": "completed" if metrics["scored_count"] == target else "failed",
            "completed_questions": len(records),
            "scored_questions": metrics["scored_count"],
        },
    )
    return metrics
