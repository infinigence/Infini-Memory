"""Score recovery skips unused source views without changing reader scheduling."""

from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest

from multimodal_memory.evaluation.artifacts import append_json, load_records
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample, JudgeScore
from multimodal_memory.evaluation.runner import evaluate_samples
from multimodal_memory.models import AnswerResult, MemoryQuery, MemoryScope


def make_case(identifier: str, scope: MemoryScope) -> EvaluationCase:
    """Create a private synthetic case independent of benchmark answers."""
    return EvaluationCase(
        id=identifier, answer="unused", query=MemoryQuery(text=identifier, scope=scope)
    )


def save_prediction(path: Path, case: EvaluationCase, status: str = "ok") -> None:
    """Persist a frozen answer in the runner's existing checkpoint format."""
    append_json(path / "predictions.jsonl", {
        "id": case.id, "sample_id": case.query.scope.sample_id,
        "status": status, "prediction": "frozen:" + case.id,
        "citations": [], "usage": {}, "timing": {}, "trace": {},
    })


class Repository:
    """Fail if a query view is loaded during an active scoring operation."""

    def __init__(self) -> None:
        self.primed: set[str] = set()
        self.loaded: list[str] = []
        self.active = Event()

    def clear_views(self) -> None:
        assert not self.active.is_set()
        self.primed.clear()

    def units(self, scope: MemoryScope) -> tuple:
        assert not self.active.is_set()
        key = scope.model_dump_json()
        self.primed.add(key)
        self.loaded.append(key)
        return ()


class Service:
    """Record only actual generation requests and require their primed scopes."""

    def __init__(self, workers: int = 2) -> None:
        self.settings = SimpleNamespace(workers=workers)
        self.repository = Repository()
        self.lexical_views: dict[str, Any] = {}
        self.calls: list[str] = []

    def query(self, query: MemoryQuery) -> AnswerResult:
        assert query.scope.model_dump_json() in self.repository.primed
        self.calls.append(query.text)
        return AnswerResult(text="new:" + query.text)


class Scorer:
    """Use deterministic synthetic scores and retain the exact input answers."""

    def __init__(self) -> None:
        self.answers: dict[str, str] = {}

    def score(self, dataset: str, case: EvaluationCase, prediction: str) -> JudgeScore:
        self.answers[case.id] = prediction
        return JudgeScore(score=1, raw_score=1)


@pytest.mark.parametrize("status", ["ok", "insufficient_evidence"])
def test_frozen_predictions_need_no_views_or_new_answers(tmp_path: Path, status: str) -> None:
    cases = tuple(make_case(str(i), MemoryScope(corpus_id="test", sample_id=str(i))) for i in range(5))
    for case in cases:
        save_prediction(tmp_path, case, status)
    frozen = (tmp_path / "predictions.jsonl").read_bytes()
    service, scorer = Service(), Scorer()
    samples = (EvaluationSample(id="synthetic", observations=(), cases=cases),)
    metrics = evaluate_samples("memlens", samples, service, scorer, tmp_path, len(cases))
    assert metrics["scored_count"] == len(cases) and metrics["failure_count"] == 0
    assert not service.repository.loaded and not service.calls
    assert scorer.answers == {case.id: "frozen:" + case.id for case in cases}
    assert (tmp_path / "predictions.jsonl").read_bytes() == frozen
    assert not (tmp_path / "retrieval_trace.jsonl").exists()
    evaluate_samples("memlens", samples, service, scorer, tmp_path, len(cases))
    assert not service.repository.loaded and not service.calls


@pytest.mark.parametrize("boundary", ["same", "time", "session", "sample"])
def test_mixed_recovery_primes_only_real_readers(tmp_path: Path, boundary: str) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    changed = {
        "same": scope, "time": scope.model_copy(update={"max_sequence": 0}),
        "session": scope.model_copy(update={"allowed_session_ids": ("s",)}),
        "sample": scope.model_copy(update={"sample_id": "b"}),
    }[boundary]
    cases = tuple(make_case(str(i), scope if i < 2 else changed) for i in range(5))
    for case in cases[:3]:
        save_prediction(tmp_path, case)
    save_prediction(tmp_path, cases[3], "service_error")
    service, scorer = Service(), Scorer()
    samples = (EvaluationSample(id="synthetic", observations=(), cases=cases),)
    metrics = evaluate_samples("memlens", samples, service, scorer, tmp_path, 5)
    assert metrics["scored_count"] == 5 and metrics["failure_count"] == 0
    assert sorted(service.calls) == ["3", "4"]
    assert set(service.repository.loaded) == {changed.model_dump_json()}
    assert 1 <= len(service.repository.loaded) <= 2
    assert scorer.answers == {str(i): ("frozen:" if i < 3 else "new:") + str(i) for i in range(5)}


def test_cached_only_batch_drains_before_same_scope_reader(tmp_path: Path) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    cases = tuple(make_case(str(i), scope) for i in range(3))
    for case in cases[:2]:
        save_prediction(tmp_path, case)
    service = Service()
    started, released = Event(), Event()

    class BlockingScorer(Scorer):
        def score(self, dataset: str, case: EvaluationCase, prediction: str) -> JudgeScore:
            if case.id == "0":
                service.repository.active.set()
                started.set()
                try:
                    assert released.wait(5)
                finally:
                    service.repository.active.clear()
            elif case.id == "1":
                assert started.wait(5)
                released.set()
            else:
                assert not service.repository.active.is_set()
            return super().score(dataset, case, prediction)

    samples = (EvaluationSample(id="a", observations=(), cases=cases),)
    metrics = evaluate_samples("memlens", samples, service, BlockingScorer(), tmp_path, 3)
    assert metrics["scored_count"] == 3
    assert service.calls == ["2"] and service.repository.loaded == [scope.model_dump_json()]


def test_judge_failure_reuses_answer_without_loading_views(tmp_path: Path) -> None:
    case = make_case("x", MemoryScope(corpus_id="test", sample_id="a"))
    save_prediction(tmp_path, case)
    frozen = (tmp_path / "predictions.jsonl").read_bytes()
    samples = (EvaluationSample(id="a", observations=(), cases=(case,)),)
    service = Service()

    class FailedScorer(Scorer):
        def score(self, dataset: str, case: EvaluationCase, prediction: str) -> JudgeScore:
            raise RuntimeError("synthetic judge unavailable")

    failed = evaluate_samples("memlens", samples, service, FailedScorer(), tmp_path, 1)
    assert failed["scored_count"] == 0 and failed["failure_count"] == 1
    assert load_records(tmp_path / "scores.jsonl")["x"]["score"] is None
    recovered = evaluate_samples("memlens", samples, service, Scorer(), tmp_path, 1)
    assert recovered["scored_count"] == 1 and recovered["failure_count"] == 0
    assert not service.calls and not service.repository.loaded
    assert (tmp_path / "predictions.jsonl").read_bytes() == frozen
