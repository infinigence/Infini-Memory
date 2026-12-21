"""One returned failure writes one checkpoint while retaining recovery semantics."""

import json
from pathlib import Path
from types import SimpleNamespace

from multimodal_memory.evaluation.artifacts import load_records
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample, JudgeScore
from multimodal_memory.evaluation.runner import evaluate_samples
from multimodal_memory.models import AnswerResult, MemoryQuery, MemoryScope


class Repository:
    """No model or persistent index is needed to exercise checkpoint control flow."""

    def clear_views(self) -> None:
        pass

    def units(self, scope: MemoryScope) -> tuple:
        return ()


class Service:
    """Mix returned failures, raised failures and successfully frozen answers."""

    def __init__(self) -> None:
        self.settings = SimpleNamespace(workers=2)
        self.repository = Repository()
        self.lexical_views: dict = {}
        self.calls: list[str] = []
        self.recovering = False

    def query(self, query: MemoryQuery) -> AnswerResult:
        self.calls.append(query.text)
        if not self.recovering:
            if query.text == "returned":
                return AnswerResult(status="service_error", trace={"error": "unavailable"})
            if query.text == "raised":
                raise RuntimeError("unavailable")
        return AnswerResult(text=query.text)


class Scorer:
    """Require durable predictions before scoring and optionally fail the judge."""

    def __init__(self, output: Path) -> None:
        self.output = output
        self.recovering = False

    def score(self, dataset: str, case: EvaluationCase, prediction: str) -> JudgeScore:
        persisted = load_records(self.output / "predictions.jsonl")
        assert persisted[case.id]["prediction"] == prediction == case.id
        if case.id == "judge-fails" and not self.recovering:
            raise RuntimeError("judge unavailable")
        return JudgeScore(score=1, raw_score=1)


def rows(path: Path, identifier: str) -> list[dict]:
    """Read exact append count rather than a last-record-wins projection."""
    return [row for line in path.read_text().splitlines()
            if (row := json.loads(line))["id"] == identifier]


def test_returned_and_raised_failures_write_once_per_attempt(tmp_path: Path) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    identifiers = ("returned", "raised", "judge-fails", "success")
    sample = EvaluationSample(id="a", observations=(), cases=tuple(
        EvaluationCase(id=name, answer=name, query=MemoryQuery(text=name, scope=scope))
        for name in identifiers
    ))
    service, scorer = Service(), Scorer(tmp_path)
    for attempt in (1, 2):
        metrics = evaluate_samples("memlens", [sample], service, scorer, tmp_path, 4)
        assert metrics["scored_count"] == 1 and metrics["failure_count"] == 3
        for name in identifiers:
            count = attempt if name in ("returned", "raised") else 1
            for filename in ("predictions.jsonl", "retrieval_trace.jsonl"):
                assert len(rows(tmp_path / filename, name)) == count
            assert service.calls.count(name) == count
    service.recovering = scorer.recovering = True
    recovered = evaluate_samples("memlens", [sample], service, scorer, tmp_path, 4)
    assert recovered["scored_count"] == 4 and recovered["failure_count"] == 0
    for name in identifiers:
        count = 3 if name in ("returned", "raised") else 1
        for filename in ("predictions.jsonl", "retrieval_trace.jsonl"):
            assert len(rows(tmp_path / filename, name)) == count
        assert service.calls.count(name) == count
    frozen = (tmp_path / "predictions.jsonl").read_bytes()
    done = evaluate_samples("memlens", [sample], service, scorer, tmp_path, 4)
    assert done["newly_scored_questions"] == 0
    assert (tmp_path / "predictions.jsonl").read_bytes() == frozen
