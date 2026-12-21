"""Single-question samples use bounded concurrency without losing scope IDs."""

from pathlib import Path
from threading import Barrier, Event, Lock
from types import SimpleNamespace

from multimodal_memory.evaluation.artifacts import load_records
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample, JudgeScore
from multimodal_memory.evaluation.runner import evaluate_samples
from multimodal_memory.models import AnswerResult, MemoryQuery, MemoryScope


def test_cross_sample_queries_overlap_and_resume(tmp_path: Path) -> None:
    barrier = Barrier(2)
    lock = Lock()
    active = 0
    maximum = 0
    calls: list[str] = []

    class Repository:
        def clear_views(self) -> None:
            assert active == 0

        def units(self, scope: MemoryScope) -> tuple:
            assert active == 0
            return ()

    class Service:
        settings = SimpleNamespace(workers=2)
        lexical_views: dict = {}
        repository = Repository()

        def query(self, query: MemoryQuery) -> AnswerResult:
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
                calls.append(query.scope.sample_id)
            barrier.wait(timeout=5)
            with lock:
                active -= 1
            return AnswerResult(text=query.scope.sample_id)

    class Scorer:
        def score(self, dataset: str, case: EvaluationCase, prediction: str) -> JudgeScore:
            assert prediction == case.query.scope.sample_id
            return JudgeScore(score=1, raw_score=1)

    samples = tuple(EvaluationSample(
        id=str(i), observations=(), cases=(EvaluationCase(
            id=str(i), answer=str(i), query=MemoryQuery(
                text="question", scope=MemoryScope(corpus_id="memlens", sample_id=str(i)),
            ),
        ),),
    ) for i in range(4))
    result = evaluate_samples("memlens", iter(samples), Service(), Scorer(), tmp_path, 4)
    assert result["scored_count"] == 4 and maximum == 2
    assert result["wall_time_seconds"] > 0
    records = load_records(tmp_path / "predictions.jsonl")
    assert all(r["sample_id"] == r["prediction"] == r["id"] for r in records.values())
    resumed = evaluate_samples("memlens", iter(samples), Service(), Scorer(), tmp_path, 4)
    assert resumed["newly_scored_questions"] == 0
    assert resumed["throughput_questions_per_minute"] == 0
    assert len(calls) == 4


def test_reuse_requires_identical_visible_scopes(tmp_path: Path) -> None:
    """Same-source batches reuse views; temporal/session boundaries rebuild."""
    scopes = [
        MemoryScope(corpus_id="test", sample_id="a"),
        MemoryScope(corpus_id="test", sample_id="a", max_sequence=1),
        MemoryScope(corpus_id="test", sample_id="a", allowed_session_ids=("s",)),
        MemoryScope(corpus_id="test", sample_id="b"),
    ]
    builds: list[str] = []
    clears = 0
    calls = 0

    class Repository:
        views: set[str] = set()

        def clear_views(self) -> None:
            nonlocal clears
            clears += 1
            self.views.clear()

        def units(self, scope: MemoryScope) -> tuple:
            key = scope.model_dump_json()
            if key not in self.views:
                builds.append(key)
                self.views.add(key)
            return ()

    class Service:
        settings = SimpleNamespace(workers=2)
        lexical_views: dict = {}
        repository = Repository()

        def query(self, query: MemoryQuery) -> AnswerResult:
            nonlocal calls
            calls += 1
            assert query.scope.model_dump_json() in self.repository.views
            return AnswerResult(text=query.scope.model_dump_json())

    class Scorer:
        def score(self, dataset: str, case: EvaluationCase, prediction: str) -> JudgeScore:
            assert prediction == case.query.scope.model_dump_json()
            return JudgeScore(score=1, raw_score=1)

    # Three batches per scope; identical samples differ in allowed history.
    cases = tuple(EvaluationCase(
        id=f"{i}-{j}", answer="unused", query=MemoryQuery(text="q", scope=scope),
    ) for i, scope in enumerate(scopes) for j in range(6))
    samples = (EvaluationSample(id="fixture", observations=(), cases=cases),)
    result = evaluate_samples("mem-gallery", samples, Service(), Scorer(), tmp_path, 24)
    assert result["scored_count"] == 24
    assert builds == [scope.model_dump_json() for scope in scopes]
    assert clears == 4 and calls == 24
    evaluate_samples("mem-gallery", samples, Service(), Scorer(), tmp_path, 24)
    assert calls == 24 and clears == 4


def test_same_scope_refills_before_slow_query_and_drains_before_new_scope(tmp_path: Path) -> None:
    """A queued same-scope query releases the slow one without closing its view."""
    started = Event()
    release = Event()
    lock = Lock()
    active = 0
    maximum = 0
    builds: list[str] = []
    scope = MemoryScope(corpus_id="test", sample_id="a")
    future_scope = scope.model_copy(update={"max_sequence": 0})

    class Repository:
        views: set[str] = set()

        def clear_views(self) -> None:
            assert active == 0
            self.views.clear()

        def units(self, value: MemoryScope) -> tuple:
            assert active == 0
            key = value.model_dump_json()
            if key not in self.views:
                builds.append(key)
                self.views.add(key)
            assert len(self.views) <= 2
            return ()

    class Service:
        settings = SimpleNamespace(workers=2)
        lexical_views: dict = {}
        repository = Repository()

        def query(self, query: MemoryQuery) -> AnswerResult:
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
            try:
                assert query.scope.model_dump_json() in self.repository.views
                if query.text == "slow":
                    started.set()
                    assert release.wait(5), "Same-scope refill waited for the slow query"
                elif query.text == "fast":
                    assert started.wait(5)
                elif query.text == "release":
                    assert started.is_set() and not release.is_set()
                    release.set()
                else:
                    assert release.is_set() and query.scope == future_scope
                return AnswerResult(text=query.text)
            finally:
                with lock:
                    active -= 1

    class Scorer:
        def score(self, dataset: str, case: EvaluationCase, prediction: str) -> JudgeScore:
            assert prediction == case.query.text
            return JudgeScore(score=1, raw_score=1)

    cases = tuple(EvaluationCase(
        id=str(i), answer=text, query=MemoryQuery(
            text=text, scope=scope if i < 3 else future_scope,
        ),
    ) for i, text in enumerate(("slow", "fast", "release", "next-scope")))
    samples = (EvaluationSample(id="a", observations=(), cases=cases),)
    result = evaluate_samples("memlens", samples, Service(), Scorer(), tmp_path, 4)
    assert result["scored_count"] == 4 and result["failure_count"] == 0
    assert maximum == 2 and builds == [scope.model_dump_json(), future_scope.model_dump_json()]


def test_continuous_refill_persists_query_and_judge_failures_for_resume(tmp_path: Path) -> None:
    """Recovery repeats a failed query but reuses a successful unscored answer."""
    calls: list[str] = []
    scope = MemoryScope(corpus_id="test", sample_id="a")

    class Repository:
        def clear_views(self) -> None:
            pass

        def units(self, value: MemoryScope) -> tuple:
            return ()

    class Service:
        settings = SimpleNamespace(workers=2)
        lexical_views: dict = {}
        repository = Repository()
        recovering = False

        def query(self, query: MemoryQuery) -> AnswerResult:
            calls.append(query.text)
            if query.text == "query-fails" and not self.recovering:
                raise RuntimeError("query failure")
            return AnswerResult(text=query.text)

    class Scorer:
        recovering = False

        def score(self, dataset: str, case: EvaluationCase, prediction: str) -> JudgeScore:
            if case.id == "judge-fails" and not self.recovering:
                raise RuntimeError("judge failure")
            assert prediction == case.id
            return JudgeScore(score=1, raw_score=1)

    cases = tuple(EvaluationCase(
        id=text, answer=text, query=MemoryQuery(text=text, scope=scope),
    ) for text in ("ok", "query-fails", "judge-fails", "refill-ok"))
    samples = (EvaluationSample(id="a", observations=(), cases=cases),)
    service, scorer = Service(), Scorer()
    result = evaluate_samples("memlens", samples, service, scorer, tmp_path, 4)
    assert result["scored_count"] == 2 and result["failure_count"] == 2
    predictions = load_records(tmp_path / "predictions.jsonl")
    assert predictions["query-fails"]["status"] == "service_error"
    assert predictions["judge-fails"]["prediction"] == "judge-fails"
    service.recovering = scorer.recovering = True
    resumed = evaluate_samples("memlens", samples, service, scorer, tmp_path, 4)
    assert resumed["scored_count"] == 4 and resumed["failure_count"] == 0
    assert calls.count("query-fails") == 2
    assert all(calls.count(text) == 1 for text in ("ok", "judge-fails", "refill-ok"))
