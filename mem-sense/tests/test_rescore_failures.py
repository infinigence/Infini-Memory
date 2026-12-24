"""CLI rescoring preserves Reader failures without sending them to the Judge."""

import json
from pathlib import Path
from typing import Any

import pytest

from multimodal_memory.evaluation import cli
from multimodal_memory.evaluation.metrics import aggregate
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.models import MemoryQuery, MemoryScope
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError


class RecordingClient:
    """Record real scorer SDK arguments without making external requests."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.calls: list[tuple[list[dict[str, Any]], str, str]] = []
        self.closed = False

    def complete(
        self, messages: list[dict[str, Any]], model: str, *, operation: str = "reader",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Fail if a synthetic Reader error placeholder reaches the Judge."""
        if any("failed placeholder" in message["content"] for message in messages):
            raise ServiceError("Reader error placeholder must not be judged")
        self.calls.append((messages, model, operation))
        return {"score": 1, "evaluation_result": "Correct"}, {}

    def close(self) -> None:
        """Track cleanup on all CLI paths."""
        self.closed = True


@pytest.mark.parametrize("dataset", ["mem-gallery", "memlens", "worldmemarena"])
@pytest.mark.parametrize("statuses", [
    ("service_error", "ok", "insufficient_evidence"),
    ("ok", "insufficient_evidence", "service_error"),
    ("service_error", "service_error"),
    ("ok", "insufficient_evidence"),
])
def test_rescore_skips_errors_preserves_success_requests_and_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    dataset: str, statuses: tuple[str, ...],
) -> None:
    settings = Settings(root=tmp_path)
    sample = EvaluationSample(
        id="sample", observations=(), cases=tuple(
            EvaluationCase(
                id=f"case-{i}", answer="synthetic reference",
                query=MemoryQuery(
                    text=f"synthetic question {i}",
                    scope=MemoryScope(corpus_id=dataset, sample_id="sample"),
                ),
            ) for i in range(len(statuses))
        ),
    )
    predictions = [
        {"id": case.id, "sample_id": sample.id, "status": status,
         "prediction": "failed placeholder" if status == "service_error" else "",
         "timing": {"total_seconds": i + 1},
         # Even contradictory old fields must not become an effective score.
         **({"score": 1, "raw_score": 1} if status == "service_error" else {})}
        for i, (case, status) in enumerate(zip(sample.cases, statuses, strict=True))
    ]
    frozen = {
        tmp_path / "predictions.jsonl": "".join(json.dumps(p) + "\n" for p in predictions).encode(),
        tmp_path / "scores.jsonl": b'{"id":"prior-score","score":0}\n',
        tmp_path / "errors.jsonl": b'{"id":"prior-error","error":"ServiceError"}\n',
    }
    for path, contents in frozen.items():
        path.write_bytes(contents)

    client = RecordingClient(settings)
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda _: None)
    monkeypatch.setattr(cli, "OpenAIClient", lambda _: client)
    loader = {"mem-gallery": cli.mem_gallery, "memlens": cli.memlens,
              "worldmemarena": cli.worldmemarena}[dataset]
    monkeypatch.setattr(loader, "load_samples", lambda *args: iter([sample]))

    def forbidden_repository(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Rescore cannot open an index or construct an embedder")

    monkeypatch.setattr(cli, "QdrantRepository", forbidden_repository)
    monkeypatch.setattr(cli, "DashScopeEmbedder", forbidden_repository)
    monkeypatch.setattr("sys.argv", ["multimodal-memory", "rescore", "--dataset", dataset,
                                     "--output", str(tmp_path)])

    # Capture the aggregate boundary as well as the persisted native metrics.
    aggregated: list[dict[str, Any]] = []

    def capture_aggregate(
        name: str, records: list[dict[str, Any]], target: int,
    ) -> dict[str, Any]:
        aggregated.extend(records)
        return aggregate(name, records, target)

    monkeypatch.setattr(cli, "aggregate", capture_aggregate)
    cli.main()
    actual = json.loads((tmp_path / "rescored_metrics.json").read_text())

    expected_client = RecordingClient(settings)
    scorer = OfficialQAScorer(expected_client)
    expected_records = []
    for case, prediction in zip(sample.cases, predictions, strict=True):
        if prediction["status"] == "service_error":
            expected_records.append({**prediction, "score": None, "raw_score": None})
        else:
            score = scorer.score(dataset, case, prediction["prediction"])
            expected_records.append({**prediction, **score.model_dump()})
    assert client.closed
    assert client.calls == expected_client.calls
    assert len(client.calls) == sum(status != "service_error" for status in statuses)
    assert all(model == "deepseek-v4.1-flash-1017" and operation == "judge"
               for _, model, operation in client.calls)
    assert aggregated == expected_records
    assert actual == aggregate(dataset, expected_records, len(statuses))
    assert actual["failure_count"] == statuses.count("service_error")
    assert actual["target_questions"] == len(statuses)
    assert actual["pending_questions"] == 0
    assert all(path.read_bytes() == contents for path, contents in frozen.items())
