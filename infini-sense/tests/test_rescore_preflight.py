"""Missing frozen predictions fail before any avoidable Judge request."""

import json
from pathlib import Path
from typing import Any

import pytest

from multimodal_memory.evaluation import cli
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.models import MemoryQuery, MemoryScope
from multimodal_memory.runtime.config import Settings


@pytest.mark.parametrize("dataset", ["mem-gallery", "memlens", "worldmemarena"])
@pytest.mark.parametrize("missing", [0, 1, 2])
@pytest.mark.parametrize("existing_config", [False, True])
def test_missing_prediction_fails_before_client_or_configuration_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    dataset: str, missing: int, existing_config: bool,
) -> None:
    settings = Settings(root=tmp_path)
    cases = tuple(EvaluationCase(
        id=f"case-{i}", answer="synthetic reference",
        query=MemoryQuery(text=f"question-{i}", scope=MemoryScope(corpus_id=dataset, sample_id="sample")),
    ) for i in range(3))
    sample = EvaluationSample(id="sample", observations=(), cases=cases)
    # Neither a null score nor an empty successful answer means a missing prediction.
    predictions = [
        {"id": case.id, "sample_id": sample.id, "status": "ok", "prediction": ""}
        for i, case in enumerate(cases) if i != missing
    ]
    frozen = {
        tmp_path / "predictions.jsonl": "".join(json.dumps(row) + "\n" for row in predictions).encode(),
        tmp_path / "scores.jsonl": b'{"id":"original-score","score":0}\n',
        tmp_path / "rescored_metrics.json": b'{"original": true}\n',
    }
    if existing_config:
        frozen[tmp_path / "run_config.json"] = b'{ "fingerprint": "same" }\n'
        monkeypatch.setattr(cli, "digest", lambda _: "same")
    for path, content in frozen.items():
        path.write_bytes(content)

    loader = {"mem-gallery": cli.mem_gallery, "memlens": cli.memlens,
              "worldmemarena": cli.worldmemarena}[dataset]
    monkeypatch.setattr(loader, "load_samples", lambda *args: iter([sample]))
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda _: None)
    monkeypatch.setattr("sys.argv", ["multimodal-memory", "rescore", "--dataset", dataset,
                                    "--output", str(tmp_path)])
    events: list[str] = []

    class Client:
        """Allow the old implementation to reach its late missing-record check."""

        def __init__(self, value: Settings) -> None:
            events.append("construct-client")
            self.settings = value

        def complete(
            self, messages: list[dict[str, Any]], model: str, *, operation: str = "reader",
        ) -> tuple[dict[str, Any], dict[str, int]]:
            """Count simulated requests; never contact a model service."""
            assert model == "deepseek-v4.1-flash-1017" and operation == "judge"
            events.append("judge-request")
            return {"score": 1, "evaluation_result": "Correct"}, {}

        def close(self) -> None:
            """Track cleanup if a client was constructed unnecessarily."""
            events.append("close-client")

    monkeypatch.setattr(cli, "OpenAIClient", Client)
    with pytest.raises(ValueError, match="Missing frozen prediction"):
        cli.main()
    assert events == []
    assert all(path.read_bytes() == content for path, content in frozen.items())
    if not existing_config:
        assert not (tmp_path / "run_config.json").exists()


def test_missing_prediction_file_does_not_create_run_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(root=tmp_path)
    output = tmp_path / "not-created"
    sample = EvaluationSample(id="sample", observations=(), cases=(EvaluationCase(
        id="one", answer="reference",
        query=MemoryQuery(text="question", scope=MemoryScope(corpus_id="memlens", sample_id="sample")),
    ),))

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Missing frozen predictions must not construct a client")

    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda _: None)
    monkeypatch.setattr(cli, "OpenAIClient", forbidden)
    monkeypatch.setattr(cli.memlens, "load_samples", lambda *args: iter([sample]))
    monkeypatch.setattr("sys.argv", ["multimodal-memory", "rescore", "--dataset", "memlens",
                                    "--output", str(output)])
    with pytest.raises(ValueError, match="Missing frozen prediction"):
        cli.main()
    assert not output.exists()


def test_later_dataset_change_keeps_defensive_missing_check_and_closes_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(root=tmp_path)
    scope = MemoryScope(corpus_id="memlens", sample_id="sample")
    original_case = EvaluationCase(id="one", answer="reference", query=MemoryQuery(text="q", scope=scope))
    replacement = original_case.model_copy(update={"id": "different"})
    loads = 0
    events: list[str] = []

    def changed_samples(*args: Any) -> Any:
        nonlocal loads
        loads += 1
        return iter([EvaluationSample(id="sample", observations=(), cases=(
            original_case if loads == 1 else replacement,
        ))])

    class Client:
        """The late guard must still release an already initialized client."""

        def __init__(self, value: Settings) -> None:
            self.settings = value
            events.append("constructed")

        def complete(self, *args: Any, **kwargs: Any) -> Any:
            """The unexpected ID must fail before a Judge sees it."""
            raise AssertionError("Unexpected ID must not be judged")

        def close(self) -> None:
            """Record cleanup on an error after the early check."""
            events.append("closed")

    prediction = b'{"id":"one","sample_id":"sample","status":"ok","prediction":""}\n'
    (tmp_path / "predictions.jsonl").write_bytes(prediction)
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda _: None)
    monkeypatch.setattr(cli, "OpenAIClient", Client)
    monkeypatch.setattr(cli.memlens, "load_samples", changed_samples)
    monkeypatch.setattr("sys.argv", ["multimodal-memory", "rescore", "--dataset", "memlens",
                                    "--output", str(tmp_path)])
    with pytest.raises(ValueError, match="Missing frozen prediction"):
        cli.main()
    assert loads == 2 and events == ["constructed", "closed"]
    assert not (tmp_path / "rescored_metrics.json").exists()
    assert (tmp_path / "predictions.jsonl").read_bytes() == prediction
