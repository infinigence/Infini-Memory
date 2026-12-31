"""Frozen-answer scoring survives failures without replaying successful Judges."""

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import pytest

from multimodal_memory.evaluation import cli, rescore
from multimodal_memory.evaluation.artifacts import code_digest, digest
from multimodal_memory.evaluation.metrics import aggregate
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.models import MemoryQuery, MemoryScope
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError, ServiceFailureDetails


class Client:
    """Run the actual scorer with captured SDK messages and injected failures."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.calls: list[tuple[list[dict[str, Any]], str, str]] = []
        self.fail_call: int | None = None
        self.interrupt_call: int | None = None
        self.closed = False

    def complete(
        self, messages: list[dict[str, Any]], model: str, *, operation: str = "reader",
    ) -> tuple[dict[str, Any], dict[str, int]]:
        """Return deterministic grades, or a redacted transport error/interrupt."""
        assert model == "deepseek-v4.1-flash-1017" and operation == "judge"
        self.calls.append((deepcopy(messages), model, operation))
        if len(self.calls) == self.fail_call:
            raise ServiceError("sensitive failure body", details=ServiceFailureDetails(category="transport"))
        if len(self.calls) == self.interrupt_call:
            raise KeyboardInterrupt
        return {"score": 0.5 if self.settings.strategy_version == "gallery" else 1,
                "evaluation_result": "Correct", "reasoning": "synthetic"}, {}

    def close(self) -> None:
        """Record all exception and healthy cleanup paths."""
        self.closed = True


def fixture(
    tmp_path: Path, dataset: str = "memlens",
    statuses: tuple[str, ...] = ("ok", "insufficient_evidence", "ok", "service_error"),
) -> tuple[Path, Path, dict[str, Any], EvaluationSample, Settings]:
    """Create a self-consistent old source manifest and complete prediction file."""
    source, output = tmp_path / "source", tmp_path / "round"
    source.mkdir()
    settings = Settings(root=tmp_path, strategy_version="gallery" if dataset == "mem-gallery" else "test")
    sample = EvaluationSample(id="sample", observations=(), cases=tuple(
        EvaluationCase(id=f"case-{i}", answer="reference", query=MemoryQuery(
            text=f"question-{i}", scope=MemoryScope(corpus_id=dataset, sample_id="sample"),
        )) for i in range(len(statuses))
    ))
    run = {
        "dataset": dataset, "split": "all", "protocol": "visual-hybrid-v1",
        "target_questions": len(statuses), "settings": settings.model_dump(mode="json"),
        "partition": None, "source_sha256": code_digest(),
        "scoring_sha256": digest({p.name: p.read_text() for p in (Path(cli.__file__).parent / "datasets").iterdir()
                                  if p.suffix in {".txt", ".json"}}),
        "public_sha256": digest({sample.id: digest([])}),
        "cases_sha256": digest({case.id: digest(case.model_dump(mode="json")) for case in sample.cases}),
    }
    run["fingerprint"] = digest(run)
    original = {**run, "source_sha256": "frozen-old-code"}
    del original["fingerprint"]
    original["fingerprint"] = digest(original)
    (source / "run_config.json").write_text(json.dumps(original))
    (source / "predictions.jsonl").write_text("".join(json.dumps({
        "id": case.id, "sample_id": sample.id, "status": status,
        "prediction": "" if status != "service_error" else "failed placeholder",
        "timing": {"total_seconds": i + 1},
    }) + "\n" for i, (case, status) in enumerate(zip(sample.cases, statuses, strict=True))))
    (source / "scores.jsonl").write_bytes(b'{"id":"do-not-import","score":1}\n')
    return source, output, run, sample, settings


def execute(
    source: Path, output: Path, run: dict[str, Any], sample: EvaluationSample,
    settings: Settings, client: Client,
) -> dict[str, Any]:
    """Exercise the complete independent run with the real scorer."""
    return rescore.rescore_frozen(source, output, run, tuple((sample.id, case) for case in sample.cases),
                                  settings, lambda _: client)


@pytest.mark.parametrize("dataset", ["mem-gallery", "memlens", "worldmemarena"])
def test_judge_failure_resumes_only_failed_scores_preserving_source_and_requests(
    tmp_path: Path, dataset: str,
) -> None:
    source, output, run, sample, settings = fixture(tmp_path, dataset)
    frozen = {p: p.read_bytes() for p in source.iterdir()}
    client = Client(settings)
    client.fail_call = 2
    first = execute(source, output, run, sample, settings, client)
    assert client.closed and len(client.calls) == 3
    assert first["scored_count"] == 2 and first["failure_count"] == 2
    journal = output / "scores.jsonl"
    prefix = journal.read_bytes()
    entries = [json.loads(line) for line in prefix.splitlines()]
    assert entries[1]["outcome"] == "judge_error"
    assert entries[1]["service_failure"]["category"] == "transport"
    assert b"sensitive failure body" not in prefix
    second_client = Client(settings)
    final = execute(source, output, run, sample, settings, second_client)
    assert second_client.closed and second_client.calls == [client.calls[1]]
    assert journal.read_bytes().startswith(prefix)
    expected_client = Client(settings)
    scorer = OfficialQAScorer(expected_client)
    predictions = [json.loads(line) for line in frozen[source / "predictions.jsonl"].splitlines()]
    expected = [
        {**prediction, **(scorer.score(dataset, case, prediction["prediction"]).model_dump()
                          if prediction["status"] != "service_error" else {"score": None, "raw_score": None})}
        for prediction, case in zip(predictions, sample.cases, strict=True)
    ]
    assert client.calls == expected_client.calls
    assert final == aggregate(dataset, expected, len(sample.cases))
    assert all(path.read_bytes() == data for path, data in frozen.items())
    saved_journal = journal.read_bytes()
    unused = Client(settings)
    assert execute(source, output, run, sample, settings, unused) == final
    assert unused.calls == [] and not unused.closed  # no client constructed
    assert journal.read_bytes() == saved_journal


def test_interrupt_after_saved_success_and_torn_tail_preserves_completed_judges(tmp_path: Path) -> None:
    source, output, run, sample, settings = fixture(tmp_path)
    client = Client(settings)
    client.interrupt_call = 2
    with pytest.raises(KeyboardInterrupt):
        execute(source, output, run, sample, settings, client)
    assert client.closed
    journal = output / "scores.jsonl"
    prefix = journal.read_bytes()
    assert len(prefix.splitlines()) == 1
    with journal.open("ab") as handle:
        handle.write(b'{"id":"case-1","outcome":')
    resumed = Client(settings)
    result = execute(source, output, run, sample, settings, resumed)
    assert result["scored_count"] == 3 and len(resumed.calls) == 2
    assert resumed.calls[0] == client.calls[1]
    assert client.calls[0] not in resumed.calls
    assert journal.read_bytes().startswith(prefix)


@pytest.mark.parametrize("damage", ["json", "utf8"])
def test_terminated_corrupt_score_is_preserved_without_replaying_judge(
    tmp_path: Path, damage: str,
) -> None:
    source, output, run, sample, settings = fixture(tmp_path, statuses=("ok",) * 2)
    execute(source, output, run, sample, settings, Client(settings))
    journal = output / "scores.jsonl"
    lines = journal.read_bytes().splitlines(keepends=True)
    lines[-1] = (lines[-1][:-2] + b"\n" if damage == "json"
                 else lines[-1].replace(b"synthetic", b"\xff"))
    journal.write_bytes(b"".join(lines))
    frozen = {p: p.read_bytes() for root in (source, output) for p in root.iterdir()}
    client = Client(settings)
    with pytest.raises(ValueError, match="Corrupted checkpoint record"):
        execute(source, output, run, sample, settings, client)
    assert not client.calls and not client.closed
    assert all(path.read_bytes() == raw for path, raw in frozen.items())


@pytest.mark.parametrize("corruption", ["prediction", "target", "settings", "code", "source-config", "journal-score", "journal-input", "journal-id", "journal-middle", "duplicate-success"])
def test_resume_rejects_changed_identity_or_corrupted_journal_before_requests(
    tmp_path: Path, corruption: str,
) -> None:
    source, output, run, sample, settings = fixture(tmp_path)
    execute(source, output, run, sample, settings, Client(settings))
    if corruption == "prediction":
        path = source / "predictions.jsonl"
        path.write_bytes(path.read_bytes().replace(b'"prediction": ""', b'"prediction": "changed"', 1))
    elif corruption == "target":
        sample = sample.model_copy(update={"cases": tuple(case.model_copy(update={"answer": "changed"}) for case in sample.cases)})
    elif corruption in ("settings", "code", "source-config"):
        run = deepcopy(run)
        if corruption == "settings":
            run["settings"]["judge_model"] = "other"
        elif corruption == "code":
            run["source_sha256"] = "changed-code"
        else:
            path = source / "run_config.json"
            path.write_text(path.read_text() + "\n")
        run["fingerprint"] = digest({k: v for k, v in run.items() if k != "fingerprint"})
    else:
        path = output / "scores.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        if corruption == "journal-middle":
            lines.insert(1, b'{broken}\n')
        elif corruption == "duplicate-success":
            lines.append(lines[0])
        else:
            row = json.loads(lines[0])
            if corruption == "journal-score":
                row["score"]["score"] = 0
            else:
                row["input_sha256" if corruption == "journal-input" else "id"] = "wrong"
                row["record_sha256"] = digest({k: v for k, v in row.items() if k != "record_sha256"})
            lines[0] = (json.dumps(row) + "\n").encode()
        path.write_bytes(b"".join(lines))
    client = Client(settings)
    with pytest.raises(ValueError):
        execute(source, output, run, sample, settings, client)
    assert not client.calls and not client.closed


@pytest.mark.parametrize("corruption", ["missing", "foreign", "sample", "malformed-tail", "duplicate-target", "missing-manifest", "invalid-fingerprint", "nonempty-output"])
def test_preflight_rejects_invalid_source_before_client_and_never_repairs_source(
    tmp_path: Path, corruption: str,
) -> None:
    source, output, run, sample, settings = fixture(tmp_path)
    path = source / "predictions.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    if corruption == "missing":
        path.write_bytes(b"".join(lines[:-1]))
    elif corruption == "foreign":
        row = json.loads(lines[0])
        row["id"] = "foreign"
        path.write_bytes(b"".join(lines) + (json.dumps(row) + "\n").encode())
    elif corruption == "sample":
        path.write_bytes(path.read_bytes().replace(b'"sample_id": "sample"', b'"sample_id": "foreign"', 1))
    elif corruption == "malformed-tail":
        path.write_bytes(path.read_bytes() + b'{"id":')
    elif corruption == "duplicate-target":
        sample = sample.model_copy(update={"cases": (*sample.cases, sample.cases[0])})
    elif corruption == "missing-manifest":
        (source / "run_config.json").unlink()
    elif corruption == "invalid-fingerprint":
        original = json.loads((source / "run_config.json").read_text())
        original["source_sha256"] = "changed"
        (source / "run_config.json").write_text(json.dumps(original))
    else:
        output.mkdir()
        (output / "unrelated.txt").write_text("retain")
    frozen = {p: p.read_bytes() for p in source.iterdir()}
    client = Client(settings)
    with pytest.raises((ValueError, FileNotFoundError)):
        execute(source, output, run, sample, settings, client)
    assert not client.calls and not client.closed
    assert all(path.read_bytes() == raw for path, raw in frozen.items())


@pytest.mark.parametrize("relative", ["source", "source/child", "."])
def test_output_must_not_overlap_source(tmp_path: Path, relative: str) -> None:
    source, _, run, sample, settings = fixture(tmp_path)
    with pytest.raises(ValueError, match="separate"):
        execute(source, tmp_path / relative, run, sample, settings, Client(settings))


def test_live_directory_lock_rejects_second_writer_and_releases(tmp_path: Path) -> None:
    source, output, run, sample, settings = fixture(tmp_path)
    client = Client(settings)
    with rescore._ownership(output):
        with pytest.raises(ValueError, match="already in use"):
            execute(source, output, run, sample, settings, client)
    assert not client.calls
    assert execute(source, output, run, sample, settings, client)["scored_count"] == 3


def test_successful_source_recovery_entries_and_complete_unterminated_tail_are_read_only(tmp_path: Path) -> None:
    source, output, run, sample, settings = fixture(tmp_path)
    path = source / "predictions.jsonl"
    original = path.read_bytes()
    failed = json.loads(original.splitlines()[0])
    failed["status"] = "service_error"
    path.write_bytes((json.dumps(failed) + "\n").encode() + original.rstrip(b"\n"))
    frozen = path.read_bytes()
    assert execute(source, output, run, sample, settings, Client(settings))["scored_count"] == 3
    assert path.read_bytes() == frozen


def test_cli_independent_round_accepts_old_source_code_without_opening_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, output, _, sample, settings = fixture(tmp_path)
    client = Client(settings)
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda _: None)
    monkeypatch.setattr(cli.memlens, "load_samples", lambda *args: iter([sample]))
    monkeypatch.setattr(cli, "OpenAIClient", lambda _: client)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Frozen scoring must not create a repository or embedder")

    monkeypatch.setattr(cli, "QdrantRepository", forbidden)
    monkeypatch.setattr(cli, "DashScopeEmbedder", forbidden)
    frozen = {p: p.read_bytes() for p in source.iterdir()}
    monkeypatch.setattr("sys.argv", ["multimodal-memory", "rescore", "--dataset", "memlens",
                                    "--output", str(source), "--rescore-output", str(output)])
    cli.main()
    assert client.closed and len(client.calls) == 3
    assert json.loads((output / "metrics.json").read_text())["scored_count"] == 3
    assert all(path.read_bytes() == raw for path, raw in frozen.items())


def test_saved_score_survives_failure_to_publish_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, output, run, sample, settings = fixture(tmp_path)
    original_write = rescore.write_json

    def interrupted_write(path: Path, value: Any) -> None:
        if path.name == "metrics.json":
            raise OSError("synthetic disk interruption")
        original_write(path, value)

    monkeypatch.setattr(rescore, "write_json", interrupted_write)
    first = Client(settings)
    with pytest.raises(OSError):
        execute(source, output, run, sample, settings, first)
    assert first.closed and len(first.calls) == 1
    assert len((output / "scores.jsonl").read_bytes().splitlines()) == 1
    monkeypatch.setattr(rescore, "write_json", original_write)
    second = Client(settings)
    assert execute(source, output, run, sample, settings, second)["scored_count"] == 3
    assert len(second.calls) == 2 and first.calls[0] not in second.calls


def test_source_change_during_judge_is_detected_before_saving_score(tmp_path: Path) -> None:
    source, output, run, sample, settings = fixture(tmp_path)

    class ChangingClient(Client):
        """Emulate another process editing a frozen input during a request."""

        def complete(self, *args: Any, **kwargs: Any) -> Any:
            result = super().complete(*args, **kwargs)
            path = source / "predictions.jsonl"
            path.write_bytes(path.read_bytes() + b"\n")
            return result

    client = ChangingClient(settings)
    with pytest.raises(ValueError, match="source changed"):
        execute(source, output, run, sample, settings, client)
    assert client.closed and len(client.calls) == 1
    assert not (output / "scores.jsonl").exists()


def test_process_lock_is_released_after_abrupt_exit(tmp_path: Path) -> None:
    import select
    import subprocess
    import sys

    source, output, run, sample, settings = fixture(tmp_path)
    script = """
import os
from pathlib import Path
import sys
from multimodal_memory.evaluation.rescore import _ownership
with _ownership(Path(sys.argv[1])):
    sys.stdout.write('ready\\n')
    sys.stdout.flush()
    sys.stdin.read(1)
    os._exit(0)
"""
    child = subprocess.Popen([sys.executable, "-c", script, str(output)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout is not None and child.stdin is not None
        assert select.select([child.stdout], [], [], 10)[0], "Child did not acquire its lock"
        assert child.stdout.readline() == "ready\n"
        blocked = Client(settings)
        with pytest.raises(ValueError, match="already in use"):
            execute(source, output, run, sample, settings, blocked)
        assert blocked.calls == []
        child.communicate("x", timeout=10)
        assert child.returncode == 0
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)
    assert execute(source, output, run, sample, settings, Client(settings))["scored_count"] == 3


def test_all_reader_failures_need_no_client_and_keep_full_denominator(tmp_path: Path) -> None:
    source, output, run, sample, settings = fixture(tmp_path, statuses=("service_error",) * 2)
    client = Client(settings)
    result = execute(source, output, run, sample, settings, client)
    assert result["scored_count"] == 0 and result["target_questions"] == 2
    assert result["micro_accuracy_bounds"] == {"lower": 0.0, "upper": 1.0}
    assert not client.calls and not client.closed


def test_cli_judge_override_keeps_frozen_source_and_separate_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, output, _, sample, settings = fixture(tmp_path)
    frozen = {p: p.read_bytes() for p in source.iterdir()}
    calls = []

    class Alternative(Client):
        def complete(self, messages: list, model: str, *, operation: str = "reader") -> tuple[dict, dict]:
            assert model == self.settings.judge_model == "second" and operation == "judge"
            calls.append(model)
            return {"score": 1}, {}

    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda _: None)
    monkeypatch.setattr(cli.memlens, "load_samples", lambda *args: iter([sample]))
    monkeypatch.setattr(cli, "OpenAIClient", Alternative)
    args = ["multimodal-memory", "rescore", "--dataset", "memlens", "--output", str(source),
            "--judge-model", "second"]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit):
        cli.main()
    args.extend(["--rescore-output", str(output)])
    cli.main()
    cli.main()
    manifest = json.loads((output / "rescore_config.json").read_bytes())
    metrics = json.loads((output / "metrics.json").read_bytes())
    assert manifest["run"]["settings"]["judge_model"] == settings.judge_model
    assert manifest["judge_model"] == metrics["judge_model"] == "second"
    assert metrics["overall_accuracy"] == 1
    assert metrics["accuracy_pct_missing_as_zero"] == 75
    args[args.index("second")] = "third"
    with pytest.raises(ValueError, match="identity mismatch"):
        cli.main()
    assert calls == ["second"] * 3
    assert {p: p.read_bytes() for p in source.iterdir()} == frozen
