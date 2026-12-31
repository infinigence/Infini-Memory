"""Independent, resumable Judge runs over immutable prediction files."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from multimodal_memory.adapters.openai import OpenAIClient
from multimodal_memory.evaluation.artifacts import append_json, digest, load_records, write_json
from multimodal_memory.evaluation.metrics import aggregate
from multimodal_memory.evaluation.models import EvaluationCase, JudgeScore
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError, ServiceFailureDetails

LOGGER = logging.getLogger("multimodal_memory")
FROZEN_FIELDS = (
    "dataset", "split", "protocol", "target_questions", "settings", "partition",
    "scoring_sha256", "public_sha256", "cases_sha256",
)


class _Prediction(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow", frozen=True)

    id: str
    sample_id: str
    status: Literal["ok", "insufficient_evidence", "service_error"]
    prediction: str


class _Score(JudgeScore):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class _Entry(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    id: str
    sample_id: str
    input_sha256: str
    outcome: Literal["scored", "reader_error", "judge_error"]
    score: _Score | None = None
    error: str | None = None
    service_failure: ServiceFailureDetails | None = None
    judge_seconds: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Keep successful scores and failure placeholders unambiguous."""
        if (self.outcome == "scored") != (self.score is not None):
            raise ValueError("Journal score does not match outcome")
        if (self.outcome == "judge_error") != (self.error is not None):
            raise ValueError("Journal error does not match outcome")
        if self.outcome != "judge_error" and self.service_failure is not None:
            raise ValueError("Only Judge failures carry service failure details")
        return self


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def _ownership(output: Path) -> Iterator[None]:
    # Linux/Unix flock is released by the kernel even after abrupt process exit.
    import fcntl

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".rescore.lock").open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Rescore output is already in use") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _predictions(raw: bytes) -> dict[str, dict[str, Any]]:
    # The source belongs to a frozen run: do not repair its tail in place.
    result = {}
    for line in raw.splitlines():
        try:
            row = json.loads(line.decode("utf-8"))
            parsed = _Prediction.model_validate(row)
        except (ValueError, UnicodeDecodeError):
            raise ValueError("Invalid frozen prediction record") from None
        # The original evaluate journal may contain failed attempts followed by
        # recovery; bind all bytes and use the final effective prediction.
        result[parsed.id] = row
    return result


def _read_journal(
    journal: Path, predictions: dict[str, dict[str, Any]], input_hashes: dict[str, str],
) -> dict[str, _Entry]:
    """Read an immutable snapshot. Only a failed judge may be superseded."""
    records: dict[str, _Entry] = {}
    if journal.exists():
        for line in journal.read_bytes().splitlines():
            value = json.loads(line)
            checksum = value.pop("record_sha256", None)
            if checksum != digest(value):
                raise ValueError("Rescore journal checksum mismatch")
            entry = _Entry.model_validate(value)
            if (entry.id not in predictions or entry.sample_id != predictions[entry.id]["sample_id"]
                    or entry.input_sha256 != input_hashes[entry.id]):
                raise ValueError("Rescore journal input mismatch")
            reader_failed = predictions[entry.id]["status"] == "service_error"
            if reader_failed != (entry.outcome == "reader_error"):
                raise ValueError("Rescore journal Reader status mismatch")
            if entry.id in records and records[entry.id].outcome != "judge_error":
                raise ValueError("Rescore journal overwrites a completed result")
            records[entry.id] = entry
    return records


def read_rescored(
    source: Path, output: Path, cases: Sequence[tuple[str, EvaluationCase]],
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Bind a separate scoring journal to the frozen predictions for offline analysis."""
    identity = json.loads((output / "rescore_config.json").read_bytes())
    files = {name: (source / name).read_bytes() for name in ("run_config.json", "predictions.jsonl")}
    if (identity["schema"] != 1
            or identity["source_sha256"] != {name: _sha(raw) for name, raw in files.items()}):
        raise ValueError("Scoring round belongs to different frozen inputs")
    archived = json.loads(files["run_config.json"])
    run = identity["run"]
    for config in (archived, run):
        if config.get("fingerprint") != digest({k: v for k, v in config.items() if k != "fingerprint"}):
            raise ValueError("Invalid scoring configuration")
    if any(archived[k] != run[k] for k in FROZEN_FIELDS):
        raise ValueError("Scoring configuration differs from source")
    predictions = _predictions(files["predictions.jsonl"])
    if (not cases or len(cases) != len(predictions) or len(cases) != run["target_questions"]
            or {case.id for _, case in cases} != predictions.keys()
            or digest({case.id: digest(case.model_dump(mode="json")) for _, case in cases}) != run["cases_sha256"]):
        raise ValueError("Scoring targets differ from the supplied dataset")
    hashes = {case.id: digest([sample, case.model_dump(mode="json"), predictions[case.id]])
              for sample, case in cases}
    if digest(hashes) != identity["inputs_sha256"]:
        raise ValueError("Scoring input hash mismatch")
    records = _read_journal(output / "scores.jsonl", predictions, hashes)
    if records.keys() != predictions.keys():
        raise ValueError("Incomplete scoring round")
    for key, entry in records.items():
        predictions[key].update(entry.score.model_dump() if entry.score else {"score": None, "raw_score": None})
    return identity.get("judge_model", run["settings"]["judge_model"]), predictions


def rescore_frozen(
    source: Path,
    output: Path,
    run: dict[str, Any],
    cases: Sequence[tuple[str, EvaluationCase]],
    settings: Settings,
    client_factory: Callable[[Settings], OpenAIClient] = OpenAIClient,
    *,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Persist a new scoring round; resume only its unfinished Judge operations.

    The optional judge override applies to the new round at the original endpoint.
    Source configuration and predictions remain byte-for-byte unchanged. This
    function never imports old scores or regenerates a Reader answer. Callers
    must confirm changed service conditions before retrying known refusals.
    """
    import time

    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Rescore output must be separate from the source directory")
    if (run.get("fingerprint") != digest({k: v for k, v in run.items() if k != "fingerprint"})
            or run.get("settings") != settings.model_dump(mode="json")):
        raise ValueError("Invalid current rescore configuration")
    source_files = {
        source / name: (source / name).read_bytes()
        for name in ("run_config.json", "predictions.jsonl")
    }
    source_stats = {path: path.stat() for path in source_files}
    original = json.loads(source_files[source / "run_config.json"])
    if original.get("fingerprint") != digest({k: v for k, v in original.items() if k != "fingerprint"}):
        raise ValueError("Invalid source run fingerprint")
    for field in FROZEN_FIELDS:
        if field not in original or original[field] != run.get(field):
            raise ValueError(f"Frozen rescore configuration mismatch: {field}")
    case_map = {case.id: (sample_id, case) for sample_id, case in cases}
    if not cases or len(case_map) != len(cases) or len(cases) != run["target_questions"]:
        raise ValueError("Rescore requires unique complete target IDs")
    if digest({key: digest(case.model_dump(mode="json")) for key, (_, case) in case_map.items()}) != run["cases_sha256"]:
        raise ValueError("Rescore target content changed during preflight")
    predictions = _predictions(source_files[source / "predictions.jsonl"])
    if predictions.keys() != case_map.keys():
        raise ValueError("Frozen predictions must match all target IDs")
    input_hashes = {}
    for identifier, (sample_id, case) in case_map.items():
        prediction = predictions[identifier]
        if prediction["sample_id"] != sample_id:
            raise ValueError("Frozen prediction sample mismatch")
        input_hashes[identifier] = digest([sample_id, case.model_dump(mode="json"), prediction])
    identity = {
        "schema": 1, "source": str(source), "run": run,
        "source_sha256": {p.name: _sha(raw) for p, raw in source_files.items()},
        "inputs_sha256": digest(input_hashes),
    }
    if judge_model is not None:
        if not judge_model.strip() or judge_model.strip() != judge_model:
            raise ValueError("Expected a nonempty judge model without surrounding whitespace")
        if run["dataset"] == "memeye" and run["split"] == "mcq":
            raise ValueError("MemEye multiple choice uses exact match without a judge")
        # Keep the frozen source fingerprint intact. A different judge needs its own journal.
        identity["judge_model"] = judge_model
        settings = settings.model_copy(update={"judge_model": judge_model})

    def unchanged(*, full: bool = False) -> None:
        for path, raw in source_files.items():
            before, now = source_stats[path], path.stat()
            if ((before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                    != (now.st_ino, now.st_size, now.st_mtime_ns, now.st_ctime_ns)
                    or full and path.read_bytes() != raw):
                raise ValueError("Frozen rescore source changed during execution")

    with _ownership(output):
        manifest = output / "rescore_config.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != identity:
                raise ValueError("Rescore identity mismatch; use a new scoring round")
        else:
            if any(p.name != ".rescore.lock" for p in output.iterdir()):
                raise ValueError("Nonempty rescore output lacks its identity")
            write_json(manifest, identity)
        journal = output / "scores.jsonl"
        # Only the new round's journal is eligible for interrupted-tail repair.
        load_records(journal)
        records = _read_journal(journal, predictions, input_hashes)
        unchanged(full=True)

        def publish() -> dict[str, Any]:
            values = []
            for identifier in case_map:
                if identifier not in records:
                    continue
                entry = records[identifier]
                values.append({
                    **predictions[identifier],
                    **(entry.score.model_dump() if entry.score else {
                        "score": None, "raw_score": None,
                    }),
                })
            metrics = aggregate(run["dataset"], values, len(cases))
            if judge_model is not None:
                metrics["judge_model"] = judge_model
            write_json(output / "metrics.json", metrics)
            write_json(output / "run_status.json", {
                "status": "completed" if metrics["scored_count"] == len(cases) else "incomplete",
                "completed_questions": len(records), "scored_questions": metrics["scored_count"],
            })
            return metrics

        client: OpenAIClient | None = None
        scorer: OfficialQAScorer | None = None
        try:
            for identifier, (sample_id, case) in case_map.items():
                if identifier in records and records[identifier].outcome != "judge_error":
                    continue
                unchanged()
                prediction = predictions[identifier]
                values: dict[str, Any] = {
                    "id": identifier, "sample_id": sample_id,
                    "input_sha256": input_hashes[identifier], "judge_seconds": 0.0,
                }
                if prediction["status"] == "service_error":
                    entry = _Entry(**values, outcome="reader_error")
                else:
                    if client is None:
                        client = client_factory(settings)
                        scorer = OfficialQAScorer(client)
                    assert scorer is not None
                    started = time.monotonic()
                    try:
                        score = scorer.score(run["dataset"], case, prediction["prediction"])
                    except Exception as exc:  # persist redacted failure; never convert to a score
                        values["judge_seconds"] = time.monotonic() - started
                        entry = _Entry(**values, outcome="judge_error", error=type(exc).__name__,
                                       service_failure=exc.details if isinstance(exc, ServiceError) else None)
                        LOGGER.error("Rescore Judge failed: %s (%s)", identifier, type(exc).__name__)
                    else:
                        values["judge_seconds"] = time.monotonic() - started
                        entry = _Entry(**values, outcome="scored", score=_Score.model_validate(score.model_dump()))
                unchanged()
                serialized = entry.model_dump(mode="json")
                append_json(journal, {**serialized, "record_sha256": digest(serialized)})
                records[identifier] = entry
                publish()
                LOGGER.info("Rescore %d/%d: %s %s", len(records), len(cases), identifier, entry.outcome)
        finally:
            if client is not None:
                client.close()
        unchanged(full=True)
        return publish()
