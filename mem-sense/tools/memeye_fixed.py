"""Re-read paired MemEye open questions at a fixed image count. Dry-run by default."""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean

from multimodal_memory.adapters.openai import OpenAIAnswerGenerator, OpenAIClient, build_reader_messages
from multimodal_memory.evaluation.artifacts import digest, write_json
from multimodal_memory.evaluation.datasets import memeye
from multimodal_memory.evaluation.memeye_scoring import JUDGE_BANDS, judge_effective
from multimodal_memory.evaluation.models import EvaluationCase
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.models import Evidence, Observation
from multimodal_memory.runtime.config import Settings, load_settings
from multimodal_memory.runtime.retry import ServiceError

if __package__:
    from ._replay import add_arguments, check_paths, checkpoints, dispatch
    from .audit_runs import delivery, matched_settings, read_run, source_digests, validate_sources
    from .infinisense.reproduce import SEED, difference
else:
    from _replay import add_arguments, check_paths, checkpoints, dispatch
    from audit_runs import delivery, matched_settings, read_run, source_digests, validate_sources
    from infinisense.reproduce import SEED, difference


@dataclass(frozen=True)
class Reading:
    """The reader gets only the public query and evidence. The judge sees the reference."""

    case: EvaluationCase
    evidence: Evidence

    def fingerprint(self, settings: Settings) -> str:
        """Bind the rendered images, labels, text and question to this checkpoint."""
        return digest([self.case.id, build_reader_messages(self.case.query, self.evidence, settings)])


def context(turns: list[Observation]) -> tuple[str, tuple[str, ...]]:
    """Use the same bounded base text and legal citation list for both arms."""
    text, ids = "", []
    for turn in turns:
        header = f"[{turn.id}] {turn.timestamp} {turn.speaker} ({turn.session_id})\n"
        if len(text) + len(header) >= 6000:
            break
        text = (text + header + turn.text[:512] + "\n")[:6000]
        ids.append(turn.id)
    return text, tuple(ids)


def plan(
    cfg: Settings, data: Path, base: Path, full: Path, original: str | None = None,
) -> tuple[dict, dict[str, Reading], dict]:
    """Align the frozen base with the Locator suffix, then replace exactly as many tail IDs."""
    a, left = read_run(base, predictions=True)
    b, right = read_run(full, predictions=True)
    settings = matched_settings(a, b)
    if a["dataset"] != "memeye" or a["split"] != "open" or left.keys() != right.keys():
        raise ValueError("Expected paired open MemEye runs")
    fields = ("base_url", "reader_model", "reader_prompt_variant", "reader_image_binding",
              "reasoning_effort", "max_completion_tokens", "image_bytes", "image_max_edge")
    if any(getattr(settings, key) != getattr(cfg, key) for key in fields):
        raise ValueError("Reader configuration differs from the frozen runs")
    public, cases, layout, jobs = {}, {}, {}, {}
    changed = total = before = after = gained = lost = 0
    for sample in memeye.load_samples(data, "open"):
        source, hashes = source_digests(sample, data, original)
        if sample.id in public or cases.keys() & hashes.keys():
            raise ValueError("Repeated history or question")
        public[sample.id] = source
        cases.update(hashes)
        turns = {o.id: o for o in sorted(sample.observations, key=lambda o: (o.sequence, o.id))}
        frames = {m.id: (m, o.id) for o in turns.values() for m in o.media}
        if len(frames) != sum(len(o.media) for o in turns.values()):
            raise ValueError("Ambiguous frame IDs")
        for case in sample.cases:
            q = case.id
            if any(run[q]["status"] != "ok" or run[q]["sample_id"] != sample.id for run in (left, right)):
                raise ValueError("Missing or inconsistent reader trace")
            trace = left[q]["trace"]
            row = delivery(case, turns, right[q]["trace"], settings)
            if (trace["scope"] != case.query.scope.model_dump(mode="json")
                    or trace["strategy_version"] != a["settings"]["strategy_version"]
                    or "referent" in trace or "zoom" in trace or trace["image_ids"] != row["base"]):
                raise ValueError("Different pre-append evidence")
            original_ids, added = row["base"], row["selected"]
            k = len(added)
            if k > len(original_ids):
                raise ValueError("Cannot replace more images than the base contains")
            replacement = original_ids[:len(original_ids)-k] + added
            text, citations = context([turns[v] for v in trace["evidence_ids"]])
            pair = []
            for ids in (original_ids, replacement):
                evidence = Evidence(
                    text=text, citations=citations, images=tuple(frames[i][0] for i in ids),
                    image_sources={i: frames[i][1] for i in ids},
                )
                reading = Reading(case, evidence)
                key = digest([q, ids])
                jobs.setdefault(key, reading)
                pair.append(key)
            layout[q] = pair
            required = {image.id for v in case.evidence_ids for image in turns[v].media}
            if not required:
                raise ValueError("Expected a visual target for every open question")
            was, now = required.issubset(original_ids), required.issubset(replacement)
            before += was
            after += now
            gained += now and not was
            lost += was and not now
            total += len(original_ids)
            changed += k > 0
    validate_sources(a, public, cases)
    return layout, jobs, {
        "questions": len(layout), "changed": changed, "history_images_per_arm": total,
        "requests": len(jobs), "base_complete": before, "locator_complete": after,
        "gained": gained, "lost": lost, "coverage_points": 100 * (after-before) / len(layout),
    }


def read_result(folder: Path, key: str) -> float | None:
    """A missing file is pending. An explicit failed call scores zero in the full denominator."""
    path = folder / "read" / f"{key}.json"
    grade = folder / "score" / path.name
    if not path.is_file():
        if grade.exists():
            raise ValueError("Grade without a reader checkpoint")
        return None
    answer = json.loads(path.read_bytes())
    if answer["key"] != key or type(answer["ok"]) is not bool:
        raise ValueError("Wrong reader checkpoint")
    if not answer["ok"]:
        if grade.exists():
            raise ValueError("Grade for a failed answer")
        return None
    if not isinstance(answer["prediction"], str) or not answer["prediction"].strip():
        raise ValueError("Blank reader answer")
    if not grade.is_file():
        return None
    result = json.loads(grade.read_bytes())
    if result["key"] != digest([key, answer["prediction"]]) or type(result["ok"]) is not bool:
        raise ValueError("Wrong scoring checkpoint")
    if not result["ok"]:
        return None
    if (type(result["raw"]) not in (int, float) or result["raw"] not in JUDGE_BANDS
            or type(result["score"]) not in (int, float) or result["score"] != judge_effective(result["raw"])):
        raise ValueError("Inconsistent MemEye grade")
    return result["score"]


def summarize(layout: dict, scores: dict[str, float | None]) -> dict:
    """Pair by question, count failed attempts separately and report absolute point differences."""
    keys = sorted(layout)
    pairs = [[scores[k] for k in layout[q]] for q in keys]
    complete = [b - a for a, b in pairs if a is not None and b is not None]
    histories = [q.partition("/")[0] for q in keys]
    return {
        "failed": [column.count(None) for column in zip(*pairs, strict=True)],
        "j_pct": [100 * mean(v or 0 for v in column) for column in zip(*pairs, strict=True)],
        "valid_pairs": len(complete),
        "valid_pair_points": 100 * mean(complete) if complete else None,
        "locator_minus_base": difference([(b or 0)-(a or 0) for a, b in pairs], histories=histories),
    }


def run(
    cfg: Settings, data: Path, base: Path, full: Path, output: Path, *,
    original: str | None = None, execute: bool = False, workers: int = 4,
) -> dict:
    """Freeze inputs, answer each distinct list once, then score against its private reference."""
    if not 1 <= workers <= min(cfg.reader_concurrency, cfg.judge_concurrency):
        raise ValueError("Invalid worker count")
    check_paths(output, data, base, full)
    layout, jobs, report = plan(cfg, data.resolve(), base, full, original)
    fingerprints = {key: item.fingerprint(cfg) for key, item in jobs.items()}
    rubric = Path(memeye.__file__).with_name("memeye.txt").read_text(encoding="utf-8")
    manifest = {
        "layout": digest(layout), "reader": digest(fingerprints),
        "scoring": digest([rubric, {k: item.case.answer for k, item in jobs.items()}]),
        "settings": digest(cfg.model_dump(mode="json")),
    }
    with checkpoints(output, manifest, execute):
        scores = {key: read_result(output, key) for key in jobs}
        pending = [key for key, value in scores.items() if value is None
                   and not (output / "score" / f"{key}.json").exists()
                   and not failed_read(output, key)]
        if execute and pending:
            client = OpenAIClient(cfg)
            reader, judge = OpenAIAnswerGenerator(client), OfficialQAScorer(client)

            def evaluate(key: str) -> None:
                item = jobs[key]
                read = output / "read" / f"{key}.json"
                score = output / "score" / read.name
                if read.exists():
                    prediction = json.loads(read.read_bytes())["prediction"]
                else:
                    if item.fingerprint(cfg) != fingerprints[key]:
                        raise ValueError("Changed reader input during replay")
                    try:
                        prediction = reader.answer(item.case.query, item.evidence).text
                    except ServiceError as exc:
                        if exc.details and exc.details.category in ("authentication", "invalid_request"):
                            raise
                        write_json(read, {"key": key, "ok": False})
                        return
                    write_json(read, {"key": key, "ok": True, "prediction": prediction})
                identity = digest([key, prediction])
                try:
                    grade = judge.score("memeye", item.case, prediction)
                except ServiceError as exc:
                    if exc.details and exc.details.category in ("authentication", "invalid_request"):
                        raise
                    write_json(score, {"key": identity, "ok": False})
                    return
                write_json(score, {"key": identity, "ok": True, "score": grade.score, "raw": grade.raw_score})

            try:
                Random(SEED).shuffle(pending)
                dispatch(evaluate, pending, workers)
            finally:
                client.close()
            scores.update({key: read_result(output, key) for key in pending})
            pending.clear()
        report.update(pending=len(pending), judge=cfg.judge_model)
        if not pending:
            report.update(summarize(layout, scores))
    return report


def failed_read(folder: Path, key: str) -> bool:
    """A recorded failure is a completed attempt."""
    path = folder / "read" / f"{key}.json"
    return path.is_file() and json.loads(path.read_bytes())["ok"] is False


def main() -> None:
    """Print aggregate coverage and, after execution, the separate paired answer contrast."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        report = run(load_settings(args.config), args.data, args.base, args.full, args.output,
                     original=args.original_data, execute=args.execute, workers=args.workers)
    except (KeyError, OSError, TypeError, ValueError, ServiceError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
