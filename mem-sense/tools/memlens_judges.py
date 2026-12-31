"""Grade frozen MEMLENS 32K answers with the published prompt. Dry-run by default."""

import argparse
import json
import logging
import os
import re
from collections import Counter
from pathlib import Path
from random import Random

from openai import APIError, OpenAI

from multimodal_memory.adapters.openai import _failure_details
from multimodal_memory.evaluation.artifacts import digest, write_json
from multimodal_memory.evaluation.datasets import memlens
from multimodal_memory.evaluation.memlens_scoring import judge_prompt, prepare_memlens_prediction
from multimodal_memory.runtime.concurrency import AdaptiveConcurrency
from multimodal_memory.runtime.config import Settings, load_settings
from multimodal_memory.runtime.retry import ServiceError, call_with_retry

if __package__:
    from ._replay import add_arguments, check_paths, checkpoints, dispatch
    from .audit_runs import matched_settings, read_run, source_digests, validate_sources
    from .infinisense.reproduce import SEED, difference
else:
    from _replay import add_arguments, check_paths, checkpoints, dispatch
    from audit_runs import matched_settings, read_run, source_digests, validate_sources
    from infinisense.reproduce import SEED, difference

MODELS = ("gpt-5.5", "qwen4-max", "qwen3-vl-plus")
DASH_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
REVISION = "77f3ab9a52fa2d6a17978e2dffe80438a4ecced2"


def options(model: str, prompt: str) -> dict:
    """Match the paper's text-only grader and decoding parameters."""
    if model not in MODELS:
        raise ValueError("Unknown MEMLENS judge")
    reasoning = ({"reasoning_effort": "none"} if model == "gpt-5.5"
                 else {"extra_body": {"enable_thinking": False}})
    limit = "max_tokens" if model == "qwen3-vl-plus" else "max_completion_tokens"
    return {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, limit: 256, **reasoning}


def decision(text: str) -> tuple[int, str]:
    """Apply the upstream parser in priority order, retaining the fallback category."""
    for name, pattern, flags in (
        ("json", r'"answer_score"\s*:\s*(\d+)', 0),
        ("prose", r'deserves\s+(\d+)\s+point', re.IGNORECASE),
        ("score", r'\[Score\]\s*:\s*(\d+)', 0),
    ):
        match = re.search(pattern, text, flags)
        if match:
            return min(int(match[1]), 1), name
    return 0, "default"


def panel(
    data: Path, base: Path, full: Path, model: str, original: str | None = None,
) -> tuple[dict[str, list[str | None]], dict[str, dict]]:
    """One rating per distinct request within a question. Empty answers count as zero."""
    a, left = read_run(base, predictions=True)
    b, right = read_run(full, predictions=True)
    matched_settings(a, b)
    if a["dataset"] != "memlens" or a["split"] != "32k" or left.keys() != right.keys():
        raise ValueError("Use paired MEMLENS 32k runs")
    public, cases, layout, jobs = {}, {}, {}, {}
    for sample in memlens.load_samples(data, "32k"):
        case, = sample.cases
        q = case.id
        source, hashes = source_digests(sample, data, original)
        public[sample.id] = source
        cases.update(hashes)
        pair = []
        for record in (left[q], right[q]):
            if record["sample_id"] != sample.id or not isinstance(record["prediction"], str):
                raise ValueError("Invalid prediction")
            text, too_long = prepare_memlens_prediction(record["prediction"])
            if record["status"] == "service_error" or not text or too_long:
                pair.append(None)
                continue
            request = options(model, judge_prompt(case, text, public=True))
            key = digest([q, digest(request)])
            jobs.setdefault(key, request)
            pair.append(key)
        layout[q] = pair
    validate_sources(a, public, cases)
    return layout, jobs


def grade(client: OpenAI, controller: AdaptiveConcurrency, payload: dict) -> dict:
    """Record the verdict and parser, without storing questions, answers or rationales."""
    def send() -> dict:
        try:
            result = client.chat.completions.create(**payload)
        except APIError as exc:
            detail = _failure_details(exc)
            transient = detail.category in {"transport", "server_error", "rate_limit"}
            raise ServiceError("Judge failed", retryable=transient, congested=transient, details=detail) from None
        if not result.choices:
            raise ServiceError("Missing judge response")
        choice = result.choices[0]
        if choice.finish_reason not in ("stop", "length") or getattr(choice.message, "refusal", None):
            raise ServiceError("Judge returned no usable verdict")
        value, parser = decision(choice.message.content or "")
        return {"score": value, "parser": parser, "status": choice.finish_reason, "model": result.model}

    return call_with_retry(send, 3, controller)


def read_rating(folder: Path, key: str) -> dict:
    """Check the request key and the score domain before resuming a panel."""
    row = json.loads((folder / f"{key}.json").read_bytes())
    if (row["key"] != key or row["ok"] is not True or row["status"] not in ("stop", "length")
            or row["parser"] not in ("json", "prose", "score", "default")
            or type(row["score"]) is not int or row["score"] not in (0, 1)
            or (row["parser"] == "default" and row["score"] != 0)):
        raise ValueError("Invalid judge checkpoint")
    return row


def summarize(layout: dict[str, list[str | None]], ratings: dict[str, dict]) -> dict:
    """Use all questions in both denominators, including readers with no answer."""
    pairs = [[ratings[k]["score"] if k else 0 for k in layout[q]] for q in sorted(layout)]
    correct = dict(zip(("base", "full"), map(sum, zip(*pairs, strict=True)), strict=True))
    return {
        "correct": correct,
        "accuracy_pct": {name: 100 * n / len(pairs) for name, n in correct.items()},
        "paired_points": difference([b - a for a, b in pairs]),
        "parsers": Counter(r["parser"] for r in ratings.values()),
        "capped": sum(r["status"] == "length" for r in ratings.values()),
        "served_models": Counter(r["model"] for r in ratings.values()),
    }


def run(
    cfg: Settings, data: Path, base: Path, full: Path, output: Path, model: str, *,
    original: str | None = None, execute: bool = False, workers: int = 4,
) -> dict:
    """Preflight both sources before creating a client or sending any request."""
    if model not in MODELS or not 1 <= workers <= cfg.judge_concurrency:
        raise ValueError("Invalid model or worker count")
    check_paths(output, data, base, full)
    layout, jobs = panel(data.resolve(), base, full, model, original)
    dash = model == "qwen3-vl-plus"
    endpoint = DASH_URL if dash else cfg.base_url
    manifest = {"revision": REVISION, "layout": digest(layout), "jobs": digest(sorted(jobs)),
                "service": digest(endpoint), "model": model}
    report = {"questions": len(layout), "judge": model, "requests": len(jobs),
              "zero_without_call": [column.count(None) for column in zip(*layout.values(), strict=True)]}
    folder = output / "ratings"
    with checkpoints(output, manifest, execute):
        ratings = {k: read_rating(folder, k) for k in jobs if (folder / f"{k}.json").is_file()}
        missing = sorted(jobs.keys() - ratings.keys())
        if execute and missing:
            name = "DASHSCOPE_API_KEY" if dash else "OPENAI_API_KEY"
            key = os.getenv(name)
            if not key:
                raise ServiceError(f"{name} environment variable is missing")
            client = OpenAI(api_key=key, base_url=endpoint, timeout=cfg.timeout, max_retries=0)
            controller = AdaptiveConcurrency(cfg.judge_concurrency)

            def save(uid: str) -> None:
                result = grade(client, controller, jobs[uid])
                write_json(folder / f"{uid}.json", {"key": uid, "ok": True, **result})

            try:
                Random(SEED).shuffle(missing)
                dispatch(save, missing, workers)
            finally:
                client.close()
            ratings.update({k: read_rating(folder, k) for k in missing})
        report["pending"] = len(jobs) - len(ratings)
        if not report["pending"]:
            report.update(summarize(layout, ratings))
    return report


def main() -> None:
    """Run one judge at a time with its own checkpoint directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--judge", choices=MODELS, required=True)
    args = parser.parse_args()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        report = run(load_settings(args.config), args.data, args.base, args.full, args.output, args.judge,
                     original=args.original_data, execute=args.execute, workers=args.workers)
    except (KeyError, OSError, TypeError, ValueError, ServiceError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
