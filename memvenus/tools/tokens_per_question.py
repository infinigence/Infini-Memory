"""Tokens per question by arm: read + answer from each run's own usage ledger (cached calls excluded), plus
the build the arm reads, spread over the questions. No API calls.

The question parse is the same request in every arm; it is paid once (in --parse-run) and counted for
every arm, so arms that reused the cached parse responses are not shown as cheaper than they are.

  python tools/tokens_per_question.py --out tokens.md --parse-run <run> \
      --arm "name|run-dir|mode|build-dir" [--arm ...] [--questions 282]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def tokens(run: Path, mode: str | None = None, stages: set | None = None) -> Counter:
    t: Counter = Counter()
    for line in (run / "usage.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("cached") or (stages and r["stage"] not in stages):
            continue
        if mode and r["stage"] == "answer" and (r.get("meta") or {}).get("mode") != mode:
            continue  # other answer sets of the same run (e.g. the LightMem rerun)
        for k, v in (("in", r.get("prompt_tokens") or 0), ("out", r.get("completion_tokens") or 0)):
            t[k] += v
            t[r["stage"], k] += v
        t["calls"] += 1
    return t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--questions", type=int, default=282)
    ap.add_argument("--parse-run", required=True, help="the run that paid for the shared question parse")
    ap.add_argument("--arm", action="append", required=True, help="name|run-dir|mode|build-dir")
    a = ap.parse_args()
    n = a.questions
    parse = tokens(Path(a.parse_run), stages={"parse"})
    builds: dict[str, Counter] = {}
    lines = ["| arm | read + answer in / out | build in / out | total in / out | yuan / question* |",
             "|---|---|---|---|---|"]
    for spec in a.arm:
        name, run, mode, build = spec.split("|")
        t = tokens(Path(run), mode)
        rin = t["in"] - t["parse", "in"] + parse["in"]
        rout = t["out"] - t["parse", "out"] + parse["out"]
        b = builds.setdefault(build, tokens(Path(build)))
        tin, tout = (rin + b["in"]) / n, (rout + b["out"]) / n
        lines.append(f"| {name} | {rin / n:,.0f} / {rout / n:,.0f} | {b['in'] / n:,.0f} / {b['out'] / n:,.0f} | "
                     f"{tin:,.0f} / {tout:,.0f} | {(tin * 0.8 + tout * 2) / 1e6:.4f} |")
    lines += ["", f"Tokens per question ({n} questions); the build is spread over the questions. The question parse "
              f"is counted in every arm (paid once, in {Path(a.parse_run).name}). *At about 0.8 yuan per million "
              "input and 2 yuan per million output tokens.", "",
              "| build | calls | prompt tokens | completion tokens |", "|---|---|---|---|"]
    for build, b in builds.items():
        lines.append(f"| {Path(build).name} | {b['calls']} | {b['in']:,} | {b['out']:,} |")
    text = "\n".join(lines) + "\n"
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
