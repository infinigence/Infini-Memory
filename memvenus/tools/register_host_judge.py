"""gpt-5.5 judge of a host alone vs the host + component: summary by category and registration in
experiments/index.json (idempotent). No API calls.

  python tools/register_host_judge.py <judge-run> <compare-dir> --base rag --tag rag_memvenus \
      --plan-id B3 --protocol <id> --method "<one line>" [--write]

<judge-run>    run.py judge over answers.<base>.jsonl and answers.<tag>.jsonl (copies of the comparison's)
<compare-dir>  the official-F1 comparison of the same two arms

Every label is re-derived offline from the run's response cache with the run's judge settings (a request that is not
cached fails, so no API call can happen). Writes <judge-run>/judge_summary.md: accuracy by category, tag - base with
paired bootstrap CIs, all and held-out (excl. conv-50). No secrets are read. Back up index.json before --write.
"""
import argparse
import fcntl
import json
import os
import sys
import tomllib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from register_compact_runs import PAPER, QA, read_jsonl, rel, sha, tokens  # noqa: E402
from register_mem0_host import paired  # noqa: E402

from memvenus.cli import _bootstrap_ci  # noqa: E402
from memvenus.evaluate import JUDGE_PROMPT_SHA256, judge_answer  # noqa: E402
from memvenus.llm import ChatClient, EndpointConfig  # noqa: E402

CONFIG = PAPER / "configs/private/memvenus_v0_locomo_judge_gpt55.toml"
NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("compare")
    ap.add_argument("--base", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--plan-id", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    run, cmp = Path(a.run).resolve(), Path(a.compare).resolve()
    tags = (a.base, a.tag)
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    want = {k for k, q in QA.items() if q.category in NAMES}
    for t in tags:
        need(sha(run / f"answers.{t}.jsonl") == sha(cmp / f"answers.{t}.jsonl"), f"answers.{t}: not the comparison's")
    raw = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["judge"]
    ep = EndpointConfig.from_dict("judge", raw)
    need((ep.model, ep.temperature, ep.extra_body, ep.json_mode) == ("gpt-5.5", 0.0, {"reasoning_effort": "none"}, True),
         "judge config: not gpt-5.5 / temperature 0 / reasoning off / JSON mode")
    client = ChatClient(ep, cache_dir=run / "cache", offline=True)
    ans = {t: {r["key"]: r for r in read_jsonl(run / f"answers.{t}.jsonl")} for t in tags}
    lab: dict[str, dict[str, int]] = {}
    for t in tags:
        judged = read_jsonl(run / f"judged.{t}.jsonl")
        keys = [r["key"] for r in judged]
        need(len(keys) == len(set(keys)) and set(keys) == want == set(ans[t]), f"judged.{t}: not the 1540 keys")
        lab[t] = {}
        for r in judged:
            k = r["key"]
            need(r["prediction"] == ans[t][k]["prediction"], f"judged.{t} {k}: prediction differs from the answers")
            need(r["judge"]["model"] == "gpt-5.5" and r["judge"]["prompt_sha256"] == JUDGE_PROMPT_SHA256,
                 f"judged.{t} {k}: judge model or prompt hash")
            try:
                again = judge_answer(client, QA[k].question, QA[k].answer_raw, r["prediction"])
            except Exception as e:  # noqa: BLE001  (offline: a missing cache entry raises)
                problems.append(f"judged.{t} {k}: not re-derivable from the cache ({type(e).__name__})")
                continue
            need(again == r["judge"]["correct"], f"judged.{t} {k}: label differs from the cached response")
            lab[t][k] = r["judge"]["correct"]
    models = Counter(json.loads(p.read_text(encoding="utf-8")).get("response_model") for p in (run / "cache").glob("*/*.json"))
    need(set(models) <= {"gpt-5.5", "gpt-5.5-2026-04-24"}, f"endpoint returned other models: {dict(models)}")
    if problems:
        print(json.dumps({"problems": problems[:20], "n_problems": len(problems)}, indent=1))
        print("VERIFICATION FAILED")
        return 2

    keys = sorted(want)
    held = [k for k in keys if not k.startswith("conv-50#")]

    def cell(ks: list[str]) -> str:
        d = [lab[a.tag][k] - lab[a.base][k] for k in ks]
        lo, hi = _bootstrap_ci(d)
        return f"{100 * sum(d) / len(d):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] ({d.count(1)}/{d.count(-1)})"

    usage = tokens(run)
    out = [f"# gpt-5.5 judge: {a.base} vs {a.tag} (LoCoMo categories 1-4, {len(keys)} questions)", "",
           f"Judge gpt-5.5, temperature 0, reasoning off, LightMem/Mem0 rubric (prompt sha256 {JUDGE_PROMPT_SHA256[:16]}…). "
           "Accuracy in %; differences paired over the same questions, bootstrap 95% CI, (better/worse questions). "
           "Every label re-derived offline from the run's response cache.", ""]
    for title, pool in (("all", keys), ("held-out (excl. conv-50)", held)):
        out += [f"## {title}", "", f"| subset | n | {a.base} | {a.tag} | diff [95% CI] (better/worse) |",
                "|---|---|---|---|---|"]
        for name, ks in [(f"{c} {n}", [k for k in pool if QA[k].category == c]) for c, n in NAMES.items()] + [("all", pool)]:
            out.append(f"| {name} | {len(ks)} | " + " | ".join(f"{100 * sum(lab[t][k] for k in ks) / len(ks):.2f}" for t in tags)
                       + f" | {cell(ks)} |")
        out.append("")
    paid = usage["calls"]
    out += [f"Judge calls paid in this run: {paid:,} ({2 * len(keys) - paid:,} served from the cache seeded with earlier "
            f"judge runs), {usage['prompt_tokens']:,} prompt and {usage['completion_tokens']:,} completion tokens. "
            "Models reported by the endpoint (whole cache): " + ", ".join(f"{m} ({n})" for m, n in models.most_common()) + "."]
    summary = "\n".join(out)
    (run / "judge_summary.md").write_text(summary + "\n", encoding="utf-8", newline="\n")
    print(summary)

    by_cat = {n.replace("-", "_"): {
        "all": paired(lab[a.base], lab[a.tag], [k for k in keys if QA[k].category == c], a.base, a.tag),
        "held_out": paired(lab[a.base], lab[a.tag], [k for k in held if QA[k].category == c], a.base, a.tag)}
        for c, n in NAMES.items()}
    entry = {
        "run_id": run.name, "kind": "comparison", "status": "verified", "include_in_comparison": True, "path": rel(run),
        "experiment_plan_id": a.plan_id, "method": a.method, "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01",
        "judge_model": "gpt-5.5", "categories": [1, 2, 3, 4], "questions": len(keys), "metric": "llm_judge_accuracy",
        "protocol_id": a.protocol, "judge_accuracy_pct": {t: round(100 * sum(lab[t].values()) / len(keys), 2) for t in tags},
        "paired": {"all": paired(lab[a.base], lab[a.tag], keys, a.base, a.tag),
                   "held_out": paired(lab[a.base], lab[a.tag], held, a.base, a.tag)},
        "by_category": by_cat, "comparison_run": cmp.name, "judge_config": rel(CONFIG),
        "judge_prompt_sha256": JUDGE_PROMPT_SHA256, "incremental_api_tokens": usage, "response_models": dict(models),
        "sources": (run / "sources.txt").read_text(encoding="utf-8").splitlines() if (run / "sources.txt").exists() else [],
        "report": summary, "registered_at": now,
        "verification": {"checks": ["answers = the comparison's", "every label re-derived offline from the cache",
                                    "judge config gpt-5.5 / T=0 / reasoning off / JSON", "endpoint models gpt-5.5 only"],
                         "passed": True}}
    if not a.write:
        print("\ndry run; pass --write to register")
        return 0
    index = PAPER / "experiments/index.json"
    with (index.parent / ".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(index.read_text(encoding="utf-8"))
        if any(e["run_id"] == run.name for e in data["experiments"]):
            print("already registered")
            return 0
        data["experiments"].append(entry)
        data["updated_at"] = now
        temp = index.with_name("index.hostjudge.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print("registered 1 new entry")
    return 0


if __name__ == "__main__":
    sys.exit(main())
