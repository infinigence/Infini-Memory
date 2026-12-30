"""Verify the LightMem + ledger v0 runs and register them in experiments/index.json (idempotent).

Uses the same locking convention as tools/register_mem0_f1.py: exclusive flock on
experiments/.index.lock, write to a temp file, os.replace. Existing run_ids are left untouched.

  python tools/register_memvenus_runs.py            # dry run: verify and print the entries
  python tools/register_memvenus_runs.py --write    # also append them to the index
"""
import fcntl
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memvenus import locomo_f1  # noqa: E402
from memvenus.locomo import load_locomo, sha256_file  # noqa: E402
from memvenus.store import EntryStore  # noqa: E402

PAPER = Path("experiments")
COMP = PAPER / "experiments/components/ledger_v0/locomo/qwen-plus-2025-12-01"
EXCL = PAPER / "experiments/excluded"
LOCOMO = Path("data/locomo10.json")
BUILD = COMP / "ledgerv0_locomo_qwenplus_build_20261113_013851"
ANSWER = COMP / "ledgerv0_locomo_qwenplus_lightmemledger_20261113_013851"
HOST = COMP / "ledgerv0_locomo_qwenplus_lightmemhost_multihop_20261112_172156"
PROMPTS = COMP / "lightmem_locomo_qwenplus_multihop_prompts_20261112_165310"
LIGHTMEM_BASELINE = "lightmem_qwenplus_512_07_full_20261111_173700"


def rel(p: Path) -> str:
    return str(p.resolve()).replace("/root/wyx-paper-storage/", "").replace(str(PAPER) + "/", "")


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def usage(p: Path) -> dict:
    out = Counter()
    for r in read_jsonl(p):
        if r.get("cached"):
            continue
        out["calls"] += 1
        out["prompt_tokens"] += r.get("prompt_tokens") or 0
        out["completion_tokens"] += r.get("completion_tokens") or 0
        if r.get("finish_reason") == "length":
            out["truncated_calls"] += 1
    out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return dict(out)


def verify() -> tuple[dict, list[str]]:
    problems: list[str] = []
    convs = load_locomo(LOCOMO)
    qa = {q.key: q for c in convs for q in c.qa}
    want = {k for k, q in qa.items() if q.category == 1}
    # ledgers: every session of every conversation, as recorded by session_done ops
    done = {c.sample_id: sum(1 for op in EntryStore.read_ops(BUILD / "ledgers" / c.sample_id / "ops.jsonl")[0]
                             if op.get("op") == "session_done") for c in convs}
    expected = {c.sample_id: len(c.sessions) for c in convs}
    if done != expected:
        problems.append(f"incomplete ledgers: {done} vs {expected}")
    stats = Counter()
    for c in convs:
        led = EntryStore.load(BUILD / "ledgers" / c.sample_id / "ops.jsonl", c.sample_id)
        stats["records"] += len(led.records)
        stats["entities"] += len(led.entities)
        for st in led.sessions_done.values():
            for k in ("windows", "truncated_calls", "loop_records_cut", "reextracted_turns"):
                stats[k] += st.get(k, 0)
    f1 = {}
    for tag in ("lightmem_saved", "lightmem", "lightmem_ledger"):
        ans = read_jsonl(ANSWER / f"answers.{tag}.jsonl")
        keys = [r["key"] for r in ans]
        if len(keys) != len(set(keys)) or set(keys) != want:
            problems.append(f"{tag}: {len(keys)} answers, {len(set(keys))} unique, match={set(keys) == want}")
        scores = {r["key"]: r["f1"] for r in read_jsonl(ANSWER / f"scores.{tag}.jsonl")}
        recomputed = {r["key"]: locomo_f1.official_score(r["prediction"], qa[r["key"]].answer_raw, 1) for r in ans}
        diff = [k for k in recomputed if abs(recomputed[k] - scores.get(k, -1)) > 1e-12]
        if diff:
            problems.append(f"{tag}: {len(diff)} stored scores differ from recomputation")
        f1[tag] = sum(recomputed.values()) / len(recomputed)
    for tag in ("lightmem_saved", "lightmem"):
        if sha256_file(ANSWER / f"answers.{tag}.jsonl") != sha256_file(HOST / f"answers.{tag}.jsonl"):
            problems.append(f"{tag}: answer file differs from its source run {HOST.name}")
    return {"ledger_sessions": sum(done.values()), "ledger_stats": dict(stats), "f1": f1}, problems


def entries(v: dict) -> list[dict]:
    now = datetime.now(timezone.utc).isoformat()
    build_u, answer_u, host_u = usage(BUILD / "usage.jsonl"), usage(ANSWER / "usage.jsonl"), usage(HOST / "usage.jsonl")
    compare = (ANSWER / "compare.md").read_text(encoding="utf-8")
    common = {"dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "registered_at": now}
    out = [
        {**common, "run_id": ANSWER.name, "kind": "component", "status": "verified", "include_in_comparison": True,
         "path": rel(ANSWER), "method": "LightMem + alignment ledger v0 (plug-in view in LightMem's frozen answer prompt)",
         "categories": [1], "expected_questions": 282, "metric": "locomo_official_f1",
         "f1": v["f1"]["lightmem_ledger"], "f1_pct": round(100 * v["f1"]["lightmem_ledger"], 2),
         "protocol_id": "ledgerv0_lightmem_locomo_multihop_qwenplus_official_f1_v1",
         "build_source_run": BUILD.name, "host_baseline_run": LIGHTMEM_BASELINE, "memory_build_reused": True,
         "supplementary_metrics": {"lightmem_saved_f1_pct": round(100 * v["f1"]["lightmem_saved"], 2),
                                   "lightmem_rerun_f1_pct": round(100 * v["f1"]["lightmem"], 2),
                                   "paired_comparison": "compare.md (paired bootstrap; conv-50 = development conversation)"},
         "incremental_api_tokens": {"ledger_build": build_u, "ledger_read_and_answer": answer_u},
         "notes": ["conv-50 was inspected during development; report held-out (9 conversations) alongside all.",
                   "MemVenus design was informed by error analysis of LightMem's answers on these 282 questions.",
                   "No same-budget control yet; the read path uses ~48k tokens per question."],
         "report": compare, "verification": {"checks": ["282 unique keys = LoCoMo category-1 keys for each answer set",
                                                         "official F1 recomputed per question = stored scores",
                                                         "baseline answer files identical to their source run",
                                                         "ledgers cover 272/272 sessions"], "passed": True,
                                              "ledger": v["ledger_stats"]}},
        {**common, "run_id": BUILD.name, "kind": "component_build", "status": "complete", "include_in_comparison": False,
         "path": rel(BUILD), "method": "alignment ledger v0 build (windowed extraction + alignment)",
         "sessions": v["ledger_sessions"], "api_tokens": build_u, "ledger": v["ledger_stats"]},
        {**common, "run_id": HOST.name, "kind": "component_control", "status": "complete", "include_in_comparison": False,
         "path": rel(HOST), "method": "LightMem saved answers, same-request rerun, and relaxed answer-length sensitivity",
         "categories": [1], "metric": "locomo_official_f1", "api_tokens": host_u,
         "supplementary_metrics": {"lightmem_saved_f1_pct": 44.36, "lightmem_rerun_f1_pct": 44.59,
                                   "lightmem_relaxed_f1_pct": 34.33}},
        {**common, "run_id": PROMPTS.name, "kind": "preparation", "status": "complete", "include_in_comparison": False,
         "path": rel(PROMPTS), "method": "LightMem frozen multi-hop answer prompts rebuilt without API calls (hash-checked)"},
    ]
    for d in sorted(EXCL.glob("ledgerv0_*")) + sorted(EXCL.glob("ledgerv0_locomo_qwenplus_lightmemledger_*")):
        if any(e["run_id"] == d.name for e in out):
            continue
        reason = (d / "EXCLUDED_REASON.txt").read_text(encoding="utf-8").strip() if (d / "EXCLUDED_REASON.txt").exists() else ""
        est = json.loads((d / "unlogged_usage_estimate.json").read_text()) if (d / "unlogged_usage_estimate.json").exists() else None
        out.append({**common, "run_id": d.name, "kind": "excluded", "status": "excluded", "include_in_comparison": False,
                    "path": rel(d), "method": "alignment ledger v0", "reason": reason,
                    "api_tokens_logged": usage(d / "usage.jsonl") if (d / "usage.jsonl").exists() else None,
                    "api_tokens_unlogged_estimate": est})
    return out


def main() -> int:
    v, problems = verify()
    print(json.dumps({k: v[k] for k in ("ledger_sessions", "f1")}, indent=1))
    if problems:
        print("VERIFICATION FAILED:", *problems, sep="\n  ")
        return 2
    new = entries(v)
    for e in new:
        print(e["run_id"], e["kind"], e["status"], e.get("f1_pct", ""))
    if "--write" not in sys.argv:
        print("dry run; pass --write to register")
        return 0
    index = PAPER / "experiments/index.json"
    with (index.parent / ".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(index.read_text(encoding="utf-8"))
        have = {e["run_id"] for e in data["experiments"]}
        added = [e for e in new if e["run_id"] not in have]
        data["experiments"].extend(added)
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        temp = index.with_name("index.ledgerv0.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(new) - len(added)} already present)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
