"""Verify the same-budget plain-fact control run and register it in experiments/index.json (idempotent).

Same locking convention as tools/register_memvenus_runs.py.

  python tools/register_plainfacts_control.py <control-run-dir> [--write]
"""
import fcntl
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memvenus import locomo_f1  # noqa: E402
from memvenus.locomo import load_locomo  # noqa: E402

PAPER = Path("experiments")
COMP = PAPER / "experiments/components/ledger_v0/locomo/qwen-plus-2025-12-01"
BUILD = COMP / "ledgerv0_locomo_qwenplus_build_20261113_013851"
MEMVENUS_ANS = COMP / "ledgerv0_locomo_qwenplus_lightmemledger_20261113_013851"


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    run = Path(sys.argv[1]).resolve()
    qa = {q.key: q for c in load_locomo("data/locomo10.json") for q in c.qa}
    want = {k for k, q in qa.items() if q.category == 1}
    problems, f1 = [], {}
    for tag in ("lightmem_saved", "lightmem", "lightmem_plainfacts", "lightmem_ledger"):
        ans = read_jsonl(run / f"answers.{tag}.jsonl")
        keys = [r["key"] for r in ans]
        if len(keys) != len(set(keys)) or set(keys) != want:
            problems.append(f"{tag}: {len(keys)} answers, {len(set(keys))} unique")
        stored = {r["key"]: r["f1"] for r in read_jsonl(run / f"scores.{tag}.jsonl")}
        rec = {r["key"]: locomo_f1.official_score(r["prediction"], qa[r["key"]].answer_raw, 1) for r in ans}
        if any(abs(rec[k] - stored.get(k, -1)) > 1e-12 for k in rec):
            problems.append(f"{tag}: stored scores differ from recomputation")
        f1[tag] = sum(rec.values()) / len(rec)
    for tag in ("lightmem_saved", "lightmem", "lightmem_ledger"):
        if sha(run / f"answers.{tag}.jsonl") != sha(MEMVENUS_ANS / f"answers.{tag}.jsonl"):
            problems.append(f"{tag}: copied answers differ from {MEMVENUS_ANS.name}")
    rows = [r for r in read_jsonl(run / "usage.jsonl")]
    paid = [r for r in rows if not r.get("cached")]
    tokens = {"calls": len(paid), "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in paid),
              "completion_tokens": sum(r.get("completion_tokens") or 0 for r in paid),
              "cached_calls": dict(Counter(r["stage"] for r in rows if r.get("cached")))}
    print(json.dumps({"f1_pct": {k: round(100 * v, 2) for k, v in f1.items()}, "tokens": tokens}, indent=1))
    if problems:
        print("VERIFICATION FAILED:", *problems, sep="\n  ")
        return 2
    entry = {
        "run_id": run.name, "kind": "component_control", "status": "verified", "include_in_comparison": True,
        "path": str(run).replace("/root/wyx-paper-storage/", "").replace(str(PAPER) + "/", ""),
        "method": "LightMem + plain-fact notes (same-budget control for the alignment ledger)",
        "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [1],
        "expected_questions": 282, "metric": "locomo_official_f1",
        "f1": f1["lightmem_plainfacts"], "f1_pct": round(100 * f1["lightmem_plainfacts"], 2),
        "protocol_id": "ledgerv0_lightmem_locomo_multihop_qwenplus_official_f1_v1",
        "build_source_run": BUILD.name, "paired_with": MEMVENUS_ANS.name,
        "supplementary_metrics": {"lightmem_ledger_f1_pct": round(100 * f1["lightmem_ledger"], 2),
                                  "lightmem_saved_f1_pct": round(100 * f1["lightmem_saved"], 2),
                                  "comparisons": ["compare.md", "compare_ledger_vs_control.md"]},
        "incremental_api_tokens": tokens,
        "notes": ["Facts = the ledger build's own extraction (per-window audit files), flattened to dated sentences:",
                  "no alignment, no structured fields, no grouping or code counting.",
                  "Same question parse (cached responses of the ledger arm), same per-entry selection, view size and",
                  "quoting; inserted at the same place in LightMem's frozen prompt.",
                  "Result: ledger - control = -0.71 F1, 95% CI [-3.52, +2.09] (held-out -0.84 [-3.78, +2.09])."],
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "verification": {"checks": ["282 unique category-1 keys per answer set", "official F1 recomputed = stored",
                                    "copied answer sets identical to their source run"], "passed": True},
    }
    if "--write" not in sys.argv:
        print("dry run; pass --write to register")
        return 0
    index = PAPER / "experiments/index.json"
    with (index.parent / ".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(index.read_text(encoding="utf-8"))
        if any(e["run_id"] == entry["run_id"] for e in data["experiments"]):
            print("already registered")
            return 0
        data["experiments"].append(entry)
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        temp = index.with_name("index.plainfacts.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print("registered", entry["run_id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
