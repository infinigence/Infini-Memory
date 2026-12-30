"""Verify and register the full-context baseline and its comparison run in experiments/index.json.

Idempotent; same locking convention as tools/register_mem0_f1.py (flock on .index.lock, temp file,
os.replace).

  python tools/register_fullctx.py <fullctx-run-dir> <comparison-run-dir> [--write]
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
from memvenus.locomo import load_locomo  # noqa: E402

PAPER = Path("experiments")
LOCOMO = Path("data/locomo10.json")


def rel(p: Path) -> str:
    s = str(p.resolve())
    root = str(PAPER.resolve()) + "/"
    return s[len(root):] if s.startswith(root) else s


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> int:
    full, comp = Path(sys.argv[1]), Path(sys.argv[2])
    qa = {q.key: q for c in load_locomo(LOCOMO) for q in c.qa}
    want = {k for k, q in qa.items() if q.category == 1}
    problems = []
    ans = read_jsonl(full / "answers.lightmem_full.jsonl")
    keys = [r["key"] for r in ans]
    if len(keys) != len(set(keys)) or set(keys) != want:
        problems.append(f"{len(keys)} answers, {len(set(keys))} unique, equal to category-1 keys: {set(keys) == want}")
    f1 = {r["key"]: locomo_f1.official_score(r["prediction"], qa[r["key"]].answer_raw, 1) for r in ans}
    stored = {r["key"]: r["f1"] for r in read_jsonl(comp / "scores.lightmem_full.jsonl")}
    if any(abs(f1[k] - stored.get(k, -1)) > 1e-12 for k in f1):
        problems.append("stored scores differ from recomputation")
    usage = Counter()
    for r in read_jsonl(full / "usage.jsonl"):
        if not r.get("cached"):
            usage["calls"] += 1
            usage["prompt_tokens"] += r.get("prompt_tokens") or 0
            usage["completion_tokens"] += r.get("completion_tokens") or 0
    rate_limits = len(read_jsonl(full / "rate_limits.jsonl")) if (full / "rate_limits.jsonl").exists() else 0
    mean = sum(f1.values()) / len(f1)
    print(json.dumps({"f1_pct": round(100 * mean, 2), "usage": usage, "rate_limit_events": rate_limits,
                      "problems": problems}, indent=1))
    if problems:
        return 2
    now = datetime.now(timezone.utc).isoformat()
    entries = [
        {"run_id": full.name, "kind": "baseline", "status": "verified", "include_in_comparison": True,
         "path": rel(full), "method": "Full conversation in LightMem's frozen answer prompt "
                                     "(retrieved memories replaced by all sessions; instructions, question and request unchanged)",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [1],
         "expected_questions": 282, "metric": "locomo_official_f1", "f1": mean, "f1_pct": round(100 * mean, 2),
         "protocol_id": "fullctx_lightmemprompt_locomo_multihop_qwenplus_official_f1_v1",
         "host_prompts_run": "lightmem_locomo_qwenplus_multihop_prompts",
         "api_tokens": dict(usage), "rate_limit_events": rate_limits, "registered_at": now,
         "verification": {"checks": ["282 unique keys = LoCoMo category-1 keys",
                                     "official F1 recomputed per question = stored scores"], "passed": True}},
        {"run_id": comp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False,
         "path": rel(comp), "method": "Paired official-F1 comparison: LightMem saved / rerun / full context / + memvenus v0",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1], "metric": "locomo_official_f1",
         "sources": (comp / "sources.txt").read_text(encoding="utf-8").splitlines(),
         "report": (comp / "compare_vs_lightmem.md").read_text(encoding="utf-8") + "\n" +
                   (comp / "compare_memvenus_vs_fullctx.md").read_text(encoding="utf-8"),
         "cost_per_question": (comp / "cost_per_question.md").read_text(encoding="utf-8"), "registered_at": now},
    ]
    if "--write" not in sys.argv:
        print("dry run; pass --write to register")
        return 0
    index = PAPER / "experiments/index.json"
    with (index.parent / ".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(index.read_text(encoding="utf-8"))
        have = {e["run_id"] for e in data["experiments"]}
        added = [e for e in entries if e["run_id"] not in have]
        data["experiments"].extend(added)
        data["updated_at"] = now
        temp = index.with_name("index.fullctx.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
