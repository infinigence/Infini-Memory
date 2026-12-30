"""Verify the Kev-selector run and its comparison run and register them in experiments/index.json (idempotent).

Checks and helpers come from tools/register_compact_runs.py; same locking convention.

  python tools/register_kev_select.py <out-prefix> [--flat] [--write]

--flat registers the view A/B of tools/run_kev_flat.sh (same Kev selection, flat view) instead.
"""
import fcntl
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from register_compact_runs import (PAPER, PROTOCOL, V0_RUNS, check_answers, check_copies, coverage,  # noqa: E402
                                   paired, read_jsonl, rel, tokens)

BUILD = PAPER / "experiments/ablations/ledger_v0/locomo/qwen-plus-2025-12-01/ledgerv0_locomo_qwenplus_compactbuild_20261113_084959"
PILOT = PAPER / "experiments/diagnostics/ledger_v0/kev_select_20261117"


def main() -> int:
    out = Path(sys.argv[1])
    flat = "--flat" in sys.argv
    run, cmp = Path(f"{out}_ledger"), Path(f"{out}_compare")
    tag, ref = ("ledger_kev_flat", "ledger_kev") if flat else ("ledger_kev", "ledger_compactbuild")
    reports = ("compare_flat_vs_grouped.md" if flat else "compare_kev_vs_current.md", "compare_all.md",
               "strict_item_set_f1.md")
    flat_notes = ["Flat-view A/B: the selected entries and verdicts are identical to the grouped-view run for "
                  "282/282 questions (6 differ only in a stored Kev probability of a duplicate entry text)."]
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []
    f1 = check_answers(run, "lightmem_ledger", problems)
    check_copies(cmp, problems)
    kev_rows = read_jsonl(run / "usage_kev.jsonl")
    kev_paid = [r for r in kev_rows if not r.get("cached")]
    manifests = sorted(run.glob("manifest.answer.*.json"))
    kev_server = json.loads(manifests[-1].read_text(encoding="utf-8")).get("kev_server") if manifests else None
    entries = [
        {"run_id": run.name, "kind": "ablation", "status": "verified", "include_in_comparison": True, "path": rel(run),
         "method": "LightMem + ledger on the compact build, compact reader with Kev-0.8B (local decision model) as the "
                   "per-entry selector instead of qwen-plus"
                   + (", flat view (same selection as the grouped-view run, Kev answers from its cache)" if flat else ""),
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [1],
         "expected_questions": 282, "metric": "locomo_official_f1", "f1": f1, "f1_pct": round(100 * f1, 2),
         "protocol_id": PROTOCOL, "build_source_run": BUILD.name, "paired_with": V0_RUNS["memvenus"].name,
         "read_settings": json.loads((run / "read_settings.json").read_text(encoding="utf-8")),
         "kev_server": kev_server, "evidence_coverage": coverage(run, "lightmem_ledger"),
         "incremental_api_tokens": tokens(run),
         "kev_usage": {"calls": len(kev_paid), "input_tokens": sum(r.get("input_tokens") or 0 for r in kev_paid),
                       "cached_calls": len(kev_rows) - len(kev_paid), "device": "one H20 (local, no API cost)"},
         "supplementary_metrics": {f"vs_{ref}": paired(cmp, ref, tag),
                                   "vs_lightmem_saved": paired(cmp, "lightmem_saved", tag),
                                   "strict_item_set_f1": (cmp / "strict_item_set_f1.md").read_text(encoding="utf-8")},
         "comparison_run": cmp.name, "pilot": rel(PILOT / "pilot_kevselect_ledger"),
         "notes": (flat_notes if flat else []) + [
                   "Selection sizes mirror qwen-plus's average (12% of the scope, 35% of it 'yes'); not tuned on gold.",
                   "Kev prompt = variant A2 of tools/kev_relevance.py, chosen on a 27-question pilot.",
                   "Offline replays of the v0 and compact runs with this code were identical (282/282).",
                   "conv-50 was inspected during development; report held-out (9 conversations) alongside all."],
         "registered_at": now,
         "verification": {"checks": ["282 unique category-1 keys", "official F1 recomputed = stored scores"],
                          "passed": True}},
        {"run_id": cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False, "path": rel(cmp),
         "method": "Paired official-F1 and strict item-set F1 comparison: "
                   + ("Kev selector, flat vs grouped view" if flat else "Kev selector vs the compact scheme and earlier arms"),
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1], "metric": "locomo_official_f1",
         "sources": (cmp / "sources.txt").read_text(encoding="utf-8").splitlines(),
         "report": "\n\n".join((cmp / r).read_text(encoding="utf-8") for r in reports),
         "tokens_per_question": (cmp / "tokens_per_question.md").read_text(encoding="utf-8"), "registered_at": now,
         "verification": {"checks": ["copied answer sets identical to their sources"], "passed": True}},
    ]
    print(json.dumps({"f1_pct": round(100 * f1, 2), "kev_calls": len(kev_paid), "problems": problems}, indent=1))
    if problems:
        print("VERIFICATION FAILED")
        return 2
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
        temp = index.with_name("index.kev.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
