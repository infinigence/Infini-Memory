"""Verify the token-reduction ablation runs and register them in experiments/index.json (idempotent).

Step 1: the compact reader on the v0 build (<step1>_ledger, <step1>_plainfacts, <step1>_compare).
Step 2: the compact build and the compact reader on it (<build>, <step2>_<arm>..., <step2>_compare).
Same locking convention as tools/register_memvenus_runs.py.

  python tools/register_compact_runs.py <step1-prefix> <compact-build-dir> <step2-prefix> [--write]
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
from memvenus.cli import _bootstrap_ci  # noqa: E402
from memvenus.locomo import load_locomo  # noqa: E402
from memvenus.store import EntryStore  # noqa: E402

PAPER = Path("experiments")
COMP = PAPER / "experiments/components/ledger_v0/locomo/qwen-plus-2025-12-01"
V0_BUILD = COMP / "ledgerv0_locomo_qwenplus_build_20261113_013851"
V0_RUNS = {"ledger": COMP / "ledgerv0_locomo_qwenplus_lightmemledger_20261113_013851",
           "plainfacts": COMP / "ledgerv0_locomo_qwenplus_lightmemplainfacts_20261113_081533"}
# offline checks of the compact code: v0 replays, token estimate, and a 3-session pilot build of conv-26
DIAG = PAPER / "experiments/diagnostics/ledger_v0/compact_20261113"
PROTOCOL = "ledgerv0_lightmem_locomo_multihop_qwenplus_official_f1_v1"
QA = {q.key: q for c in load_locomo("data/locomo10.json") for q in c.qa}
WANT = {k for k, q in QA.items() if q.category == 1}


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rel(p: Path) -> str:
    return str(p.resolve()).replace("/root/wyx-paper-storage/", "").replace(str(PAPER) + "/", "")


def tokens(run: Path) -> dict:
    rows = read_jsonl(run / "usage.jsonl")
    paid = [r for r in rows if not r.get("cached")]
    by = Counter()
    for r in paid:
        by[r["stage"]] += 1
    return {"calls": len(paid), "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in paid),
            "completion_tokens": sum(r.get("completion_tokens") or 0 for r in paid),
            "calls_by_stage": dict(by), "cached_calls": dict(Counter(r["stage"] for r in rows if r.get("cached")))}


def check_answers(run: Path, tag: str, problems: list[str]) -> float:
    ans = read_jsonl(run / f"answers.{tag}.jsonl")
    keys = [r["key"] for r in ans]
    if len(keys) != len(set(keys)) or set(keys) != WANT:
        problems.append(f"{run.name}/{tag}: {len(keys)} answers, {len(set(keys))} unique, = category-1 keys: {set(keys) == WANT}")
    stored = {r["key"]: r["f1"] for r in read_jsonl(run / f"scores.{tag}.jsonl")}
    rec = {r["key"]: locomo_f1.official_score(r["prediction"], QA[r["key"]].answer_raw, 1) for r in ans}
    if any(abs(rec[k] - stored.get(k, -1)) > 1e-12 for k in rec):
        problems.append(f"{run.name}/{tag}: stored scores differ from recomputation")
    return sum(rec.values()) / len(rec)


def check_copies(cmp: Path, problems: list[str]) -> None:
    for line in (cmp / "sources.txt").read_text(encoding="utf-8").splitlines():
        tag, digest, src = line.split(" ", 2)
        if sha(cmp / f"answers.{tag}.jsonl") != digest or sha(Path(src)) != digest:
            problems.append(f"{cmp.name}: answers.{tag}.jsonl differs from {src}")


def paired(cmp: Path, ref: str, tag: str) -> dict:
    """Paired official-F1 difference tag - ref (in points) with its bootstrap 95% CI, all and held-out."""
    a = {r["key"]: r["f1"] for r in read_jsonl(cmp / f"scores.{ref}.jsonl")}
    b = {r["key"]: r["f1"] for r in read_jsonl(cmp / f"scores.{tag}.jsonl")}
    out = {}
    for name, keys in (("all", sorted(a)), ("held_out", [k for k in sorted(a) if not k.startswith("conv-50#")])):
        d = [b[k] - a[k] for k in keys]
        lo, hi = _bootstrap_ci(d)
        out[name] = {"n": len(d), "diff": round(100 * sum(d) / len(d), 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)]}
    return out


def replay_identical(arm: str, problems: list[str]) -> str:
    """The v0 run replayed offline with the default (v0) reader settings of the new code."""
    tag = f"lightmem_{arm}"
    old = {r["key"]: r for r in read_jsonl(V0_RUNS[arm] / f"answers.{tag}.jsonl")}
    new = {r["key"]: r for r in read_jsonl(DIAG / f"v0_replay_{arm}" / f"answers.{tag}.jsonl")}
    same = sum(old[k]["prediction"] == r["prediction"] and old[k]["memvenus"]["view"] == r["memvenus"]["view"]
               for k, r in new.items() if k in old)
    if not len(old) == len(new) == same:
        problems.append(f"v0 replay of {arm}: {same} identical of {len(new)} replayed, {len(old)} in the v0 run")
    return f"default (v0) reader settings replay the v0 run offline: {same}/{len(old)} identical predictions and views"


def coverage(run: Path, tag: str) -> dict:
    rows = [r["memvenus"] for r in read_jsonl(run / f"answers.{tag}.jsonl")]
    out = {}
    for c in ("write_coverage", "select_coverage", "read_coverage"):
        vals = [r[c] for r in rows if r.get(c) is not None]
        out[c] = round(sum(vals) / len(vals), 4)
    return out


def main() -> int:
    step1, build, step2 = Path(sys.argv[1]), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []
    entries: list[dict] = []
    f1: dict[str, float] = {}

    def answer_entry(run: Path, arm: str, build_run: Path, method: str, compare: Path, notes: list[str],
                     own: str, refs: list[str], checks: list[str] = ()) -> dict:
        tag = f"lightmem_{arm}"
        f1[run.name] = check_answers(run, tag, problems)
        return {"run_id": run.name, "kind": "ablation", "status": "verified", "include_in_comparison": True,
                "path": rel(run), "method": method, "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01",
                "judge_model": None, "categories": [1], "expected_questions": 282, "metric": "locomo_official_f1",
                "f1": f1[run.name], "f1_pct": round(100 * f1[run.name], 2), "protocol_id": PROTOCOL,
                "build_source_run": build_run.name, "paired_with": V0_RUNS[arm].name,
                "read_settings": json.loads((run / "read_settings.json").read_text(encoding="utf-8")),
                "evidence_coverage": coverage(run, tag), "incremental_api_tokens": tokens(run),
                "supplementary_metrics": {f"vs_{ref}": paired(compare, ref, own) for ref in refs},
                "comparison_run": compare.name, "notes": notes, "registered_at": now,
                "verification": {"checks": ["282 unique category-1 keys", "official F1 recomputed = stored scores",
                                            *checks], "passed": True}}

    def compare_entry(cmp: Path, method: str, reports: list[str]) -> dict:
        check_copies(cmp, problems)
        return {"run_id": cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False,
                "path": rel(cmp), "method": method, "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01",
                "categories": [1], "metric": "locomo_official_f1",
                "sources": (cmp / "sources.txt").read_text(encoding="utf-8").splitlines(),
                "report": "\n\n".join((cmp / r).read_text(encoding="utf-8") for r in reports if (cmp / r).exists()),
                "tokens_per_question": (cmp / "tokens_per_question.md").read_text(encoding="utf-8"),
                "registered_at": now, "verification": {"checks": ["copied answer sets identical to their sources"],
                                                       "passed": True}}

    cmp1 = Path(f"{step1}_compare")
    for arm, name in (("ledger", "ledger v0"), ("plainfacts", "plain-fact notes")):
        entries.append(answer_entry(
            Path(f"{step1}_{arm}"), arm, V0_BUILD,
            f"LightMem + {name}, compact reader (read side only: short lines in size-based batches, numbered "
            "yes/maybe verdicts with a no-count check, code grouping by label, fewer quotes, each turn quoted once)",
            cmp1, ["Same build (v0) and same cached question parse as the v0 arm; only the reader settings differ.",
                   "conv-50 was inspected during development; report held-out (9 conversations) alongside all."],
            own=f"{arm}_compact", refs=[f"{arm}_v0"], checks=[replay_identical(arm, problems)]))
    entries.append(compare_entry(cmp1, "Paired official-F1 comparison: v0 reader vs compact reader, ledger and plain facts",
                                 ["compare_ledger.md", "compare_plainfacts.md", "compare_all.md"]))

    bs = json.loads((build / "build_settings.json").read_text(encoding="utf-8"))
    stats = Counter()
    for d in sorted(p for p in (build / "ledgers").iterdir() if p.is_dir()):
        led = EntryStore.load(d / "ops.jsonl", d.name)
        stats.update(records=len(led.records), entities=len(led.entities), sessions=len(led.sessions_done))
        for st in led.sessions_done.values():
            stats.update(windows=st.get("windows", 0), truncated_calls=st.get("truncated_calls", 0),
                         loop_records_cut=st.get("loop_records_cut", 0), reextracted_turns=st.get("reextracted_turns", 0),
                         align_calls=st.get("align_calls", 0))
    if stats["sessions"] != 272:
        problems.append(f"{build.name}: {stats['sessions']} of 272 sessions")
    entries.append({"run_id": build.name, "kind": "ablation_build", "status": "complete", "include_in_comparison": False,
                    "path": rel(build), "method": "ledger build, compact profile (short-key extraction without model "
                                                  "dates, 2,000-token cap, no alignment)",
                    "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "build_settings": bs,
                    "api_tokens": tokens(build), "ledger": dict(stats),
                    "pilot": {"path": rel(DIAG / "pilot_compactbuild_conv26"), "scope": "conv-26, sessions 1-3",
                              "api_tokens": tokens(DIAG / "pilot_compactbuild_conv26")},
                    "notes": ["About 95% of the truncated extraction calls are paraphrase loops (>= 5 records cut "
                              "after the last record citing a new turn), as in the v0 build; the compact format "
                              "loops in 17% of the windows (v0: 8%), 32% of its extraction output."],
                    "registered_at": now})

    cmp2 = Path(f"{step2}_compare")
    arms = [a for a in ("ledger", "plainfacts") if Path(f"{step2}_{a}").exists()]
    for arm in arms:
        entries.append(answer_entry(
            Path(f"{step2}_{arm}"), arm, build,
            f"LightMem + {'ledger' if arm == 'ledger' else 'plain-fact notes'} on the compact build (no alignment), "
            "compact reader", cmp2,
            ["Build: short-key extraction without model date estimates, 2,000-token cap, no alignment.",
             "conv-50 was inspected during development; report held-out (9 conversations) alongside all."],
            own=f"{arm}_compactbuild", refs=[f"{arm}_v0", f"{arm}_compact", "plainfacts_v0"]))
    entries.append(compare_entry(cmp2, "Paired official-F1 comparison: v0, compact reader, compact build",
                                 sorted(p.name for p in cmp2.glob("compare_*.md"))))

    print(json.dumps({"f1_pct": {k: round(100 * v, 2) for k, v in f1.items()}, "build": dict(stats),
                      "problems": problems}, indent=1))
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
        temp = index.with_name("index.compact.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
