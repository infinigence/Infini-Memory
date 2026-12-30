"""Verify E1 (tools/run_e1_lightmem.sh) and register it in experiments/index.json (idempotent).

  python tools/register_e1.py <out-prefix> [--write]

Registers the categories 1-4 LightMem prompt export, the categories 2-4 answer run, its comparison run (with the
10-question trial as its pilot) and the Kev cache conversion it relied on. No API calls. Same locking convention
as tools/register_kev_select.py; back up index.json before --write.
"""
import fcntl
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from register_compact_runs import PAPER, QA, read_jsonl, rel, sha, tokens  # noqa: E402

from memvenus import locomo_f1  # noqa: E402
from memvenus.cli import _bootstrap_ci  # noqa: E402

ABL = PAPER / "experiments/ablations/ledger_v0/locomo/qwen-plus-2025-12-01"
COMP = PAPER / "experiments/components/ledger_v0/locomo/qwen-plus-2025-12-01"
BUILD = ABL / "ledgerv0_locomo_qwenplus_compactbuild_20261113_084959"
KEVFLAT = ABL / "ledgerv0_locomo_qwenplus_kevflat_20261117_ledger"
KEVFLAT_CMP = ABL / "ledgerv0_locomo_qwenplus_kevflat_20261117_compare"
PROMPTS = COMP / "lightmem_locomo_qwenplus_cat1234_prompts_20261117_083309"
KEV_CACHE_DIAG = PAPER / "experiments/diagnostics/ledger_v0/kev_cache_20261117"
LIGHTMEM = "lightmem_qwenplus_512_07_full_20261111_173700"
PROTOCOL = "ledgerv0_lightmem_locomo_cat1234_qwenplus_official_f1_v1"
NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}


def paired(a: dict, b: dict, keys: list[str]) -> dict:
    d = [b[k] - a[k] for k in keys]
    lo, hi = _bootstrap_ci(d)
    return {"n": len(d), "lightmem": round(100 * sum(a[k] for k in keys) / len(keys), 2),
            "component": round(100 * sum(b[k] for k in keys) / len(keys), 2),
            "diff": round(100 * sum(d) / len(d), 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
            "better_worse_same": [sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d),
                                  sum(abs(x) <= 1e-9 for x in d)]}


def main() -> int:
    out = Path(sys.argv[1])
    run, cmp, trial = Path(f"{out}_ledger"), Path(f"{out}_compare"), Path(f"{out}_trial_compare")
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    want = {c: {k for k, q in QA.items() if q.category == c} for c in NAMES}
    # the prompt export
    psum = json.loads((PROMPTS / "summary.json").read_text(encoding="utf-8"))
    prompts = {r["key"]: r for r in read_jsonl(PROMPTS / "lightmem_prompts.jsonl")}
    need(sha(PROMPTS / "lightmem_prompts.jsonl") == psum["output_sha256"], "prompt export: file hash differs from summary")
    need(set(prompts) == set().union(*want.values()) and psum["report"].get("ok") == 1540
         and not psum["report"].get("mismatch"), "prompt export: not 1540 checked category 1-4 questions")
    old = read_jsonl(COMP / "lightmem_locomo_qwenplus_multihop_prompts_20261112_165310/lightmem_prompts.jsonl")
    need(all(prompts[r["key"]] == r for r in old) and len(old) == 282, "prompt export: multi-hop rows differ from 11-12")
    # the categories 2-4 answers
    ans = read_jsonl(run / "answers.lightmem_ledger.jsonl")
    keys = [r["key"] for r in ans]
    need(len(keys) == len(set(keys)) and set(keys) == want[2] | want[3] | want[4],
         f"{run.name}: {len(keys)} answers, not the 1258 category 2-4 questions")
    need(all(r["host_prompt_sha256"] == prompts[r["key"]]["prompt_sha256"] for r in ans),
         f"{run.name}: a LightMem prompt differs from the export")
    settings = json.loads((run / "read_settings.json").read_text(encoding="utf-8"))
    need(settings == json.loads((KEVFLAT / "read_settings.json").read_text(encoding="utf-8"))
         and settings["profile"] == "compact_kev_flat", f"{run.name}: read settings differ from the kevflat run")
    servers = [json.loads(p.read_text(encoding="utf-8")).get("kev_server") for p in sorted(run.glob("manifest.answer.*.json"))]
    need(bool(servers) and all(s and s.get("run") == settings["kev_run"] for s in servers),
         f"{run.name}: a manifest's Kev server is not the pinned run")
    # the merged answer set and the scores
    comp = {r["key"]: r for r in read_jsonl(cmp / "answers.component.jsonl")}
    mh = {r["key"]: r for r in read_jsonl(KEVFLAT / "answers.lightmem_ledger.jsonl")}
    need(len(comp) == 1540 and set(comp) == set().union(*want.values()), "answers.component: not categories 1-4")
    need(all(comp[k] == r for k, r in mh.items()) and all(comp[r["key"]] == r for r in ans),
         "answers.component: rows differ from the kevflat run or this run")
    for line in (cmp / "sources.txt").read_text(encoding="utf-8").splitlines():
        digest, src = line.split(" ", 1)
        need(sha(Path(src)) == digest, f"sources.txt: {src} changed")
    f1 = {}
    for tag in ("component", "lightmem_saved"):
        stored = {r["key"]: r["f1"] for r in read_jsonl(cmp / f"scores.{tag}.jsonl")}
        rows = {r["key"]: r for r in read_jsonl(cmp / f"answers.{tag}.jsonl")}
        f1[tag] = {k: locomo_f1.official_score(r["prediction"], QA[k].answer_raw, QA[k].category) for k, r in rows.items()}
        need(set(stored) == set(f1[tag]) and all(abs(f1[tag][k] - stored[k]) <= 1e-12 for k in stored),
             f"scores.{tag}: stored scores differ from recomputation")
    saved_mh = {r["key"]: r["prediction"] for r in read_jsonl(KEVFLAT_CMP / "answers.lightmem_saved.jsonl")}
    need(all(r["prediction"] == saved_mh[k] for k, r in read_jsonl_by_key(cmp / "answers.lightmem_saved.jsonl").items()
             if k in saved_mh) and len(saved_mh) == 282, "answers.lightmem_saved: multi-hop rows differ from the kevflat comparison")

    held = lambda ks: [k for k in ks if not k.startswith("conv-50#")]  # noqa: E731
    by_cat = {}
    for c, name in NAMES.items():
        ks = sorted(want[c])
        tr = [comp[k]["memvenus"] for k in ks]
        by_cat[f"{c}_{name}"] = {
            "all": paired(f1["lightmem_saved"], f1["component"], ks),
            "held_out": paired(f1["lightmem_saved"], f1["component"], held(ks)),
            "evidence_coverage": {cv: round(sum(t[cv] for t in tr if t.get(cv) is not None)
                                            / max(1, sum(t.get(cv) is not None for t in tr)), 4)
                                  for cv in ("write_coverage", "select_coverage", "read_coverage")}}
    ks = sorted(comp)
    k234 = sorted(want[2] | want[3] | want[4])
    overall = {"all": paired(f1["lightmem_saved"], f1["component"], ks),
               "held_out": paired(f1["lightmem_saved"], f1["component"], held(ks)),
               "categories_2_4": paired(f1["lightmem_saved"], f1["component"], k234),
               "categories_2_4_held_out": paired(f1["lightmem_saved"], f1["component"], held(k234))}
    kev_rows = read_jsonl(run / "usage_kev.jsonl")
    kev_paid = [r for r in kev_rows if not r.get("cached")]
    usage = tokens(run)
    yuan = (usage["prompt_tokens"] * 0.8 + usage["completion_tokens"] * 2) / 1e6
    reports = "\n\n".join((cmp / r).read_text(encoding="utf-8") for r in ("e1_by_category.md", "e1_recall_check.md"))
    trial_keys = sorted(r["key"] for r in read_jsonl(trial / "answers.component.jsonl"))
    conv = json.loads((KEV_CACHE_DIAG / "kev_compact/conversion.json").read_text(encoding="utf-8"))
    entries = [
        {"run_id": PROMPTS.name, "kind": "preparation", "status": "complete", "include_in_comparison": False,
         "path": rel(PROMPTS), "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None,
         "categories": [1, 2, 3, 4], "questions": 1540,
         "method": "LightMem frozen answer prompts for categories 1-4 rebuilt without API calls "
                   "(tools/dump_lightmem_prompts.py; LightMem's own retrieval over its post-update store)",
         "source_run": LIGHTMEM, "output_sha256": psum["output_sha256"], "check_report": psum["report"],
         "notes": ["Every prompt checked against the run: 956 by the answer cache's prompt/request/memory hashes and "
                   "retrieved ids, 584 by stored retrieved count and speaker distribution.",
                   "The 282 multi-hop rows are identical to lightmem_locomo_qwenplus_multihop_prompts_20261112_165310.",
                   "conv-30#80 and #81 re-indexed by question text (LightMem's copy drops category 5)."],
         "registered_at": now},
        {"run_id": KEV_CACHE_DIAG.name, "kind": "diagnostic", "status": "complete", "include_in_comparison": False,
         "path": rel(KEV_CACHE_DIAG),
         "method": "Kev cache moved to the compact format (one probs.jsonl line per request; ledger_v0/kev.py, "
                   "tools/compact_kev_cache.py): the kevselect run's cache converted, keys and probabilities unchanged",
         "conversion": {k: conv[k] for k in ("requests", "samples", "bytes", "source_json_bytes", "sha256")},
         "notes": ["Offline replays of ledgerv0_locomo_qwenplus_kevselect_20261117_ledger (compact_kev) and "
                   "ledgerv0_locomo_qwenplus_kevflat_20261117_ledger (compact_kev_flat) from the converted cache: "
                   "282/282 identical predictions and views, before and after the swap (replay_*, replay_*_inplace).",
                   "The kevselect run's cache/kev now holds the converted cache (18 MB, was 824 MB in 204,278 files); "
                   "the original files were archived when the cache was converted; re-converting the archive "
                   "gives the same probs.jsonl)."],
         "registered_at": now},
        {"run_id": run.name, "kind": "ablation", "status": "verified", "include_in_comparison": True, "path": rel(run),
         "experiment_plan_id": "E1",
         "method": "LightMem + component (compact build, Kev-0.8B selector, flat view; read profile compact_kev_flat) "
                   "on LoCoMo categories 2-4, in LightMem's frozen answer prompts; multi-hop is "
                   + KEVFLAT.name,
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [2, 3, 4],
         "expected_questions": 1258, "metric": "locomo_official_f1",
         "f1": round(sum(f1["component"][k] for k in k234) / len(k234), 6),
         "f1_pct": round(100 * sum(f1["component"][k] for k in k234) / len(k234), 2),
         "protocol_id": PROTOCOL, "build_source_run": BUILD.name, "host_prompts": PROMPTS.name,
         "read_settings": settings, "kev_server": servers,
         "incremental_api_tokens": usage, "approx_yuan": round(yuan, 2),
         "kev_usage": {"calls": len(kev_paid), "input_tokens": sum(r.get("input_tokens") or 0 for r in kev_paid),
                       "cached_calls": len(kev_rows) - len(kev_paid), "device": "one H20 (local, no API cost)"},
         "comparison_run": cmp.name, "pilot": rel(trial),
         "notes": ["Reader settings frozen as in the multi-hop run; nothing tuned on categories 2-4.",
                   f"First 10 questions answered in a trial (keys {','.join(trial_keys)}; random from the 9 held-out "
                   "conversations, seed 20261117), the rest resumed in the same run.",
                   "An earlier trial attempt stopped before any API call (prompt path matched the export's .pid file; "
                   "log kept as ledgerv0_locomo_qwenplus_e1cat234_20261117_trial_failed_pathbug.log).",
                   "Kev served on GPU 3 for the trial and GPU 7 for the rest; same pinned checkpoint.",
                   "conv-50 was inspected during development; report held-out (9 conversations) alongside all."],
         "registered_at": now,
         "verification": {"checks": ["1258 unique category 2-4 keys", "LightMem prompt hash = export, every row",
                                     "read settings = kevflat run", "Kev server = pinned run"], "passed": True}},
        {"run_id": cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False, "path": rel(cmp),
         "experiment_plan_id": "E1",
         "method": "E1: LightMem saved answers vs LightMem + component on LoCoMo categories 1-4, official F1 by "
                   "category with paired bootstrap CIs (all and held-out)",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1, 2, 3, 4], "questions": 1540,
         "metric": "locomo_official_f1", "protocol_id": PROTOCOL, "baseline_run": LIGHTMEM,
         "f1_pct": {"lightmem_saved": round(100 * sum(f1["lightmem_saved"].values()) / 1540, 2),
                    "component": round(100 * sum(f1["component"].values()) / 1540, 2)},
         "paired_vs_lightmem_saved": overall, "by_category": by_cat,
         "sources": (cmp / "sources.txt").read_text(encoding="utf-8").splitlines(), "report": reports,
         "notes": ["answers.component = categories 2-4 from " + run.name + " + the 282 multi-hop answers of "
                   + KEVFLAT.name + " (rows identical).",
                   "Strict item-set F1 only for multi-hop: categories 2-4 have single answers (dates, phrases) that "
                   "commas would split.",
                   "e1_by_category.md was regenerated offline with the fixed summary step after a syntax error in that "
                   "step of the first run (answers and scores unaffected; code hashes in CODE_SHA256SUMS.txt).",
                   "e1_recall_check.md: gold-token recall (length-insensitive) and exact-match share per category."],
         "registered_at": now,
         "verification": {"checks": ["1540 unique category 1-4 keys", "merged rows identical to their runs",
                                     "official F1 recomputed = stored scores", "sources.txt hashes current",
                                     "LightMem multi-hop predictions = kevflat comparison's"], "passed": True}},
    ]
    print(json.dumps({"f1_pct": entries[3]["f1_pct"], "overall": overall,
                      "by_category": {c: v["all"]["diff"] for c, v in by_cat.items()},
                      "kev_calls": len(kev_paid), "yuan": round(yuan, 2), "problems": problems}, indent=1))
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
        temp = index.with_name("index.e1.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present): "
          f"{Counter(e['kind'] for e in added)}")
    return 0


def read_jsonl_by_key(p: Path) -> dict:
    return {r["key"]: r for r in read_jsonl(p)}


if __name__ == "__main__":
    sys.exit(main())
