"""Verify E4 (tools/run_e4.sh) and register it in experiments/index.json (idempotent).

  python tools/register_e4.py <out-prefix> <diagnostics-dir> [--write]

<out-prefix>       the answer runs' prefix (…/ledgerv0_locomo_qwenplus_e4_20261118: _sim30_ledger, _sim90_ledger,
                   _compare)
<diagnostics-dir>  the read-side directory (candidates/, e4_scope_ledger, e4_views_report.md, replay_*)

Registers the read-side diagnostic, the two answer runs and the comparison. No API calls. Same locking
convention as tools/register_e1.py; back up index.json before --write.
"""
import fcntl
import gzip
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
BUILD = ABL / "ledgerv0_locomo_qwenplus_compactbuild_20261113_084959"
E1 = ABL / "ledgerv0_locomo_qwenplus_e1cat234_20261117"
COMP = PAPER / "experiments/components/ledger_v0/locomo/qwen-plus-2025-12-01"
PROMPTS = COMP / "lightmem_locomo_qwenplus_cat1234_prompts_20261117_083309"
PROTOCOL = "ledgerv0_lightmem_locomo_cat1234_qwenplus_official_f1_v1"
NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}


def paired(a: dict, b: dict, keys: list[str]) -> dict:
    d = [b[k] - a[k] for k in keys]
    lo, hi = _bootstrap_ci(d)
    return {"n": len(d), "ref": round(100 * sum(a[k] for k in keys) / len(keys), 2),
            "arm": round(100 * sum(b[k] for k in keys) / len(keys), 2), "diff": round(100 * sum(d) / len(d), 2),
            "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
            "better_worse_same": [sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d), sum(abs(x) <= 1e-9 for x in d)]}


def kev_usage(run: Path) -> dict:
    rows = []
    for p in (run / "usage_kev.jsonl.gz", run / "usage_kev.jsonl"):
        if p.exists():
            opener = gzip.open if p.suffix == ".gz" else open
            with opener(p, "rt", encoding="utf-8") as f:
                rows += [json.loads(x) for x in f if x.strip()]
    paid = [r for r in rows if not r.get("cached")]
    return {"calls": len(paid), "input_tokens": sum(r.get("input_tokens") or 0 for r in paid),
            "cached_calls": len(rows) - len(paid), "device": "one H20 (local, no API cost)"}


def main() -> int:
    out, diag = Path(sys.argv[1]), Path(sys.argv[2])
    cmp = Path(f"{out}_compare")
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    want = {k for k, q in QA.items() if q.category in NAMES}
    prompts = {r["key"]: r["prompt_sha256"] for r in read_jsonl(PROMPTS / "lightmem_prompts.jsonl")}
    cand_file = diag / "candidates/candidates.jsonl"
    csum = json.loads((diag / "candidates/summary.json").read_text(encoding="utf-8"))
    need(sha(cand_file) == csum["output_sha256"], "candidates.jsonl differs from its summary")
    method_settings = json.loads((E1.parent / f"{E1.name}_ledger/read_settings.json").read_text(encoding="utf-8"))
    runs, settings, prob_only = {}, {}, {}
    for k in (30, 90):
        run = Path(f"{out}_sim{k}_ledger")
        runs[k] = run
        ans = {r["key"]: r for r in read_jsonl(run / "answers.lightmem_ledger.jsonl")}
        views = {r["key"]: r for r in read_jsonl(run / "views.lightmem_ledger.jsonl")}
        need(set(ans) == want == set(views), f"sim{k}: not the 1540 category 1-4 questions")
        need(all(r["host_prompt_sha256"] == prompts[key] for key, r in ans.items()), f"sim{k}: a LightMem prompt differs")
        # picks and view; a stored probability may differ where two entries of one question share a text (one cache
        # key: the live read-side run got two values, answering read the one kept)
        picks = lambda r: [(x["id"], x["verdict"]) for x in r["memvenus"]["selected"]]  # noqa: E731
        need(all(picks(ans[key]) == picks(views[key]) and ans[key]["memvenus"]["view"] == views[key]["memvenus"]["view"]
                 for key in ans), f"sim{k}: answers' selection or view differs from the read-side run")
        prob_only[k] = sum(ans[key]["memvenus"]["selected"] != views[key]["memvenus"]["selected"] for key in ans)
        need(all(len(r["memvenus"]["selected"]) <= k for r in ans.values()), f"sim{k}: more than k entries selected")
        s = json.loads((run / "read_settings.json").read_text(encoding="utf-8"))
        settings[k] = s
        need(s["candidates"] == "similarity" and s["cand_k"] == k and s["cand_file_sha256"] == sha(cand_file),
             f"sim{k}: candidate settings or candidate file hash wrong")
        same = {x: y for x, y in s.items() if x not in ("candidates", "cand_k", "cand_file", "cand_file_sha256")}
        need(same == {x: y for x, y in method_settings.items() if x in same}, f"sim{k}: other read settings differ")
        live = [r for r in read_jsonl(run / "usage_kev.jsonl") if not r.get("cached")]
        need(not live, f"sim{k}: {len(live)} Kev calls during answering (expected the cache only)")
    # scores
    f1 = {}
    for tag in ("component", "lightmem_saved", "sim30", "sim90"):
        rows = {r["key"]: r for r in read_jsonl(cmp / f"answers.{tag}.jsonl")}
        stored = {r["key"]: r["f1"] for r in read_jsonl(cmp / f"scores.{tag}.jsonl")}
        f1[tag] = {k: locomo_f1.official_score(r["prediction"], QA[k].answer_raw, QA[k].category) for k, r in rows.items()}
        need(set(rows) == want and all(abs(f1[tag][k] - stored[k]) <= 1e-12 for k in stored),
             f"scores.{tag}: not 1540 questions or stored scores differ from recomputation")
    need(sha(cmp / "answers.component.jsonl") == sha(Path(f"{E1}_compare/answers.component.jsonl")),
         "answers.component differs from E1's")
    for k in (30, 90):
        need({r["key"]: r["prediction"] for r in read_jsonl(cmp / f"answers.sim{k}.jsonl")}
             == {r["key"]: r["prediction"] for r in read_jsonl(runs[k] / "answers.lightmem_ledger.jsonl")},
             f"answers.sim{k} differs from its run")
    held = lambda ks: [k for k in ks if not k.startswith("conv-50#")]  # noqa: E731
    keys = sorted(want)
    by_cat = {}
    for c, name in NAMES.items():
        ks = [k for k in keys if QA[k].category == c]
        by_cat[f"{c}_{name}"] = {f"sim{k}_vs_component": {"all": paired(f1["component"], f1[f"sim{k}"], ks),
                                                         "held_out": paired(f1["component"], f1[f"sim{k}"], held(ks))}
                                 for k in (30, 90)}
    overall = {f"sim{k}_vs_component": {"all": paired(f1["component"], f1[f"sim{k}"], keys),
                                        "held_out": paired(f1["component"], f1[f"sim{k}"], held(keys))} for k in (30, 90)}
    cost = {}
    for k, run in runs.items():
        t = tokens(run)
        cost[f"sim{k}"] = {"tokens": t, "approx_yuan": round((t["prompt_tokens"] * 0.8 + t["completion_tokens"] * 2) / 1e6, 2),
                           "kev": kev_usage(run)}
    scope = diag / "e4_scope_ledger"
    report = (diag / "e4_views_report.md").read_text(encoding="utf-8")
    need("identical selected entries and verdicts for 1539 of 1540" in report, "views report: scope arm check changed")
    entries = [
        {"run_id": diag.name, "kind": "diagnostic", "status": "complete", "include_in_comparison": False,
         "path": rel(diag), "experiment_plan_id": "E4",
         "method": "E4 read side, no API calls: bge-m3 ranking of every compact-build ledger entry per question "
                   "(tools/embed_candidates.py), then views only (answer --views-only) for three candidate sources: "
                   "the question's people/time scope (the method), and the top 30 / 90 entries by similarity; same Kev "
                   "selector, selection budget (capped at k) and flat view",
         "dataset": "LoCoMo10", "categories": [1, 2, 3, 4], "questions": 1540,
         "embedding": {k: csum[k] for k in ("model", "model_files_sha256", "max_seq_length", "dtype", "versions",
                                             "embedded_text", "output_sha256", "evidence_turn_coverage_of_top_k")},
         "read_side_report": report, "scope_arm_kev": kev_usage(scope),
         "notes": ["Offline replays with the code that adds the candidate settings: v0, Kev grouped and Kev flat runs "
                   "282/282 identical predictions and views (replay_v0, replay_kev_grouped, replay_kev_flat).",
                   "The scope arm reproduces the method's selection for 1539/1540 questions; conv-42#33 differs in one "
                   "'maybe' entry with duplicate text (identical view).",
                   "The sim arms' read-side runs were moved to the ablations directory and answered there "
                   f"({Path(f'{out}_sim30_ledger').name}, {Path(f'{out}_sim90_ledger').name}).",
                   "bge-m3 from ModelScope revision e44369c5623cc146f016da906583db4ee0e3488d (pytorch_model.bin sha256 = "
                   "the Hugging Face LFS hash), in BAAI/bge-m3."],
         "registered_at": now},
    ]
    for k, run in runs.items():
        entries.append(
            {"run_id": run.name, "kind": "ablation", "status": "verified", "include_in_comparison": True, "path": rel(run),
             "experiment_plan_id": "E4",
             "method": f"Retrieve-then-filter control: LightMem + component with candidates = the {k} ledger entries "
                       "closest to the question by bge-m3 (instead of the people/time scope); same Kev-0.8B selector, "
                       f"selection budget (12% of the scope, at least 10, capped at {k}), flat view and LightMem prompts",
             "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [1, 2, 3, 4],
             "expected_questions": 1540, "metric": "locomo_official_f1",
             "f1": round(sum(f1[f"sim{k}"].values()) / 1540, 6), "f1_pct": round(100 * sum(f1[f"sim{k}"].values()) / 1540, 2),
             "protocol_id": PROTOCOL, "build_source_run": BUILD.name, "host_prompts": PROMPTS.name,
             "candidate_file": rel(cand_file), "read_settings": settings[k],
             "incremental_api_tokens": cost[f"sim{k}"]["tokens"], "approx_yuan": cost[f"sim{k}"]["approx_yuan"],
             "kev_usage": cost[f"sim{k}"]["kev"], "comparison_run": cmp.name, "read_side_run": diag.name,
             "notes": ["Kev was asked in the read-side step (views only); answers used the Kev cache only (--kev-offline).",
                       f"Selected entries, verdicts and views identical to the read-side run for 1540/1540 questions "
                       f"({prob_only[k]} differ only in a stored Kev probability of a duplicate entry text).",
                       "The method's Kev answers were copied into the cache first, so shared entries have the same probability.",
                       "Question parses were copied from the method's runs (same request)."],
             "registered_at": now,
             "verification": {"checks": ["1540 unique category 1-4 keys", "LightMem prompt hash = export, every row",
                                         "selection and view = the read-side run", "read settings = method except candidates",
                                         "candidate file hash", "no live Kev call while answering"], "passed": True}})
    entries.append(
        {"run_id": cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False, "path": rel(cmp),
         "experiment_plan_id": "E4",
         "method": "E4: method (people/time scope) vs retrieve-then-filter (top 30 / 90 by bge-m3), same selector, budget "
                   "and view; official F1 by category with paired bootstrap CIs, LightMem saved answers as reference",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1, 2, 3, 4], "questions": 1540,
         "metric": "locomo_official_f1", "protocol_id": PROTOCOL,
         "f1_pct": {t: round(100 * sum(v.values()) / 1540, 2) for t, v in f1.items()},
         "paired": overall, "by_category": by_cat,
         "sources": (cmp / "sources.txt").read_text(encoding="utf-8").splitlines(),
         "report": (cmp / "e4_by_category.md").read_text(encoding="utf-8"),
         "notes": ["answers.component = E1's answers (same file); strict item-set F1 for multi-hop only."],
         "registered_at": now,
         "verification": {"checks": ["official F1 recomputed = stored scores", "component = E1 answers",
                                     "sim answers = their runs"], "passed": True}})
    print(json.dumps({"f1_pct": entries[-1]["f1_pct"], "overall": overall, "cost": cost, "problems": problems},
                     indent=1))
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
        temp = index.with_name("index.e4.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present): "
          f"{Counter(e['kind'] for e in added)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
