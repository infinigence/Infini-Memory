"""Verify the E4 k=150 supplement and register it in experiments/index.json (idempotent). No API calls.

  python tools/register_e4_k150.py <out-prefix> <diagnostics-dir> [--write]

Registers <out-prefix>_sim150_memvenus (read side for categories 1-4, answers for multi-hop) and
<out-prefix>_k150_compare (multi-hop: method vs sim30 / sim90 / sim150). Back up index.json before --write.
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
from register_e4 import BUILD, E1, PROMPTS, PROTOCOL, kev_usage, paired  # noqa: E402

from memvenus import locomo_f1  # noqa: E402


def main() -> int:
    out, diag = Path(sys.argv[1]), Path(sys.argv[2])
    run, cmp = Path(f"{out}_sim150_memvenus"), Path(f"{out}_k150_compare")
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    all_keys = {k for k, q in QA.items() if q.category in (1, 2, 3, 4)}
    mh = {k for k, q in QA.items() if q.category == 1}
    prompts = {r["key"]: r["prompt_sha256"] for r in read_jsonl(PROMPTS / "lightmem_prompts.jsonl")}
    cand_file = diag / "candidates/candidates.jsonl"
    views = {r["key"]: r for r in read_jsonl(run / "views.lightmem_memvenus.jsonl")}
    ans = {r["key"]: r for r in read_jsonl(run / "answers.lightmem_memvenus.jsonl")}
    need(set(views) == all_keys, "views: not the 1540 category 1-4 questions")
    need(set(ans) == mh, "answers: not the 282 multi-hop questions")
    need(all(r["host_prompt_sha256"] == prompts[k] for k, r in ans.items()), "a LightMem prompt differs from the export")
    picks = lambda r: [(x["id"], x["verdict"]) for x in r["memvenus"]["selected"]]  # noqa: E731
    need(all(picks(ans[k]) == picks(views[k]) and ans[k]["memvenus"]["view"] == views[k]["memvenus"]["view"] for k in ans),
         "answers' selection or view differs from the read-side run")
    need(all(len(r["memvenus"]["selected"]) <= 150 for r in views.values()), "more than 150 entries selected")
    s = json.loads((run / "read_settings.json").read_text(encoding="utf-8"))
    method = json.loads((Path(f"{E1}_memvenus") / "read_settings.json").read_text(encoding="utf-8"))
    need(s["candidates"] == "similarity" and s["cand_k"] == 150 and s["cand_file_sha256"] == sha(cand_file),
         "candidate settings or candidate file hash wrong")
    need({k: v for k, v in s.items() if k in method and not k.startswith("cand")} ==
         {k: v for k, v in method.items() if not k.startswith("cand")}, "other read settings differ from the method")
    live = [r for r in read_jsonl(run / "usage_kev.jsonl") if not r.get("cached")]
    need(not live, f"{len(live)} Kev calls while answering (expected the cache only)")
    f1 = {}
    for tag in ("component", "lightmem_saved", "sim30", "sim90", "sim150"):
        rows = {r["key"]: r for r in read_jsonl(cmp / f"answers.{tag}.jsonl")}
        stored = {r["key"]: r["f1"] for r in read_jsonl(cmp / f"scores.{tag}.jsonl")}
        f1[tag] = {k: locomo_f1.official_score(r["prediction"], QA[k].answer_raw, 1) for k, r in rows.items()}
        need(set(rows) == mh and all(abs(f1[tag][k] - stored[k]) <= 1e-12 for k in stored),
             f"scores.{tag}: not 282 multi-hop questions or stored scores differ")
    need({r["key"]: r["prediction"] for r in read_jsonl(cmp / "answers.sim150.jsonl")} ==
         {k: r["prediction"] for k, r in ans.items()}, "answers.sim150 differs from its run")
    for line in (cmp / "sources.txt").read_text(encoding="utf-8").splitlines():
        tag, digest, src = line.split(" ", 2)
        need(sha(Path(src.split(" (categories")[0])) == digest, f"sources.txt: {tag} source changed")
    keys = sorted(mh)
    held = [k for k in keys if not k.startswith("conv-50#")]
    over = {f"{a}_vs_component": {"all": paired(f1["component"], f1[a], keys), "held_out": paired(f1["component"], f1[a], held)}
            for a in ("sim30", "sim90", "sim150")}
    capped = sum(max(10, round(0.12 * r["memvenus"]["select_info"]["scope_lines"])) > 150 for r in views.values())
    capped_mh = sum(max(10, round(0.12 * views[k]["memvenus"]["select_info"]["scope_lines"])) > 150 for k in mh)
    t = tokens(run)
    yuan = round((t["prompt_tokens"] * 0.8 + t["completion_tokens"] * 2) / 1e6, 2)
    report = (diag / "e4_views_report_k150.md").read_text(encoding="utf-8")
    entries = [
        {"run_id": run.name, "kind": "ablation", "status": "verified", "include_in_comparison": True, "path": rel(run),
         "experiment_plan_id": "E4",
         "method": "Retrieve-then-filter control, k=150 (supplement): LightMem + component with candidates = the 150 "
                   "memvenus entries closest to the question by bge-m3; same Kev-0.8B selector, selection budget (12% of "
                   "the scope, at least 10, capped at 150), flat view and LightMem prompts. Read side for categories 1-4, "
                   "answers for multi-hop only",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [1],
         "read_side_categories": [1, 2, 3, 4], "expected_questions": 282, "metric": "locomo_official_f1",
         "f1": round(sum(f1["sim150"].values()) / 282, 6), "f1_pct": round(100 * sum(f1["sim150"].values()) / 282, 2),
         "protocol_id": PROTOCOL, "build_source_run": BUILD.name, "host_prompts": PROMPTS.name,
         "candidate_file": rel(cand_file), "read_settings": s, "incremental_api_tokens": t, "approx_yuan": yuan,
         "kev_usage": kev_usage(run), "comparison_run": cmp.name, "read_side_report": report,
         "notes": ["Why: sim90 selected 77.4 entries on average (cap 90), the method 85-87; with k=150 the similarity arm "
                   "selects 85.7 on multi-hop (84.1 overall), as many as the method.",
                   f"The budget exceeds 150 for {capped} of 1540 questions ({capped_mh} multi-hop); those stay capped.",
                   "Kev cache seeded with the sim90 run's cache (the top 90 get the same probabilities); Kev asked for the "
                   "rest in the read-side step; answers used the cache only.",
                   "Selected entries, verdicts and views of the answers identical to the read-side run, 282/282."],
         "registered_at": now,
         "verification": {"checks": ["1540 views, 282 multi-hop answers", "LightMem prompt hash = export",
                                     "selection and view = the read-side run", "read settings = method except candidates",
                                     "candidate file hash", "no live Kev call while answering"], "passed": True}},
        {"run_id": cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False, "path": rel(cmp),
         "experiment_plan_id": "E4",
         "method": "E4 supplement on multi-hop: method (people/time scope) vs retrieve-then-filter with k = 30 / 90 / 150, "
                   "official F1 and strict item-set F1 with paired bootstrap CIs",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1], "questions": 282,
         "metric": "locomo_official_f1", "protocol_id": PROTOCOL,
         "f1_pct": {a: round(100 * sum(v.values()) / 282, 2) for a, v in f1.items()}, "paired": over,
         "sources": (cmp / "sources.txt").read_text(encoding="utf-8").splitlines(),
         "report": (cmp / "e4_by_category.md").read_text(encoding="utf-8"), "registered_at": now,
         "verification": {"checks": ["official F1 recomputed = stored scores", "sources.txt hashes current"], "passed": True}},
    ]
    print(json.dumps({"f1_pct": entries[1]["f1_pct"], "sim150_vs_component": over["sim150_vs_component"], "yuan": yuan,
                      "capped": [capped, capped_mh], "problems": problems}, indent=1))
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
        temp = index.with_name("index.e4k150.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present): "
          f"{Counter(e['kind'] for e in added)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
