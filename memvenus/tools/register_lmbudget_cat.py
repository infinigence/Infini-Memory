"""Verify the same-budget host control on LoCoMo categories 1-4 (LightMem retrieving 180 memories) and register it in
experiments/index.json (idempotent). No API calls. The multi-hop part was registered by tools/register_lmbudget.py.

  python tools/register_lmbudget_cat.py <prompts-dir> <cat234-run> <multihop-run> <compare-dir> [--write]

<prompts-dir>   tools/dump_lightmem_budget_prompts.py output, --total-limit 180, categories 1-4
<cat234-run>    run.py answer --mode lightmem on those prompts, categories 2-4
<multihop-run>  the multi-hop budget run (answers reused for category 1)
<compare-dir>   answers/scores of lightmem_saved, budget, component (1,540) and budget_report_cat.md
Back up index.json before --write.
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
from register_e4 import E1, PROMPTS, PROTOCOL, paired  # noqa: E402

from memvenus import locomo_f1  # noqa: E402

COMP = PAPER / "experiments/components/ledger_v0/locomo/qwen-plus-2025-12-01"
MH_PROMPTS = COMP / "lightmem_locomo_qwenplus_budget180_multihop_prompts_20261118"
NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}
LIMIT = 180


def head_tail(prompt: str) -> tuple[str, str]:
    return prompt.split("Memories for user ")[0], prompt.rsplit("\n\nQuestion: ", 1)[1]


def main() -> int:
    pdir, run, mhrun, cmp = (Path(x) for x in sys.argv[1:5])
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    allk = {k for k, q in QA.items() if q.category in (1, 2, 3, 4)}
    rest = {k for k in allk if QA[k].category != 1}
    psum = json.loads((pdir / "summary.json").read_text(encoding="utf-8"))
    prompts = {r["key"]: r for r in read_jsonl(pdir / "lightmem_prompts.jsonl")}
    p60 = {r["key"]: r for r in read_jsonl(PROMPTS / "lightmem_prompts.jsonl")}
    mhp = {r["key"]: r for r in read_jsonl(MH_PROMPTS / "lightmem_prompts.jsonl")}
    need(set(prompts) == allk, "prompts: not the 1,540 category 1-4 questions")
    need(psum["output_sha256"] == sha(pdir / "lightmem_prompts.jsonl"), "prompts: summary hash differs from the file")
    need(psum["total_limit"] == LIMIT and all(r["retrieved_count"] == LIMIT for r in prompts.values()),
         f"prompts: not {LIMIT} memories everywhere")
    need(all(head_tail(prompts[k]["prompt"]) == head_tail(p60[k]["prompt"]) for k in allk),
         "prompts: template head or question tail differs from the 60-memory prompts")
    need(all(prompts[k]["prompt_sha256"] == r["prompt_sha256"] and prompts[k]["request_sha256"] == r["request_sha256"]
             for k, r in mhp.items()), "prompts: multi-hop rows differ from the multi-hop export")

    ans = {r["key"]: r for r in read_jsonl(run / "answers.lightmem.jsonl")}
    need(set(ans) == rest, "answers: not the 1,258 category 2-4 questions")
    need(all(r["mode"] == "lightmem" and r["host_prompt_sha256"] == prompts[k]["prompt_sha256"] == r["prompt_sha256"]
             for k, r in ans.items()), "answers: a prompt differs from the export, or something was inserted")
    use = [r for r in read_jsonl(run / "usage.jsonl")]
    paid = [r for r in use if not r.get("cached")]
    need({r["model"] for r in use} == {"qwen-plus-2025-12-01"} and {r["endpoint"] for r in use} == {"answer_lightmem"},
         "usage: calls other than qwen-plus answer calls")
    need({(r.get("meta") or {}).get("key") for r in use} == rest, "usage: answer calls do not cover the 1,258 questions")
    mh_ans = {r["key"]: r for r in read_jsonl(mhrun / "answers.lightmem.jsonl")}

    f1 = {}
    for tag in ("lightmem_saved", "budget", "component"):
        rows = {r["key"]: r for r in read_jsonl(cmp / f"answers.{tag}.jsonl")}
        stored = {r["key"]: r["f1"] for r in read_jsonl(cmp / f"scores.{tag}.jsonl")}
        f1[tag] = {k: locomo_f1.official_score(r["prediction"], QA[k].answer_raw, QA[k].category) for k, r in rows.items()}
        need(set(rows) == allk == set(stored) and all(abs(f1[tag][k] - stored[k]) <= 1e-12 for k in stored),
             f"scores.{tag}: not 1,540 questions or stored scores differ")
    need({r["key"]: r["prediction"] for r in read_jsonl(cmp / "answers.budget.jsonl")} ==
         {**{k: r["prediction"] for k, r in mh_ans.items()}, **{k: r["prediction"] for k, r in ans.items()}},
         "answers.budget differs from the two budget runs")
    for tag in ("lightmem_saved", "component"):
        need({r["key"]: r["prediction"] for r in read_jsonl(Path(f"{E1}_compare") / f"answers.{tag}.jsonl")} ==
             {r["key"]: r["prediction"] for r in read_jsonl(cmp / f"answers.{tag}.jsonl")},
             f"answers.{tag} differs from the E1 comparison")
    for line in (cmp / "sources.txt").read_text(encoding="utf-8").splitlines():
        tag, digest, src = line.split(" ", 2)
        need(sha(Path(src.split(" (")[0])) == digest, f"sources.txt: {tag} source changed")
    report = (cmp / "budget_report_cat.md").read_text(encoding="utf-8")
    need("PROBLEMS" not in report, "budget_report_cat.md reports problems")

    keys = sorted(allk)
    held = [k for k in keys if not k.startswith("conv-50#")]
    over = {}
    for name, ks in [("all", keys)] + [(NAMES[c], [k for k in keys if QA[k].category == c]) for c in (1, 2, 3, 4)]:
        hs = [k for k in ks if k in set(held)]
        over[name] = {"budget_vs_lightmem60": {"all": paired(f1["lightmem_saved"], f1["budget"], ks),
                                               "held_out": paired(f1["lightmem_saved"], f1["budget"], hs)},
                      "component_vs_budget": {"all": paired(f1["budget"], f1["component"], ks),
                                              "held_out": paired(f1["budget"], f1["component"], hs)}}
    t = tokens(run)
    yuan = round((t["prompt_tokens"] * 0.8 + t["completion_tokens"] * 2) / 1e6, 2)
    by_cat = lambda m, c: round(100 * sum(v for k, v in m.items() if QA[k].category == c) /  # noqa: E731
                                sum(QA[k].category == c for k in m), 2)
    entries = [
        {"run_id": pdir.name, "kind": "preparation", "status": "complete", "include_in_comparison": False,
         "path": rel(pdir), "experiment_plan_id": "C0-budget", "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01",
         "judge_model": None, "categories": [1, 2, 3, 4], "questions": 1540,
         "method": f"LightMem answer prompts with {LIMIT} retrieved memories instead of 60 for categories 1-4, rebuilt "
                   "without API calls (tools/dump_lightmem_budget_prompts.py); only --total-limit changes",
         "source_run": psum["run_dir"], "output_sha256": psum["output_sha256"], "total_limit": LIMIT,
         "approx_tokens_by_category": psum["approx_tokens_by_category"],
         "notes": ["One k for every category: LightMem + component's real prompt tokens are 7,279-7,326 per question in "
                   "every category, and LightMem's 60-memory prompts 2,610-2,672 chars/4.",
                   "The 282 multi-hop rows are identical to lightmem_locomo_qwenplus_budget180_multihop_prompts_20261118.",
                   "Template head and question tail identical to the 60-memory prompts for all 1,540 questions."],
         "registered_at": now},
        {"run_id": run.name, "kind": "ablation", "status": "verified", "include_in_comparison": True, "path": rel(run),
         "experiment_plan_id": "C0-budget",
         "method": f"Same-budget host control, categories 2-4: LightMem alone with {LIMIT} retrieved memories, answered "
                   "by qwen-plus-2025-12-01 (whole prompt as one system message, temperature 0, thinking off), nothing "
                   "inserted. Multi-hop: ledgerv0_locomo_qwenplus_lmbudget180_20261118",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [2, 3, 4],
         "expected_questions": 1258, "metric": "locomo_official_f1",
         "f1_pct_by_category": {NAMES[c]: by_cat({k: f1["budget"][k] for k in rest}, c) for c in (2, 3, 4)},
         "protocol_id": PROTOCOL, "host_prompts": pdir.name, "incremental_api_tokens": t, "approx_yuan": yuan,
         "paid_calls": len(paid), "comparison_run": cmp.name, "registered_at": now,
         "verification": {"checks": ["1,258 answers, mode lightmem", "prompt hash = budget export, nothing inserted",
                                     "only qwen-plus answer calls", "official F1 recomputed = stored"], "passed": True}},
        {"run_id": cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False, "path": rel(cmp),
         "experiment_plan_id": "C0-budget",
         "method": "Categories 1-4: LightMem 60 memories (saved answers) vs LightMem 180 memories (same budget) vs "
                   "LightMem + component; official F1 by category with paired bootstrap CIs, all and held-out",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1, 2, 3, 4], "questions": 1540,
         "metric": "locomo_official_f1", "protocol_id": PROTOCOL,
         "f1_pct": {a: {"all": round(100 * sum(v.values()) / len(v), 2), **{NAMES[c]: by_cat(v, c) for c in (1, 2, 3, 4)}}
                    for a, v in f1.items()},
         "paired": over, "sources": (cmp / "sources.txt").read_text(encoding="utf-8").splitlines(), "report": report,
         "registered_at": now,
         "verification": {"checks": ["official F1 recomputed = stored scores", "sources.txt hashes current",
                                     "reference answers = the E1 comparison", "budget answers = the two budget runs"],
                          "passed": True}},
    ]
    print(json.dumps({"f1_pct": entries[2]["f1_pct"],
                      "component_vs_budget": {n: v["component_vs_budget"]["all"] for n, v in over.items()},
                      "yuan": yuan, "paid_calls": len(paid), "problems": problems}, indent=1))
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
        temp = index.with_name("index.lmbudgetcat.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present): "
          f"{Counter(e['kind'] for e in added)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
