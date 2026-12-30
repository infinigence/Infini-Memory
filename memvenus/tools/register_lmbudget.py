"""Verify the same-budget host control (LightMem retrieving 180 memories, LoCoMo multi-hop) and register it in
experiments/index.json (idempotent). No API calls.

  python tools/register_lmbudget.py <prompts-dir> <answer-run> <compare-dir> <probe-dir> [--write]

<prompts-dir>  tools/dump_lightmem_budget_prompts.py output, --total-limit 180, category 1
<answer-run>   run.py answer --mode lightmem on those prompts
<compare-dir>  answers/scores of lightmem_saved, budget, component (282 multi-hop) and budget_report.md
<probe-dir>    the k probe (k120 ... k200 summaries) and check60.log (the same script with --total-limit 60
               reproducing the frozen 1,540 prompts)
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
from register_e4 import E1, PROMPTS, paired  # noqa: E402

from memvenus import locomo_f1  # noqa: E402

KEVFLAT = PAPER / "experiments/ablations/memvenus_v0/locomo/qwen-plus-2025-12-01/memvenus_v0_locomo_qwenplus_kevflat_memvenus"
PROTOCOL = "memvenus_v0_lightmem_locomo_multihop_qwenplus_official_f1_v1"
LIMIT = 180


def main() -> int:
    pdir, run, cmp, probe = (Path(x) for x in sys.argv[1:5])
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    mh = {k for k, q in QA.items() if q.category == 1}
    psum = json.loads((pdir / "summary.json").read_text(encoding="utf-8"))
    prompts = {r["key"]: r for r in read_jsonl(pdir / "lightmem_prompts.jsonl")}
    p60 = {r["key"]: r for r in read_jsonl(PROMPTS / "lightmem_prompts.jsonl")}
    need(set(prompts) == mh, "prompts: not the 282 multi-hop questions")
    need(psum["output_sha256"] == sha(pdir / "lightmem_prompts.jsonl"), "prompts: summary hash differs from the file")
    need(psum["total_limit"] == LIMIT and all(r["retrieved_count"] == LIMIT for r in prompts.values()),
         f"prompts: not {LIMIT} memories everywhere")
    need(all(prompts[k]["prompt"].split("Memories for user ")[0] == p60[k]["prompt"].split("Memories for user ")[0]
             and prompts[k]["prompt"].rsplit("\n\nQuestion: ", 1)[1] == p60[k]["prompt"].rsplit("\n\nQuestion: ", 1)[1]
             for k in mh), "prompts: template head or question tail differs from the 60-memory prompts")
    check = [json.loads(x) for x in (probe / "check60.log").read_text(encoding="utf-8").splitlines()
             if x.startswith("{") and "checked_against" in x]
    need(len(check) == 1 and check[0]["identical"] == check[0]["rows"] == check[0]["frozen_rows"] == 1540,
         "check60.log: the 60-memory rebuild does not reproduce all 1,540 frozen prompts")
    probes = {int(p.name[1:]): json.loads((p / "summary.json").read_text(encoding="utf-8"))["approx_tokens_mean"]
              for p in sorted(probe.glob("k*")) if (p / "summary.json").exists()}

    ans = {r["key"]: r for r in read_jsonl(run / "answers.lightmem.jsonl")}
    need(set(ans) == mh, "answers: not the 282 multi-hop questions")
    need(all(r["mode"] == "lightmem" and r["host_prompt_sha256"] == prompts[k]["prompt_sha256"]
             and r["prompt_sha256"] == r["host_prompt_sha256"] for k, r in ans.items()),
         "answers: a prompt differs from the export, or something was inserted")
    use = [r for r in read_jsonl(run / "usage.jsonl") if not r.get("cached")]
    need(len(use) == 282 and {r["model"] for r in use} == {"qwen-plus-2025-12-01"}
         and {r["endpoint"] for r in use} == {"answer_lightmem"}, "usage: not 282 paid qwen-plus answer calls")
    comp_use = [r for r in read_jsonl(KEVFLAT / "usage.jsonl") if r.get("endpoint") == "answer_lightmem"
                and not r.get("cached") and (r.get("meta") or {}).get("mode") == "lightmem+memvenus"]
    tok = {"budget": sum(r["prompt_tokens"] for r in use) / max(len(use), 1),
           "component": sum(r["prompt_tokens"] for r in comp_use) / max(len(comp_use), 1)}
    need(len(comp_use) == 282, "component run: not 282 paid answer calls")

    f1 = {}
    for tag in ("lightmem_saved", "budget", "component"):
        rows = {r["key"]: r for r in read_jsonl(cmp / f"answers.{tag}.jsonl")}
        stored = {r["key"]: r["f1"] for r in read_jsonl(cmp / f"scores.{tag}.jsonl")}
        f1[tag] = {k: locomo_f1.official_score(r["prediction"], QA[k].answer_raw, 1) for k, r in rows.items()}
        need(set(rows) == mh == set(stored) and all(abs(f1[tag][k] - stored[k]) <= 1e-12 for k in stored),
             f"scores.{tag}: not 282 multi-hop questions or stored scores differ")
    need({r["key"]: r["prediction"] for r in read_jsonl(cmp / "answers.budget.jsonl")} ==
         {k: r["prediction"] for k, r in ans.items()}, "answers.budget differs from its run")
    for tag in ("lightmem_saved", "component"):
        src = {r["key"]: r for r in read_jsonl(Path(f"{E1}_compare") / f"answers.{tag}.jsonl") if r["key"] in mh}
        need({k: r["prediction"] for k, r in src.items()} ==
             {r["key"]: r["prediction"] for r in read_jsonl(cmp / f"answers.{tag}.jsonl")},
             f"answers.{tag} differs from the E1 comparison")
    for line in (cmp / "sources.txt").read_text(encoding="utf-8").splitlines():
        tag, digest, src = line.split(" ", 2)
        need(sha(Path(src.split(" (categories")[0])) == digest, f"sources.txt: {tag} source changed")
    report = (cmp / "budget_report.md").read_text(encoding="utf-8")
    need("PROBLEMS" not in report, "budget_report.md reports problems")

    keys = sorted(mh)
    held = [k for k in keys if not k.startswith("conv-50#")]
    over = {"budget_vs_lightmem60": {"all": paired(f1["lightmem_saved"], f1["budget"], keys),
                                     "held_out": paired(f1["lightmem_saved"], f1["budget"], held)},
            "component_vs_budget": {"all": paired(f1["budget"], f1["component"], keys),
                                    "held_out": paired(f1["budget"], f1["component"], held)}}
    t = tokens(run)
    yuan = round((t["prompt_tokens"] * 0.8 + t["completion_tokens"] * 2) / 1e6, 2)
    entries = [
        {"run_id": pdir.name, "kind": "preparation", "status": "complete", "include_in_comparison": False,
         "path": rel(pdir), "experiment_plan_id": "C0-budget", "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01",
         "judge_model": None, "categories": [1], "questions": 282,
         "method": f"LightMem answer prompts with {LIMIT} retrieved memories instead of 60, rebuilt without API calls "
                   "(tools/dump_lightmem_budget_prompts.py): same frozen post-update store, embedder, combined retrieval "
                   "and answer template; only --total-limit changes",
         "source_run": psum["run_dir"], "output_sha256": psum["output_sha256"], "total_limit": LIMIT,
         "approx_tokens_mean": psum["approx_tokens_mean"], "probe_approx_tokens": probes,
         "check_60": check[0] if check else None,
         "notes": [f"k chosen so the real prompt matches LightMem + component on multi-hop ({tok['component']:,.0f} "
                   "tokens): chars/4 by k from the probe, scaled by real/approx at k=60 (2,758 / 2,642).",
                   "Path check: the same script with --total-limit 60 reproduced all 1,540 frozen category 1-4 prompts "
                   "byte for byte (check60.log).",
                   "Template head and question tail identical to the 60-memory prompts for all 282 questions."],
         "registered_at": now},
        {"run_id": run.name, "kind": "ablation", "status": "verified", "include_in_comparison": True, "path": rel(run),
         "experiment_plan_id": "C0-budget",
         "method": f"Same-budget host control: LightMem alone with {LIMIT} retrieved memories, its prompt as long as "
                   "LightMem + component's; answered by qwen-plus-2025-12-01 (whole prompt as one system message, "
                   "temperature 0, thinking off), nothing inserted",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [1],
         "expected_questions": 282, "metric": "locomo_official_f1",
         "f1": round(sum(f1["budget"].values()) / 282, 6), "f1_pct": round(100 * sum(f1["budget"].values()) / 282, 2),
         "protocol_id": PROTOCOL, "host_prompts": pdir.name, "incremental_api_tokens": t, "approx_yuan": yuan,
         "prompt_tokens_per_question": {k: round(v, 1) for k, v in tok.items()}, "comparison_run": cmp.name,
         "registered_at": now,
         "verification": {"checks": ["282 answers, mode lightmem", "prompt hash = budget export, nothing inserted",
                                     "282 paid qwen-plus calls", "official F1 recomputed = stored"], "passed": True}},
        {"run_id": cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False, "path": rel(cmp),
         "experiment_plan_id": "C0-budget",
         "method": "Multi-hop: LightMem 60 memories (saved answers) vs LightMem 180 memories (same budget) vs LightMem + "
                   "component; official F1 and strict item-set F1, paired bootstrap CIs, all and held-out",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1], "questions": 282,
         "metric": "locomo_official_f1", "protocol_id": PROTOCOL,
         "f1_pct": {a: round(100 * sum(v.values()) / 282, 2) for a, v in f1.items()}, "paired": over,
         "sources": (cmp / "sources.txt").read_text(encoding="utf-8").splitlines(), "report": report,
         "registered_at": now,
         "verification": {"checks": ["official F1 recomputed = stored scores", "sources.txt hashes current",
                                     "reference answers = the E1 comparison's multi-hop rows"], "passed": True}},
    ]
    print(json.dumps({"f1_pct": entries[2]["f1_pct"], "paired": over, "tokens": tok, "yuan": yuan, "probes": probes,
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
        temp = index.with_name("index.lmbudget.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present): "
          f"{Counter(e['kind'] for e in added)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
