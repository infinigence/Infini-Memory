"""Verify the A-MEM-host runs (A-MEM alone vs A-MEM + component, LoCoMo categories 1-4) and register them in
experiments/index.json (idempotent). No API calls.

  python tools/register_amem_host.py <prompts-dir> <out-prefix> [--write]

<prompts-dir>         tools/dump_amem_prompts.py output (amem_prompts.jsonl, summary.json, scratch/ with the rewrites)
<out-prefix>_memvenus   answers.amem.jsonl (categories 2-4) and answers.amem_memvenus.jsonl (1-4), one run, cache seeded
<out-prefix>_compare  answers.amem.jsonl = the frozen run's 282 multi-hop answers + the run's 1,258; host_report.md
Back up index.json before --write; same locking convention as tools/register_e1.py.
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
from register_e4 import kev_usage  # noqa: E402
from register_mem0_host import paired  # noqa: E402

from memvenus import locomo_f1  # noqa: E402

ABL = PAPER / "experiments/ablations/memvenus_v0/locomo/qwen-plus-2025-12-01"
E1 = ABL / "memvenus_v0_locomo_qwenplus_e1cat234"
KEVFLAT = ABL / "memvenus_v0_locomo_qwenplus_kevflat_memvenus"
BUILD = ABL / "memvenus_v0_locomo_qwenplus_compactbuild"
AMEM_RUN = PAPER / "experiments/baselines/amem/locomo/qwen-plus-2025-12-01/amem_locomo_qwenplus_top60_full"
LM60 = PAPER / ("experiments/components/memvenus_v0/locomo/qwen-plus-2025-12-01/"
                "lightmem_locomo_qwenplus_cat1234_prompts/lightmem_prompts.jsonl")
NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}
PROTOCOL = "memvenus_v0_amemhost_locomo_cat1234_qwenplus_official_f1_v1"
TAGS = ("amem", "amem_memvenus")
MEM, QUE = "Memories for user ", "\n\nQuestion: "


def main() -> int:
    pdir, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    run, cmp = Path(f"{out}_memvenus"), Path(f"{out}_compare")
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    want = {k for k, q in QA.items() if q.category in NAMES}
    mh = {k for k in want if QA[k].category == 1}
    # --- the prompt export
    psum = json.loads((pdir / "summary.json").read_text(encoding="utf-8"))
    need(sha(pdir / "amem_prompts.jsonl") == psum["output_sha256"], "prompt export: file hash differs from the summary")
    prompts = {r["key"]: r for r in read_jsonl(pdir / "amem_prompts.jsonl")}
    lm = {r["key"]: r for r in read_jsonl(LM60)}
    need(set(prompts) == want, "prompt export: not the 1540 category 1-4 questions")
    need(psum["checked"] == psum["check_ok"] == 282 and not psum["problems"],
         "prompt export: the 282 multi-hop requests were not all reproduced")
    need(all(prompts[k]["check_ok"] and prompts[k]["rewrite_from_run_cache"] for k in mh),
         "prompt export: a multi-hop question not checked or its rewrite not from the run's cache")
    need(all(r["prompt"][:r["prompt"].find(MEM)] == lm[k]["prompt"][:lm[k]["prompt"].find(MEM)]
             and r["prompt"][r["prompt"].rfind(QUE):] == lm[k]["prompt"][lm[k]["prompt"].rfind(QUE):]
             for k, r in prompts.items()), "prompt export: LightMem's template (head, question tail) not kept")
    rewrites = read_jsonl(pdir / "scratch" / "api_usage.jsonl") if (pdir / "scratch" / "api_usage.jsonl").exists() else []
    need(len(rewrites) == psum["new_rewrite_calls"] == len(want) - len(mh),
         f"prompt export: {len(rewrites)} new query rewrites, expected {len(want) - len(mh)}")
    need({r["stage"] for r in rewrites} <= {"query_rewrite"}, "prompt export: calls other than query rewrites")
    # --- the run
    ans = {t: {r["key"]: r for r in read_jsonl(run / f"answers.{t}.jsonl")} for t in TAGS}
    need(set(ans["amem"]) == want - mh, "answers.amem: not the 1258 category 2-4 questions")
    need(set(ans["amem_memvenus"]) == want, "answers.amem_memvenus: not the 1540 category 1-4 questions")
    for t in TAGS:
        need(all(r["host_prompt_sha256"] == prompts[k]["prompt_sha256"] for k, r in ans[t].items()),
             f"answers.{t}: a host prompt differs from the export")
    need(all(r["prompt_sha256"] == r["host_prompt_sha256"] for r in ans["amem"].values()),
         "answers.amem: something was inserted into the host prompt")
    need(all(r["prompt_sha256"] != r["host_prompt_sha256"] for r in ans["amem_memvenus"].values()),
         "answers.amem_memvenus: a prompt has no notes inserted")
    s = json.loads((run / "read_settings.json").read_text(encoding="utf-8"))
    e1 = json.loads((Path(f"{E1}_memvenus") / "read_settings.json").read_text(encoding="utf-8"))
    need({x: v for x, v in s.items() if x in e1} == e1, "read settings differ from the LightMem host run (E1)")
    method = {}
    for p in (KEVFLAT / "answers.lightmem_memvenus.jsonl", Path(f"{E1}_memvenus/answers.lightmem_memvenus.jsonl")):
        method.update({r["key"]: r for r in read_jsonl(p)})
    picks = lambda r: [(x["id"], x["verdict"]) for x in r["memvenus"]["selected"]]  # noqa: E731
    same = sum(ans["amem_memvenus"][k]["memvenus"]["view"] == method[k]["memvenus"]["view"] for k in want)
    need(same == len(want), f"inserted notes identical to the LightMem host run for only {same} of {len(want)} questions")
    pick_diff = sorted(k for k in want if picks(ans["amem_memvenus"][k]) != picks(method[k]))
    need(len(pick_diff) <= 5, f"selections differ from the LightMem host run for {len(pick_diff)} questions")
    use = read_jsonl(run / "usage.jsonl")
    live_parse = sum(1 for r in use if r["stage"] == "parse" and not r.get("cached"))
    need(live_parse == 0, f"{live_parse} question parses were asked live (expected the method's cache)")
    live_kev = [r for r in read_jsonl(run / "usage_kev.jsonl") if not r.get("cached")]
    need(not live_kev, f"{len(live_kev)} live Kev calls (expected the method's cache)")
    paid = [r for r in use if not r.get("cached")]
    by_mode = {m: [r for r in paid if (r.get("meta") or {}).get("mode") == m] for m in ("amem", "amem+memvenus")}
    tok = {m: round(sum(r["prompt_tokens"] for r in v) / max(1, len(v)), 1) for m, v in by_mode.items()}
    # --- the comparison: A-MEM alone = the frozen run's multi-hop answers + this run's categories 2-4
    cmp_ans = {t: {r["key"]: r for r in read_jsonl(cmp / f"answers.{t}.jsonl")} for t in TAGS}
    need(set(cmp_ans["amem"]) == want and set(cmp_ans["amem_memvenus"]) == want, "compare: not 1540 questions per arm")
    need(all(cmp_ans["amem"][k]["prediction"] == (ans["amem"][k]["prediction"] if k in ans["amem"]
                                                  else prompts[k]["saved_prediction"]) for k in want),
         "compare answers.amem: not the frozen multi-hop answers plus this run's")
    saved_frozen = {}
    for k in mh:
        sid, op = prompts[k]["sample_id"], prompts[k]["amem_op_index"]
        saved_frozen[k] = json.loads((AMEM_RUN / "answers" / sid / f"{op:04d}.json").read_text(encoding="utf-8"))["prediction"]
    need(all(saved_frozen[k] == prompts[k]["saved_prediction"] for k in mh), "saved multi-hop answers differ from the run's")
    need({k: r["prediction"] for k, r in cmp_ans["amem_memvenus"].items()} ==
         {k: r["prediction"] for k, r in ans["amem_memvenus"].items()}, "compare answers.amem_memvenus differ from the run")
    f1 = {t: {k: locomo_f1.official_score(r["prediction"], QA[k].answer_raw, QA[k].category)
              for k, r in cmp_ans[t].items()} for t in TAGS}
    for t in TAGS:
        stored = {r["key"]: r["f1"] for r in read_jsonl(cmp / f"scores.{t}.jsonl")}
        need(set(stored) == want and all(abs(f1[t][k] - stored[k]) <= 1e-12 for k in stored),
             f"scores.{t}: stored F1 differs from recomputation")
    report = (cmp / "host_report.md").read_text(encoding="utf-8")
    need("PROBLEMS" not in report, "host_report.md reports problems")
    keys = sorted(want)
    held = [x for x in keys if not x.startswith("conv-50#")]
    overall = {"all": paired(f1["amem"], f1["amem_memvenus"], keys, "amem", "amem_memvenus"),
               "held_out": paired(f1["amem"], f1["amem_memvenus"], held, "amem", "amem_memvenus")}
    by_cat = {n: {"all": paired(f1["amem"], f1["amem_memvenus"], [x for x in keys if QA[x].category == c], "amem", "amem_memvenus"),
                  "held_out": paired(f1["amem"], f1["amem_memvenus"], [x for x in held if QA[x].category == c], "amem", "amem_memvenus")}
              for c, n in NAMES.items()}
    usage = tokens(run)
    rw = {"calls": len(rewrites), "prompt_tokens": sum(r["prompt_tokens"] for r in rewrites),
          "completion_tokens": sum(r["completion_tokens"] for r in rewrites)}
    yuan = round((usage["prompt_tokens"] + rw["prompt_tokens"]) * 0.8 / 1e6
                 + (usage["completion_tokens"] + rw["completion_tokens"]) * 2 / 1e6, 2)
    entries = [
        {"run_id": pdir.name, "kind": "preparation", "status": "complete", "include_in_comparison": False,
         "path": rel(pdir), "experiment_plan_id": "C2",
         "method": "A-MEM's answer prompts for LoCoMo categories 1-4, rebuilt from the frozen A-MEM run with its own code "
                   "(tools/dump_amem_prompts.py): the saved memory of each conversation, A-MEM's query rewrite, 60 seed "
                   "notes plus links, deduplicated and capped at 60, in the run's answer template (LightMem's)",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1, 2, 3, 4], "questions": len(want),
         "amem_run": AMEM_RUN.name, "output_sha256": psum["output_sha256"],
         "approx_tokens_by_category": psum["approx_tokens_by_category"], "query_rewrite_api_usage": rw,
         "notes": ["All 282 multi-hop answer requests of the frozen run reproduced (request hash and retrieved note ids); "
                   "their query rewrites came from the run's response cache.",
                   f"The other {len(want) - len(mh)} questions got new query rewrites with the run's request parameters "
                   f"(qwen-plus, temperature 0.1, top_p 0.1, JSON), operation ids {psum['new_op_offset']} + LoCoMo index.",
                   "A-MEM's notes carry the context and tags written by memory evolution, so its prompts are long "
                   "(about 32k tokens per question)."],
         "registered_at": now},
        {"run_id": run.name, "kind": "ablation", "status": "verified", "include_in_comparison": True, "path": rel(run),
         "experiment_plan_id": "C2/C3",
         "method": "A-MEM as a host for the component: A-MEM alone (categories 2-4; multi-hop from the frozen run) and "
                   "A-MEM + component (compact_kev_flat, categories 1-4), with the same entry store, read settings, notes, "
                   "answer model and request shape as the LightMem, Mem0 and RAG host runs",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [1, 2, 3, 4],
         "expected_questions": len(want), "metric": "locomo_official_f1",
         "f1_pct": {t: round(100 * sum(v.values()) / len(v), 2) for t, v in f1.items()},
         "protocol_id": PROTOCOL, "build_source_run": BUILD.name, "host_prompts": pdir.name, "read_settings": s,
         "prompt_tokens_per_question": tok, "incremental_api_tokens": usage, "approx_yuan_incl_rewrites": yuan,
         "kev_usage": kev_usage(run), "cache_seed": (run / "cache_seed.txt").read_text(encoding="utf-8"),
         "comparison_run": cmp.name, "registered_at": now,
         "notes": [f"Inserted notes (view text) identical to the LightMem host run for {same} of {len(want)} questions; "
                   f"selections differ for {len(pick_diff)} {pick_diff} (cut-off near-ties, not in the view).",
                   "The 282 multi-hop A-MEM-alone answers are the frozen run's saved answers to the same request."],
         "verification": {"checks": ["host prompt hash = export", "nothing inserted in the A-MEM arm",
                                     "notes inserted in every A-MEM + component prompt", "read settings = E1",
                                     "inserted notes identical to the LightMem host run", "no live parse or Kev call",
                                     "saved multi-hop answers = the frozen run's", "official F1 recomputed = stored"],
                          "passed": True}},
        {"run_id": cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False, "path": rel(cmp),
         "experiment_plan_id": "C2/C3",
         "method": "A-MEM alone vs A-MEM + component, official F1 by category with paired bootstrap CIs (all and held-out)",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1, 2, 3, 4], "questions": len(want),
         "metric": "locomo_official_f1", "protocol_id": PROTOCOL, "paired": {"overall": overall, "by_category": by_cat},
         "report": report, "registered_at": now,
         "verification": {"checks": ["official F1 recomputed = stored", "answers = the run's and the frozen run's"],
                          "passed": True}},
    ]
    print(json.dumps({"f1_pct": entries[1]["f1_pct"], "overall": overall,
                      "by_category": {n: v["all"]["diff"] for n, v in by_cat.items()}, "tokens": tok, "yuan": yuan,
                      "rewrites": rw, "same_notes": same, "pick_diff": pick_diff, "problems": problems[:10]}, indent=1))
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
        temp = index.with_name("index.amemhost.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present): "
          f"{Counter(e['kind'] for e in added)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
