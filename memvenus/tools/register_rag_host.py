"""Verify the RAG-host runs (RAG alone vs RAG + component, LoCoMo categories 1-4) and register them in
experiments/index.json (idempotent). No API calls.

  python tools/register_rag_host.py <prompts-dir> <out-prefix> [--write]

<prompts-dir>         tools/build_rag_prompts.py output (rag_prompts.jsonl, rankings.jsonl, k_grid.json, summary.json)
<out-prefix>_memvenus   answers.rag.jsonl, answers.rag_memvenus.jsonl (both arms, one run; cache seeded from the method)
<out-prefix>_compare  official-F1 comparison of the two arms (tools/run_rag_host.sh compare, host_report.md)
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
LM60 = PAPER / ("experiments/components/memvenus_v0/locomo/qwen-plus-2025-12-01/"
                "lightmem_locomo_qwenplus_cat1234_prompts/lightmem_prompts.jsonl")
NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}
PROTOCOL = "memvenus_v0_raghost_locomo_cat1234_qwenplus_official_f1_v1"
TAGS = ("rag", "rag_memvenus")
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
    # --- the prompt export
    psum = json.loads((pdir / "summary.json").read_text(encoding="utf-8"))
    grid = json.loads((pdir / "k_grid.json").read_text(encoding="utf-8"))
    need(sha(pdir / "rag_prompts.jsonl") == psum["output_sha256"] and sha(pdir / "rankings.jsonl") == psum["rankings_sha256"],
         "prompt export: file hashes differ from the summary")
    prompts = {r["key"]: r for r in read_jsonl(pdir / "rag_prompts.jsonl")}
    lm = {r["key"]: r for r in read_jsonl(LM60)}
    k = psum["chosen_k"]
    need(set(prompts) == want, "prompt export: not the 1540 category 1-4 questions")
    need(sha(LM60) == psum["lightmem_prompts_sha256"], "prompt export: built from another LightMem prompt file")
    need(grid["chosen_k"] == k and min(grid["mean_approx_tokens_by_k"], key=lambda x: (
        abs(grid["mean_approx_tokens_by_k"][x] - grid["target_lightmem_mean_approx_tokens"]), int(x))) == str(k),
         "k is not the one the length rule picks")
    need(all(r["retrieved_count"] == k and r["lightmem_prompt_sha256"] == lm[key]["prompt_sha256"]
             and r["prompt"][:r["prompt"].find(MEM)] == lm[key]["prompt"][:lm[key]["prompt"].find(MEM)]
             and r["prompt"][r["prompt"].rfind(QUE):] == lm[key]["prompt"][lm[key]["prompt"].rfind(QUE):]
             for key, r in prompts.items()), "prompt export: not k turns, or LightMem's template not kept")
    # --- the two answer arms
    ans = {t: {r["key"]: r for r in read_jsonl(run / f"answers.{t}.jsonl")} for t in TAGS}
    for t in TAGS:
        need(set(ans[t]) == want, f"answers.{t}: not the 1540 category 1-4 questions")
        need(all(r["host_prompt_sha256"] == prompts[key]["prompt_sha256"] for key, r in ans[t].items()),
             f"answers.{t}: a host prompt differs from the export")
    need(all(r["prompt_sha256"] == r["host_prompt_sha256"] for r in ans["rag"].values()),
         "answers.rag: something was inserted into the host prompt")
    need(all(r["prompt_sha256"] != r["host_prompt_sha256"] for r in ans["rag_memvenus"].values()),
         "answers.rag_memvenus: a prompt has no notes inserted")
    s = json.loads((run / "read_settings.json").read_text(encoding="utf-8"))
    e1 = json.loads((Path(f"{E1}_memvenus") / "read_settings.json").read_text(encoding="utf-8"))
    need({x: v for x, v in s.items() if x in e1} == e1, "read settings differ from the LightMem host run (E1)")
    method = {}
    for p in (KEVFLAT / "answers.lightmem_memvenus.jsonl", Path(f"{E1}_memvenus/answers.lightmem_memvenus.jsonl")):
        method.update({r["key"]: r for r in read_jsonl(p)})
    picks = lambda r: [(x["id"], x["verdict"]) for x in r["memvenus"]["selected"]]  # noqa: E731
    same = sum(ans["rag_memvenus"][key]["memvenus"]["view"] == method[key]["memvenus"]["view"] for key in want)
    need(same == len(want), f"inserted notes identical to the LightMem host run for only {same} of {len(want)} questions")
    pick_diff = sorted(key for key in want if picks(ans["rag_memvenus"][key]) != picks(method[key]))
    # a selection may differ only at the cut-off, between entries that did not reach the view: E1 scored a few Kev
    # requests twice live (3rd-4th decimal apart) and the merged cache keeps the later value
    need(len(pick_diff) <= 5, f"selections differ from the LightMem host run for {len(pick_diff)} questions")
    use = read_jsonl(run / "usage.jsonl")
    live_parse = sum(1 for r in use if r["stage"] == "parse" and not r.get("cached"))
    need(live_parse == 0, f"{live_parse} question parses were asked live (expected the method's cache)")
    live_kev = [r for r in read_jsonl(run / "usage_kev.jsonl") if not r.get("cached")]
    need(not live_kev, f"{len(live_kev)} live Kev calls (expected the method's cache)")
    paid = [r for r in use if not r.get("cached")]
    by_mode = {m: [r for r in paid if (r.get("meta") or {}).get("mode") == m] for m in ("rag", "rag+memvenus")}
    tok = {m: round(sum(r["prompt_tokens"] for r in v) / max(1, len(v)), 1) for m, v in by_mode.items()}
    # --- official F1
    f1 = {t: {key: locomo_f1.official_score(r["prediction"], QA[key].answer_raw, QA[key].category)
              for key, r in ans[t].items()} for t in TAGS}
    for t in TAGS:
        stored = {r["key"]: r["f1"] for r in read_jsonl(cmp / f"scores.{t}.jsonl")}
        need(set(stored) == want and all(abs(f1[t][key] - stored[key]) <= 1e-12 for key in stored),
             f"scores.{t}: stored F1 differs from recomputation")
        need({r["key"]: r["prediction"] for r in read_jsonl(cmp / f"answers.{t}.jsonl")} ==
             {key: r["prediction"] for key, r in ans[t].items()}, f"compare answers.{t} differ from the run")
    report = (cmp / "host_report.md").read_text(encoding="utf-8")
    need("PROBLEMS" not in report, "host_report.md reports problems")
    keys = sorted(want)
    held = [x for x in keys if not x.startswith("conv-50#")]
    overall = {"all": paired(f1["rag"], f1["rag_memvenus"], keys, "rag", "rag_memvenus"),
               "held_out": paired(f1["rag"], f1["rag_memvenus"], held, "rag", "rag_memvenus")}
    by_cat = {n: {"all": paired(f1["rag"], f1["rag_memvenus"], [x for x in keys if QA[x].category == c], "rag", "rag_memvenus"),
                  "held_out": paired(f1["rag"], f1["rag_memvenus"], [x for x in held if QA[x].category == c], "rag", "rag_memvenus")}
              for c, n in NAMES.items()}
    usage = tokens(run)
    yuan = round((usage["prompt_tokens"] * 0.8 + usage["completion_tokens"] * 2) / 1e6, 2)
    entries = [
        {"run_id": pdir.name, "kind": "preparation", "status": "complete", "include_in_comparison": False,
         "path": rel(pdir), "experiment_plan_id": "B1",
         "method": f"RAG host prompts: plain dense retrieval (bge-m3) of the raw dialogue turns, top {k} turns per question "
                   "in LightMem's answer template (memory block replaced, LightMem's layout and date line); no API calls",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1, 2, 3, 4], "questions": len(want),
         "chosen_k": k, "k_rule": psum["k_rule"], "target_lightmem_mean_approx_tokens": psum["target_lightmem_mean_approx_tokens"],
         "rag_mean_approx_tokens": psum["rag_mean_approx_tokens"],
         "evidence_turn_recall_of_top_k": psum["evidence_turn_recall_of_top_k"], "model_files_sha256": psum["model_files_sha256"],
         "output_sha256": psum["output_sha256"], "rankings_sha256": psum["rankings_sha256"], "registered_at": now},
        {"run_id": run.name, "kind": "ablation", "status": "verified", "include_in_comparison": True, "path": rel(run),
         "experiment_plan_id": "B1/B2",
         "method": "RAG as a host for the component: RAG alone and RAG + component (compact_kev_flat: Kev-0.8B selector, "
                   "12% / 35%, flat view), LoCoMo categories 1-4, with the same entry store, read settings, notes, answer "
                   "model and request shape as the LightMem and Mem0 host runs",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [1, 2, 3, 4],
         "expected_questions": len(want), "metric": "locomo_official_f1",
         "f1_pct": {t: round(100 * sum(v.values()) / len(v), 2) for t, v in f1.items()},
         "protocol_id": PROTOCOL, "build_source_run": BUILD.name, "host_prompts": pdir.name, "read_settings": s,
         "prompt_tokens_per_question": tok, "incremental_api_tokens": usage, "approx_yuan": yuan,
         "kev_usage": kev_usage(run), "cache_seed": (run / "cache_seed.txt").read_text(encoding="utf-8"),
         "comparison_run": cmp.name, "registered_at": now,
         "notes": [f"Inserted notes (view text) identical to the LightMem host run for {same} of {len(want)} questions: "
                   "the method's question parses and Kev probabilities were copied in first and the run used --kev-offline "
                   "(no live parse or Kev call).",
                   f"Selected entries differ for {len(pick_diff)} question(s) {pick_diff}: one 'maybe' entry swapped at "
                   "the selection cut-off, neither in the view. The E1 run had scored 195 Kev requests twice live with "
                   "probabilities 3rd-4th decimal apart; the merged cache keeps the later value.",
                   "A 10-question trial (trial_keys.txt) was answered first in the same run; the full run resumed it."],
         "verification": {"checks": ["1540 answers per arm", "host prompt hash = export", "nothing inserted in the RAG arm",
                                     "notes inserted in every RAG + component prompt", "read settings = E1",
                                     "inserted notes identical to the LightMem host run", "no live parse or Kev call",
                                     "official F1 recomputed = stored"], "passed": True}},
        {"run_id": cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False, "path": rel(cmp),
         "experiment_plan_id": "B1/B2",
         "method": "RAG alone vs RAG + component, official F1 by category with paired bootstrap CIs (all and held-out)",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1, 2, 3, 4], "questions": len(want),
         "metric": "locomo_official_f1", "protocol_id": PROTOCOL, "paired": {"overall": overall, "by_category": by_cat},
         "report": report, "registered_at": now,
         "verification": {"checks": ["official F1 recomputed = stored", "answers = the run's"], "passed": True}},
    ]
    print(json.dumps({"f1_pct": entries[1]["f1_pct"], "overall": overall,
                      "by_category": {n: v["all"]["diff"] for n, v in by_cat.items()}, "tokens": tok, "yuan": yuan,
                      "same_notes": same, "pick_diff": pick_diff, "problems": problems[:10]}, indent=1))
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
        temp = index.with_name("index.raghost.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present): "
          f"{Counter(e['kind'] for e in added)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
