"""Verify the Mem0-host runs (Mem0 alone vs Mem0 + component, categories 1-4) and the gpt-5.5 judge run, and
register them in experiments/index.json (idempotent). No API calls.

  python tools/register_mem0_host.py <out-prefix> [--write]

<out-prefix>/_memvenus          answers.mem0.jsonl, answers.mem0_memvenus.jsonl (both arms, one run)
<out-prefix>/_compare         official-F1 comparison, two arms
<out-prefix>/_judge           gpt-5.5 labels of both arms, re-derived offline from the run's response cache
plus the Mem0 prompt export under runs/components/mem0_locomo_qwenplus_cat1234_prompts.

Back up index.json before --write; same locking convention as tools/register_e1.py.
"""
import fcntl
import json
import os
import sys
import tomllib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from register_compact_runs import PAPER, QA, read_jsonl, rel, sha, tokens  # noqa: E402

from memvenus import locomo_f1  # noqa: E402
from memvenus.cli import _bootstrap_ci  # noqa: E402
from memvenus.evaluate import JUDGE_PROMPT_SHA256, judge_answer  # noqa: E402
from memvenus.llm import ChatClient, EndpointConfig  # noqa: E402

ABL = PAPER / "experiments/ablations/memvenus_v0/locomo/qwen-plus-2025-12-01"
E1 = ABL / "memvenus_v0_locomo_qwenplus_e1cat234"
BASE = Path("runs/components/mem0_locomo_qwenplus_cat1234_prompts")
BUILD = ABL / "memvenus_v0_locomo_qwenplus_compactbuild"
CONFIG = PAPER / "configs/private/memvenus_v0_locomo_judge_gpt55.toml"
MEM0_RUN = PAPER / "experiments/baselines/mem0/locomo/qwen-plus-2025-12-01/mem0_oss221_qwenplus_official_f1_multihop"
NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}
PROTOCOL = "memvenus_v0_mem0host_locomo_cat1234_qwenplus_f1_gpt55_judge_v1"
TAGS = ("mem0", "mem0_memvenus")


def paired(a: dict, b: dict, keys: list[str], na: str, nb: str) -> dict:
    d = [b[k] - a[k] for k in keys]
    lo, hi = _bootstrap_ci(d)
    return {"n": len(d), na: round(100 * sum(a[k] for k in keys) / len(keys), 2),
            nb: round(100 * sum(b[k] for k in keys) / len(keys), 2),
            "diff": round(100 * sum(d) / len(d), 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
            "better_worse_same": [sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d), sum(abs(x) <= 1e-9 for x in d)]}


def main() -> int:
    out = Path(sys.argv[1]).resolve()
    v2 = "--v2" in sys.argv  # the 29 questions re-answered with the LightMem host run's question parse, merged
    run, cmp, jdg = Path(f"{out}_memvenus"), Path(f"{out}_compare"), Path(f"{out}_judge")
    redo = Path(f"{out}_redo29_memvenus")
    if v2:
        cmp, jdg = Path(f"{out}_v2_compare"), Path(f"{out}_v2_judge")
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    want = {k for k, q in QA.items() if q.category in NAMES}
    # --- the prompt export
    psum = json.loads((BASE / "summary.json").read_text(encoding="utf-8"))
    need(sha(BASE / "mem0_prompts.jsonl") == psum["output_sha256"], "prompt export: file hash differs from summary")
    prompts = {r["key"]: r for r in read_jsonl(BASE / "mem0_prompts.jsonl")}
    need(set(prompts) == want and psum["report"].get("ok") == 282 and not psum["report"].get("mismatch"),
         "prompt export: not 1540 questions, or a stored Mem0 prompt mismatched")
    # --- the two answer arms (v2: the merged answer sets of the comparison directory)
    ans = {t: {r["key"]: r for r in read_jsonl((cmp if v2 else run) / f"answers.{t}.jsonl")} for t in TAGS}
    if v2:
        redone = {r["key"]: r for r in read_jsonl(redo / "answers.mem0_memvenus.jsonl")}
        first = {r["key"]: r for r in read_jsonl(run / "answers.mem0_memvenus.jsonl")}
        need(set(redone) == set((redo / "keys.txt").read_text(encoding="utf-8").strip().split(",")) and len(redone) == 29,
             "redo run: not the 29 listed questions")
        need(all(ans["mem0_memvenus"][k] == (redone[k] if k in redone else first[k]) for k in want),
             "v2 answers: not the first run with the 29 redone rows swapped in")
        need(read_jsonl(cmp / "answers.mem0.jsonl") == read_jsonl(run / "answers.mem0.jsonl"),
             "v2 answers.mem0: differs from the first run")
        need(not [r for r in read_jsonl(redo / "usage_kev.jsonl") if not r.get("cached")],
             "redo run: live Kev calls (expected the cache only)")
    for t in TAGS:
        need(set(ans[t]) == want, f"answers.{t}: not the 1540 category 1-4 questions")
        need(all(r["host_prompt_sha256"] == prompts[k]["prompt_sha256"] for k, r in ans[t].items()),
             f"answers.{t}: a host prompt differs from the export")
    need(all(r["prompt_sha256"] == r["host_prompt_sha256"] for r in ans["mem0"].values()),
         "answers.mem0: the prompt differs from the host prompt (nothing should be inserted)")
    need(all(r["prompt_sha256"] != r["host_prompt_sha256"] for r in ans["mem0_memvenus"].values()),
         "answers.mem0_memvenus: a prompt has no view inserted")
    s = json.loads((run / "read_settings.json").read_text(encoding="utf-8"))
    e1 = json.loads((Path(f"{E1}_memvenus") / "read_settings.json").read_text(encoding="utf-8"))
    need({k: v for k, v in s.items() if k in e1} == {k: v for k, v in e1.items()}, "read settings differ from E1")
    # views: identical to the LightMem-host run except where the question parse was drawn fresh
    m = {}
    for p in (ABL / "memvenus_v0_locomo_qwenplus_kevflat_memvenus/answers.lightmem_memvenus.jsonl",
              Path(f"{E1}_memvenus/answers.lightmem_memvenus.jsonl")):
        m.update({r["key"]: r for r in read_jsonl(p)})
    diff = [k for k in want if ans["mem0_memvenus"][k]["memvenus"]["view"] != m[k]["memvenus"]["view"]]
    need(all(ans["mem0_memvenus"][k]["memvenus"]["parsed"] != m[k]["memvenus"]["parsed"] for k in diff),
         "views differ from the LightMem host run while the question parse is the same")
    if v2:
        need(not diff, f"v2: {len(diff)} views still differ from the LightMem host run")
    live_parse = sum(1 for r in read_jsonl(run / "usage.jsonl") if r["stage"] == "parse" and not r.get("cached"))
    # --- official F1 from the answers
    f1 = {t: {k: locomo_f1.official_score(r["prediction"], QA[k].answer_raw, QA[k].category) for k, r in ans[t].items()}
          for t in TAGS}
    for t in TAGS:
        stored = {r["key"]: r["f1"] for r in read_jsonl(cmp / f"scores.{t}.jsonl")}
        need(set(stored) == want and all(abs(f1[t][k] - stored[k]) <= 1e-12 for k in stored),
             f"scores.{t}: stored F1 differs from recomputation")
    # --- the judge labels, re-derived from the cache with the run's own settings
    raw = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["judge"]
    ep = EndpointConfig.from_dict("judge", raw)
    need((ep.model, ep.temperature, ep.extra_body, ep.json_mode) == ("gpt-5.5", 0.0, {"reasoning_effort": "none"}, True),
         "judge config: not gpt-5.5 / temperature 0 / reasoning off / JSON mode")
    client = ChatClient(ep, cache_dir=jdg / "cache", offline=True)
    lab = {}
    for t in TAGS:
        judgements = read_jsonl(jdg / f"judged.{t}.jsonl")
        need({r["key"] for r in judgements} == want, f"judged.{t}: not the 1540 category 1-4 questions")
        lab[t] = {}
        for r in judgements:
            k = r["key"]
            need(r["prediction"] == ans[t][k]["prediction"], f"judged.{t} {k}: prediction differs from the answers")
            need(r["judge"]["model"] == "gpt-5.5" and r["judge"]["prompt_sha256"] == JUDGE_PROMPT_SHA256,
                 f"judged.{t} {k}: judge model or prompt hash")
            try:
                again = judge_answer(client, QA[k].question, QA[k].answer_raw, r["prediction"])
            except Exception as e:  # noqa: BLE001  (offline: a missing cache entry raises)
                problems.append(f"judged.{t} {k}: not re-derivable from the cache ({type(e).__name__})")
                continue
            need(again == r["judge"]["correct"], f"judged.{t} {k}: label differs from the cached response")
            lab[t][k] = r["judge"]["correct"]
    models = Counter(json.loads(p.read_text(encoding="utf-8")).get("response_model")
                     for p in (jdg / "cache").glob("*/*.json"))
    need(set(models) <= {"gpt-5.5", "gpt-5.5-2026-04-24"}, f"judge endpoint returned other models: {dict(models)}")

    keys = sorted(want)
    held = [k for k in keys if not k.startswith("conv-50#")]
    by_cat_f1 = {f"{c}_{n}": {"all": paired(f1["mem0"], f1["mem0_memvenus"], [k for k in keys if QA[k].category == c], "mem0", "mem0_memvenus"),
                              "held_out": paired(f1["mem0"], f1["mem0_memvenus"], [k for k in held if QA[k].category == c], "mem0", "mem0_memvenus")}
                 for c, n in NAMES.items()}
    by_cat_j = {f"{c}_{n}": {"all": paired(lab["mem0"], lab["mem0_memvenus"], [k for k in keys if QA[k].category == c], "mem0", "mem0_memvenus"),
                             "held_out": paired(lab["mem0"], lab["mem0_memvenus"], [k for k in held if QA[k].category == c], "mem0", "mem0_memvenus")}
                for c, n in NAMES.items()}
    overall = {"f1_all": paired(f1["mem0"], f1["mem0_memvenus"], keys, "mem0", "mem0_memvenus"),
               "f1_held_out": paired(f1["mem0"], f1["mem0_memvenus"], held, "mem0", "mem0_memvenus"),
               "judge_all": paired(lab["mem0"], lab["mem0_memvenus"], keys, "mem0", "mem0_memvenus"),
               "judge_held_out": paired(lab["mem0"], lab["mem0_memvenus"], held, "mem0", "mem0_memvenus")}
    usage, jusage = tokens(run), tokens(jdg)
    yuan = (usage["prompt_tokens"] * 0.8 + usage["completion_tokens"] * 2) / 1e6
    entries = [
        {"run_id": BASE.name, "kind": "preparation", "status": "complete", "include_in_comparison": False,
         "path": rel(BASE), "experiment_plan_id": "C1",
         "method": "Mem0's frozen answer prompts for LoCoMo categories 1-4 rebuilt without API calls "
                   "(tools/dump_mem0_prompts.py): copy of each conversation's Mem0 store, Mem0's native hybrid search "
                   "(vector + BM25, threshold 0.1, top 60, no rerank), Mem0's own answer template",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1, 2, 3, 4], "questions": 1540,
         "mem0_run": MEM0_RUN.name, "output_sha256": psum["output_sha256"], "check_report": psum["report"],
         "memory_count_mean": round(sum(r["retrieved_count"] for r in prompts.values()) / len(prompts), 2),
         "notes": ["282 of 1,540 questions had a stored prompt (Mem0's multi-hop run); all 282 matched byte for byte. "
                   "The other 1,258 had none to check against.",
                   "The run's own dataset.json holds category 1 only; the questions come from datasets/locomo/locomo10.json.",
                   "Mem0's telemetry Qdrant store is redirected to scratch (MEM0_DIR); the SDK's LLM client is replaced by "
                   "one that raises, so no model can be called; FASTEMBED_CACHE_PATH is set for BM25."],
         "registered_at": now},
        {"run_id": run.name, "kind": "ablation", "status": "verified", "include_in_comparison": True, "path": rel(run),
         "experiment_plan_id": "C2/C3",
         "method": "Mem0 as a host for the component: Mem0 alone and Mem0 + component (compact_kev_flat: Kev-0.8B "
                   "selector, 12% / 35%, flat view), LoCoMo categories 1-4, in Mem0's own answer prompt, with the same "
                   "entry store, read settings, answer model and request shape as the LightMem host run",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": "gpt-5.5", "categories": [1, 2, 3, 4],
         "expected_questions": 1540, "metric": "locomo_official_f1", "protocol_id": PROTOCOL,
         "build_source_run": BUILD.name, "host_prompts": BASE.name, "read_settings": s,
         "f1_pct": {t: round(100 * sum(f1[t].values()) / 1540, 2) for t in TAGS},
         "judge_accuracy_pct": {t: round(100 * sum(lab[t].values()) / len(keys), 2) for t in TAGS},
         "paired_vs_mem0": {"f1": overall["f1_all"], "f1_held_out": overall["f1_held_out"],
                            "judge": overall["judge_all"], "judge_held_out": overall["judge_held_out"]},
         "by_category": {"f1": by_cat_f1, "judge": by_cat_j},
         "evidence_coverage": {c: round(sum(v) / len(v), 4) for c in ("write_coverage", "select_coverage", "read_coverage")
                               for v in [[r["memvenus"][c] for r in ans["mem0_memvenus"].values() if r["memvenus"].get(c) is not None]]},
         "incremental_api_tokens": usage, "approx_yuan": round(yuan, 2), "judge_run": jdg.name,
         "judge_config": rel(CONFIG), "judge_prompt_sha256": JUDGE_PROMPT_SHA256,
         "judge_models_returned": dict(models), "comparison_run": cmp.name,
         "notes": ["Both arms answered in one run, so they share the prompts and the request shape.",
                   "Archived Mem0 multi-hop F1 is 48.21; this run's Mem0-alone arm scores 48.75 because both arms answer "
                   "from the rebuilt prompts; use the paired difference, and say so in the paper.",
                   f"The first attempts of this arm ran before the method runs' question-parse responses were copied in, "
                   f"so {live_parse} questions were parsed live (temperature 0.1). {len(diff)} of those parses differ "
                   "from the LightMem host run's; their Kev questions were not cached, so the arm was finished against a "
                   "live Kev server instead of --kev-offline. The view therefore differs from the LightMem host run on "
                   f"those {len(diff)} questions; on the other {1540 - len(diff)} it is identical. The Mem0-alone arm has "
                   "no view, so the Mem0 vs Mem0 + component comparison is unaffected.",
                   "conv-50 was inspected during development; held-out results exclude it."],
         "registered_at": now,
         "verification": {"checks": ["1540 unique category 1-4 keys per arm",
                                     "host prompt hash = Mem0 export, every row",
                                     "no-component arm keeps the host prompt; every component arm prompt has a view",
                                     "read settings = the LightMem host run",
                                     "views equal the LightMem host run except where the parse was drawn live",
                                     "stored official F1 = recomputation",
                                     "every judge label re-derived offline from the cached response",
                                     "judge model gpt-5.5 / prompt sha256 / returned models"],
                          "passed": not problems}},
        {"run_id": cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False, "path": rel(cmp),
         "experiment_plan_id": "C2/C3",
         "method": "Paired Mem0 vs Mem0 + component on LoCoMo categories 1-4: official F1 by category with bootstrap CIs",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1, 2, 3, 4], "questions": 1540,
         "metric": "locomo_official_f1", "protocol_id": PROTOCOL,
         "report": (cmp / "compare_mem0_host.md").read_text(encoding="utf-8"), "registered_at": now},
        {"run_id": jdg.name, "kind": "comparison", "status": "verified", "include_in_comparison": True, "path": rel(jdg),
         "experiment_plan_id": "C2/C3",
         "method": "gpt-5.5 judge (LightMem/Mem0 rubric) for the two Mem0-host answer sets, accuracy by category "
                   "with paired bootstrap CIs (all and held-out)",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": "gpt-5.5",
         "judge_models_returned": dict(models), "judge_endpoint": ep.base_url,
         "judge_parameters": {"temperature": ep.temperature, **ep.extra_body, "response_format": "json_object"},
         "judge_prompt_sha256": JUDGE_PROMPT_SHA256, "judge_config": rel(CONFIG),
         "categories": [1, 2, 3, 4], "questions": 1540, "metric": "llm_judge_accuracy", "protocol_id": PROTOCOL,
         "answer_source_run": run.name, "accuracy_pct": {t: round(100 * sum(lab[t].values()) / len(keys), 2) for t in TAGS},
         "paired_vs_mem0": {"judge": overall["judge_all"], "judge_held_out": overall["judge_held_out"]},
         "by_category": by_cat_j, "incremental_api_tokens": jusage,
         "report": (jdg / "judge_summary.md").read_text(encoding="utf-8"),
         "notes": ["Same judge config, rubric and request format as the E1 judge run (gpt-5.5, temperature 0, "
                   "reasoning off); identical (question, answer) pairs were served once from the response cache."],
         "registered_at": now,
         "verification": {"checks": ["1540 unique keys per arm, predictions = the answers",
                                     "every label re-derived offline from the cached response",
                                     "judge model and prompt hash"], "passed": not problems}},
    ]
    if v2:
        ru = tokens(redo)
        entries = [
            {"run_id": redo.name, "kind": "ablation", "status": "verified", "include_in_comparison": False,
             "path": rel(redo), "experiment_plan_id": "C2/C3",
             "method": "Mem0 + component, the 29 questions whose question parse had been drawn live in the first run, "
                       "re-answered with the LightMem host run's cached parse and Kev answers (--kev-offline)",
             "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1, 2, 3, 4], "questions": 29,
             "keys": sorted(redone), "read_settings": json.loads((redo / "read_settings.json").read_text(encoding="utf-8")),
             "incremental_api_tokens": ru, "supplements": run.name,
             "notes": ["Views and selections identical to the LightMem host run for all 29; predictions changed on "
                       f"{sum(redone[k]['prediction'] != first[k]['prediction'] for k in redone)}."],
             "registered_at": now, "verification": {"checks": ["29 listed keys", "no live Kev call"], "passed": not problems}},
            {**entries[2], "run_id": cmp.name, "path": rel(cmp), "status": "verified", "include_in_comparison": True,
             "method": "Paired Mem0 vs Mem0 + component on LoCoMo categories 1-4 (official F1 by category), with the 29 "
                       "re-answered questions merged in, so that every question shows the LightMem host run's view",
             "f1_pct": {t: round(100 * sum(f1[t].values()) / 1540, 2) for t in TAGS},
             "paired_vs_mem0": {"f1": overall["f1_all"], "f1_held_out": overall["f1_held_out"]},
             "by_category": by_cat_f1, "supersedes": f"{out.name}_compare",
             "sources": (cmp / "sources.txt").read_text(encoding="utf-8").splitlines(),
             "notes": ["Use this comparison (not the first one) for the paper: the view inserted into Mem0's prompt is "
                       "the LightMem host run's view for all 1,540 questions."]},
            {**entries[3], "run_id": jdg.name, "path": rel(jdg), "answer_source_run": cmp.name,
             "supersedes": f"{out.name}_judge",
             "notes": entries[3]["notes"] + ["Started from the first judge run's response cache; only the changed "
                                             "predictions were sent (5 paid calls)."]},
        ]
    print(json.dumps({"f1_pct": {t: round(100 * sum(f1[t].values()) / 1540, 2) for t in TAGS}, "judge_accuracy_pct": {t: round(100 * sum(lab[t].values()) / len(keys), 2) for t in TAGS},
                      "paired": {k: {kk: vv for kk, vv in v.items() if kk in ("diff", "ci95", "n")}
                                 for k, v in overall.items()},
                      "views_differing_from_lightmem": len(diff), "live_parses": live_parse,
                      "yuan": round(yuan, 2), "problems": problems[:10], "n_problems": len(problems)}, indent=1))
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
        temp = index.with_name("index.mem0host.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present): "
          f"{Counter(e['kind'] for e in added)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
