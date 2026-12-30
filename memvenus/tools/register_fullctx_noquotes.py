"""Verify and register (experiments/index.json, idempotent) the full-context reference on LoCoMo categories 1-4 with its
gpt-5.5 judge, and the no-source-turns ablation on multi-hop. No API calls.

  python tools/register_fullctx_noquotes.py <fullctx-cat234-run> <fullctx-compare> <fullctx-judge> \
      <noquotes-run> <noquotes-compare> [--write]

<fullctx-cat234-run>  run.py answer --mode lightmem_full on categories 2-4 (LightMem's template, the whole conversation
                      instead of its memories); multi-hop comes from the 2026-11-13 run with the same mode and prompts
<fullctx-compare>     answers.full (1,540: both runs), answers.component, answers.lightmem_saved, scores
<fullctx-judge>       gpt-5.5 labels of answers.full; labels of component and lightmem_saved re-derived from the cache
<noquotes-run>        lightmem+memvenus, compact_kev_flat with quotes_per_entry=0 and quotes_maybe=0, multi-hop
<noquotes-compare>    answers.noquotes and answers.component (282 multi-hop)
Every judge label is re-derived offline from the judge run's cache. Back up index.json before --write.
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

from attribute_gain import set_f1  # noqa: E402
from register_compact_runs import PAPER, QA, read_jsonl, rel, sha, tokens  # noqa: E402
from register_mem0_host import paired  # noqa: E402

from memvenus import locomo_f1  # noqa: E402
from memvenus.evaluate import JUDGE_PROMPT_SHA256, judge_answer  # noqa: E402
from memvenus.llm import ChatClient, EndpointConfig  # noqa: E402
from memvenus.reader import CANDIDATE_DEFAULTS  # noqa: E402

ABL = PAPER / "experiments/ablations/ledger_v0/locomo/qwen-plus-2025-12-01"
E1_CMP = ABL / "ledgerv0_locomo_qwenplus_e1cat234_20261117_compare"
E1_JUDGE = ABL / "ledgerv0_locomo_qwenplus_e1judge_gpt55_20261118"
KEVFLAT = ABL / "ledgerv0_locomo_qwenplus_kevflat_20261117_ledger"
FULL_MH = PAPER / ("experiments/baselines/full_context/locomo/qwen-plus-2025-12-01/"
                   "fullctx_locomo_qwenplus_lightmemprompt_multihop_20261113_084250")
PROMPTS60 = PAPER / ("experiments/components/ledger_v0/locomo/qwen-plus-2025-12-01/"
                     "lightmem_locomo_qwenplus_cat1234_prompts_20261117_083309/lightmem_prompts.jsonl")
CONFIG = PAPER / "configs/private/ledger_v0_locomo_judge_gpt55.toml"
NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}


def main() -> int:
    fc_run, fc_cmp, fc_jdg, nq_run, nq_cmp = (Path(x).resolve() for x in sys.argv[1:6])
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    want = {k for k, q in QA.items() if q.category in NAMES}
    mh = {k for k in want if QA[k].category == 1}
    lm = {r["key"]: r for r in read_jsonl(PROMPTS60)}

    # ---------------- full context, categories 1-4
    c234 = {r["key"]: r for r in read_jsonl(fc_run / "answers.lightmem_full.jsonl")}
    c1 = {r["key"]: r for r in read_jsonl(FULL_MH / "answers.lightmem_full.jsonl")}
    need(set(c234) == want - mh and set(c1) == mh, "full context: not 1,258 + 282 questions")
    need(all(r["mode"] == "lightmem_full" and r["host_prompt_sha256"] == lm[k]["prompt_sha256"]
             and r["prompt_sha256"] != r["host_prompt_sha256"] for k, r in {**c1, **c234}.items()),
         "full context: a row is not lightmem_full on the 60-memory LightMem prompt")
    full = {r["key"]: r["prediction"] for r in read_jsonl(fc_cmp / "answers.full.jsonl")}
    need(full == {k: r["prediction"] for k, r in {**c1, **c234}.items()}, "answers.full differs from the two runs")
    for tag, src in (("component", E1_CMP / "answers.component.jsonl"), ("lightmem_saved", E1_CMP / "answers.lightmem_saved.jsonl")):
        need(sha(fc_cmp / f"answers.{tag}.jsonl") == sha(src), f"fullctx compare answers.{tag}: not the E1 comparison's")
    f1 = {}
    for tag in ("lightmem_saved", "full", "component"):
        rows = {r["key"]: r for r in read_jsonl(fc_cmp / f"answers.{tag}.jsonl")}
        sc = {r["key"]: r["f1"] for r in read_jsonl(fc_cmp / f"scores.{tag}.jsonl")}
        f1[tag] = {k: locomo_f1.official_score(r["prediction"], QA[k].answer_raw, QA[k].category) for k, r in rows.items()}
        need(set(rows) == want == set(sc) and all(abs(f1[tag][k] - sc[k]) <= 1e-12 for k in sc),
             f"fullctx scores.{tag}: not 1,540 or differ from recomputation")
    # judge labels, all three answer sets, re-derived from the judge run's cache
    raw = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["judge"]
    ep = EndpointConfig.from_dict("judge", raw)
    need((ep.model, ep.temperature, ep.extra_body, ep.json_mode) == ("gpt-5.5", 0.0, {"reasoning_effort": "none"}, True),
         "judge config: not gpt-5.5 / temperature 0 / reasoning off / JSON mode")
    client = ChatClient(ep, cache_dir=fc_jdg / "cache", offline=True)
    lab: dict[str, dict[str, int]] = {}
    for tag in ("lightmem_saved", "full", "component"):
        need(sha(fc_jdg / f"answers.{tag}.jsonl") == sha(fc_cmp / f"answers.{tag}.jsonl"), f"judge answers.{tag}: not the comparison's")
        judged = read_jsonl(fc_jdg / f"judged.{tag}.jsonl")
        need({r["key"] for r in judged} == want and len(judged) == len(want), f"judged.{tag}: not the 1,540 keys")
        lab[tag] = {}
        for r in judged:
            k = r["key"]
            need(r["judge"]["model"] == "gpt-5.5" and r["judge"]["prompt_sha256"] == JUDGE_PROMPT_SHA256, f"judged.{tag} {k}: judge")
            try:
                again = judge_answer(client, QA[k].question, QA[k].answer_raw, r["prediction"])
            except Exception as e:  # noqa: BLE001  (offline: a missing cache entry raises)
                problems.append(f"judged.{tag} {k}: not re-derivable from the cache ({type(e).__name__})")
                continue
            need(again == r["judge"]["correct"], f"judged.{tag} {k}: label differs from the cached response")
            lab[tag][k] = r["judge"]["correct"]
    for tag in ("lightmem_saved", "component"):
        e1 = {r["key"]: r["judge"]["correct"] for r in read_jsonl(E1_JUDGE / f"judged.{tag}.jsonl")}
        need(e1 == lab[tag], f"judged.{tag}: labels differ from the E1 judge run")
    models = Counter(json.loads(p.read_text(encoding="utf-8")).get("response_model") for p in (fc_jdg / "cache").glob("*/*.json"))
    need(set(models) <= {"gpt-5.5", "gpt-5.5-2026-04-24"}, f"endpoint returned other models: {dict(models)}")

    # ---------------- no source turns, multi-hop
    nq = {r["key"]: r for r in read_jsonl(nq_run / "answers.lightmem_ledger.jsonl")}
    meth = {r["key"]: r for r in read_jsonl(KEVFLAT / "answers.lightmem_ledger.jsonl")}
    s = json.loads((nq_run / "read_settings.json").read_text(encoding="utf-8"))
    # the method run predates the candidate settings; it used their defaults (scope, no candidate file)
    ms = {**CANDIDATE_DEFAULTS, **json.loads((KEVFLAT / "read_settings.json").read_text(encoding="utf-8"))}
    need(set(nq) == mh, "no source turns: not the 282 multi-hop questions")
    need((s["quotes_per_entry"], s["quotes_maybe"]) == (0, 0) and
         {k: v for k, v in s.items() if k not in ("quotes_per_entry", "quotes_maybe")} ==
         {k: v for k, v in ms.items() if k not in ("quotes_per_entry", "quotes_maybe")},
         "no source turns: read settings differ from the method beyond the quotes")
    picks = lambda r: [(x["id"], x["verdict"]) for x in r["memvenus"]["selected"]]  # noqa: E731
    need(all(picks(nq[k]) == picks(meth[k]) for k in mh), "no source turns: a selection differs from the method's")
    need(all(': "' not in line for r in nq.values() for line in r["memvenus"]["view"].splitlines()),
         "no source turns: a quoted turn remains in a view")
    need(all(r["host_prompt_sha256"] == lm[k]["prompt_sha256"] for k, r in nq.items()), "no source turns: host prompt")
    live_kev = [r for r in read_jsonl(nq_run / "usage_kev.jsonl") if not r.get("cached")]
    need(not live_kev, f"no source turns: {len(live_kev)} live Kev calls")
    need({r["key"]: r["prediction"] for r in read_jsonl(nq_cmp / "answers.noquotes.jsonl")} ==
         {k: r["prediction"] for k, r in nq.items()}, "no-quotes compare answers differ from the run")
    nqf1 = {k: locomo_f1.official_score(r["prediction"], QA[k].answer_raw, 1) for k, r in nq.items()}
    cf1 = {k: f1["component"][k] for k in mh}
    strict = {t: {k: set_f1(p, QA[k].answer_raw)[2] for k, p in d.items()} for t, d in
              (("component", {k: meth[k]["prediction"] for k in mh}), ("noquotes", {k: r["prediction"] for k, r in nq.items()}))}
    need(all(meth[k]["prediction"] == json.loads(x)["prediction"] for x in (E1_CMP / "answers.component.jsonl").read_text(encoding="utf-8").splitlines()
             for k in [json.loads(x)["key"]] if k in mh), "kevflat answers differ from the E1 component answers")

    keys = sorted(want)
    held = [k for k in keys if not k.startswith("conv-50#")]
    by_cat = lambda m, c: round(100 * sum(v for k, v in m.items() if QA[k].category == c) / sum(QA[k].category == c for k in m), 2)  # noqa: E731
    fc_tab = {t: {"f1": {"all": round(100 * sum(f1[t].values()) / len(keys), 2), **{NAMES[c]: by_cat(f1[t], c) for c in NAMES}},
                  "judge": {"all": round(100 * sum(lab[t].values()) / len(keys), 2), **{NAMES[c]: by_cat(lab[t], c) for c in NAMES}}}
              for t in ("lightmem_saved", "full", "component")}
    fc_pair = {f"{m}_component_vs_full": {
        name: {"all": paired(d["full"], d["component"], [k for k in keys if sel(k)], "full", "component"),
               "held_out": paired(d["full"], d["component"], [k for k in held if sel(k)], "full", "component")}
        for name, sel in [("all", lambda k: True)] + [(NAMES[c], (lambda c: lambda k: QA[k].category == c)(c)) for c in NAMES]}
        for m, d in (("f1", f1), ("judge", lab))}
    mhk = sorted(mh)
    mh_held = [k for k in mhk if not k.startswith("conv-50#")]
    nq_pair = {"f1": {"all": paired(cf1, nqf1, mhk, "component", "noquotes"),
                      "held_out": paired(cf1, nqf1, mh_held, "component", "noquotes")},
               "strict": {"all": paired(strict["component"], strict["noquotes"], mhk, "component", "noquotes")}}
    fc_tok = tokens(fc_run)
    nq_tok = tokens(nq_run)
    jtok = tokens(fc_jdg)
    yuan = lambda t: round((t["prompt_tokens"] * 0.8 + t["completion_tokens"] * 2) / 1e6, 2)  # noqa: E731
    entries = [
        {"run_id": fc_run.name, "kind": "baseline", "status": "verified", "include_in_comparison": True, "path": rel(fc_run),
         "experiment_plan_id": "C4",
         "method": "Full-context reference, LoCoMo categories 2-4: LightMem's answer prompt with its retrieved memories "
                   "replaced by the whole conversation (mode lightmem_full), qwen-plus-2025-12-01, temperature 0, thinking "
                   "off; multi-hop from fullctx_locomo_qwenplus_lightmemprompt_multihop_20261113_084250 (same mode, prompts)",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [2, 3, 4],
         "expected_questions": len(c234), "metric": "locomo_official_f1", "host_prompts": PROMPTS60.parent.name,
         "f1_pct_by_category": {NAMES[c]: by_cat({k: f1["full"][k] for k in c234}, c) for c in (2, 3, 4)},
         "incremental_api_tokens": fc_tok, "approx_yuan": yuan(fc_tok),
         "prompt_tokens_per_question": round(fc_tok["prompt_tokens"] / max(1, fc_tok["calls"]), 1), "registered_at": now,
         "notes": ["Three questions (conv-26#0, conv-30#0, conv-42#0) were answered first as a trial in the same run."],
         "verification": {"checks": ["1,258 answers, mode lightmem_full", "host prompt hash = the 60-memory export"],
                          "passed": True}},
        {"run_id": fc_cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False, "path": rel(fc_cmp),
         "experiment_plan_id": "C4",
         "method": "Full context (1,540: the 2026-11-13 multi-hop run and the 2026-11-19 categories 2-4 run) vs LightMem "
                   "saved answers and LightMem + component, official F1 by category",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1, 2, 3, 4], "questions": len(keys),
         "metric": "locomo_official_f1", "table": fc_tab, "paired": {"f1_component_vs_full": fc_pair["f1_component_vs_full"]},
         "sources": (fc_cmp / "sources.txt").read_text(encoding="utf-8").splitlines(), "registered_at": now,
         "verification": {"checks": ["official F1 recomputed = stored", "answers.full = the two runs",
                                     "component and lightmem_saved = the E1 comparison"], "passed": True}},
        {"run_id": fc_jdg.name, "kind": "comparison", "status": "verified", "include_in_comparison": True, "path": rel(fc_jdg),
         "experiment_plan_id": "C4/C5",
         "method": "gpt-5.5 judge (LightMem/Mem0 rubric) of the full-context answers on LoCoMo categories 1-4; LightMem and "
                   "LightMem + component labels re-derived from the cache (identical to the E1 judge run)",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": "gpt-5.5", "categories": [1, 2, 3, 4],
         "questions": len(keys), "metric": "llm_judge_accuracy", "judge_prompt_sha256": JUDGE_PROMPT_SHA256,
         "judge_config": rel(CONFIG), "table": fc_tab, "paired": {"judge_component_vs_full": fc_pair["judge_component_vs_full"]},
         "incremental_api_tokens": jtok, "response_models": dict(models), "registered_at": now,
         "verification": {"checks": ["every label re-derived offline from the cache", "E1 labels unchanged",
                                     "judge config gpt-5.5 / T=0 / reasoning off / JSON"], "passed": True}},
        {"run_id": nq_run.name, "kind": "ablation", "status": "verified", "include_in_comparison": True, "path": rel(nq_run),
         "experiment_plan_id": "E1 (ablation: no source turns)",
         "method": "Ablation, LoCoMo multi-hop: LightMem + component with the view's quoted source turns removed "
                   "(compact_kev_flat, quotes_per_entry=0, quotes_maybe=0); the same selection, from the method's caches",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [1],
         "expected_questions": 282, "metric": "locomo_official_f1", "f1_pct": round(100 * sum(nqf1.values()) / 282, 2),
         "read_settings": s, "incremental_api_tokens": nq_tok, "approx_yuan": yuan(nq_tok), "comparison_run": nq_cmp.name,
         "paired_vs_method": nq_pair, "registered_at": now,
         "notes": ["Two questions (conv-26#3, conv-41#2) were answered first as a trial in the same run.",
                   "Selected entries and verdicts identical to the method for 282/282 questions; no quoted turn in any view."],
         "verification": {"checks": ["282 answers", "read settings = method except quotes", "selection = method",
                                     "no quoted turn in the views", "no live Kev call"], "passed": True}},
        {"run_id": nq_cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False, "path": rel(nq_cmp),
         "experiment_plan_id": "E1 (ablation: no source turns)",
         "method": "Method vs no source turns, LoCoMo multi-hop, official F1 and strict item-set F1",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1], "questions": 282,
         "metric": "locomo_official_f1", "paired": nq_pair,
         "report": (nq_cmp / "compare_noquotes.md").read_text(encoding="utf-8"), "registered_at": now,
         "verification": {"checks": ["official F1 recomputed"], "passed": True}},
    ]
    print(json.dumps({"fullctx": fc_tab, "fullctx_component_vs_full": {m: v["all"]["all"] for m, v in fc_pair.items()},
                      "noquotes": nq_pair, "yuan": {"fullctx": yuan(fc_tok), "noquotes": yuan(nq_tok)},
                      "judge_calls": jtok["calls"], "problems": problems[:10]}, indent=1))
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
        temp = index.with_name("index.fullctxnoquotes.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present): "
          f"{Counter(e['kind'] for e in added)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
