"""Verify the MemR3-on-LightMem runs (as released, and with the baselines' answer-length rule) and the four-arm
comparison, and register them in experiments/index.json (idempotent). No API calls.

  python tools/register_memr3_lightmem.py <memr3-run> <memr3-short-run> <compare-dir> [--write]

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
from register_mem0_host import paired  # noqa: E402

from memvenus import locomo_f1  # noqa: E402

E1 = PAPER / "experiments/ablations/ledger_v0/locomo/qwen-plus-2025-12-01/ledgerv0_locomo_qwenplus_e1cat234_20261117_compare"
MEMR3_COMMIT = "76aeb0d6a853e27c10525b14db04ec34fe8ef6a3"
ARMS = ("lightmem_saved", "component", "memr3_lightmem", "memr3_lightmem_short")
NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}
PROTOCOL = "ledgerv0_memr3_lightmem_locomo_cat1234_qwenplus_official_f1_v1"


def main() -> int:
    m_run, s_run, cmp = (Path(x).resolve() for x in sys.argv[1:4])
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    want = {k for k, q in QA.items() if q.category in NAMES}
    st = {r: json.loads((r / "settings.json").read_text(encoding="utf-8")) for r in (m_run, s_run)}
    for r, s in st.items():
        need(s["memr3_commit"] == MEMR3_COMMIT and (s["top_k"], s["max_iterations"], s["max_reflect_streak"]) == (15, 5, 1),
             f"{r.name}: not the pinned MemR3 commit or not 15 / 5 / 1")
        ep = s["endpoint"]
        need((ep["model"], ep["temperature"], ep["extra_body"]) == ("qwen-plus-2025-12-01", 0.0, {"enable_thinking": False}),
             f"{r.name}: endpoint is not qwen-plus-2025-12-01 / temperature 0 / thinking off")
    need("answer_length_rule" not in st[m_run] and st[s_run].get("answer_length_rule") == "8. The answer should be less than 5-6 words.",
         "length rule missing from the short run or present in the plain run")
    ans = {"memr3_lightmem": {r["key"]: r for r in read_jsonl(m_run / "answers.memr3_lightmem.jsonl")},
           "memr3_lightmem_short": {r["key"]: r for r in read_jsonl(s_run / "answers.memr3_lightmem_short.jsonl")}}
    for t, rows in ans.items():
        need(set(rows) == want and all(r["prediction"].strip() for r in rows.values()),
             f"{t}: not 1540 non-empty answers")
    same = sum(ans["memr3_lightmem"][k]["memr3"]["retrievals"] == ans["memr3_lightmem_short"][k]["memr3"]["retrievals"]
               and ans["memr3_lightmem"][k]["memr3"]["evidence"] == ans["memr3_lightmem_short"][k]["memr3"]["evidence"]
               for k in want)
    need(same == len(want), f"controller path differs between the two MemR3 arms for {len(want) - same} questions")
    short_use = read_jsonl(s_run / "usage.jsonl")
    live_gen = [r for r in short_use if r["stage"] == "memr3_generate" and not r.get("cached")]
    need(not live_gen, f"short run: {len(live_gen)} controller calls not from the plain run's cache")
    f1 = {}
    for t in ARMS:
        rows = {r["key"]: r for r in read_jsonl(cmp / f"answers.{t}.jsonl")}
        stored = {r["key"]: r["f1"] for r in read_jsonl(cmp / f"scores.{t}.jsonl")}
        f1[t] = {k: locomo_f1.official_score(r["prediction"], QA[k].answer_raw, QA[k].category) for k, r in rows.items()}
        need(set(rows) == want == set(stored) and all(abs(f1[t][k] - stored[k]) <= 1e-12 for k in stored),
             f"scores.{t}: not 1540 questions or stored F1 differs")
    for t in ("lightmem_saved", "component"):
        need(sha(cmp / f"answers.{t}.jsonl") == sha(E1 / f"answers.{t}.jsonl"), f"answers.{t}: not the E1 comparison's")
    for t in ("memr3_lightmem", "memr3_lightmem_short"):
        need({r["key"]: r["prediction"] for r in read_jsonl(cmp / f"answers.{t}.jsonl")} ==
             {k: r["prediction"] for k, r in ans[t].items()}, f"compare answers.{t} differ from the run")
    report = (cmp / "memr3_report.md").read_text(encoding="utf-8")
    need("PROBLEMS" not in report, "memr3_report.md reports problems")
    keys = sorted(want)
    held = [k for k in keys if not k.startswith("conv-50#")]
    pairs = (("lightmem_saved", "memr3_lightmem"), ("lightmem_saved", "memr3_lightmem_short"),
             ("memr3_lightmem", "component"), ("memr3_lightmem_short", "component"))
    over = {f"{b}_minus_{a}": {"all": paired(f1[a], f1[b], keys, a, b), "held_out": paired(f1[a], f1[b], held, a, b)}
            for a, b in pairs}
    usage = {r.name: tokens(r) for r in (m_run, s_run)}
    yuan = {n: round((u["prompt_tokens"] * 0.8 + u["completion_tokens"] * 2) / 1e6, 2) for n, u in usage.items()}
    words = {t: round(sum(len(str(r["prediction"]).split()) for r in read_jsonl(cmp / f"answers.{t}.jsonl")) / len(want), 1)
             for t in ARMS}
    entries = [
        {"run_id": m_run.name, "kind": "baseline", "status": "verified", "include_in_comparison": True, "path": rel(m_run),
         "experiment_plan_id": "plugin-memr3",
         "method": "MemR3 (Du et al., NeurIPS 2026; github.com/mbzuai-ai4bio/memr3 at 76aeb0d) as a plug-in on LightMem: "
                   "its released controller unchanged, LightMem's frozen store and combined retrieval as its backend "
                   "(top 15 unseen memories per retrieval, LightMem's memory format), 5 iterations, reflect streak 1; all "
                   "calls to qwen-plus-2025-12-01, temperature 0, thinking off (tools/run_memr3_lightmem.py)",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [1, 2, 3, 4],
         "expected_questions": len(want), "metric": "locomo_official_f1",
         "f1_pct": round(100 * sum(f1["memr3_lightmem"].values()) / len(want), 2), "answer_words": words["memr3_lightmem"],
         "protocol_id": PROTOCOL, "settings": st[m_run], "incremental_api_tokens": usage[m_run.name],
         "approx_yuan": yuan[m_run.name], "comparison_run": cmp.name, "registered_at": now,
         "notes": ["MemR3's final answer prompt omits rule 8 of the baselines' answer prompt in its own repository "
                   "('The answer should be less than 5-6 words.'); its answers average 142 words, so the official F1 "
                   "(token overlap) is very low. See the length-rule run for a length-matched comparison.",
                   "Paced first with 2 concurrent requests, then resumed with 8 (pacing.jsonl); requests unchanged."],
         "verification": {"checks": ["pinned commit, 15 / 5 / 1", "shared answer endpoint", "1540 non-empty answers",
                                     "official F1 recomputed = stored"], "passed": True}},
        {"run_id": s_run.name, "kind": "baseline", "status": "verified", "include_in_comparison": True, "path": rel(s_run),
         "experiment_plan_id": "plugin-memr3",
         "method": "MemR3 on LightMem with the baselines' answer-length rule ('The answer should be less than 5-6 words.', "
                   "from MemR3's prompts.py ANSWER_PROMPT and LightMem's prompt) added to its final answer prompt; every "
                   "controller call replayed from the plain run's cache, only the final answer call new",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": None, "categories": [1, 2, 3, 4],
         "expected_questions": len(want), "metric": "locomo_official_f1",
         "f1_pct": round(100 * sum(f1["memr3_lightmem_short"].values()) / len(want), 2),
         "answer_words": words["memr3_lightmem_short"], "protocol_id": PROTOCOL, "settings": st[s_run],
         "incremental_api_tokens": usage[s_run.name], "approx_yuan": yuan[s_run.name], "comparison_run": cmp.name,
         "registered_at": now,
         "notes": [f"Retrievals and evidence state identical to the plain run for {same} of {len(want)} questions; "
                   "no controller call was paid.",
                   "69 rate-limit waits (HTTP 429) were retried by the client (rate_limits.jsonl); no request failed."],
         "verification": {"checks": ["length rule only in this run", "controller path identical to the plain run",
                                     "no live controller call", "1540 non-empty answers", "official F1 recomputed = stored"],
                          "passed": True}},
        {"run_id": cmp.name, "kind": "comparison", "status": "complete", "include_in_comparison": False, "path": rel(cmp),
         "experiment_plan_id": "plugin-memr3",
         "method": "LightMem vs LightMem + component vs MemR3 on LightMem (as released / with the answer-length rule), "
                   "official F1 by category with paired bootstrap CIs, all and held-out",
         "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "categories": [1, 2, 3, 4], "questions": len(want),
         "metric": "locomo_official_f1", "protocol_id": PROTOCOL,
         "f1_pct": {t: round(100 * sum(v.values()) / len(want), 2) for t, v in f1.items()},
         "f1_pct_by_category": {t: {NAMES[c]: round(100 * sum(v[k] for k in keys if QA[k].category == c) /
                                                    sum(QA[k].category == c for k in keys), 2) for c in NAMES}
                                for t, v in f1.items()},
         "answer_words": words, "paired": over, "sources": (cmp / "sources.txt").read_text(encoding="utf-8").splitlines(),
         "report": report, "registered_at": now,
         "verification": {"checks": ["official F1 recomputed = stored", "LightMem and component answers = E1's"],
                          "passed": True}},
    ]
    print(json.dumps({"f1_pct": entries[2]["f1_pct"], "words": words, "paired_all": {k: (v["all"]["diff"], v["all"]["ci95"])
                      for k, v in over.items()}, "yuan": yuan, "same_path": same, "problems": problems}, indent=1))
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
        temp = index.with_name("index.memr3.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {len(added)} new entries (skipped {len(entries) - len(added)} already present): "
          f"{Counter(e['kind'] for e in added)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
