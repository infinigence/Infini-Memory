"""Verify the E1 LLM-judge run (gpt-5.5, LightMem/Mem0 rubric) and register it in experiments/index.json (idempotent).

  python tools/register_e1_judge.py <judge-run-dir> [--write]

Every label is re-derived offline from the run's response cache with the run's judge settings (a request that is not
cached fails, so no API call can happen). No secrets are read. Same locking convention as tools/register_e1.py;
back up index.json before --write.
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

from memvenus.cli import _bootstrap_ci  # noqa: E402
from memvenus.evaluate import JUDGE_PROMPT_SHA256, judge_answer  # noqa: E402
from memvenus.llm import ChatClient, EndpointConfig  # noqa: E402

ABL = PAPER / "experiments/ablations/ledger_v0/locomo/qwen-plus-2025-12-01"
E1_CMP = ABL / "ledgerv0_locomo_qwenplus_e1cat234_20261117_compare"
CONFIG = PAPER / "configs/private/ledger_v0_locomo_judge_gpt55.toml"
LIGHTMEM = "lightmem_qwenplus_512_07_full_20261111_173700"
PROTOCOL = "ledgerv0_lightmem_locomo_cat1234_gpt55_judge_v1"
NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}
TAGS = ("lightmem_saved", "component")


def paired(a: dict, b: dict, keys: list[str]) -> dict:
    d = [b[k] - a[k] for k in keys]
    lo, hi = _bootstrap_ci(d)
    return {"n": len(d), "lightmem": round(100 * sum(a[k] for k in keys) / len(keys), 2),
            "component": round(100 * sum(b[k] for k in keys) / len(keys), 2),
            "diff": round(100 * sum(d) / len(d), 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
            "component_better_worse_same": [d.count(1), d.count(-1), d.count(0)]}


def main() -> int:
    run = Path(sys.argv[1]).resolve()
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    want = {k for k, q in QA.items() if q.category in NAMES}
    # the answer copies are the E1 comparison's answer sets
    for line in (run / "sources.txt").read_text(encoding="utf-8").splitlines():
        digest, _, src = line.partition("  ")
        if len(digest) == 64 and src:
            need(sha(Path(src)) == digest == sha(run / Path(src).name), f"sources.txt: {Path(src).name} differs")
    for tag in TAGS:
        need(sha(run / f"answers.{tag}.jsonl") == sha(E1_CMP / f"answers.{tag}.jsonl"),
             f"answers.{tag}: not the E1 comparison's")

    # every label re-derived from the cache with the run's judge settings
    raw = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["judge"]
    ep = EndpointConfig.from_dict("judge", raw)
    need((ep.model, ep.temperature, ep.extra_body, ep.json_mode) == ("gpt-5.5", 0.0, {"reasoning_effort": "none"}, True),
         "judge config: not gpt-5.5 / temperature 0 / reasoning off / JSON mode")
    client = ChatClient(ep, cache_dir=run / "cache", offline=True)
    ans = {t: {r["key"]: r for r in read_jsonl(run / f"answers.{t}.jsonl")} for t in TAGS}
    lab: dict[str, dict[str, int]] = {}
    for t in TAGS:
        judged = read_jsonl(run / f"judged.{t}.jsonl")
        keys = [r["key"] for r in judged]
        need(len(keys) == len(set(keys)) and set(keys) == want == set(ans[t]), f"judged.{t}: not the 1540 category 1-4 keys")
        lab[t] = {}
        for r in judged:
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
    models = Counter(json.loads(p.read_text(encoding="utf-8")).get("response_model") for p in (run / "cache").glob("*/*.json"))
    need(set(models) <= {"gpt-5.5", "gpt-5.5-2026-04-24"}, f"endpoint returned other models: {dict(models)}")

    keys = sorted(want)
    held = [k for k in keys if not k.startswith("conv-50#")]
    by_cat = {f"{c}_{n}": {"all": paired(lab["lightmem_saved"], lab["component"], [k for k in keys if QA[k].category == c]),
                           "held_out": paired(lab["lightmem_saved"], lab["component"], [k for k in held if QA[k].category == c])}
              for c, n in NAMES.items()}
    k234 = [k for k in keys if QA[k].category != 1]
    overall = {"all": paired(lab["lightmem_saved"], lab["component"], keys),
               "held_out": paired(lab["lightmem_saved"], lab["component"], held),
               "categories_2_4": paired(lab["lightmem_saved"], lab["component"], k234)}
    stored = {k: int(ans["lightmem_saved"][k]["baseline_judge"]["correct"]) for k in keys}
    agree_qwen = {"n": len(keys), "agree_pct": round(100 * sum(stored[k] == lab["lightmem_saved"][k] for k in keys) / len(keys), 1),
                  "qwen_correct_pct": round(100 * sum(stored.values()) / len(keys), 2),
                  "wrong_to_correct": sum(stored[k] == 0 and lab["lightmem_saved"][k] == 1 for k in keys),
                  "correct_to_wrong": sum(stored[k] == 1 and lab["lightmem_saved"][k] == 0 for k in keys)}
    old = json.loads((run / "gpt55_multihop_labels_20261112.json").read_text(encoding="utf-8"))
    pairs = [(old[f"{QA[k].sample_id}#{ans['lightmem_saved'][k]['lightmem_qa_index']}"], lab["lightmem_saved"][k])
             for k in keys if QA[k].category == 1]
    need(len(pairs) == 282, "earlier gpt-5.5 multi-hop labels: not 282 matched")
    agree_old = {"n": len(pairs), "agree_pct": round(100 * sum(p == q for p, q in pairs) / len(pairs), 1),
                 "wrong_to_correct": sum(p == 0 and q == 1 for p, q in pairs),
                 "correct_to_wrong": sum(p == 1 and q == 0 for p, q in pairs)}
    usage = tokens(run)
    manifests = sorted(p.name for p in run.glob("manifest.judge.*.json"))
    entry = {
        "run_id": run.name, "kind": "comparison", "status": "verified", "include_in_comparison": True, "path": rel(run),
        "experiment_plan_id": "E1",
        "method": "E1 LLM judge: LightMem saved answers vs LightMem + component (compact_kev_flat) on LoCoMo categories "
                  "1-4, both judged by gpt-5.5 with the LightMem/Mem0 judge rubric; accuracy by category with paired "
                  "bootstrap CIs (all and held-out)",
        "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": "gpt-5.5",
        "judge_models_returned": dict(models), "judge_endpoint": ep.base_url,
        "judge_parameters": {"temperature": ep.temperature, **ep.extra_body, "response_format": "json_object"},
        "judge_prompt_sha256": JUDGE_PROMPT_SHA256, "judge_config": rel(CONFIG),
        "categories": [1, 2, 3, 4], "questions": 1540, "metric": "llm_judge_accuracy", "protocol_id": PROTOCOL,
        "answer_source_run": E1_CMP.name, "baseline_run": LIGHTMEM, "answers_regenerated": False,
        "accuracy_pct": {t: round(100 * sum(lab[t].values()) / len(keys), 2) for t in TAGS},
        "paired_vs_lightmem_saved": overall, "by_category": by_cat,
        "agreement": {"vs_lightmem_stored_qwen_plus_judge": agree_qwen,
                      "vs_gpt55_multihop_regrade_20261112": agree_old},
        "incremental_api_tokens": usage,
        "report": (run / "judge_summary.md").read_text(encoding="utf-8"), "manifests": manifests,
        "notes": ["Rubric: LightMem's experiments/locomo/llm_judge.py (the Mem0 evaluation rubric), in the 2026-11-11 "
                  "uniform request format (rubric as system message, question/gold/answer as user JSON, label only). "
                  "User decision 2026-11-18: keep this lenient rubric for LoCoMo, no extra strict judge.",
                  "Both answer sets judged with identical requests; identical (question, answer) pairs were served once "
                  "from the response cache.",
                  "A 3+3-question smoke test ran first: diagnostics/ledger_v0/judge_gpt55_smoke_20261118.",
                  "Run with OPENAI_API_KEY unset in the environment, so the key came from the config's secrets file.",
                  "gpt-5.5 is more lenient than the qwen-plus judge stored with LightMem's answers; do not compare these "
                  "accuracies with judge scores reported in the LightMem or Mem0 papers."],
        "registered_at": now,
        "verification": {"checks": ["answer copies = E1 comparison answer sets (sha256)",
                                    "1540 unique category 1-4 keys per answer set, predictions = answers",
                                    "every label re-derived offline from the cached response with the run's judge settings",
                                    "judge model gpt-5.5 / prompt sha256 / returned models gpt-5.5 only"],
                         "passed": not problems},
    }
    print(json.dumps({"accuracy_pct": entry["accuracy_pct"], "overall": overall,
                      "by_category": {c: v["all"]["diff"] for c, v in by_cat.items()},
                      "agreement": entry["agreement"], "tokens": usage, "models": dict(models),
                      "problems": problems[:10], "n_problems": len(problems)}, indent=1))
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
        if any(e["run_id"] == entry["run_id"] for e in data["experiments"]):
            print(f"{entry['run_id']} already registered; nothing written")
            return 0
        data["experiments"].append(entry)
        data["updated_at"] = now
        temp = index.with_name("index.e1judge.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print(f"registered {entry['run_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
