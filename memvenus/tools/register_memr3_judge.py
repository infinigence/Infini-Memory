"""gpt-5.5 judge for MemR3 on LightMem vs the component: four groups (LightMem, LightMem + component, MemR3 as
released, MemR3 with the answer-length rule), summary by category and registration in experiments/index.json
(idempotent). No API calls.

  python tools/register_memr3_judge.py <judge-run> <compare-dir> [--write]

Every label is re-derived offline from the run's response cache with the run's judge settings (a request that is not
cached fails). The LightMem and component labels must equal the E1 judge run's. Writes <judge-run>/judge_summary.md.
Back up index.json before --write.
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
from register_mem0_host import paired  # noqa: E402

from memvenus.cli import _bootstrap_ci  # noqa: E402
from memvenus.evaluate import JUDGE_PROMPT_SHA256, judge_answer  # noqa: E402
from memvenus.llm import ChatClient, EndpointConfig  # noqa: E402

ABL = PAPER / "experiments/ablations/memvenus_v0/locomo/qwen-plus-2025-12-01"
E1_JUDGE = ABL / "memvenus_v0_locomo_qwenplus_e1judge_gpt55"
CONFIG = PAPER / "configs/private/memvenus_v0_locomo_judge_gpt55.toml"
PROTOCOL = "memvenus_v0_memr3_lightmem_locomo_cat1234_qwenplus_gpt55_judge_v1"
TAGS = ("lightmem_saved", "component", "memr3_lightmem", "memr3_lightmem_short")
LABEL = {"lightmem_saved": "LightMem", "component": "LightMem + component", "memr3_lightmem": "MemR3 (as released)",
         "memr3_lightmem_short": "MemR3 (length rule)"}
PAIRS = (("lightmem_saved", "memr3_lightmem"), ("lightmem_saved", "memr3_lightmem_short"),
         ("lightmem_saved", "component"), ("memr3_lightmem", "component"), ("memr3_lightmem_short", "component"),
         ("memr3_lightmem_short", "memr3_lightmem"))
NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def main() -> int:
    run, cmp = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    now = datetime.now(timezone.utc).isoformat()
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    want = {k for k, q in QA.items() if q.category in NAMES}
    for t in TAGS:
        need(sha(run / f"answers.{t}.jsonl") == sha(cmp / f"answers.{t}.jsonl"), f"answers.{t}: not the comparison's")
    ep = EndpointConfig.from_dict("judge", tomllib.loads(CONFIG.read_text(encoding="utf-8"))["judge"])
    need((ep.model, ep.temperature, ep.extra_body, ep.json_mode) == ("gpt-5.5", 0.0, {"reasoning_effort": "none"}, True),
         "judge config: not gpt-5.5 / temperature 0 / reasoning off / JSON mode")
    client = ChatClient(ep, cache_dir=run / "cache", offline=True)
    ans = {t: {r["key"]: r for r in read_jsonl(run / f"answers.{t}.jsonl")} for t in TAGS}
    lab: dict[str, dict[str, int]] = {}
    for t in TAGS:
        judged = read_jsonl(run / f"judged.{t}.jsonl")
        keys = [r["key"] for r in judged]
        need(len(keys) == len(set(keys)) and set(keys) == want == set(ans[t]), f"judged.{t}: not the 1540 keys")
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
    for t in ("lightmem_saved", "component"):
        e1 = {r["key"]: r["judge"]["correct"] for r in read_jsonl(E1_JUDGE / f"judged.{t}.jsonl")}
        need(e1 == lab[t], f"judged.{t}: labels differ from the E1 judge run")
    models = Counter(json.loads(p.read_text(encoding="utf-8")).get("response_model") for p in (run / "cache").glob("*/*.json"))
    need(set(models) <= {"gpt-5.5", "gpt-5.5-2026-04-24"}, f"endpoint returned other models: {dict(models)}")
    if problems:
        print(json.dumps({"problems": problems[:20], "n_problems": len(problems)}, indent=1))
        print("VERIFICATION FAILED")
        return 2

    keys = sorted(want)
    held = [k for k in keys if not k.startswith("conv-50#")]

    def cell(a: str, b: str, ks: list[str]) -> str:
        d = [lab[b][k] - lab[a][k] for k in ks]
        lo, hi = _bootstrap_ci(d)
        return f"{100 * sum(d) / len(d):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"

    usage = tokens(run)
    words = {t: round(sum(len(str(r["prediction"]).split()) for r in ans[t].values()) / len(want), 1) for t in TAGS}
    out = [f"# gpt-5.5 judge: MemR3 vs the component on LightMem (LoCoMo categories 1-4, {len(keys)} questions)", "",
           f"Judge gpt-5.5, temperature 0, reasoning off, LightMem/Mem0 rubric (prompt sha256 {JUDGE_PROMPT_SHA256[:16]}…), "
           "which tells the judge to be generous with longer answers. Accuracy in %; differences paired over the same "
           "questions (bootstrap 95% CI), column minus row label order as written. LightMem and component labels are the "
           "E1 judge run's (identical, re-derived from the cache).", "",
           "Answer length (words): " + ", ".join(f"{LABEL[t]} {words[t]}" for t in TAGS), ""]
    for title, pool in (("all", keys), ("held-out (excl. conv-50)", held)):
        out += [f"## {title}", "", "| subset | n | " + " | ".join(LABEL[t] for t in TAGS) + " | "
                + " | ".join(f"{LABEL[b]} − {LABEL[a]}" for a, b in PAIRS) + " |",
                "|---|---|" + "---|" * (len(TAGS) + len(PAIRS))]
        for name, ks in [(f"{c} {n}", [k for k in pool if QA[k].category == c]) for c, n in NAMES.items()] + [("all", pool)]:
            out.append(f"| {name} | {len(ks)} | " + " | ".join(f"{100 * sum(lab[t][k] for k in ks) / len(ks):.2f}" for t in TAGS)
                       + " | " + " | ".join(cell(a, b, ks) for a, b in PAIRS) + " |")
        out.append("")
    paid = usage["calls"]
    out += [f"Judge calls paid in this run: {paid:,} ({4 * len(keys) - paid:,} served from the cache seeded with earlier "
            f"judge runs), {usage['prompt_tokens']:,} prompt and {usage['completion_tokens']:,} completion tokens. "
            "Models reported by the endpoint (whole cache): " + ", ".join(f"{m} ({n})" for m, n in models.most_common()) + "."]
    summary = "\n".join(out)
    (run / "judge_summary.md").write_text(summary + "\n", encoding="utf-8", newline="\n")
    print(summary)

    entry = {
        "run_id": run.name, "kind": "comparison", "status": "verified", "include_in_comparison": True, "path": rel(run),
        "experiment_plan_id": "plugin-memr3",
        "method": "gpt-5.5 judge, LightMem vs LightMem + component vs MemR3 on LightMem (as released / with the "
                  "answer-length rule), LoCoMo categories 1-4, LightMem/Mem0 rubric; accuracy by category with paired "
                  "bootstrap CIs (all and held-out)",
        "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": "gpt-5.5", "categories": [1, 2, 3, 4],
        "questions": len(keys), "metric": "llm_judge_accuracy", "protocol_id": PROTOCOL,
        "judge_accuracy_pct": {t: round(100 * sum(lab[t].values()) / len(keys), 2) for t in TAGS},
        "judge_accuracy_pct_by_category": {t: {n.replace("-", "_"): round(100 * sum(lab[t][k] for k in keys if QA[k].category == c)
                                                                         / sum(QA[k].category == c for k in keys), 2)
                                               for c, n in NAMES.items()} for t in TAGS},
        "answer_words": words,
        "paired": {f"{b}_minus_{a}": {"all": paired(lab[a], lab[b], keys, a, b), "held_out": paired(lab[a], lab[b], held, a, b)}
                   for a, b in PAIRS},
        "comparison_run": cmp.name, "judge_config": rel(CONFIG), "judge_prompt_sha256": JUDGE_PROMPT_SHA256,
        "incremental_api_tokens": usage, "response_models": dict(models),
        "sources": (run / "sources.txt").read_text(encoding="utf-8").splitlines(), "report": summary, "registered_at": now,
        "verification": {"checks": ["answers = the comparison's", "every label re-derived offline from the cache",
                                    "LightMem and component labels = the E1 judge run's",
                                    "judge config gpt-5.5 / T=0 / reasoning off / JSON", "endpoint models gpt-5.5 only"],
                         "passed": True}}
    if "--write" not in sys.argv:
        print("\ndry run; pass --write to register")
        return 0
    index = PAPER / "experiments/index.json"
    with (index.parent / ".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(index.read_text(encoding="utf-8"))
        if any(e["run_id"] == run.name for e in data["experiments"]):
            print("already registered")
            return 0
        data["experiments"].append(entry)
        data["updated_at"] = now
        temp = index.with_name("index.memr3judge.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print("registered 1 new entry")
    return 0


if __name__ == "__main__":
    sys.exit(main())
