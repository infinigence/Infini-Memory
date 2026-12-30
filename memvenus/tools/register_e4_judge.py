"""gpt-5.5 judge for the E4 retrieve-then-filter arms: summary by category and registration in experiments/index.json
(idempotent). No API calls.

  python tools/register_e4_judge.py <judge-run> <compare-dir> [--write]

<judge-run>    run.py judge over answers.{lightmem_saved,sim30,sim90,component}.jsonl, its cache seeded with the earlier
               qwen-plus judge runs (tools/e4_judge/judge_e4.sh on the server)
<compare-dir>  the E4 comparison (ledgerv0_locomo_qwenplus_e4_20261118_compare)

Every label of the four arms is re-derived offline from the run's response cache with the run's judge settings (a
request that is not cached fails, so no API call can happen). The lightmem_saved and component labels must equal the
E1 judge run's. Writes <judge-run>/judge_summary.md: accuracy by category, component - sim30 and component - sim90
with paired bootstrap CIs, all and held-out (excl. conv-50). No secrets are read. Back up index.json before --write.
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
from register_e4 import paired  # noqa: E402

from memvenus.cli import _bootstrap_ci  # noqa: E402
from memvenus.evaluate import JUDGE_PROMPT_SHA256, judge_answer  # noqa: E402
from memvenus.llm import ChatClient, EndpointConfig  # noqa: E402

ABL = PAPER / "experiments/ablations/ledger_v0/locomo/qwen-plus-2025-12-01"
E1_JUDGE = ABL / "ledgerv0_locomo_qwenplus_e1judge_gpt55_20261118"
CONFIG = PAPER / "configs/private/ledger_v0_locomo_judge_gpt55.toml"
PROTOCOL = "ledgerv0_lightmem_locomo_cat1234_gpt55_judge_v1"
TAGS = ("lightmem_saved", "sim30", "sim90", "component")
LABEL = {"lightmem_saved": "LightMem 60", "sim30": "retrieve-then-filter k=30", "sim90": "retrieve-then-filter k=90",
         "component": "LightMem + component"}
NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
SEEDS = ["ledgerv0_locomo_qwenplus_e1judge_gpt55_20261118", "ledgerv0_locomo_qwenplus_lmbudget180_judge_gpt55_20261118",
         "ledgerv0_locomo_qwenplus_memr3lightmem_20261119_judge", "ledgerv0_locomo_qwenplus_raghost_20261118_judge",
         "ledgerv0_locomo_qwenplus_e5mem0host_20261118_v2_judge", "ledgerv0_locomo_qwenplus_memoryoshost_20261119_judge",
         "ledgerv0_locomo_qwenplus_amemhost_20261119_judge", "ledgerv0_locomo_qwenplus_fullctx_cat1234_20261119_judge"]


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
        return f"{100 * sum(d) / len(d):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] ({d.count(1)}/{d.count(-1)})"

    usage = tokens(run)
    out = [f"# gpt-5.5 judge, E4 retrieve-then-filter (LoCoMo categories 1-4, {len(keys)} questions)", "",
           f"Judge gpt-5.5, temperature 0, reasoning off, LightMem/Mem0 rubric (prompt sha256 {JUDGE_PROMPT_SHA256[:16]}…). "
           "LightMem 60 = LightMem's saved answers; retrieve-then-filter k = the top-k entries of the same entry store by "
           "BGE-M3 similarity, judged by the same Kev and shown in the same flat view; LightMem + component = "
           "compact_kev_flat. Accuracy in %; differences paired over the same questions, bootstrap 95% CI, "
           "(better/worse questions). The LightMem 60 and component labels are the E1 judge run's (identical, re-derived "
           "from the cache).", ""]
    for title, pool in (("all", keys), ("held-out (excl. conv-50)", held)):
        out += [f"## {title}", "", "| subset | n | " + " | ".join(LABEL[t] for t in TAGS)
                + " | component - k30 | component - k90 |", "|---|---|---|---|---|---|---|---|"]
        for name, ks in [(f"{c} {n}", [k for k in pool if QA[k].category == c]) for c, n in NAMES.items()] + [("all", pool)]:
            out.append(f"| {name} | {len(ks)} | " + " | ".join(f"{100 * sum(lab[t][k] for k in ks) / len(ks):.2f}" for t in TAGS)
                       + f" | {cell('sim30', 'component', ks)} | {cell('sim90', 'component', ks)} |")
        out.append("")
    paid = usage["calls"]
    out += [f"Judge calls paid in this run: {paid:,} ({len(TAGS) * len(keys) - paid:,} served from the cache seeded with "
            f"the earlier qwen-plus judge runs), {usage['prompt_tokens']:,} prompt and {usage['completion_tokens']:,} "
            "completion tokens. Models reported by the endpoint: "
            + ", ".join(f"{m} ({n})" for m, n in models.most_common()) + "."]
    summary = "\n".join(out)
    (run / "judge_summary.md").write_text(summary + "\n", encoding="utf-8", newline="\n")
    print(summary)

    def pairs(ks_of) -> dict:
        return {f"component_vs_{t}": {"all": paired(lab[t], lab["component"], ks_of(keys)),
                                      "held_out": paired(lab[t], lab["component"], ks_of(held))} for t in ("sim30", "sim90")}

    by_cat = {n.replace("-", "_"): pairs(lambda pool, c=c: [k for k in pool if QA[k].category == c]) for c, n in NAMES.items()}
    entry = {
        "run_id": run.name, "kind": "comparison", "status": "verified", "include_in_comparison": True, "path": rel(run),
        "experiment_plan_id": "E4",
        "method": "gpt-5.5 judge for E4: LightMem 60 memories (saved answers) vs retrieve-then-filter k=30 and k=90 "
                  "(top-k by BGE-M3 similarity, same Kev, same flat view) vs LightMem + component (compact_kev_flat), "
                  "LoCoMo categories 1-4, LightMem/Mem0 rubric; accuracy by category with paired bootstrap CIs (all and "
                  "held-out)",
        "dataset": "LoCoMo10", "model": "qwen-plus-2025-12-01", "judge_model": "gpt-5.5", "categories": [1, 2, 3, 4],
        "questions": len(keys), "metric": "llm_judge_accuracy", "protocol_id": PROTOCOL,
        "judge_accuracy_pct": {t: round(100 * sum(lab[t].values()) / len(keys), 2) for t in TAGS},
        "paired": pairs(lambda pool: pool), "by_category": by_cat, "comparison_run": cmp.name,
        "judge_config": rel(CONFIG), "judge_prompt_sha256": JUDGE_PROMPT_SHA256, "cache_seed": SEEDS,
        "incremental_api_tokens": usage, "response_models": dict(models), "report": summary, "registered_at": now,
        "verification": {"checks": ["answers = the E4 comparison's", "every label re-derived offline from the cache",
                                    "LightMem 60 and component labels = the E1 judge run's", "judge config gpt-5.5 / T=0 / "
                                    "reasoning off / JSON", "endpoint models gpt-5.5 only"], "passed": True}}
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
        temp = index.with_name("index.e4judge.%d.tmp" % os.getpid())
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index)
    print("registered 1 new entry")
    return 0


if __name__ == "__main__":
    sys.exit(main())
