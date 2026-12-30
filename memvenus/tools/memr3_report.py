"""MemR3 vs our component, both on LightMem, LoCoMo categories 1-4: official F1 (and, when present, gpt-5.5 judge labels)
by category with paired bootstrap CIs, answer length, and MemR3's controller statistics. No API calls.

  python tools/memr3_report.py <compare-dir> [--judge-dir <judge run with judged.<tag>.jsonl>]

<compare-dir> holds answers/scores for lightmem_saved (LightMem's saved answers), component (LightMem + component,
compact_kev_flat), memr3_lightmem (MemR3 as released, LightMem backend) and memr3_lightmem_short (the same with the
baselines' answer-length rule added to its final answer prompt; every controller step identical).
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memvenus import locomo_f1  # noqa: E402
from memvenus.cli import _bootstrap_ci  # noqa: E402
from memvenus.locomo import load_locomo  # noqa: E402

ARMS = ("lightmem_saved", "component", "memr3_lightmem", "memr3_lightmem_short")
LABEL = {"lightmem_saved": "LightMem", "component": "LightMem + component", "memr3_lightmem": "MemR3 (as released)",
         "memr3_lightmem_short": "MemR3 (length rule)"}
PAIRS = (("memr3_lightmem", "lightmem_saved"), ("memr3_lightmem_short", "lightmem_saved"),
         ("component", "lightmem_saved"), ("component", "memr3_lightmem"), ("component", "memr3_lightmem_short"))
NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def read(p: Path) -> dict[str, dict]:
    return {r["key"]: r for r in map(json.loads, open(p, encoding="utf-8")) if r}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("compare")
    ap.add_argument("--judge-dir")
    a = ap.parse_args()
    cmp = Path(a.compare)
    qa = {q.key: q for c in load_locomo("data/locomo10.json") for q in c.qa}
    ans = {t: read(cmp / f"answers.{t}.jsonl") for t in ARMS}
    sc = {t: read(cmp / f"scores.{t}.jsonl") for t in ARMS}
    keys = sorted(ans["memr3_lightmem"])
    problems = []
    for t in ARMS:
        if set(ans[t]) != set(keys) or set(sc[t]) != set(keys):
            problems.append(f"{t}: not the same {len(keys)} questions")
    keys = sorted(set.intersection(*(set(ans[t]) for t in ARMS)))
    f1 = {t: {k: sc[t][k]["f1"] for k in keys} for t in ARMS}
    for t in ARMS:
        bad = [k for k in keys if abs(locomo_f1.official_score(ans[t][k]["prediction"], qa[k].answer_raw, qa[k].category)
                                      - f1[t][k]) > 1e-12]
        if bad:
            problems.append(f"{t}: stored F1 differs from the official score for {bad[:3]}")
    same_path = sum(ans["memr3_lightmem"][k]["memr3"]["retrievals"] == ans["memr3_lightmem_short"][k]["memr3"]["retrievals"]
                    and ans["memr3_lightmem"][k]["memr3"]["evidence"] == ans["memr3_lightmem_short"][k]["memr3"]["evidence"]
                    for k in keys)
    if same_path != len(keys):
        problems.append(f"the two MemR3 arms differ before the final answer for {len(keys) - same_path} questions")
    metrics = {"official F1": f1}
    if a.judge_dir:
        jd = Path(a.judge_dir)
        lab = {t: {r["key"]: r["judge"]["correct"] for r in map(json.loads, open(jd / f"judged.{t}.jsonl", encoding="utf-8"))}
               for t in ARMS if (jd / f"judged.{t}.jsonl").exists()}
        if set(lab) == set(ARMS) and all(set(v) >= set(keys) for v in lab.values()):
            metrics["gpt-5.5 judge"] = {t: {k: lab[t][k] for k in keys} for t in ARMS}
        else:
            problems.append("judge labels missing for some arms or questions")

    def cell(x: str, y: str, ks: list[str], m: dict) -> str:
        d = [m[x][k] - m[y][k] for k in ks]
        lo, hi = _bootstrap_ci(d)
        return f"{100 * sum(d) / len(d):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"

    out = [f"# MemR3 vs the component on LightMem (LoCoMo, {len(keys)} questions)", "",
           "Same LightMem store and retrieval, same answering model and request settings (qwen-plus-2025-12-01, "
           "temperature 0, thinking off). MemR3 as released answers from its evidence state with its own final prompt, "
           "which drops the baselines' rule 'The answer should be less than 5-6 words.'; the length-rule arm adds it "
           f"back (controller path identical for {same_path} of {len(keys)} questions). Paired bootstrap 95% CI.", ""]
    groups = [(f"{c} {n}", [k for k in keys if qa[k].category == c]) for c, n in NAMES.items()] + [("all", keys)]
    held = [k for k in keys if not k.startswith("conv-50#")]
    for mname, m in metrics.items():
        for title, pool in (("all", keys), ("held-out (excl. conv-50)", held)):
            out += [f"## {mname}, {title}", "", "| subset | n | " + " | ".join(LABEL[t] for t in ARMS) + " | "
                    + " | ".join(f"{LABEL[x]} - {LABEL[y]}" for x, y in PAIRS) + " |",
                    "|---|---|" + "---|" * (len(ARMS) + len(PAIRS))]
            for name, ks0 in groups:
                ks = [k for k in ks0 if k in set(pool)]
                out.append(f"| {name} | {len(ks)} | " + " | ".join(f"{100 * mean(m[t][k] for k in ks):.2f}" for t in ARMS)
                           + " | " + " | ".join(cell(x, y, ks, m) for x, y in PAIRS) + " |")
            out.append("")
    out += ["## Answer length (words per answer)", "", "| subset | " + " | ".join(LABEL[t] for t in ARMS) + " |",
            "|---|" + "---|" * len(ARMS)]
    for name, ks in groups:
        out.append(f"| {name} | " + " | ".join(f"{mean(len(str(ans[t][k]['prediction']).split()) for k in ks):.1f}"
                                              for t in ARMS) + " |")
    st = [ans["memr3_lightmem"][k]["memr3"] for k in keys]
    out += ["", "## MemR3 controller (per question, mean)", "",
            f"- LLM calls {mean(s['llm_calls'] for s in st):.2f}; iterations {mean(s['iterations'] or 0 for s in st):.2f}; "
            f"retrievals {mean(len(s['retrievals']) for s in st):.2f}; LightMem memories seen {mean(s['memories_seen'] for s in st):.1f}",
            f"- questions that stopped at the iteration limit: "
            f"{sum(1 for s in st if 'Reached iteration limit' in str(s.get('gaps')))} of {len(st)}"]
    print("\n".join(out))
    if problems:
        print("\nPROBLEMS: " + "; ".join(problems))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
