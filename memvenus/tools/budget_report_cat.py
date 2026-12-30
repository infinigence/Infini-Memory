"""Same-budget host control on LoCoMo categories 1-4: LightMem retrieving more memories vs LightMem + component,
by category. No API calls. The multi-hop-only version (with the question-type split) is tools/budget_report.py.

  python tools/budget_report_cat.py <compare-dir> --budget-runs R1,R2 --component-runs R1,R2 \
      --prompts-60 <60-memory prompts.jsonl> --prompts-budget <budget prompts.jsonl>

<compare-dir>      answers/scores for lightmem_saved (LightMem's saved answers, 60 memories), budget (LightMem alone
                   with more memories) and component (LightMem + component, compact_kev_flat), the same questions
--budget-runs      runs that answered the budget arm (usage.jsonl: real prompt tokens, mode lightmem)
--component-runs   runs that answered the component arm (usage.jsonl, mode lightmem+memvenus)

Reports, by category and overall: real prompt tokens per question of both arms, official F1 of the three arms with
paired bootstrap CIs (budget - LightMem 60, component - budget), all and held-out (excl. conv-50); strict item-set F1
for multi-hop; answer length; and the share of gold items present in what the answerer saw, for multi-hop list and
single questions and for single-hop (temporal answers are dates written many ways, open-domain answers are
inferences, so a surface match says little there).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from attribute_gain import memories, present, set_f1, sets, view_parts  # noqa: E402

from memvenus import locomo_f1  # noqa: E402
from memvenus.cli import _bootstrap_ci  # noqa: E402
from memvenus.locomo import load_locomo  # noqa: E402

LOCOMO = "data/locomo10.json"
ARMS = ("lightmem_saved", "budget", "component")
NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def read(p: Path) -> dict[str, dict]:
    return {r["key"]: r for r in map(json.loads, open(p, encoding="utf-8")) if r}


def prompt_tokens(runs: list[Path], mode: str) -> dict[str, int]:
    """Real prompt tokens of the first answer call per question. Cached calls count too: LoCoMo repeats a few
    questions word for word within a conversation (same prompt, so the answer comes from the cache), and the cache
    keeps the original call's token counts."""
    out: dict[str, int] = {}
    for run in runs:
        for line in open(run / "usage.jsonl", encoding="utf-8"):
            if "answer_lightmem" not in line:
                continue
            r = json.loads(line)
            m = r.get("meta") or {}
            if r.get("endpoint") == "answer_lightmem" and m.get("mode") == mode:
                out.setdefault(m["key"], r["prompt_tokens"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("compare")
    ap.add_argument("--budget-runs", required=True)
    ap.add_argument("--component-runs", required=True)
    ap.add_argument("--prompts-60", required=True)
    ap.add_argument("--prompts-budget", required=True)
    args = ap.parse_args()
    cmp = Path(args.compare)
    p60, pbud = read(Path(args.prompts_60)), read(Path(args.prompts_budget))
    qa = {q.key: q for c in load_locomo(LOCOMO) for q in c.qa}
    ans = {a: read(cmp / f"answers.{a}.jsonl") for a in ARMS}
    sc = {a: read(cmp / f"scores.{a}.jsonl") for a in ARMS}
    keys = sorted(ans["budget"])
    problems = []
    if any(set(ans[a]) != set(keys) or set(sc[a]) != set(keys) for a in ARMS):
        sys.exit("the three arms do not cover the same questions")
    cat = {k: qa[k].category for k in keys}
    f1 = {a: {k: sc[a][k]["f1"] for k in keys} for a in ARMS}
    for a in ARMS:
        bad = [k for k in keys if abs(locomo_f1.official_score(ans[a][k]["prediction"], qa[k].answer_raw, cat[k])
                                      - f1[a][k]) > 1e-12]
        if bad:
            problems.append(f"{a}: stored F1 differs from the official score for {bad[:3]}")
    if any(ans["budget"][k]["host_prompt_sha256"] != pbud[k]["prompt_sha256"]
           or ans["budget"][k]["prompt_sha256"] != pbud[k]["prompt_sha256"] for k in keys):
        problems.append("budget arm: a prompt differs from the budget export, or something was inserted")
    if any(ans["component"][k]["host_prompt_sha256"] != p60[k]["prompt_sha256"] for k in keys):
        problems.append("component arm: the host prompt differs from the 60-memory export")
    limits = sorted({pbud[k]["retrieved_count"] for k in keys})
    tok = {"budget": prompt_tokens([Path(x) for x in args.budget_runs.split(",")], "lightmem"),
           "component": prompt_tokens([Path(x) for x in args.component_runs.split(",")], "lightmem+memvenus")}
    for a, t in tok.items():
        miss = [k for k in keys if k not in t]
        if miss:
            problems.append(f"{a} arm: no answer call for {len(miss)} questions, e.g. {miss[:3]}")
    strict = {a: {k: set_f1(ans[a][k]["prediction"], qa[k].answer_raw)[2] for k in keys if cat[k] == 1} for a in ARMS}

    def diff(a: str, ref: str, ks: list[str], m: dict) -> str:
        d = [m[a][k] - m[ref][k] for k in ks]
        lo, hi = _bootstrap_ci(d)
        b, w = sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d)
        return f"{100 * sum(d) / len(d):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] ({b}/{w})"

    def mean(m: dict, a: str, ks) -> float:
        return 100 * sum(m[a][k] for k in ks) / len(ks)

    def tmean(a: str, ks) -> str:
        v = [tok[a][k] for k in ks if k in tok[a]]
        return f"{sum(v) / len(v):,.0f} ({len(v)})" if v else "-"

    cats = sorted(set(cat.values()))
    groups = [(f"{c} {NAMES[c]}", [k for k in keys if cat[k] == c]) for c in cats] + [("all", keys)]
    out = [f"# Same-budget host control by category: LightMem with {', '.join(map(str, limits))} memories vs LightMem + "
           f"component (LoCoMo, {len(keys)} questions)", "",
           "Same frozen LightMem store, embedder, combined retrieval and answer template; only the number of retrieved "
           "memories changes (60 in LightMem's saved run). Answerer qwen-plus-2025-12-01, temperature 0, thinking off, "
           "same request shape for every arm. Differences: paired bootstrap 95% CI, (better/worse questions).", "",
           "## Prompt budget (real prompt tokens per question from the API usage records; in brackets, questions "
           "counted; repeated questions answered from the cache keep the original call's counts)", "","| subset | n | LightMem, more memories | LightMem + component |", "|---|---|---|---|"]
    out += [f"| {name} | {len(ks)} | {tmean('budget', ks)} | {tmean('component', ks)} |" for name, ks in groups]
    out.append("")
    for title, pool in (("all", keys), ("held-out (excl. conv-50)", [k for k in keys if not k.startswith("conv-50#")])):
        out += [f"## Official F1, {title} (n={len(pool)})", "",
                "| subset | n | LightMem 60 | LightMem more memories | LightMem + component | more memories - 60 | "
                "component - more memories |", "|---|---|---|---|---|---|---|"]
        for name, ks0 in groups:
            ks = [k for k in ks0 if k in set(pool)]
            out.append(f"| {name} | {len(ks)} | " + " | ".join(f"{mean(f1, a, ks):.2f}" for a in ARMS) + " | "
                       + diff("budget", "lightmem_saved", ks, f1) + " | " + diff("component", "budget", ks, f1) + " |")
        mh = [k for k in pool if cat[k] == 1]
        if mh:
            out.append(f"| multi-hop, strict item-set F1 | {len(mh)} | "
                       + " | ".join(f"{mean(strict, a, mh):.2f}" for a in ARMS) + " | "
                       + diff("budget", "lightmem_saved", mh, strict) + " | " + diff("component", "budget", mh, strict)
                       + " |")
        out.append("")
    out += ["## Answer length (words per answer)", "", "| subset | LightMem 60 | LightMem more memories | "
            "LightMem + component |", "|---|---|---|---|"]
    for name, ks in groups:
        out.append(f"| {name} | " + " | ".join(
            f"{sum(len(str(ans[a][k]['prediction']).split()) for k in ks) / len(ks):.1f}" for a in ARMS) + " |")

    seen: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for k in keys:
        c = cat[k]
        if c == 1 and ans["budget"][k].get("type_heuristic") not in ("list", "single"):
            continue
        if c not in (1, 4):
            continue
        m60, mbud = sets(memories(p60[k]["prompt"])), sets(memories(pbud[k]["prompt"]))
        ent, quo = view_parts(ans["component"][k]["memvenus"]["view"] or "")
        view = sets(ent) + sets(quo)
        for g in (x.strip() for x in str(qa[k].answer_raw).split(",")):
            p = [present(g, s) for s in (m60, mbud, view)]
            if p[0] is None:
                continue
            name = NAMES[c]
            seen[name]["items"] += 1
            for col, hit in zip(("60", "more", "view", "60+view"), (p[0], p[1], p[2], p[0] or p[2])):
                seen[name][col] += bool(hit)
    out += ["", "## Gold items present in the context", "",
            "Surface match, as in tools/attribute_gain.py: a line of the context holds the item's content words (two "
            "thirds for items over two words). Multi-hop: list and single questions; single-hop: all.", "",
            "| subset | items | LightMem 60 memories | LightMem more memories | component view | 60 memories + view |",
            "|---|---|---|---|---|---|"]
    for name, s in seen.items():
        out.append(f"| {name} | {s['items']} | " + " | ".join(f"{100 * s[c] / s['items']:.1f}%"
                                                             for c in ("60", "more", "view", "60+view")) + " |")
    print("\n".join(out))
    if problems:
        print("\nPROBLEMS: " + "; ".join(problems))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
