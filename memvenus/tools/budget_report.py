"""Same-budget host control on LoCoMo multi-hop: does LightMem catch up when it simply retrieves more? No API calls.

  python tools/budget_report.py <compare-dir> <budget-run> <component-run> <prompts-60.jsonl> <prompts-budget.jsonl>

<compare-dir>    holds answers/scores for lightmem_saved (LightMem's saved answers, 60 memories), component
                 (LightMem + component, compact_kev_flat) and budget (LightMem alone, more memories), 282 questions
<budget-run>     the run that answered the budget arm (usage.jsonl: real prompt tokens)
<component-run>  the run that answered the component arm (usage.jsonl: real prompt tokens)

Reports official F1 and strict item-set F1 with paired bootstrap CIs (all, held-out excl. conv-50), by rough type,
real prompt tokens per question, answer length, and for list and single questions the share of gold items present
in what the answerer saw (same surface match as tools/attribute_gain.py: one line holding the item's content words).
"""
import json
import sys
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
LABEL = {"lightmem_saved": "LightMem, 60 memories", "budget": "LightMem, more memories (same budget)",
         "component": "LightMem + component"}


def read(p: Path) -> dict[str, dict]:
    return {r["key"]: r for r in map(json.loads, open(p, encoding="utf-8")) if r}


def prompt_tokens(run: Path, mode: str) -> tuple[int, float]:
    rows = [json.loads(x) for x in open(run / "usage.jsonl", encoding="utf-8") if x.strip()]
    rows = [r for r in rows if r.get("endpoint") == "answer_lightmem" and (r.get("meta") or {}).get("mode") == mode
            and not r.get("cached")]
    return len(rows), sum(r["prompt_tokens"] for r in rows) / max(len(rows), 1)


def main() -> int:
    cmp, budget_run, comp_run = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    p60 = read(Path(sys.argv[4]))
    pbud = read(Path(sys.argv[5]))
    qa = {q.key: q for c in load_locomo(LOCOMO) for q in c.qa}
    ans = {a: read(cmp / f"answers.{a}.jsonl") for a in ARMS}
    sc = {a: read(cmp / f"scores.{a}.jsonl") for a in ARMS}
    keys = sorted(ans["budget"])
    if len(keys) != 282 or any(set(ans[a]) != set(keys) or set(sc[a]) != set(keys) for a in ARMS):
        sys.exit("the three arms do not cover the same 282 questions")
    problems = []
    f1 = {a: {k: sc[a][k]["f1"] for k in keys} for a in ARMS}
    for a in ARMS:
        bad = [k for k in keys if abs(locomo_f1.official_score(ans[a][k]["prediction"], qa[k].answer_raw, 1) - f1[a][k]) > 1e-12]
        if bad:
            problems.append(f"{a}: stored F1 differs from the official score for {bad[:3]}")
    if any(ans["budget"][k]["host_prompt_sha256"] != pbud[k]["prompt_sha256"] for k in keys):
        problems.append("budget arm: a prompt differs from the budget export")
    if any(ans["component"][k]["host_prompt_sha256"] != p60[k]["prompt_sha256"] for k in keys):
        problems.append("component arm: the host prompt differs from the 60-memory export")
    strict = {a: {k: set_f1(ans[a][k]["prediction"], qa[k].answer_raw)[2] for k in keys} for a in ARMS}
    ty = {k: ans["budget"][k]["type_heuristic"] for k in keys}

    def row(a: str, ref: str, ks: list[str], m: dict) -> str:
        d = [m[a][k] - m[ref][k] for k in ks]
        lo, hi = _bootstrap_ci(d)
        b, w = sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d)
        return f"{100 * sum(d) / len(d):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] ({b}/{w})"

    def mean(m: dict, a: str, ks) -> float:
        return 100 * sum(m[a][k] for k in ks) / len(ks)

    n_bud, tok_bud = prompt_tokens(budget_run, "lightmem")
    n_comp, tok_comp = prompt_tokens(comp_run, "lightmem+memvenus")
    limit = {k: pbud[k]["retrieved_count"] for k in keys}
    out = ["# Same-budget host control: LightMem retrieving more memories vs LightMem + component "
           "(LoCoMo multi-hop, 282 questions)", "",
           "Same frozen LightMem store, embedder, combined retrieval and answer template; only the number of retrieved "
           f"memories changes ({min(limit.values())}-{max(limit.values())} instead of 60). Answerer qwen-plus-2025-12-01, "
           "temperature 0, thinking off, same request shape as the other arms. Differences: paired bootstrap 95% CI, "
           "(better/worse questions).", "",
           "## Prompt budget (real prompt tokens per question, from the API usage records)", "",
           "| arm | prompt tokens | calls |", "|---|---|---|",
           f"| {LABEL['budget']} | {tok_bud:,.0f} | {n_bud} |",
           f"| {LABEL['component']} | {tok_comp:,.0f} | {n_comp} |", ""]
    if n_bud != 282 or n_comp != 282:
        problems.append(f"expected 282 paid answer calls per arm, got {n_bud} and {n_comp}")
    for title, pool in (("all", keys), ("held-out (excl. conv-50)", [k for k in keys if not k.startswith("conv-50#")])):
        out += [f"## Official F1 and strict item-set F1, {title} (n={len(pool)})", "",
                "| metric | " + " | ".join(LABEL[a] for a in ARMS) + " | budget - LightMem 60 | component - budget |",
                "|---|---|---|---|---|---|"]
        for name, m in (("official F1", f1), ("strict item-set F1", strict)):
            out.append(f"| {name} | " + " | ".join(f"{mean(m, a, pool):.2f}" for a in ARMS) + " | "
                       + row("budget", "lightmem_saved", pool, m) + " | " + row("component", "budget", pool, m) + " |")
        out.append("")
    types = [t for t in ("list", "single", "count", "temporal") if any(ty[k] == t for k in keys)]
    out += ["## By rough question type (official F1, all)", "",
            "| type | n | " + " | ".join(LABEL[a] for a in ARMS) + " | component - budget |", "|---|---|---|---|---|---|"]
    for t in types:
        ks = [k for k in keys if ty[k] == t]
        out.append(f"| {t} | {len(ks)} | " + " | ".join(f"{mean(f1, a, ks):.2f}" for a in ARMS) + " | "
                   + row("component", "budget", ks, f1) + " |")
    words = {a: sum(len(str(ans[a][k]["prediction"]).split()) for k in keys) / len(keys) for a in ARMS}
    out += ["", "Answer length (words per answer): " + ", ".join(f"{LABEL[a]} {words[a]:.1f}" for a in ARMS), ""]

    # gold items of list and single questions present in what the answerer saw
    seen = {"LightMem 60 memories": 0, "LightMem more memories": 0, "component view": 0,
            "LightMem 60 memories + component view": 0}
    n_items = 0
    for k in keys:
        if ty[k] not in ("list", "single"):
            continue
        m60, mbud = sets(memories(p60[k]["prompt"])), sets(memories(pbud[k]["prompt"]))
        ent, quo = view_parts(ans["component"][k]["memvenus"]["view"] or "")
        view = sets(ent) + sets(quo)
        for g in (x.strip() for x in str(qa[k].answer_raw).split(",")):
            p = [present(g, s) for s in (m60, mbud, view)]
            if p[0] is None:
                continue
            n_items += 1
            for name, hit in zip(seen, (p[0], p[1], p[2], p[0] or p[2])):
                seen[name] += bool(hit)
    out += [f"## Gold items present in the context (list and single questions, {n_items} items)", "",
            "Surface match, as in tools/attribute_gain.py: a line of the context holds the item's content words "
            "(two thirds for items over two words). Paraphrased evidence is missed.", "",
            "| context | items present |", "|---|---|"]
    out += [f"| {name} | {100 * v / n_items:.1f}% |" for name, v in seen.items()]
    print("\n".join(out))
    if problems:
        print("\nPROBLEMS: " + "; ".join(problems))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
