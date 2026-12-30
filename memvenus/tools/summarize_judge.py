"""LLM-judge accuracy of two answer sets by LoCoMo category, with paired bootstrap CIs, and agreement checks. No API calls.

    python tools/summarize_judge.py <judge-run-dir> [--base lightmem_saved] [--tag component] [--old-labels labels.json]

Reads judged.<tag>.jsonl (run.py judge) and answers.<base>.jsonl. Agreement is reported against the base answers'
stored judge (baseline_judge, e.g. LightMem's own qwen-plus judge) and, with --old-labels ({"<sample>#<lightmem
index>": 0/1}), against an earlier judging of the same base answers. The models the endpoint reported are read from
the run's response cache.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memvenus.cli import _bootstrap_ci  # noqa: E402

NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def rows(path: Path) -> dict[str, dict]:
    return {r["key"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--base", default="lightmem_saved")
    ap.add_argument("--tag", default="component")
    ap.add_argument("--old-labels")
    ap.add_argument("--dev-samples", default="conv-50")
    a = ap.parse_args()
    run = Path(a.run_dir)
    jb, jt = rows(run / f"judged.{a.base}.jsonl"), rows(run / f"judged.{a.tag}.jsonl")
    ans = rows(run / f"answers.{a.base}.jsonl")
    keys = sorted(jt)
    if set(jb) != set(jt) or set(ans) != set(jt):
        sys.exit(f"answer sets differ: {len(jb)} / {len(jt)} judged, {len(ans)} answers")
    cat = {k: jt[k]["category"] for k in keys}
    dev = set(a.dev_samples.split(",")) if a.dev_samples else set()
    out = [f"# LLM judge ({jt[keys[0]]['judge']['model']}): {a.base} vs {a.tag}, {len(keys)} questions", "",
           f"Judge prompt sha256 {jt[keys[0]]['judge']['prompt_sha256'][:16]}… (LightMem/Mem0 rubric). Accuracy in %; "
           "differences are paired over the same questions (bootstrap 95% CI).", ""]
    for name, pool in (("all", keys), (f"held-out (excl. {','.join(sorted(dev))})",
                                       [k for k in keys if k.split("#")[0] not in dev])):
        out += [f"## {name}", "", f"| subset | n | {a.base} | {a.tag} | diff [95% CI] | {a.tag} better / worse |",
                "|---|---|---|---|---|---|"]
        for label, sub in [(f"{c} {NAMES[c]}", [k for k in pool if cat[k] == c]) for c in (1, 2, 3, 4)] + [
                ("categories 2-4", [k for k in pool if cat[k] != 1]), ("all", pool)]:
            if not sub:
                continue
            x = [jb[k]["judge"]["correct"] for k in sub]
            y = [jt[k]["judge"]["correct"] for k in sub]
            d = [q - p for p, q in zip(x, y)]
            lo, hi = _bootstrap_ci(d)
            out.append(f"| {label} | {len(sub)} | {sum(x) / len(sub) * 100:.2f} | {sum(y) / len(sub) * 100:.2f} | "
                       f"{sum(d) / len(sub) * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}] | "
                       f"{d.count(1)} / {d.count(-1)} |")
        out.append("")

    out += ["## Agreement checks (base answers)", ""]
    stored = {k: ans[k].get("baseline_judge") for k in keys}
    if all(stored.values()):
        model = Counter(s["model"] for s in stored.values()).most_common(1)[0][0]
        out += [f"Against the stored judge of the base answers ({model}):", "",
                "| category | n | agree % | stored correct % | new correct % | stored WRONG -> new CORRECT | "
                "stored CORRECT -> new WRONG |", "|---|---|---|---|---|---|---|"]
        for c in (1, 2, 3, 4, None):
            sub = [k for k in keys if c is None or cat[k] == c]
            s = [int(stored[k]["correct"]) for k in sub]
            n = [jb[k]["judge"]["correct"] for k in sub]
            out.append(f"| {'all' if c is None else f'{c} {NAMES[c]}'} | {len(sub)} | "
                       f"{sum(p == q for p, q in zip(s, n)) / len(sub) * 100:.1f} | {sum(s) / len(sub) * 100:.1f} | "
                       f"{sum(n) / len(sub) * 100:.1f} | {sum(p == 0 and q == 1 for p, q in zip(s, n))} | "
                       f"{sum(p == 1 and q == 0 for p, q in zip(s, n))} |")
        out.append("")
    if a.old_labels:
        old = json.loads(Path(a.old_labels).read_text(encoding="utf-8"))
        pairs = [(old[f"{ans[k]['sample_id']}#{ans[k]['lightmem_qa_index']}"], jb[k]["judge"]["correct"]) for k in keys
                 if f"{ans[k]['sample_id']}#{ans[k].get('lightmem_qa_index')}" in old]
        out += [f"Against the earlier judging in {Path(a.old_labels).name} (same answers, same judge model): "
                f"{len(pairs)} questions, agree {sum(p == q for p, q in pairs) / len(pairs) * 100:.1f}% "
                f"({sum(p == 0 and q == 1 for p, q in pairs)} WRONG -> CORRECT, "
                f"{sum(p == 1 and q == 0 for p, q in pairs)} CORRECT -> WRONG).", ""]

    models, tok = Counter(), Counter()
    for p in (run / "cache").glob("*/*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        models[r.get("response_model")] += 1
    for u in map(json.loads, open(run / "usage.jsonl", encoding="utf-8")):
        if u["stage"] == "judge" and not u.get("cached"):
            tok["calls"] += 1
            tok["in"] += u.get("prompt_tokens") or 0
            tok["out"] += u.get("completion_tokens") or 0
    out += [f"Judge calls paid: {tok['calls']:,} ({len(keys) * 2 - tok['calls']:,} identical requests served from the "
            f"cache), {tok['in']:,} prompt and {tok['out']:,} completion tokens. Models reported by the endpoint: "
            + ", ".join(f"{m} ({n})" for m, n in models.most_common()) + "."]
    text = "\n".join(out)
    print(text)
    (run / "judge_summary.md").write_text(text + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
