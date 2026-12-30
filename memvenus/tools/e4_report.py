"""Reports for E4, the retrieve-then-filter control (tools/run_e4.sh). No API calls.

  python tools/e4_report.py coverage <out-prefix> <method-answers.jsonl> [--arms scope,sim30,sim90]
  python tools/e4_report.py answers <compare-dir> [--arms component,sim30,sim90]

coverage: from the read-side runs (<out-prefix>_<arm>_memvenus/views.lightmem_memvenus.jsonl, or name=<run-dir> in
--arms), by category: the share of
gold evidence turns behind the candidates, the selected entries and the view; entries selected; view length; the
overlap of each arm's selection with the scope arm's; and whether the scope arm reproduces the method's selection.
answers: official F1 by category (and strict item-set F1 for multi-hop), paired bootstrap CIs against the method
("component") and LightMem's saved answers, all and held-out.
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from memvenus.cli import _bootstrap_ci  # noqa: E402

NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def read(p: Path) -> dict[str, dict]:
    return {r["key"]: r for r in map(json.loads, open(p, encoding="utf-8"))}


def mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def subsets(keys: list[str], cat: dict[str, int]):
    for c, name in NAMES.items():
        ks = [k for k in keys if cat[k] == c]
        if ks:
            yield f"{c} {name}", ks
    yield "all", keys


def coverage(args) -> None:
    dirs = dict(a.split("=", 1) if "=" in a else (a, f"{args.prefix}_{a}_memvenus") for a in args.arms.split(","))
    arms = list(dirs)
    views = {a: read(Path(d) / "views.lightmem_memvenus.jsonl") for a, d in dirs.items()}
    method = read(Path(args.method))
    keys = sorted(views[arms[0]])
    for a in arms:
        if sorted(views[a]) != keys:
            sys.exit(f"{a}: {len(views[a])} views, {len(keys)} in {arms[0]}")
    cat = {k: views[arms[0]][k]["category"] for k in keys}
    pick = {a: {k: {(s["id"], s["verdict"]) for s in views[a][k]["memvenus"]["selected"]} for k in keys} for a in arms}
    out = [f"# E4 read side: candidates by people and time (scope) vs by bge-m3 similarity (sim<k>), {len(keys)} questions",
           "", "Evidence coverage = share of gold evidence turns behind the candidates / the selected entries / the "
           "entries shown in the view; full = questions with every evidence turn in the view.", ""]
    if "scope" in arms:
        same = sum(pick["scope"][k] == {(s["id"], s["verdict"]) for s in method[k]["memvenus"]["selected"]}
                   for k in keys if k in method)
        out += [f"Scope arm vs the method's answer runs: identical selected entries and verdicts for {same} of "
                f"{sum(k in method for k in keys)} questions.", ""]
    for name, ks in subsets(keys, cat):
        out += [f"## {name} (n={len(ks)})", "", "| arm | candidates | evidence: candidates | selected | views | full in view "
                "| selected entries | view chars | overlap with scope |", "|---|---|---|---|---|---|---|---|---|"]
        for a in arms:
            tr = [views[a][k]["memvenus"] for k in ks]
            info = [t["select_info"] for t in tr]
            ncand = mean(i.get("candidates", i.get("select_lines")) for i in info)
            ov = "-" if a == "scope" or "scope" not in arms else \
                f"{100 * mean(len({i for i, _ in pick[a][k]} & {i for i, _ in pick['scope'][k]}) / max(1, len(pick['scope'][k])) for k in ks):.1f}%"
            out.append(f"| {a} | {ncand:.0f} | {100 * mean(t.get('candidate_coverage') for t in tr):.1f}% | "
                       f"{100 * mean(t.get('select_coverage') for t in tr):.1f}% | {100 * mean(t.get('read_coverage') for t in tr):.1f}% | "
                       f"{100 * mean(None if t.get('read_coverage') is None else float(t['read_coverage'] >= 0.999) for t in tr):.1f}% | "
                       f"{mean(len(t['selected']) for t in tr):.1f} | {mean(len(t['view']) for t in tr):,.0f} | {ov} |")
        out.append("")
    print("\n".join(out))


def answers(args) -> None:
    from attribute_gain import set_f1
    from memvenus.locomo import load_locomo
    cmp = Path(args.compare)
    arms = args.arms.split(",")
    qa = {q.key: q for c in load_locomo(args.locomo) for q in c.qa}
    sc = {t: read(cmp / f"scores.{t}.jsonl") for t in ["lightmem_saved", *arms]}
    keys = sorted(sc[arms[0]])
    for t, rows in sc.items():
        if not set(keys) <= set(rows):
            sys.exit(f"scores.{t} lacks questions of {arms[0]}")
    cat = {k: sc[arms[0]][k]["category"] for k in keys}
    strict = {t: {k: set_f1(sc[t][k]["prediction"], qa[k].answer_raw)[2] for k in keys if cat[k] == 1} for t in sc}

    def diff(t: str, ref: str, ks: list[str], get) -> str:
        d = [get(t, k) - get(ref, k) for k in ks]
        lo, hi = _bootstrap_ci(d)
        return f"{100 * sum(d) / len(d):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"

    f1 = lambda t, k: sc[t][k]["f1"]  # noqa: E731
    st = lambda t, k: strict[t][k]  # noqa: E731
    out = [f"# E4: official F1, method (component: candidates by people and time) vs retrieve-then-filter "
           f"(sim<k>: the k memvenus entries closest by bge-m3), {len(keys)} questions", ""]
    for title, pool in (("all", keys), ("held-out (excl. conv-50)", [k for k in keys if not k.startswith("conv-50#")])):
        out += [f"## {title}", "", "| subset | n | " + " | ".join(["lightmem_saved", *arms]) + " | "
                + " | ".join(f"{a} - component [95% CI]" for a in arms if a != "component") + " |",
                "|---|---|" + "---|" * (1 + len(arms) + sum(a != "component" for a in arms))]
        for name, ks in subsets(pool, cat):
            out.append(f"| {name} | {len(ks)} | " + " | ".join(f"{100 * mean(f1(t, k) for k in ks):.2f}" for t in ["lightmem_saved", *arms])
                       + " | " + " | ".join(diff(a, "component", ks, f1) for a in arms if a != "component") + " |")
        mh = [k for k in pool if cat[k] == 1]
        if mh:
            out.append(f"| multi-hop, strict item-set F1 | {len(mh)} | " + " | ".join(f"{100 * mean(st(t, k) for k in mh):.2f}"
                                                                                for t in ["lightmem_saved", *arms])
                       + " | " + " | ".join(diff(a, "component", mh, st) for a in arms if a != "component") + " |")
        out.append("")
    print("\n".join(out))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("coverage")
    c.add_argument("prefix")
    c.add_argument("method", help="the method's answers for these questions (with memvenus traces)")
    c.add_argument("--arms", default="scope,sim30,sim90")
    a = sub.add_parser("answers")
    a.add_argument("compare")
    a.add_argument("--arms", default="component,sim30,sim90")
    a.add_argument("--locomo", default="data/locomo10.json")
    args = ap.parse_args()
    (coverage if args.cmd == "coverage" else answers)(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
