"""A host alone vs the host + component, by LoCoMo category. No API calls.

  python tools/host_report.py <compare-dir> --base rag --tag rag_memvenus \
      [--same-notes-as <E1 compare>/answers.component.jsonl]

Reads answers/scores.<base>.jsonl and answers/scores.<tag>.jsonl (run.py score). Reports official F1 by category with
paired bootstrap CIs (all, held-out excl. conv-50), strict item-set F1 for multi-hop, answer length, the component's
evidence coverage (write / select / view) by category, and whether the host prompts behind the two arms are the same.
With --same-notes-as, counts the questions whose inserted notes (selected entries and view) are identical to another
host's component run, e.g. LightMem's, so the comparison across hosts uses the same notes.
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from attribute_gain import set_f1  # noqa: E402

from memvenus import locomo_f1  # noqa: E402
from memvenus.cli import _bootstrap_ci  # noqa: E402
from memvenus.locomo import load_locomo  # noqa: E402

NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def read(p: Path) -> dict[str, dict]:
    return {r["key"]: r for r in map(json.loads, open(p, encoding="utf-8")) if r}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("compare")
    ap.add_argument("--base", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--same-notes-as")
    ap.add_argument("--locomo", default="data/locomo10.json")
    a = ap.parse_args()
    cmp = Path(a.compare)
    qa = {q.key: q for c in load_locomo(a.locomo) for q in c.qa}
    ans = {t: read(cmp / f"answers.{t}.jsonl") for t in (a.base, a.tag)}
    sc = {t: read(cmp / f"scores.{t}.jsonl") for t in (a.base, a.tag)}
    keys = sorted(ans[a.tag])
    problems = []
    if set(ans[a.base]) != set(keys) or any(set(sc[t]) != set(keys) for t in sc):
        sys.exit("the two arms do not cover the same questions")
    f1 = {t: {k: sc[t][k]["f1"] for k in keys} for t in sc}
    for t in sc:
        bad = [k for k in keys if abs(locomo_f1.official_score(ans[t][k]["prediction"], qa[k].answer_raw, qa[k].category)
                                      - f1[t][k]) > 1e-12]
        if bad:
            problems.append(f"{t}: stored F1 differs from the official score for {bad[:3]}")
    if any(ans[a.base][k]["host_prompt_sha256"] != ans[a.tag][k]["host_prompt_sha256"] for k in keys):
        problems.append("the two arms were not given the same host prompts")
    if any(ans[a.base][k]["prompt_sha256"] != ans[a.base][k]["host_prompt_sha256"] for k in keys):
        problems.append(f"{a.base}: something was inserted into the host prompt")
    inserted = sum(ans[a.tag][k]["prompt_sha256"] != ans[a.tag][k]["host_prompt_sha256"] for k in keys)
    strict = {t: {k: set_f1(ans[t][k]["prediction"], qa[k].answer_raw)[2] for k in keys if qa[k].category == 1} for t in sc}

    def diff(ks: list[str], m: dict) -> str:
        d = [m[a.tag][k] - m[a.base][k] for k in ks]
        lo, hi = _bootstrap_ci(d)
        b, w = sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d)
        return f"{100 * sum(d) / len(d):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] ({b}/{w})"

    def mean(m: dict, t: str, ks) -> float:
        return 100 * sum(m[t][k] for k in ks) / len(ks)

    cats = sorted({qa[k].category for k in keys})
    out = [f"# {a.base} vs {a.tag}: official F1 by category ({len(keys)} questions)", "",
           f"Paired bootstrap 95% CI, (better/worse questions). Same host prompt for both arms; the notes were inserted "
           f"into {inserted} of {len(keys)} prompts.", ""]
    for title, pool in (("all", keys), ("held-out (excl. conv-50)", [k for k in keys if not k.startswith("conv-50#")]),
                        ("dev (conv-50)", [k for k in keys if k.startswith("conv-50#")])):
        if not pool:
            continue
        out += [f"## {title}", "", f"| subset | n | {a.base} | {a.tag} | diff [95% CI] (better/worse) |",
                "|---|---|---|---|---|"]
        for name, ks in [(f"{c} {NAMES[c]}", [k for k in pool if qa[k].category == c]) for c in cats] + [("all", pool)]:
            if ks:
                out.append(f"| {name} | {len(ks)} | {mean(f1, a.base, ks):.2f} | {mean(f1, a.tag, ks):.2f} | {diff(ks, f1)} |")
        mh = [k for k in pool if qa[k].category == 1]
        if mh:
            out.append(f"| multi-hop, strict item-set F1 | {len(mh)} | {mean(strict, a.base, mh):.2f} | "
                       f"{mean(strict, a.tag, mh):.2f} | {diff(mh, strict)} |")
        out.append("")
    out += ["## Answer length and the component's evidence coverage", "",
            f"| subset | words {a.base} | words {a.tag} | written | selected | in the view |", "|---|---|---|---|---|---|"]
    for name, ks in [(f"{c} {NAMES[c]}", [k for k in keys if qa[k].category == c]) for c in cats] + [("all", keys)]:
        cov = {}
        for field in ("write_coverage", "select_coverage", "read_coverage"):
            v = [ans[a.tag][k]["memvenus"].get(field) for k in ks]
            v = [x for x in v if isinstance(x, (int, float))]
            cov[field] = f"{100 * sum(v) / len(v):.1f}%" if v else "-"
        w = {t: sum(len(str(ans[t][k]["prediction"]).split()) for k in ks) / len(ks) for t in sc}
        out.append(f"| {name} | {w[a.base]:.1f} | {w[a.tag]:.1f} | {cov['write_coverage']} | {cov['select_coverage']} | "
                   f"{cov['read_coverage']} |")
    if a.same_notes_as:
        other = read(Path(a.same_notes_as))
        picks = lambda r: [(x["id"], x["verdict"]) for x in r["memvenus"]["selected"]]  # noqa: E731
        same_view = [k for k in keys if k in other and other[k]["memvenus"]["view"] == ans[a.tag][k]["memvenus"]["view"]]
        same_pick = [k for k in same_view if picks(other[k]) == picks(ans[a.tag][k])]
        out += ["", f"Inserted notes (the view text) identical to {a.same_notes_as}: {len(same_view)} of {len(keys)} "
                    f"questions; selected entries and verdicts also identical for {len(same_pick)}. A selection that "
                    "differs under an identical view is a near-tie at the selection cut-off between entries that did not "
                    "reach the view (the other run's live Kev scores differ in the 3rd-4th decimal for a few requests "
                    "scored twice)."]
        if len(same_view) != len(keys):
            problems.append(f"the inserted notes differ from the other host's run for {len(keys) - len(same_view)} "
                            f"questions, e.g. {[k for k in keys if k not in set(same_view)][:3]}")
    print("\n".join(out))
    if problems:
        print("\nPROBLEMS: " + "; ".join(problems))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
