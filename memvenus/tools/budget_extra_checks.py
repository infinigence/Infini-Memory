"""Extra offline checks for the same-budget host control (tools/budget_report_cat.py). No API calls.

  python tools/budget_extra_checks.py <compare-dir>

1. ISO dates: LightMem's memories carry ISO dates and its answers sometimes copy them ("2023-07-02" where the gold
   says "2 July 2023"), which the official F1 scores near zero. The component - budget difference on temporal and
   single-hop, with and without those questions.
2. Gold-token recall: the share of the gold answer's tokens (official normalisation and stemming) found in the
   prediction. Long answers do not lower it, so a gain here is not a by-product of shorter answers.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memvenus import locomo_f1  # noqa: E402
from memvenus.cli import _bootstrap_ci  # noqa: E402
from memvenus.locomo import load_locomo  # noqa: E402

ARMS = ("lightmem_saved", "budget", "component")
ISO = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def toks(s) -> list[str]:
    return [locomo_f1.ps.stem(w) for w in locomo_f1.normalize_answer(str(s)).split()]


def recall(pred, gold, cat: int) -> float:
    gold = str(gold).split(";")[0].strip() if cat == 3 else str(gold)
    g, p = Counter(toks(gold)), Counter(toks(pred))
    return sum((g & p).values()) / max(sum(g.values()), 1)


def main() -> int:
    cmp = Path(sys.argv[1])
    qa = {q.key: q for c in load_locomo("data/locomo10.json") for q in c.qa}
    ans = {a: {r["key"]: r for r in map(json.loads, open(cmp / f"answers.{a}.jsonl", encoding="utf-8"))} for a in ARMS}
    f1 = {a: {r["key"]: r["f1"] for r in map(json.loads, open(cmp / f"scores.{a}.jsonl", encoding="utf-8"))}
          for a in ARMS}
    rec = {a: {k: recall(r["prediction"], qa[k].answer_raw, qa[k].category) for k, r in ans[a].items()} for a in ARMS}

    def diff(a: str, b: str, ks: list[str], m: dict) -> str:
        d = [m[a][k] - m[b][k] for k in ks]
        lo, hi = _bootstrap_ci(d)
        return f"{100 * sum(d) / len(d):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] (n={len(ks)})"

    out = ["# Extra checks for the same-budget control (offline)", "",
           "## 1. ISO dates copied from LightMem's memories", ""]
    for c, name in ((2, "temporal"), (4, "single-hop")):
        ks = sorted(k for k in ans["budget"] if qa[k].category == c)
        iso = {a: {k for k in ks if ISO.search(str(ans[a][k]["prediction"]))} for a in ARMS}
        none = [k for k in ks if not any(k in iso[a] for a in ARMS)]
        out += [f"- {name}: answers with an ISO date: " + ", ".join(f"{a} {len(iso[a])}" for a in ARMS),
                f"  - component - budget, all: {diff('component', 'budget', ks, f1)}",
                f"  - without the questions the budget arm answered with an ISO date: "
                f"{diff('component', 'budget', [k for k in ks if k not in iso['budget']], f1)}",
                f"  - without questions any arm answered with an ISO date: {diff('component', 'budget', none, f1)}"]
    out += ["", "## 2. Gold-token recall (share of the gold answer's tokens in the prediction)", "",
            "| subset | n | " + " | ".join(ARMS) + " | component - budget | budget - lightmem_saved |",
            "|---|---|---|---|---|---|---|"]
    for c, name in ((1, "multi-hop"), (2, "temporal"), (3, "open-domain"), (4, "single-hop"), (0, "all")):
        ks = sorted(k for k in ans["budget"] if c == 0 or qa[k].category == c)
        out.append(f"| {name} | {len(ks)} | " + " | ".join(f"{100 * sum(rec[a][k] for k in ks) / len(ks):.2f}"
                                                          for a in ARMS)
                   + f" | {diff('component', 'budget', ks, rec)} | {diff('budget', 'lightmem_saved', ks, rec)} |")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
