"""Where does the gain over LightMem come from? Offline attribution on LoCoMo multi-hop (no API calls).

The official multi-hop F1 splits the gold answer at commas and scores each gold item by its best match among
the predicted items, so a question's F1 is the mean over its gold items. For every gold item of the list and
single questions, this script looks the item up in each context the answerer saw: LightMem's retrieved
memories, the side-channel view (its entry sentences and its quoted dialogue turns separately), and the full
conversation. An item counts as present when one line of the context holds all of its content words (two
thirds of them for items of more than two words) after the official normalisation and Porter stemming. This
is a surface match: paraphrased evidence is missed. The paired F1 difference between an arm and LightMem is
then split exactly by where the gold item was present.

  python tools/attribute_gain.py [--out report.md]
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nltk.stem import PorterStemmer  # noqa: E402

from memvenus import locomo_f1  # noqa: E402
from memvenus.cli import _bootstrap_ci  # noqa: E402
from memvenus.evaluate import full_context  # noqa: E402
from memvenus.locomo import load_locomo  # noqa: E402

LOCOMO = "data/locomo10.json"
E = Path("experiments")
C = E / "components/ledger_v0/locomo/qwen-plus-2025-12-01"
A = E / "ablations/ledger_v0/locomo/qwen-plus-2025-12-01"
LEDGER_V0 = C / "ledgerv0_locomo_qwenplus_lightmemledger_20261113_013851"
PROMPTS = C / "lightmem_locomo_qwenplus_multihop_prompts_20261112_165310/lightmem_prompts.jsonl"
VIEW_ARMS = ("v0 ledger", "plain facts v0", "current (compact)")
HEAD = ("Ledger view", "Interpretation:", "Time restriction:", "Memory notes for:")
QUOTE = re.compile(r"^\s+D\d+:\d+ \(")
STOP = set("a an the and or of to in on at for with her his their its is was are were by from as that this "
           "be been into about some s".split())
WORDS = {"once": 1, "twice": 2, "thrice": 3, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10}
ps = PorterStemmer()


def arms() -> dict[str, Path]:
    full = sorted(E.glob("baselines/full_context/locomo/qwen-plus-2025-12-01/"
                         "fullctx_locomo_qwenplus_lightmemprompt_multihop_*/answers.lightmem_full.jsonl"))
    if len(full) != 1:
        sys.exit(f"expected one full-context answer set, found {full}")
    return {"LightMem": LEDGER_V0 / "answers.lightmem.jsonl", "full context": full[0],
            "v0 ledger": LEDGER_V0 / "answers.lightmem_ledger.jsonl",
            "plain facts v0": C / "ledgerv0_locomo_qwenplus_lightmemplainfacts_20261113_081533/answers.lightmem_plainfacts.jsonl",
            "current (compact)": A / "ledgerv0_locomo_qwenplus_compactfull_20261116_ledger/answers.lightmem_ledger.jsonl"}


def toks(s) -> set[str]:
    return {ps.stem(w) for w in locomo_f1.normalize_answer(str(s)).split() if w not in STOP}


def sets(text: str) -> list[set[str]]:
    return [toks(line) for line in text.splitlines() if line.strip()]


def present(item: str, line_sets: list[set[str]]) -> bool | None:
    it = toks(item)
    if not it:
        return None
    need = len(it) if len(it) <= 2 else math.ceil(2 * len(it) / 3)
    return any(len(it & s) >= need for s in line_sets)


def memories(prompt: str) -> str:
    i, j = prompt.find("Memories for user "), prompt.rfind("\n\nQuestion: ")
    if not 0 <= i < j:
        raise ValueError("unexpected LightMem prompt layout")
    return prompt[i:j]


def view_parts(view: str) -> tuple[str, str]:
    """(entry lines, quoted dialogue lines) of a view, without its header lines."""
    ent, quo = [], []
    for line in view.splitlines():
        if line.strip() and not line.startswith(HEAD):
            (quo if QUOTE.match(line) else ent).append(line)
    return "\n".join(ent), "\n".join(quo)


def best_per_item(pred: str, gold: str) -> list[float]:
    """The official multi-hop F1 before averaging: each gold item's best F1 over the predicted items."""
    preds = [p.strip() for p in str(pred).split(",")]
    return [max(locomo_f1.f1_score(p, g.strip()) for p in preds) for g in str(gold).split(",")]


def set_f1(pred: str, gold: str, threshold: float = 0.5) -> tuple[float, float, float]:
    """Precision, recall and F1 of the predicted items against the gold items, matched one to one
    (highest token F1 first, at least `threshold`). Unlike the official score, wrong extra items count."""
    preds = [p.strip() for p in str(pred).split(",") if p.strip()]
    golds = [g.strip() for g in str(gold).split(",") if g.strip()]
    if not preds or not golds:
        return 0.0, 0.0, 0.0
    pairs = sorted(((locomo_f1.f1_score(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(golds)),
                   reverse=True)
    used_p, used_g = set(), set()
    for s, i, j in pairs:
        if s < threshold:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
    m = len(used_p)
    p, r = m / len(preds), m / len(golds)
    return p, r, (2 * p * r / (p + r) if m else 0.0)


def number(s) -> int | None:
    s = str(s).lower()
    m = re.search(r"\d+", s)
    if m:
        return int(m.group())
    return next((n for w, n in WORDS.items() if re.search(rf"\b{w}\b", s)), None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()
    convs = {c.sample_id: c for c in load_locomo(LOCOMO)}
    qa = {q.key: q for c in convs.values() for q in c.qa}
    rows = {a: {r["key"]: r for r in map(json.loads, open(p, encoding="utf-8"))} for a, p in arms().items()}
    keys = sorted(rows["LightMem"])
    if len(keys) != 282 or any(set(r) != set(keys) for r in rows.values()):
        sys.exit("the answer sets do not cover the same 282 questions")
    prompts = {r["key"]: r["prompt"] for r in map(json.loads, open(PROMPTS, encoding="utf-8"))}
    ty = {k: rows["LightMem"][k]["type_heuristic"] for k in keys}
    best = {a: {k: best_per_item(rows[a][k]["prediction"], qa[k].answer_raw) for k in keys} for a in rows}
    f1 = {a: {k: sum(b) / len(b) for k, b in best[a].items()} for a in rows}
    for a in rows:
        for k in keys:
            if abs(f1[a][k] - locomo_f1.official_score(rows[a][k]["prediction"], qa[k].answer_raw, 1)) > 1e-9:
                sys.exit(f"per-item scores do not reproduce the official F1 for {a} {k}")
    nq = len(keys)
    types = [t for t in ("list", "single", "count", "temporal") if any(ty[k] == t for k in keys)]
    out = ["# Where the gain over LightMem comes from (LoCoMo multi-hop, official F1)", "",
           "Offline, from the stored answers, LightMem prompts and views (no API calls). Per-item scores reproduce "
           "the official F1 of every question.", "",
           "## 1. By question type", "",
           "Mean F1 of each type; in brackets, the type's share of the arm's difference from LightMem, in points of "
           "the 282-question mean.", "",
           "| arm | F1 | " + " | ".join(f"{t} ({sum(ty[k] == t for k in keys)})" for t in types) + " |",
           "|---|---|" + "---|" * len(types)]
    for a in rows:
        cells = []
        for t in types:
            ks = [k for k in keys if ty[k] == t]
            cells.append(f"{sum(f1[a][k] for k in ks) / len(ks) * 100:.1f} "
                         f"({sum(f1[a][k] - f1['LightMem'][k] for k in ks) / nq * 100:+.2f})")
        out.append(f"| {a} | {sum(f1[a].values()) / nq * 100:.2f} | " + " | ".join(cells) + " |")

    full_sets = {s: sets(full_context(c)) for s, c in convs.items()}
    items = []  # one per gold item of the list and single questions
    for k in keys:
        if ty[k] not in ("list", "single"):
            continue
        mem = sets(memories(prompts[k]))
        parts = {a: tuple(sets(x) for x in view_parts(rows[a][k]["memvenus"]["view"])) for a in VIEW_ARMS}
        golds = [g.strip() for g in str(qa[k].answer_raw).split(",")]
        for i, g in enumerate(golds):
            d = {"key": k, "n": len(golds), "gold": g, "M": present(g, mem),
                 "F": present(g, full_sets[qa[k].sample_id]), "best": {a: best[a][k][i] for a in rows}}
            for a, (e, q) in parts.items():
                d[a] = (bool(present(g, e)), bool(present(g, q)))
            items.append(d)
    words = [d for d in items if d["M"] is not None]

    def pct(f) -> float:
        return sum(1 for d in words if f(d)) / len(words) * 100

    def inv(d, a) -> bool:
        return d[a][0] or d[a][1]

    out += ["", "## 2. Is the answer in the context at all?", "",
            f"{len(items)} gold items of the list and single questions, {len(words)} of them with content words "
            "(the others are left out of sections 2 and 3).", "",
            "| context | gold items present |", "|---|---|",
            f"| LightMem's retrieved memories | {pct(lambda d: d['M']):.1f}% |"]
    for a in VIEW_ARMS:
        out += [f"| {a} view, entry sentences only | {pct(lambda d, a=a: d[a][0]):.1f}% |",
                f"| {a} view, entries and quotes | {pct(lambda d, a=a: inv(d, a)):.1f}% |",
                f"| LightMem memories + {a} view | {pct(lambda d, a=a: d['M'] or inv(d, a)):.1f}% |"]
    out.append(f"| full conversation | {pct(lambda d: d['F']):.1f}% |")

    ctx = {"LightMem": lambda d: d["M"], "full context": lambda d: d["F"]}
    for a in VIEW_ARMS:
        ctx[a] = lambda d, a=a: d["M"] or inv(d, a)

    def mean(xs, a) -> float:
        return sum(d["best"][a] for d in xs) / len(xs) if xs else float("nan")

    out += ["", "## 3. Present versus used", "",
            "Item F1 is the gold item's best F1 among the predicted items, as in the official score.", "",
            "| arm | gold items present in its own context | mean item F1 when present | when absent | overall |",
            "|---|---|---|---|---|"]
    for a, f in ctx.items():
        p = [d for d in words if f(d)]
        q = [d for d in words if not f(d)]
        out.append(f"| {a} | {len(p) / len(words) * 100:.1f}% | {mean(p, a):.3f} | {mean(q, a):.3f} | "
                   f"{mean(words, a):.3f} |")

    def view_class(a):
        def cls(d) -> str:
            if d["M"] is None:
                return "no content words"
            e, q = d[a]
            if d["M"]:
                return "in LightMem's memories and the view" if (e or q) else "only in LightMem's memories"
            if e:
                return "only in the view (entry sentence)"
            return "only in the view (quoted turn only)" if q else "in neither"
        return cls

    def full_class(d) -> str:
        if d["M"] is None:
            return "no content words"
        if d["M"]:
            return "in LightMem's memories and the conversation" if d["F"] else "only in LightMem's memories"
        return "only in the conversation" if d["F"] else "in neither"

    out += ["", "## 4. The gain split by where the answer was", "",
            "Contributions add up exactly to the arm's F1 difference from LightMem on the list and single questions, "
            "in points of the 282-question mean."]
    for a, cls in [(a, view_class(a)) for a in VIEW_ARMS] + [("full context", full_class)]:
        contrib, n, b0, b1 = Counter(), Counter(), Counter(), Counter()
        for d in items:
            c = cls(d)
            contrib[c] += (d["best"][a] - d["best"]["LightMem"]) / d["n"] / nq * 100
            n[c] += 1
            b0[c] += d["best"]["LightMem"]
            b1[c] += d["best"][a]
        out += ["", f"### {a} minus LightMem: {sum(contrib.values()):+.2f} points", "",
                f"| where the gold item was | gold items | LightMem item F1 | {a} item F1 | contribution (points) |",
                "|---|---|---|---|---|"]
        for c in sorted(n, key=lambda c: -abs(contrib[c])):
            out.append(f"| {c} | {n[c]} | {b0[c] / n[c]:.3f} | {b1[c] / n[c]:.3f} | {contrib[c]:+.2f} |")

    ks = [k for k in keys if ty[k] == "list"]
    out += ["", "## 5. Answer format on the list questions", "",
            "| arm | words per answer | items per answer | predicted items matching a gold item (F1 >= 0.5) |",
            "|---|---|---|---|"]
    for a in rows:
        nw = ni = hit = 0
        for k in ks:
            pred = str(rows[a][k]["prediction"])
            preds = [p.strip() for p in pred.split(",") if p.strip()]
            golds = [g.strip() for g in str(qa[k].answer_raw).split(",")]
            nw += len(pred.split())
            ni += len(preds)
            hit += sum(max(locomo_f1.f1_score(p, g) for g in golds) >= 0.5 for p in preds)
        out.append(f"| {a} | {nw / len(ks):.1f} | {ni / len(ks):.2f} | {hit / max(1, ni) * 100:.1f}% |")

    ks = [k for k in keys if ty[k] == "count"]
    out += ["", f"## 6. Count questions: number right of {len(ks)} (digits or number words)", "",
            "| arm | right |", "|---|---|"]
    for a in rows:
        out.append(f"| {a} | {sum(number(rows[a][k]['prediction']) == number(qa[k].answer_raw) for k in ks)} |")

    sf = {a: {k: set_f1(rows[a][k]["prediction"], qa[k].answer_raw) for k in keys} for a in rows}
    lk = [k for k in keys if ty[k] == "list"]
    out += ["", "## 7. A score that also counts wrong extra items", "",
            "The official multi-hop F1 takes each gold item's best match and ignores extra predicted items. Here "
            "predicted and gold items are matched one to one (token F1 >= 0.5); precision, recall and their F1 are "
            "averaged over the questions. Difference from LightMem with a paired bootstrap 95% CI.", "",
            "| arm | precision | recall | item-set F1 (282) | diff vs LightMem [95% CI] | item-set F1, list questions |",
            "|---|---|---|---|---|---|"]
    for a in rows:
        d = [sf[a][k][2] - sf["LightMem"][k][2] for k in keys]
        lo, hi = _bootstrap_ci(d)
        diff = "-" if a == "LightMem" else f"{sum(d) / nq * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]"
        out.append(f"| {a} | {sum(sf[a][k][0] for k in keys) / nq * 100:.1f} | {sum(sf[a][k][1] for k in keys) / nq * 100:.1f} | "
                   f"{sum(sf[a][k][2] for k in keys) / nq * 100:.2f} | {diff} | {sum(sf[a][k][2] for k in lk) / len(lk) * 100:.2f} |")

    cur = "current (compact)"
    cls = view_class(cur)
    out += ["", "## 8. Examples: items LightMem missed (item F1 < 0.2) and the current arm got (> 0.8)", ""]
    for want in ("only in the view (entry sentence)", "in LightMem's memories and the view"):
        out.append(f"{want}:")
        for d in [d for d in items if cls(d) == want and d["best"]["LightMem"] < 0.2 and d["best"][cur] > 0.8][:4]:
            k = d["key"]
            out.append(f"- {k} {qa[k].question} | gold item: {d['gold']} | LightMem: {rows['LightMem'][k]['prediction']} "
                       f"| current: {rows[cur][k]['prediction']}")
        out.append("")
    text = "\n".join(out) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
