"""Build matched image additions from scoped histories. Standard library only. No model calls."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

SEED = 20261228
STAGES = ("open", "no_query_image", "one_missing", "in_preview", "with_foil", "known_files", "eligible")
BANDS = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1.}
EXAMPLE = {
    "question": "q", "history": "h", "query_image": False, "ready": True,
    "base": ["a"], "required": ["a", "b"], "previews": ["a", "b", "c", "d", "e"],
    "facts": {
        "a": ["s1", "wide", "A", 1, True],
        "b": ["s1", "wide", "B", 2, True],
        "c": ["s1", "wide", "C", 3, True],
        "d": ["s1", "wide", "A", 2, True],
        "e": ["s1", "wide", "E", 5, True],
    },
}


def identifiers(value: list) -> bool:
    return (type(value) is list and all(type(i) is str and i for i in value)
            and len(value) == len(set(value)))


def check(item: dict) -> None:
    if (not isinstance(item, dict) or set(item) != set(EXAMPLE)
            or any(type(item[k]) is not str or not item[k] for k in ("question", "history"))
            or any(type(item[k]) is not bool for k in ("query_image", "ready"))
            or not all(identifiers(item[k]) for k in ("base", "required", "previews"))
            or not item["required"] or type(item["facts"]) is not dict):
        raise ValueError("Need one scoped history, query and base flags, and distinct IDs in each list")
    for code, facts in item["facts"].items():
        if (type(code) is not str or not code or type(facts) is not list or len(facts) != 5
                or any(type(s) is not str or not s for s in facts[:3])
                or type(facts[3]) is not int or type(facts[4]) is not bool):
            raise ValueError("Each fact needs session-date, dimensions, rendered pixels, turn and prior-use flag")


def tie_order(question: str, target: str, previews: list[str]) -> list[str]:
    def priority(i: str) -> tuple[str, str]:
        return sha256(f"{SEED}|{question}|{target}|{i}".encode()).hexdigest(), i

    return sorted(previews, key=priority)


def screen(item: dict, order: list[str] | None = None) -> tuple[int, list[str]]:
    """Return the last stage reached and target followed by all eligible alternatives.

    Use prior-use status only after finding a foil without this restriction. Treat
    encoded RGB and shape as a joint identity. Resolve ties before seeing scores.
    """
    check(item)
    base, required, pool, facts = (item[k] for k in ("base", "required", "previews", "facts"))
    if item["query_image"]:
        return 0, []
    missing = set(required).difference(base)
    if len(missing) != 1:
        return 1, []
    target, = missing
    if target not in pool:
        return 2, []
    if not set(base + pool) <= facts.keys():
        raise ValueError("Missing metadata for an eligible base or preview")
    if order is None:
        order = tie_order(item["question"], target, pool)
    if not identifiers(order) or set(order) != set(pool):
        raise ValueError("Tie order must be a permutation of the preview IDs")
    origin = facts[target]
    hidden = {tuple(facts[k][1:3]) for k in base}
    if tuple(origin[1:3]) in hidden:
        return 3, []
    hidden.add(tuple(origin[1:3]))
    choices = [i for i in order if i not in required and facts[i][:2] == origin[:2]
               and tuple(facts[i][1:3]) not in hidden]
    if not choices:
        return 3, []
    known = [i for i in choices if facts[i][4] and origin[4]]
    if not known:
        return 4, []
    if not item["ready"]:
        return 5, []
    known.sort(key=lambda i: abs(facts[i][3] - origin[3]))
    return 6, [target, *known]


def decode(row: list, ordinal: int) -> tuple[dict, list[str], list[str]]:
    """Recover question-local IDs from the numerical archive, using only ranks to break ties."""
    history, has_query, ready, base, required, previews, facts, ties, chosen = row
    if (any(type(i) is not int or i < 0 for i in [history, *base, *required, *previews, *ties, *chosen])
            or any(len(r) != 6 or any(type(i) is not int or i < 0 for i in r[:5]) for r in facts)):
        raise ValueError("Expected nonnegative ordinals")
    info = {str(i): [str(group), str(dim), str(rgb), seq, used] for i, group, dim, rgb, seq, used in facts}
    if len(info) != len(facts):
        raise ValueError("Duplicate image facts")
    item = {"question": str(ordinal), "history": str(history), "query_image": has_query,
            "ready": ready, "base": list(map(str, base)), "required": list(map(str, required)),
            "previews": list(map(str, previews)), "facts": info}
    return item, list(map(str, ties)), list(map(str, chosen))


def enroll(items: list[dict], orders: list[list[str]] | None = None) -> tuple[dict, list]:
    """Keep the full denominator and record cumulative eligibility, including all exclusions."""
    if not isinstance(items, list) or not items or (orders is not None and len(items) != len(orders)):
        raise ValueError("Expected one nonempty panel")
    totals = dict.fromkeys(STAGES, 0)
    eligible, seen = [], set()
    for j, item in enumerate(items):
        stage, chosen = screen(item, None if orders is None else orders[j])
        name = item["question"]
        if name in seen:
            raise ValueError("Question keys must be unique")
        seen.add(name)
        for key in STAGES[:stage+1]:
            totals[key] += 1
        if chosen:
            eligible.append((item, chosen))
    return totals, eligible


def jobs(trials: list, draws: int, every: bool = False) -> list:
    """A job carries IDs for a local adapter. No condition, annotation or grade goes to the reader."""
    if type(draws) is not int or draws < 1:
        raise ValueError("Draws must be positive")
    work = []
    for j, (item, chosen) in enumerate(trials):
        design = [*(chosen if every else chosen[:2]), None]
        for arm, addition in enumerate(design):
            for draw in range(draws):
                task = {"question": item["question"], "base": item["base"], "append": addition}
                stamp = json.dumps([item, design, draw, arm, draws], sort_keys=True, separators=(",", ":"))
                task["job"] = sha256(stamp.encode()).hexdigest()
                work.append((task, j, arm, draw))
    Random(SEED).shuffle(work)
    return work


def contrasts(raw: list, histories: list[str], seed: int = SEED) -> dict:
    """Weight questions equally, then compare all arms without pooling runs across questions."""
    if not raw or len(raw) != len(histories):
        raise ValueError("A paired set of graded questions is required")
    marks, counts = [], []
    for arms in raw:
        if len(arms) < 3 or not arms[0] or any(len(a) != len(arms[0]) for a in arms):
            raise ValueError("Expected target, at least one alternative and omission with common draws")
        if any(g is not None and (type(g) not in (float, int) or g not in BANDS) for a in arms for g in a):
            raise ValueError("Expected raw five-band grades or null")
        vals = [mean(BANDS.get(g, 0.) for g in arm) for arm in arms]
        marks.append([vals[0], mean(vals[1:-1]), vals[-1], vals[1]])
        counts.append(len(arms)-2)
    out = {}
    for label, k in [("alternative", 1), ("omission", 2), ("nearest", 3)]:
        diffs = [v[0]-v[k] for v in marks]
        n = len(diffs)
        rng = Random(seed)
        boot = sorted(100 * sum(rng.choices(diffs, k=n)) / n for _ in range(10000))
        groups = Counter()
        for h, d in zip(histories, diffs, strict=True):
            groups[h] += d
        effect = 100*mean(diffs)
        flip = None
        if len(groups) <= 12:
            extreme = sum(abs(sum(t*s for t, s in zip(groups.values(), signs, strict=True)))
                          >= abs(sum(diffs)) - 1e-9 for signs in product((-1, 1), repeat=len(groups)))
            flip = extreme / 2**len(groups)
        out[label] = {"delta": effect, "ci": [boot[250], boot[9749]], "flip_p": flip,
                      "wins": sum(d > 1e-10 for d in diffs), "losses": sum(d < -1e-10 for d in diffs)}
    return {"questions": len(raw), "alternatives": sum(counts), "histories": len(set(histories)),
            "missing_grades": sum(g is None for q in raw for arm in q for g in arm),
            "scores": [100*mean(col) for col in zip(*marks, strict=True)], "target_minus": out}


def score(trials: list, replies: list, draws: int, every: bool) -> dict:
    """Check a complete schedule. Missing calls must be explicit nulls."""
    results = {}
    for row in replies:
        if (not isinstance(row, dict) or set(row) != {"job", "raw"}
                or not isinstance(row["job"], str) or row["job"] in results):
            raise ValueError("One raw grade per job is required")
        results[row["job"]] = row["raw"]
    raw = [[[None]*draws for _ in range(len(ids)+1 if every else 3)] for _, ids in trials]
    schedule = jobs(trials, draws, every)
    if set(results) != {t["job"] for t, *_ in schedule}:
        raise ValueError("Missing, stale or extraneous jobs")
    for task, j, arm, draw in schedule:
        raw[j][arm][draw] = results[task["job"]]
    return contrasts(raw, [q["history"] for q, _ in trials], seed=20261229 if draws > 1 else SEED)


def verify(tables: dict) -> dict:
    """Redo selection from ordinal classes before using any released experimental scores."""
    cases = [decode(row, i) for i, row in enumerate(tables["omission_design"])]
    items, order, known = zip(*cases, strict=True)
    stages, trials = enroll(list(items), list(order))
    selected = {q["question"]: ids[:2] for q, ids in trials}
    if any(selected.get(str(i), []) != expected for i, expected in enumerate(known)):
        raise ValueError("Reconstructed alternatives disagree with the original choice")
    histories = [q["history"] for q, _ in trials]
    group = {h: n for n, h in enumerate(dict.fromkeys(histories))}
    ties, counts, distances = 0, [], []
    for j, ((q, ids), old, repeated) in enumerate(zip(
        trials, tables["natural"], tables["natural_repeat"], strict=True
    )):
        if (group[q["history"]] != old[0] or len(q["base"]) != old[1]
                or repeated[:4] != [j, *old[:3]]):
            raise ValueError("Score rows do not follow the recovered panel")
        seq = [q["facts"][i][3] for i in ids]
        d = [abs(x-seq[0]) for x in seq[1:]]
        counts.append(len(d))
        distances.append(d[0])
        ties += d.count(d[0]) > 1
    first = [[[v] for v in row[-1]] for row in tables["natural"]]
    rerun = [[[x[0] for x in arm] for arm in row[-1]] for row in tables["natural_repeat"]]
    extra = {}
    if "alternatives" in tables:
        all_arms = []
        for j, ((_, expected), (idx, ids, arms)) in enumerate(zip(trials, tables["alternatives"], strict=True)):
            if idx != j or ids != list(map(int, expected)) or len(arms) != len(ids)+1:
                raise ValueError("Mismatch in alternative set, order or read count")
            all_arms.append([[r[0]] for r in arms])
        extra["all"] = contrasts(all_arms, histories)
        shared = [[a[k]+b[k]+c[j] for k, j in enumerate((0, 1, -1))]
                  for a, b, c in zip(first, rerun, all_arms, strict=True)]
        if any(len(arm) != 5 for row in shared for arm in row):
            raise ValueError("Expected five shared draws for each of three inputs")
        extra["shared"] = contrasts(shared, histories)
    return {**extra, "stages": stages, "pool": dict(sorted(Counter(counts).items())),
            "alternatives": sum(counts), "nearest_ties": ties,
            "distances": dict(sorted(Counter(distances).items())),
            "first": contrasts(first, histories), "repeat": contrasts(rerun, histories, seed=20261229)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--example", action="store_true", help="Write one example case as JSON")
    mode.add_argument("--input", type=Path, help="JSON array of scoped cases")
    mode.add_argument("--paper", type=Path, help="Rebuild the original study using outcomes.json")
    parser.add_argument("--scores", type=Path, help="JSON array with job and raw grade for each scheduled read")
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--all", action="store_true", help="Use all eligible alternative IDs for each question")
    parser.add_argument("--output", type=Path, required=True, help="New file. Treat jobs as private.")
    args = parser.parse_args()
    if args.draws < 1 or (not args.input and (args.scores or args.draws != 1 or args.all)):
        parser.error("Use --input for scheduling and grading. Draws must be positive.")
    if args.example:
        result = [EXAMPLE]
    elif args.paper:
        result = verify(json.loads(args.paper.read_bytes()))
    else:
        cases = json.loads(args.input.read_bytes())
        stages, trials = enroll(cases)
        if args.scores:
            result = {"stages": stages, **score(trials, json.loads(args.scores.read_bytes()), args.draws, args.all)}
        else:
            result = {"stages": stages, "jobs": [job for job, *_ in jobs(trials, args.draws, args.all)]}
    payload = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(payload+"\n")


if __name__ == "__main__":
    main()
