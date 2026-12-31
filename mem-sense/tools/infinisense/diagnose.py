"""Audit image delivery from annotated lists, without calling a reader or using network access."""

import argparse
import json
from collections import Counter
from itertools import chain
from math import comb, fsum
from pathlib import Path


def coefficient(sizes: list[int], k: int) -> int:
    """Count legal k-ID subsets by multiplying (1 + size*x) for each content class."""
    if type(k) is not int or any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("Expected integer degrees and positive class sizes")
    if not 0 <= k <= len(sizes):
        return 0
    ways = [1] + [0]*k
    for i, size in enumerate(sizes, start=1):
        for j in range(min(i, k), 0, -1):
            ways[j] += size*ways[j-1]
    return ways[k]


def diagnose(
    base: list[str],
    candidates: list[str],
    required: list[str],
    selected: list[str],
    *,
    capacity: int = 2,
    drop: int = 0,
    content: dict[str, str] | None = None,
) -> dict[str, int | bool | float]:
    """Score one exact-ID task with an immutable prefix and no reuse of any base file.

    Remove the last drop IDs, keep the prefix, then append selected. A base
    file remains ineligible even if dropped. Content maps each ID to an opaque
    file class. Omitting it declares that different IDs have different bytes.
    Uniform probability is over legal unordered ID sets at the realized count.
    """
    lists = (base, candidates, required, selected)
    if (any(not isinstance(seq, list) or not all(type(i) is str and i for i in seq)
            or len(seq) != len(set(seq)) for seq in lists) or not required):
        raise ValueError("Expected lists of distinct nonempty strings and at least one required ID")
    if (type(capacity) is not int or not 0 <= len(selected) <= capacity
            or type(drop) is not int or not 0 <= drop <= len(base)):
        raise ValueError("Invalid capacity or tail length")
    universe = set(chain.from_iterable(lists))
    if content is None:
        content = {i: i for i in universe}
    if (not isinstance(content, dict)
            or not all(type(content.get(i)) is str and content[i] for i in universe)):
        raise ValueError("Missing or invalid file class")
    original = {content[i] for i in base}
    if len(original) != len(base):
        raise ValueError("Base repeats a file")
    eligible = {v for v in candidates if content[v] not in original}
    k = len(selected)
    if not set(selected) <= eligible or len({content[v] for v in selected}) != k:
        raise ValueError("Selected ID is ineligible or repeats a file")
    needed = set(required) - set(base[:len(base)-drop])
    groups = Counter(content[v] for v in eligible)
    forced = {content[v] for v in needed}
    compatible = needed <= eligible and len(forced) == len(needed)
    legal = coefficient(list(groups.values()), k)
    free = [size for key, size in groups.items() if key not in forced]
    good = coefficient(free, k-len(needed)) if compatible else 0
    observed = needed.issubset(selected)
    fixed = good > 0
    upper = compatible and len(needed) <= capacity
    if not 0 <= good <= legal or not legal or not observed <= fixed <= upper:
        raise ValueError("Inconsistent legal selection counts")
    return {
        "eligible": len(eligible),
        "duplicate_pairs": sum(comb(m, 2) for m in groups.values()),
        "sole_class": groups[next(iter(forced))] if compatible and len(needed) == 1 else 0,
        "missing": len(needed), "added": k,
        "legal": legal, "successful": good, "uniform": good / legal,
        "observed": observed, "possible_at_count": fixed, "possible_at_capacity": upper,
        "requires_more": upper and not fixed, "choice_miss": fixed and not observed,
    }


def rank_previews(
    turns: list[tuple[str, list[str]]], hits: list[int], shown: list[str],
    content: dict[str, str], exclude: set[str], space: int,
) -> tuple[int, list[tuple[str, int, int]], dict[str, list[str]]]:
    """Fill unused slots without labels, text or pixels. Hits index the full turn list from zero.

    A turn consists of a session and ordered IDs. Include text-only turns. Use
    an opaque content key per file and put query content keys in exclude.
    Returns the preview count before deduplication, eligible (ID, minimum cost,
    best exact hit rank or zero) in first-occurrence order, and new IDs only.
    """
    if (type(space) is not int or not 0 <= space <= 2
            or any(type(j) is not int or not 0 <= j < len(turns) for j in hits)
            or any(not isinstance(v, str) or not v for v in exclude)):
        raise ValueError("Invalid capacity, hit position or exclusion key")
    indices, offsets = Counter(), []
    for session, ids in turns:
        if not isinstance(session, str) or not session or not isinstance(ids, list):
            raise ValueError("Invalid session identifier or image list")
        offsets.append(indices[session])
        indices[session] += 1
    if (not isinstance(shown, list)
            or any(not isinstance(i, str) or not i or not isinstance(content.get(i), str) or not content[i]
                   for i in chain(shown, *(ids for _, ids in turns)))
            or len(shown) != len({content[i] for i in shown})):
        raise ValueError("Invalid file mapping or duplicate delivery")
    blocked = {content[i] for i in shown} | exclude
    by_session: dict[str, list[tuple[int, int]]] = {}
    for rank, j in enumerate(hits, 1):
        by_session.setdefault(turns[j][0], []).append((rank, offsets[j]))
    costs: dict[str, int] = {}
    exact: dict[str, int] = {}
    count = 0
    for j, (s, ids) in enumerate(turns):
        if s not in by_session:
            continue
        for i in ids[:60-count]:
            count += 1
            if content[i] in blocked:
                continue
            for rank, local in by_session[s]:
                cost = rank*(1+abs(local-offsets[j]))
                costs[i] = min(costs.get(i, cost), cost)
                if local == offsets[j]:
                    exact[i] = min(exact.get(i, rank), rank)
        if count == 60:
            break

    def take(order: list[str]) -> list[str]:
        kept = {}
        for i in order:
            if len(kept) == space:
                break
            kept.setdefault(content[i], i)
        return list(kept.values())

    # Sorting is stable. Dict iteration preserves the first preview occurrence.
    stats = [(i, v, exact.get(i, 0)) for i, v in costs.items()]
    return count, stats, {
        "near": take(sorted(costs, key=costs.__getitem__)),
        "hit": take(sorted(costs, key=lambda i: exact.get(i, len(hits)+1))),
        "order": take(list(costs)),
    }


EXAMPLES = [
    {"retrieved": ["a", "b"], "credit": [1, 0.5],
     "base": ["a"], "candidates": ["b", "c", "d", "e"], "required": ["b"],
     "selected": ["c", "e"], "content": {"a": "A", "b": "B", "c": "B", "d": "D", "e": "E"}},
    {"retrieved": ["b"], "credit": [0, 1],
     "base": ["a"], "candidates": ["b", "c"], "required": ["b", "c"], "selected": ["b"]},
    {"retrieved": [], "credit": [0.5, 0],
     "base": ["a", "b"], "drop": 1, "capacity": 1, "candidates": ["a", "b", "c"],
     "required": ["b"], "selected": ["c"]},
]


def _evaluate(records: list[dict]) -> tuple[list[dict], list[float], int]:
    """Check paired data and compute every weight before discarding local keys."""
    if not records or not isinstance(records[0], dict):
        raise ValueError("Expected nonempty delivery records")
    results, keys = [], set()
    counts, orders, references, labels = Counter(), {}, {}, {}
    pairs = []
    optional = {"question", "order", "run", "retrieved", "credit"}
    fields = optional.intersection(records[0])
    grouped = {"question", "order", "run"}
    if fields & grouped and not grouped <= fields:
        raise ValueError("Supply question, order and run together")
    for n, row in enumerate(records, 1):
        try:
            if not isinstance(row, dict) or optional.intersection(row) != fields:
                raise ValueError("Use the same optional fields throughout")
            if grouped <= fields:
                q, order, repeat = row["question"], row["order"], row["run"]
                if any(type(x) is not str or not x for x in (q, order, repeat)):
                    raise ValueError("Missing grouping key")
            else:
                q, order, repeat = str(n), "1", "1"
            if (q, order, repeat) in keys:
                raise ValueError("Duplicate run for a question and order")
            keys.add((q, order, repeat))
            pair = (q, order)
            counts[pair] += 1
            orders.setdefault(q, set()).add(order)
            pairs.append(pair)
            facts = diagnose(**{k: v for k, v in row.items() if k not in optional})
            required, base = set(row["required"]), row["base"]
            if labels.setdefault(q, required) != required:
                raise ValueError("Required IDs changed within a question")
            added = len(required.intersection(row["selected"]))
            lost = len(required.intersection(base)) - len(required.intersection(base[:len(base)-row.get("drop", 0)]))
            facts.update(base_complete=required.issubset(base), new_clues=added, lost_clues=lost)
            if "retrieved" in fields:
                retrieved = row["retrieved"]
                if (not isinstance(retrieved, list) or any(type(x) is not str or not x for x in retrieved)
                        or len(set(retrieved)) != len(retrieved)):
                    raise ValueError("Invalid retrieved IDs")
                facts["retrieval_complete"] = required.issubset(retrieved)
                facts["delivery_gap"] = facts["retrieval_complete"] and not facts["base_complete"]
            before = None
            if "credit" in fields:
                scores = row["credit"]
                if (not isinstance(scores, list) or len(scores) != 2
                        or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in scores)):
                    raise ValueError("Supply two normalized credits")
                before, after = scores
                facts["delta"] = after-before
            reference = (base, before)
            if references.setdefault(pair, reference) != reference:
                raise ValueError("Base list or score changed within an order")
            results.append(facts)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid delivery record {n}") from error
    weights = [1/(counts[q, order]*len(orders[q])) for q, order in pairs]
    return results, weights, len(orders)


def run(records: list[dict]) -> list[dict]:
    """One numeric result per input. Do not emit names or grouping keys."""
    return _evaluate(records)[0]


def summarize(records: list[dict]) -> dict:
    """Weight runs within orders, orders within questions, then questions equally."""
    results, weights, n = _evaluate(records)
    items = list(zip(results, weights, strict=True))
    has_scores = "delta" in results[0]

    def subtotal(group: list) -> dict:
        out = {"draws": len(group), "weight": fsum(w for _, w in group)}
        if has_scores:
            net = fsum(r["delta"]*w for r, w in group)
            out.update(credit=net, contribution_points=100*net/n)
        return out

    def change(row: dict) -> str:
        if row["lost_clues"]:
            return "evicted_clue"
        if row["base_complete"]:
            return "already"
        if row["observed"]:
            return "completed"
        return "partial" if row["new_clues"] else "no_new"

    groups = ("already", "no_new", "partial", "completed", "evicted_clue")
    flags = ("base_complete", "observed", "possible_at_count", "possible_at_capacity",
             "choice_miss", "requires_more")
    out = {
        **subtotal(items), "questions": n,
        "rates_pct": {k: 100*fsum(w for r, w in items if r[k])/n for k in flags},
        "changes": {k: subtotal([(r, w) for r, w in items if change(r) == k]) for k in groups},
    }
    if "retrieval_complete" in results[0]:
        path = {}
        for label, hit in (("all", True), ("partial", False)):
            eligible = [(r, w) for r, w in items if r["retrieval_complete"] == hit]
            gaps = [(r, w) for r, w in eligible if not r["base_complete"]]
            path[label] = {
                "retrieved": subtotal(eligible), "base_incomplete": subtotal(gaps),
                "repairable": subtotal([(r, w) for r, w in gaps if r["possible_at_capacity"]]),
                "repaired": subtotal([(r, w) for r, w in gaps if r["observed"]]),
            }
        out["retrieval"] = path
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--example", action="store_true", help="Write three example input records")
    group.add_argument("--input", type=Path, help="One JSON object per line")
    parser.add_argument("--output", required=True, type=Path, help="New output file")
    parser.add_argument("--summary", action="store_true", help="One aggregate JSON object for --input")
    args = parser.parse_args()
    if args.example and args.summary:
        parser.error("--summary requires --input")
    if args.example:
        rows = EXAMPLES
    else:
        with args.input.open(encoding="utf-8") as reader:
            data = [json.loads(line) for line in reader]
        rows = [summarize(data)] if args.summary else run(data)
    with args.output.open("x", encoding="utf-8") as writer:
        for entry in rows:
            writer.write(json.dumps(entry, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
