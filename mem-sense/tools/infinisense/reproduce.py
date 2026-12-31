"""Offline reanalysis of numerical scores. Python standard library only."""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from hashlib import sha256
from itertools import combinations, product
from math import comb, isfinite
from pathlib import Path
from random import Random
from statistics import mean
from typing import Any

FIELDS = {
    "completion_trace": 742,
    "answer_ids": 56, "review_grades": 56,
    "score_logs": 53, "timings": 2082,
    "open_policies": 371, "paired_backbone": 742,
    "proposals": 2870,
    "open": 371, "mc": 371, "mc_reference": 28, "navigation": 28, "judges": 367, "gallery": 1711, "lens": 789,
    "gallery_format": 1711, "gallery_direct": 1711, "lens_judges": 789,
    "shortcuts": 399, "surface": 1711, "semantic": 1711, "lens_literal": 789,
    "fixed": 371, "legacy": 371, "controlled": 109,
    "memeye": 109, "memeye_removal": 109, "phrasing": 371,
    "attribution": 109, "proximity": 2134, "lens_reach": 789, "gallery_reach": 1711, "extension": 48, "importance": 55, "natural": 56,
    "omission_design": 371, "alternatives": 56, "contexts": 109, "natural_repeat": 56, "views": 315, "support": 79,
    "open_fill": 371, "mc_fill": 371,
    "open_slots": 371, "mc_slots": 371,
    "open_repeat": 371, "mc_repeat": 371,
    "open_cap": 371, "mc_cap": 371, "open_reach": 371, "mc_reach": 371,
}
VIEWS = ("hybrid", "same_count", "top5", "lexical", "vector", "turns", "sessions")
SEED = 20261228
SYSTEMS = ("Mem0", "A-Mem", "MemoryOS", "FC(V)", "SRAG(V)", "MIRIX", "MMA", "M2A", "InfiniSense")
FIXED = ("base", "curator", "locator", "rerank", "direct")
POLICIES = ("base", "locator_add", "random_add", "direct_add", "locator_swap",
            "random_swap", "direct_swap")


def percent(values: Any) -> float:
    return 100 * mean(values)


def difference(changes: list[float], draws: int = 5000,
               histories: list[int] | None = None, *, seed: int = SEED) -> dict:
    """Resample the supplied units. Exact flips use whole histories, retaining unit weights."""
    n = len(changes)
    if n < 1 or any(not isfinite(y) or abs(y) > 2 for y in changes):
        raise ValueError("Invalid paired difference")
    if draws == 5000:
        changes = [round(y, 10) for y in changes]
    rng = Random(seed)
    boot = sorted(100*sum(rng.choices(changes, k=n))/n for _ in range(draws))
    up = sum(y > 1e-10 for y in changes)
    down = sum(y < -1e-10 for y in changes)
    active = up + down
    tail = sum(comb(active, j) for j in range(min(up, down)+1))
    result = {
        "units": n, "delta": percent(changes), "ci": [boot[draws//40], boot[-1-draws//40]],
        "wins": up, "losses": down, "ties": n-active, "sign_p": min(1.0, 2*tail/2**active),
    }
    if draws == 10000:
        result["ci_97_5"] = [boot[125], boot[9874]]
    groups = defaultdict(list)
    for h, value in zip(histories if histories is not None else range(n), changes, strict=True):
        groups[h].append(value)
    if len(groups) > 1:
        sums = [sum(v) for v in groups.values()]
        total = sum(sums)
        omit = [100 * (total - sum(block))/(n-len(block)) for block in groups.values()]
        result.update({"groups": len(sums), "omit": [min(omit), max(omit)]})
        if len(sums) <= 12:
            extremes = sum(
                abs(sum(s*v for s, v in zip(signs, sums))) >= abs(total)-1e-9
                for signs in product((-1, 1), repeat=len(sums))
            )
            result["flip_p"] = extremes / (2**len(sums))
            result["group_delta"] = [percent(v) for v in groups.values()]
    return result


def item_counts(changes: list[float]) -> dict[str, int]:
    """Individual question counts, separate from the sampling-unit sign counts."""
    return {"question_wins": sum(x > 1e-10 for x in changes),
            "question_losses": sum(x < -1e-10 for x in changes),
            "questions": len(changes)}


def pooled(repeats: list) -> list:
    """First pool available repeats of each order. Leave absent orders explicit."""
    result = []
    for order in zip(*repeats, strict=True):
        valid = [x for x in order if x is not None]
        if set(valid) - {0, 0.5, 1}:
            raise ValueError("Unexpected effective score")
        result.append(mean(valid) if valid else None)
    return result


def question(repeats: list) -> float:
    """Question-weighted contrast convention. Any order with no score gets zero."""
    return mean(x or 0 for x in pooled(repeats))


def grid(rows: list) -> dict:
    """Macro average of twelve published cells. Only available observations enter a cell."""
    names = [f"{backbone}/{method}" for backbone in ("primary", "second")
             for method in SYSTEMS] + ["base", "nozoom", "noref"]
    table = {}
    for i, name in enumerate(names, 2):
        groups = [[] for _ in range(12)]
        for row in rows:
            groups[row[1]].extend(x for x in pooled(row[i]) if x is not None)
        values = [percent(v) for v in groups]
        table[name] = {
            "cells": values, "macro": mean(values),
            "question_mean": percent(question(r[i]) for r in rows),
            "missing": [sum(r[i][j].count(None) for r in rows) for j in range(len(rows[0][i]))],
        }
    comparisons = {}
    for z in (4, 5, 7, 18, 19, 20):
        comparisons[names[z]] = difference(
            [question(r[10])-question(r[z+2]) for r in rows], histories=[r[0] for r in rows],
        )
    return {"systems": table, "full_minus": comparisons}


def release_bounds(rows: list, changes: list) -> dict:
    """Hold unchanged responses fixed and bound every changed item on the earlier release."""
    if any(len(r) != 2 or type(r[0]) is not int or type(r[1]) is not int
           or not 0 <= r[0] < len(rows) or not 0 <= r[1] < 12 for r in changes):
        raise ValueError("Invalid revision link")
    earlier = dict(changes)
    if not earlier or list(earlier) != sorted(r[0] for r in changes):
        raise ValueError("Expected distinct revised questions in row order")
    groups = {rows[i][0] for i in earlier}
    if len(groups) != 1 or any((r[0] in groups) != (i in earlier) for i, r in enumerate(rows)):
        raise ValueError("Expected exactly one revised history")
    current = [r[1] for r in rows]
    original = [earlier.get(i, cell) for i, cell in enumerate(current)]
    if set(current) != set(range(12)) or set(original) != set(range(12)):
        raise ValueError("Expected twelve populated cells on both releases")
    current_counts = [current.count(j) for j in range(12)]
    original_counts = [original.count(j) for j in range(12)]

    def summarize(column: int) -> dict:
        sums = [0.0]*12
        gaps = [0]*12
        for i, row in enumerate(rows):
            cell = original[i]
            if i in earlier:
                gaps[cell] += 1
                continue
            repeats = row[column]
            if (len(repeats) != 3 or any(len(r) != 4 for r in repeats)
                    or any(v not in (0, 1, None) for r in repeats for v in r)):
                raise ValueError("Invalid four-rotation responses")
            sums[cell] += mean(v or 0 for r in repeats for v in r)
        macro = [percent((s + v*g)/n for s, g, n in zip(sums, gaps, original_counts, strict=True))
                 for v in (0, 1)]
        questions = [100*(sum(sums) + v*len(earlier))/len(rows) for v in (0, 1)]
        return {"macro": macro, "questions": questions}

    return {
        "current_counts": current_counts, "earlier_counts": original_counts,
        "changed": len(earlier), "unchanged": len(rows)-len(earlier),
        "reassigned": sum(current[i] != cell for i, cell in changes),
        "primary": summarize(10), "second": summarize(19),
    }


def navigation(rows: list, links: list, paired: list) -> dict:
    """Hold 343 archived questions fixed and replace all four rotations in one history."""
    bounds = release_bounds(rows, links)
    if len(rows) != 371 or len(links) != 28 or len(paired) != len(links):
        raise ValueError("Missing navigation release or question")
    old = dict(links)
    july = [r[1] for r in rows]
    may = [old.get(i, pos) for i, pos in enumerate(july)]
    for block in paired:
        if len(block) != 2 or any(len(b) != 2 for b in block):
            raise ValueError("Each release needs both backbones")
        for b in block:
            for order in b:
                if len(order) != 4 or any(v is not None and (type(v) is not int or v not in (0, 1)) for v in order):
                    raise ValueError("Invalid rotation response")

    def macro(values: list[float], labels: list[int]) -> float:
        bins: list[list[float]] = [[] for _ in range(12)]
        for v, cell in zip(values, labels, strict=True):
            bins[cell].append(v)
        return percent(mean(x) for x in bins)

    results = {}
    for j, (label, column) in enumerate((("primary", 10), ("second", 19))):
        original = [mean(x or 0 for draw in row[column] for x in draw) for row in rows]
        scores = []
        item = {}
        for t, (snapshot, labels) in enumerate((("may", may), ("july", july))):
            observed = [r[j][t] for r in paired]
            observed_means = [mean(s or 0 for s in block) for block in observed]
            revised = dict(zip(old, observed_means, strict=True))
            combined = [revised.get(i, x) for i, x in enumerate(original)]
            scores.append((observed_means, combined))
            item[snapshot] = {
                "missing": sum(x is None for block in observed for x in block),
                "correct": sum(x or 0 for block in observed for x in block),
                "by_rotation": [sum(v or 0 for v in col) for col in zip(*observed, strict=True)],
                "unanimously_correct": sum(x == 1 for x in observed_means),
                "navigation": percent(observed_means), "macro": macro(combined, labels),
                "questions": percent(combined),
            }
        before, after = scores
        item["may_minus_july"] = difference([a-b for a, b in zip(before[0], after[0], strict=True)])
        item["archive_navigation"] = percent(original[i] for i in old)
        item["july_in_may_cells"] = macro(after[1], may)
        item["regroup"] = item["july_in_may_cells"] - item["july"]["macro"]
        item["response"] = item["may"]["macro"] - item["july_in_may_cells"]
        item["macro_change"] = item["may"]["macro"] - item["july"]["macro"]
        for key in ("macro", "questions"):
            lo, hi = bounds[label][key]
            if not lo-1e-8 <= item["may"][key] <= hi+1e-8:
                raise ValueError("May replay outside the prespecified logical bounds")
        results[label] = item
    return results


def navigation_summary(result: dict) -> list[str]:
    """Separate the fresh navigation comparison from the mixed-run macro calculation."""
    lines = [
        "", "## MemEye navigation rerun", "",
        "Each release has 28 questions with four orders. The mixed macro scores retain the other "
        "343 questions. The middle macro column assigns fresh July answers to May cells.", "",
        "| Backbone | July /112 | May /112 | July % | May % | May minus July | Paired 95% interval | "
        "July macro | Regrouped | May macro |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("primary", "DeepSeek"), ("second", "GPT-6-luna")):
        row = result[key]
        july, may, delta = row["july"], row["may"], row["may_minus_july"]
        lines.append(f"| {label} | {july['correct']} | {may['correct']} | {july['navigation']:.2f} | "
                     f"{may['navigation']:.2f} | {delta['delta']:+.2f} | {interval(delta)} | "
                     f"{july['macro']:.2f} | {row['july_in_may_cells']:.2f} | {may['macro']:.2f} |")
    return lines


def judges(rows: list) -> dict:
    results = {}
    for name, start, end in (("InfiniSense", 1, 4), ("SRAG(V)", 4, 5), ("M2A", 5, 6)):
        macro = []
        for j in (0, 1):
            by_cell = defaultdict(list)
            for row in rows:
                by_cell[row[0]].append(mean(z[j] for z in row[start:end]))
            if len(by_cell) != 12:
                raise ValueError("Missing cell")
            macro.append(percent(mean(v) for v in by_cell.values()))
        results[name] = {
            "macro": macro, "agreement": sum(a == b for row in rows for a, b in row[start:end]),
            "answers": len(rows)*(end-start),
        }
    return results


def history_pool(changes: list[float], codes: list[int]) -> dict:
    """Resample entire conversations, keeping the original question-weighted estimand."""
    grouped = defaultdict(list)
    for key, value in zip(codes, changes, strict=True):
        grouped[key].append(value)
    blocks = [(sum(g), len(g)) for _, g in sorted(grouped.items())]
    if len(blocks) < 2:
        raise ValueError("Need at least two histories")
    rng = Random(SEED)
    boot = []
    for _ in range(10000):
        sample = rng.choices(blocks, k=len(blocks))
        boot.append(100*sum(x for x, _ in sample)/sum(n for _, n in sample))
    boot.sort()
    total = sum(changes)
    omit = [100*(total-x)/(len(codes)-n) for x, n in blocks]
    return {"delta": percent(changes), "histories": len(blocks), "ci": [boot[250], boot[9749]],
            "omit": [min(omit), max(omit)], "equal_history": percent(x/n for x, n in blocks)}


def macro_audit(rows: list, second: bool) -> dict:
    """Same 12 cells as the main table. Resample whole questions within each cell."""
    names = list(SYSTEMS[:-1]) + ([] if second else ["base"])
    offset = 11 if second else 2
    columns = [offset+8, *range(offset, offset+8)] + ([] if second else [20])
    cells: list[list] = [[] for _ in range(12)]
    for row in rows:
        histories, idx = row[:2]
        if not 0 <= idx < len(cells):
            raise ValueError("Unknown cell")
        totals = []
        for k in columns:
            valid = [v for v in pooled(row[k]) if v is not None]
            totals.append((sum(valid), len(valid)))
        cells[idx].append((histories, totals))

    def theta(data: list) -> list[float]:
        """Available rotations are pooled after the within-order repeat average."""
        means = []
        for column in zip(*data, strict=True):
            vals, counts = zip(*column, strict=True)
            if not sum(counts):
                raise ValueError("No scored observations in sampled cell")
            means.append(sum(vals)/sum(counts))
        return [means[0]-m for m in means[1:]]

    if not all(cells):
        raise ValueError("All twelve cells required")
    data = [[v for _, v in cell] for cell in cells]
    observed = [percent(z) for z in zip(*(theta(v) for v in data), strict=True)]
    rng = Random(SEED)
    samples = []
    for _ in range(5000):
        parts = [theta(rng.choices(cell, k=len(cell))) for cell in data]
        samples.append([100*sum(z)/12 for z in zip(*parts, strict=True)])
    deviations = [
        max(abs(x-y) for x, y in zip(sample, observed, strict=True)) for sample in samples
    ]
    radius = sorted(deviations)[4749]
    groups = sorted({r[0] for r in rows})
    if not 2 <= len(groups) <= 8:
        raise ValueError("Expected two to eight histories")
    omit = []
    for h in groups:
        available = [[v for task, v in cell if task != h] for cell in cells]
        present = [theta(part) for part in available if part]
        empty = 12-len(present)
        omit.append((empty, [100*sum(z)/12 for z in zip(*present, strict=True)]))
    counts = [0 for _ in names]
    for flags in product((False, True), repeat=len(groups)):
        swap = dict(zip(groups, flags, strict=True))
        total = [0.]*len(names)
        for cell in cells:
            for k in range(len(names)):
                a = b = n = m = 0
                for h, item in cell:
                    x, y = (item[k+1], item[0]) if swap[h] else (item[0], item[k+1])
                    a += x[0]
                    b += y[0]
                    n += x[1]
                    m += y[1]
                total[k] += a/n - b/m
        for k, diff in enumerate(observed):
            counts[k] += abs(100*total[k]/12) >= abs(diff) - 1e-9

    result = {}
    for k, diff in enumerate(observed):
        boot = sorted(s[k] for s in samples)
        full_support = [t[k] for empty, t in omit if not empty]
        missing = [[t[k] - 100*empty/12, t[k]+100*empty/12] for empty, t in omit if empty]
        result[names[k]] = {
            "delta": diff, "ci": [boot[125], boot[4874]],
            "joint": [diff-radius, diff+radius], "swap_fraction": counts[k]/(2**len(groups)),
            "complete_omissions": [min(full_support), max(full_support)] if full_support else [],
            "partial_bounds": missing,
        }
    return {
        "cell_sizes": [len(c) for c in cells], "cell_histories": [len({h for h, _ in c}) for c in cells],
        "joint_radius": radius, "comparisons": result,
    }


GALLERY_TYPES = ("AR", "CD", "FR", "KR", "MR", "TR", "TTL", "VR", "VS")
GALLERY_SYSTEMS = ("Mem0", "A-Mem", "FC(V)", "SRAG(V)", "M2A", "base", "full")
LEXICAL = ("raw", "raw_f1", "raw_bleu", "blind", "unsorted", "formatted", "f1", "bleu")


def direct_credit(arm: list, visual: bool, usage: list | None, grades: list) -> list:
    """Read raw lexical scores. Convert a separate visual match or blinded rubric grade to credit."""
    if (len(arm) != 4 or type(arm[0]) is not int or arm[0] not in (0, 1)
            or not all(type(v) in (int, float) and 0 <= v <= 1 for v in arm[1:3])
            or (arm[0] and tuple(arm[1:3]) not in ((1, 1), (0, 0)))):
        raise ValueError("Invalid direct lexical scores")
    target = arm[-1]
    if usage is None or usage[2]:
        if target is not None or any(arm[:3]):
            raise ValueError("Unanswered question received credit")
        return [0, 0., 0., 0.]
    if type(target) is not int:
        raise ValueError("Missing direct evaluation")
    if visual:
        if grades or target not in (0, 1):
            raise ValueError("Expected exact visual set score")
        return [*arm[:3], target]
    if not 0 <= target < len(grades):
        raise ValueError("Unresolved rubric reference")
    g = grades[target]
    score = 0 if g is None or g[0] <= .25 else .5 if g[0] == .5 else 1
    return [*arm[:3], score]


def direct_row(row: list, visual: bool) -> tuple[list, list]:
    """Validate the deduplication pattern and cost of one pair of reader runs."""
    _, _, requests, outputs, grades = row
    if (len(requests) not in (1, 2) or len(outputs) != 2
            or (len(requests) == 1 and outputs[0] != outputs[1]) or len(grades) > len(requests)):
        raise ValueError("Broken direct pairing")
    for u in requests:
        if u is None:
            continue
        if (len(u) != 7 or any(type(u[i]) is not bool for i in (1, 2))
                or any(type(u[i]) is not int for i in (0, 3, 4, 5, 6))
                or u[0] not in range(3) or u[3] not in range(101) or u[4] not in range(1000)
                or not 0 < u[3]*1000+u[4] <= 100000 or u[5] not in range(4097) or u[6] not in range(1, 4)):
            raise ValueError("Inconsistent reader usage")
    if not visual:
        ids = [x[-1] for x in outputs if x[-1] is not None]
        if any(type(k) is not int for k in ids) or list(dict.fromkeys(ids)) != list(range(len(grades))):
            raise ValueError("Grades must be observed in the order of first use")
        if len(ids) == 2 and ids[0] == ids[1] and outputs[0] != outputs[1]:
            raise ValueError("One answer cannot have two different lexical scores")
    elif grades:
        raise ValueError("Unexpected rubric grade for visual search")
    for g in grades:
        if g is not None and (len(g) != 4 or type(g[0]) not in (int, float)
                              or g[0] not in (0, .25, .5, .75, 1)
                              or any(type(n) is not int or not 1 <= n <= 10000 for n in g[1:])):
            raise ValueError("Invalid direct grade or usage")
    scores = [direct_credit(arm, visual, requests[i % len(requests)], grades) for i, arm in enumerate(outputs)]
    return scores[0], scores[1]


def gallery_direct(rows: list, archive: list, prior: list) -> dict:
    """Preserve question weights and share verdicts within, but never across, questions."""
    histories, types, paired = [], [], []
    readers, graders = [], []
    for row, old, scores in zip(rows, archive, prior, strict=True):
        history, label = row[:2]
        if (type(history) is not int or type(label) is not int or history != old[-1] or label != scores[0]
                or label not in range(len(GALLERY_TYPES)) or (GALLERY_TYPES[label] == "VS") is not old[0]):
            raise ValueError("Direct-reader history or question type mismatch")
        paired.append(direct_row(row, old[0]))
        types.append(GALLERY_TYPES[label])
        histories.append(history)
        readers.extend(row[2])
        graders.extend(row[4])
    if (len(paired) != 1711 or len(readers) != 2396 or set(histories) != set(range(20))
            or set(types) != set(GALLERY_TYPES) or types.count("VS") != 306):
        raise ValueError("Incomplete gallery panel")
    valid = [u for u in readers if u is not None]
    judged = [g for g in graders if g is not None]
    metrics = ("em", "f1", "bleu", "mixed")
    arms = ("base", "full")
    changes = [[p[1][i] - p[0][i] for p in paired] for i in range(4)]

    def block(index: list[int]) -> dict:
        result: dict = {"questions": len(index)}
        for k, name in enumerate(arms):
            result[name] = {key: percent(paired[j][k][i] for j in index) for i, key in enumerate(metrics)}
            result[name]["matches"] = sum(paired[j][k][0] for j in index)
            result[name]["credit"] = sum(paired[j][k][3] for j in index)
            result[name]["empty"] = sum(p is None or p[2] for j in index
                                         for p in [rows[j][2][k % len(rows[j][2])]])
        result["paired"] = {key: {**item_counts([d[j] for j in index]), "delta": percent(d[j] for j in index)}
                            for key, d in zip(metrics, changes, strict=True)}
        return result

    def split(groups: list, labels: list) -> dict:
        return {str(key): block([j for j, g in enumerate(groups) if g == key]) for key in labels}

    differing = [j for j, row in enumerate(rows) if len(row[2]) == 2]
    return {
        "all": block(list(range(len(paired)))), "shared": len(paired) - len(differing),
        "distinct": block(differing), "types": split(types, list(GALLERY_TYPES)),
        "histories": split(histories, list(range(20))),
        "visual": split([t == "VS" for t in types], [False, True]),
        "paired": {key: {**history_pool(d, histories), **item_counts(d)}
                   for key, d in zip(metrics, changes, strict=True)},
        "reader": {"requests": len(readers), "failures": len(readers)-len(valid),
                   "input": sum(u[3]*1000+u[4] for u in valid), "output": sum(u[5] for u in valid),
                   "capped": sum(u[1] for u in valid), "empty": sum(u[2] for u in valid),
                   "attempts_successful": sum(u[6] for u in valid),
                   "model_aliases": [sum(u[0] == k for u in valid) for k in range(3)]},
        "judge": {"requests": len(graders), "failures": len(graders)-len(judged),
                  "input": sum(v[1] for v in judged), "output": sum(v[2] for v in judged),
                  "attempts_successful": sum(v[3] for v in judged)},
    }


def direct_summary(result: dict) -> list[str]:
    """Summarize the prospective output rule separately from post hoc formatting."""
    a = result["all"]
    out = [
        "", "## Mem-Gallery direct generation", "",
        "The complete reader output is scored. Mixed uses set match for visual search and the five-band "
        "rubric elsewhere. Only EM is the primary measure.", "",
        "| System | Matches | EM | F1 | BLEU-1 | Mixed |", "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, s in (("base", "Calibrated base"), ("full", "InfiniSense")):
        p = a[k]
        out.append(f"| {s} | {p['matches']} | {p['em']:.2f} | {p['f1']:.2f} | {p['bleu']:.2f} | {p['mixed']:.2f} |")
    out.extend(["", "Full minus base in points, resampling conversations. Last column omits one at a time.",
                "", "| Score | Wins | Losses | Change | 95% interval | Leave one out |",
                "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for k, s in (("em", "EM"), ("f1", "F1"), ("bleu", "BLEU-1"), ("mixed", "Mixed")):
        v = result["paired"][k]
        out.append(f"| {s} | {v['question_wins']} | {v['question_losses']} | {v['delta']:+.2f} | "
                   f"{interval(v)} | {interval(v, 'omit')} |")
    for key, label in (("types", "Type"), ("histories", "History")):
        out.extend(["", f"| {label} | Questions | Base EM | Full EM | Wins | Losses |",
                    "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for name, row in result[key].items():
            delta = row["paired"]["em"]
            out.append(f"| {name} | {row['questions']} | {row['base']['em']:.2f} | {row['full']['em']:.2f} | "
                       f"{delta['question_wins']} | {delta['question_losses']} |")
    out.extend(["", f"{result['shared']} shared reader requests. Each question contributes exactly once per system. "
                f"{result['reader']['requests']} reader and {result['judge']['requests']} grading requests."])
    return out


def gallery_format(rows: list, archive: list) -> dict:
    """Score public output conventions separately from the historical hybrid score."""
    if not rows:
        raise ValueError("No lexical outcomes")
    conversations = []
    labels = []
    for row, old in zip(rows, archive, strict=True):
        if (len(row) != len(GALLERY_SYSTEMS)+1 or type(row[0]) is not int
                or not 0 <= row[0] < len(GALLERY_TYPES)):
            raise ValueError("Invalid system count or category")
        label = GALLERY_TYPES[row[0]]
        if ((label == "VS") is not old[0] or type(old[-1]) is not int or old[-1] < 0
                or len(old) != len(GALLERY_SYSTEMS)+2):
            raise ValueError("Gallery records misaligned")
        labels.append(label)
        conversations.append(old[-1])
        for metrics in row[1:]:
            if (len(metrics) != len(LEXICAL)
                    or not all(type(v) in (int, float) and 0 <= v <= 1 for v in metrics)
                    or not all(type(metrics[j]) is int for j in (0, 3, 4, 5))):
                raise ValueError("Malformed lexical outcome")
            raw, raw_f1, raw_bleu, blind, unsorted, formatted, f1, bleu = metrics
            if ((label != "VS" and unsorted != formatted)
                    or (label not in ("VS", "CD") and blind != unsorted)
                    or (raw and (raw_f1, raw_bleu) not in ((1, 1), (0, 0)))
                    or (formatted and (f1, bleu) not in ((1, 1), (0, 0)))):
                raise ValueError("Inconsistent formatter outcomes")
    systems = {}
    for i, method in enumerate(GALLERY_SYSTEMS, 1):
        columns = list(zip(*(r[i] for r in rows), strict=True))
        systems[method] = {
            "means": {m: percent(v) for m, v in zip(LEXICAL, columns, strict=True)},
            "counts": {LEXICAL[j]: sum(columns[j]) for j in (0, 3, 4, 5)},
        }
    by_type = {}
    for name in sorted(set(labels)):
        block = [r[-1] for r, label in zip(rows, labels, strict=True) if label == name]
        by_type[name] = {
            **item_counts([r[5]-r[0] for r in block]),
            **{LEXICAL[j]: sum(r[j] for r in block) for j in (0, 3, 4, 5)},
        }

    def compare(changes: list[int]) -> dict:
        return {**item_counts(changes), **history_pool(changes, conversations)}

    return {
        "questions": len(rows), "systems": systems, "full_by_type": by_type,
        "formatted_minus_raw": compare([r[-1][5]-r[-1][0] for r in rows]),
        "full_minus": {name: compare([r[-1][5]-r[i][5] for r in rows])
                       for i, name in enumerate(GALLERY_SYSTEMS[:-1], 1)},
    }


def format_summary(result: dict) -> list[str]:
    """Render the nested controls at a common precision, with both secondary metrics."""
    out = [
        "", "## Mem-Gallery public lexical measures", "",
        ("Percent over all questions. Blind changes only explicit UNKNOWN. "
        "In order adds polarity and ID extraction. Sorted also orders the IDs."),
        "", "| System | Raw EM | Blind | In order | Sorted EM | Raw F1 | F1 | Raw BLEU-1 | BLEU-1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, record in result["systems"].items():
        name = {"base": "Calibrated base", "full": "InfiniSense"}.get(key, key)
        fields = [record["means"][LEXICAL[j]] for j in (0, 3, 4, 5, 1, 6, 2, 7)]
        out.append(f"| {name} | " + " | ".join(f"{x:.2f}" for x in fields) + " |")
    out.extend([
        "", "Formatted EM differences in points. Resample conversations, keeping question weights.", "",
        "| Comparison | Wins | Losses | Change | Conversation 95% interval | Leave one out |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    comparisons = {"Same system vs raw": result["formatted_minus_raw"], **result["full_minus"]}
    for name, contrast in comparisons.items():
        out.append(f"| {name} | {contrast['question_wins']} | {contrast['question_losses']} | "
                   f"{contrast['delta']:+.2f} | {interval(contrast)} | {interval(contrast, 'omit')} |")
    return out


def gallery(rows: list) -> dict:
    history = [r[-1] for r in rows]
    rows = [r[:-1] for r in rows]
    values = {}
    for j, name in enumerate(GALLERY_SYSTEMS, 1):
        values[name] = {
            "total": sum(r[j] or 0 for r in rows), "all": percent(r[j] or 0 for r in rows),
            "VS": percent(r[j] or 0 for r in rows if r[0]),
            "other": percent(r[j] or 0 for r in rows if not r[0]),
            "missing": sum(r[j] is None for r in rows),
        }
    cluster = history_pool([(r[-1] or 0)-(r[-2] or 0) for r in rows], history)
    return {"histories": cluster, "systems": values, "full_minus_base": difference(
        [(r[-1] or 0)-(r[-2] or 0) for r in rows],
    )}


def lens(rows: list) -> dict:
    return {
        "correct": [sum(v or 0 for v in column) for column in zip(*rows, strict=True)],
        "full_minus_calibrated": difference([(r[0] or 0)-(r[2] or 0) for r in rows]),
        "full_minus_earlier": difference([(r[0] or 0)-(r[1] or 0) for r in rows]),
    }


LENS_JUDGES = ("DeepSeek", "GPT-5.5", "Qwen4-Max", "Qwen3-VL-Plus")


def judge_agreement(left: list[int], right: list[int]) -> dict:
    """Compare decisions on answered questions only. The common failure is not an agreement."""
    n = len(left)
    if n == 0 or len(right) != n:
        raise ValueError("Empty or misaligned judges")
    a = sum(x > y for x, y in zip(left, right, strict=True))
    b = sum(x < y for x, y in zip(left, right, strict=True))
    expected_errors = sum(left)*(n-sum(right))+sum(right)*(n-sum(left))
    return {"answered": n, "only_first": a, "only_second": b, "agree": n-a-b,
            "kappa": 1-(a+b)*n/expected_errors if expected_errors else None}


def judge_record(record: list) -> None:
    """Verify numeric decisions and distinguish truncated from unparseable outputs."""
    if not isinstance(record, list) or len(record) != 6:
        raise ValueError("Invalid grade layout")
    decision, parser, capped, tokens, produced, attempts = record
    if (any(type(v) is not int for v in [decision, parser, tokens, produced, attempts])
            or type(capped) is not bool or decision not in (0, 1) or parser not in range(4)
            or (parser == 3 and decision) or tokens not in range(1, 10001)
            or produced not in range(1, 257) or attempts not in range(1, 4)):
        raise ValueError("Invalid judge decision or accounting")


def judge_arm(values: list, labels: list, subset: list[bool]) -> dict:
    """Use the same denominator per arm and identical paired resampling across judges."""
    def summarize(indices: list[int]) -> dict:
        return {"n": len(indices), "credits": [sum(values[i][j] for i in indices) for j in range(3)]}

    ids = list(range(len(values)))
    part = [i for i in ids if subset[i]]
    result = {"all": summarize(ids), "subset": summarize(part),
              "tasks": [summarize([i for i in ids if labels[i] == k]) for k in range(5)]}
    for j, name in ((1, "base"), (2, "earlier")):
        change = [r[0]-r[j] for r in values]
        result[name] = difference(change)
        result[name]["omit_type"] = [
            percent(change[i] for i in ids if labels[i] != k) for k in range(5)
        ]
    return result


def lens_judges(rows: list, original: list, reach: list) -> dict:
    """Align four sets of grades on three archived outputs including one failure."""
    if len(rows) != 789 or len(rows) != len(original) or len(rows) != len(reach):
        raise ValueError("Incomplete grading panel")
    panels = {k: [] for k in LENS_JUDGES}
    calls = {k: [] for k in LENS_JUDGES[1:]}
    capped = {k: [] for k in calls}
    responded, kinds, subset = [], [], []
    for row, old, source in zip(rows, original, reach, strict=True):
        kind, selected, idx, group = row
        if (type(kind) is not int or kind not in range(5) or kind != source[0] or type(selected) is not bool
                or len(idx) != 3 or len(old) != 4 or not 1 <= len(group) <= 3
                or any(type(v) is not int or v not in range(3) for v in idx if v is not None)
                or list(dict.fromkeys(v for v in idx if v is not None)) != list(range(len(group)))):
            raise ValueError("Invalid question, type or within-item sharing")
        archive = [old[j] for j in (0, 2, 1)]
        if (any((v is None) != (j is None) or (v is not None and
                (type(v) not in (int, float) or v not in (0, 1))) for v, j in zip(archive, idx, strict=True))
                or None in idx[1:]):
            raise ValueError("Unexpected archived grades or missingness")
        kinds.append(kind)
        responded.append(idx[0] is not None)
        subset.append(selected)
        panels[LENS_JUDGES[0]].append([int(v or 0) for v in archive])
        for task in group:
            for name, record in zip(calls, task, strict=True):
                judge_record(record)
                calls[name].append(record)
        for j, name in enumerate(calls):
            panels[name].append([0 if v is None else group[v][j][0] for v in idx])
            capped[name].append([v is not None and group[v][j][2] for v in idx])
    if (sum(responded) != 788 or any(len(v) != 1363 for v in calls.values())
            or [kinds.count(i) for i in range(5)] != [246, 194, 116, 143, 90]
            or [sum(s and c == i for s, c in zip(subset, kinds, strict=True)) for i in range(5)]
            != [61, 48, 29, 35, 22]):
        raise ValueError("Changed benchmark composition or request count")
    result = {key: judge_arm(values, kinds, subset) for key, values in panels.items()}
    usage = {}
    for name, records in calls.items():
        used = capped[name]
        usage[name] = {
            "calls": len(records), "input": sum(v[3] for v in records), "output": sum(v[4] for v in records),
            "attempts": sum(v[5] for v in records), "capped": sum(v[2] for v in records),
            "parser_counts": [sum(v[1] == code for v in records) for code in range(4)],
            "cap_zero": [sum(r[j] and not c[j] for r, c in zip(panels[name], used, strict=True))
                         for j in range(3)],
            "cap_one": [sum(r[j] or c[j] for r, c in zip(panels[name], used, strict=True))
                        for j in range(3)],
        }
    pairs, common = {}, []
    for blocks in zip(*panels.values(), strict=True):
        common.append([min(answers) for answers in zip(*blocks, strict=True)])
    for a, b in combinations(panels, 2):
        pairs[a+"/"+b] = [judge_agreement(
            [r[j] for i, r in enumerate(panels[a]) if j or responded[i]],
            [r[j] for i, r in enumerate(panels[b]) if j or responded[i]],
        ) for j in range(3)]
    dissent = [i for i in range(len(rows)) if responded[i] and len({r[i][0] for r in panels.values()}) > 1]
    return {
        "judges": result, "usage": usage, "pairwise": pairs, "all_credit": judge_arm(common, kinds, subset),
        "answered": sum(responded), "split": len(dissent),
        "split_by_type": [sum(kinds[i] == k for i in dissent) for k in range(5)],
        "missing_by_type": [sum(not r and t == k for t, r in zip(kinds, responded, strict=True))
                            for k in range(5)],
    }


def judge_summary(report: dict) -> list[str]:
    """Keep the original archived judge and every regrade visible with their denominators."""
    rows = [
        "", "## MEMLENS 32K fixed answers across judges", "",
        "DeepSeek is the archived judge. The three new judges use the public prompt. "
        "None is the original benchmark judge. The subset is nested.", "",
        "| Judge | Full | Base | Earlier | Full % | Base % | Earlier % | Full minus base | 95% interval |"
        " Subset full | Subset base | Subset earlier |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, data in report["judges"].items():
        all_items, selected = data["all"], data["subset"]
        credits = all_items["credits"]
        fields = [*map(str, credits), *(f"{100*i/all_items['n']:.2f}" for i in credits),
                  f"{data['base']['delta']:.2f}", interval(data["base"]), *map(str, selected["credits"])]
        rows.append("| " + name + " | " + " | ".join(fields) + " |")
    rows.extend(["", f"All judges credit {report['all_credit']['all']['credits'][0]} full-system outputs. "
                 f"Decisions differ on {report['split']} of {report['answered']} answered questions. "
                 "One missing answer scores zero. Full and subset denominators are 789 and 195.", ""])
    return rows


def surface(rows: list, outcomes: list, gallery_rows: list) -> dict:
    """No question-type routing. Keep every system, raw prediction and task-aware result."""
    if len(rows) != 1711:
        raise ValueError("Incomplete output comparison")
    for row, original, item in zip(rows, outcomes, gallery_rows, strict=True):
        if (len(row) != len(GALLERY_SYSTEMS) or len(original) != 8
                or item[0] != (GALLERY_TYPES[original[0]] == "VS")):
            raise ValueError("Mismatched Gallery scoring records")
        for triple in row:
            if (len(triple) != 3 or type(triple[0]) is not int
                    or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in triple)):
                raise ValueError("Invalid lexical metrics")
    systems = {}
    groups = [v[-1] for v in gallery_rows]
    for j, method in enumerate(GALLERY_SYSTEMS):
        matches, f1, bleu = zip(*(r[j] for r in rows), strict=True)
        vs_raw = [a-b[j+1][0] for a, b in zip(matches, outcomes, strict=True)]
        vs_shape = [a-b[j+1][5] for a, b in zip(matches, outcomes, strict=True)]
        systems[method] = {
            "correct": sum(matches), "em": percent(matches), "f1": percent(f1), "bleu": percent(bleu),
            "minus_raw": item_counts(vs_raw), "minus_shape": item_counts(vs_shape),
            "visual": item_counts([d for d, r in zip(vs_shape, gallery_rows, strict=True) if r[0]]),
        }
    gaps = {}
    for j in (1, 5):
        delta = [r[-1][0]-r[j][0] for r in rows]
        gaps[GALLERY_SYSTEMS[j]] = {**item_counts(delta), **history_pool(delta, groups)}
    return {"systems": systems, "full_minus": gaps}


def rescore_text(arm: list, grades: list) -> list | None:
    """Decode an actual change, using zero for the lowest two rubric bands."""
    if arm is None:
        return None
    if (not isinstance(arm, list) or len(arm) != 3
            or any(type(n) is not int or not 0 <= n < len(grades) for n in arm)
            or len(set(arm)) < 2):
        raise ValueError("Invalid or unchanged group")
    return [0 if grades[k][0] <= .25 else .5 if grades[k][0] == .5 else 1 for k in arm]


def semantic(rows: list, archive: list) -> dict:
    """Compare both formatters on the non-image-search questions that either changes."""
    if len(rows) != 1711:
        raise ValueError("Missing Gallery contrast")
    jobs, tokens_in, tokens_out, attempts = 0, 0, 0, 0
    names = ("full", "base", "A-Mem")
    panels: dict[str, list] = {m: [] for m in names}
    audit: dict[str, list] = {m: [] for m in names}
    for (indices, grades), prior in zip(rows, archive, strict=True):
        if len(indices) != 3 or (prior[0] and (grades or any(i is not None for i in indices))):
            raise ValueError("Missing arm or image-search example")
        for score, ip, op, num in grades:
            if (type(score) not in (int, float) or score not in (0, .25, .5, .75, 1)
                    or any(type(n) is not int or n not in range(1, 10001) for n in (ip, op, num))):
                raise ValueError("Invalid rubric score or token count")
            jobs += 1
            tokens_in += ip
            tokens_out += op
            attempts += num
        for code, name in zip(indices, names, strict=True):
            triple = rescore_text(code, grades)
            if triple is not None:
                panels[name].append((prior[-1], triple, code[1] != code[2]))
                audit[name].append(prior[1+GALLERY_SYSTEMS.index(name)])
        if list(dict.fromkeys(i for g in indices if g is not None for i in g)) != list(range(len(grades))):
            raise ValueError("Unreferenced or unordered grade")
    if jobs != 1478 or [len(panel) for panel in panels.values()] != [363, 357, 253]:
        raise ValueError("Regrade coverage changed")

    def compare(panel: list, left: int, right: int) -> dict:
        gaps = [r[left]-r[right] for _, r, _ in panel]
        return {**item_counts(gaps), **history_pool(gaps, [z[0] for z in panel])}

    by_method = {}
    for name, panel in panels.items():
        old = audit[name]
        if any(v not in (0, .5, 1) for v in old):
            raise ValueError("Missing original raw verdict on an edited answer")
        rerated = [r[0]-v for (_, r, _), v in zip(panel, old, strict=True)]
        counts = [sum(group == i for group, _, _ in panel) for i in sorted({v[-1] for v in archive})]
        by_method[name] = {
            "by_history": counts, "archive_raw": sum(old), "rerated": item_counts(rerated),
            "received": [sum(r[j] for _, r, _ in panel) for j in range(3)],
            "n": len(panel), "shape": compare(panel, 1, 0), "surface": compare(panel, 2, 0),
            "nonidentical": compare([z for z in panel if z[2]], 2, 1),
        }
    return {"requests": jobs, "input": tokens_in, "output": tokens_out, "attempts": attempts,
            "methods": by_method}


def lens_literal(rows: list, panel: list, archive: list) -> dict:
    """Do explicit strings and deterministic closed answers account for the positive verdicts?"""
    if len(rows) != 789 or not all(len(r) == 3 for r in rows):
        raise ValueError("MEMLENS rule coverage differs")
    result = {}
    for j, name in enumerate(("full", "base", "earlier")):
        checks, unanimous, closed = [], [], []
        for r, (kind, _, mapping, batch), scores in zip(rows, panel, archive, strict=True):
            bits, idx = r[j], mapping[j]
            if (len(bits) != 4 or any(type(v) is not int or v not in (0, 1) for v in bits)
                    or (idx is None and any(bits))):
                raise ValueError("Invalid literal decision")
            if idx is None:
                continue
            votes = [int(scores[(0, 2, 1)[j]]), *(v[0] for v in batch[idx])]
            unanimous.append(min(votes))
            checks.append(bits)
            if kind in (1, 3, 4):
                closed.append([bits[-1], *votes])
        if len(checks) != 789-int(j == 0) or len(closed) != 427-int(j == 0):
            raise ValueError("Wrong valid-answer or closed-form count")
        result[name] = {
            "credited": [sum(b) for b in zip(*checks, strict=True)],
            "agreement": [judge_agreement([b[i] for b in checks], unanimous) for i in (2, 3)],
            "closed": [judge_agreement([b[0] for b in closed], [b[i] for b in closed]) for i in range(1, 5)],
            "closed_credited": sum(b[0] for b in closed), "all": sum(unanimous),
        }
    gap = difference([row[0][3]-row[1][3] for row in rows])
    return {"methods": result, "full_minus_base": gap}


def checks_summary(report: dict) -> list[str]:
    """List sensitivity checks alongside the original metrics, with explicit sample sizes."""
    out = [
        "", "## Mem-Gallery output-only formatting", "",
        "Same 1,711 answers. No task code was used to format the output.", "",
        "| System | EM | F1 | BLEU-1 | Gains over raw | Losses to raw | Gains over sorted | Losses to sorted |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in report["surface"]["systems"].items():
        raw, shape = r["minus_raw"], r["minus_shape"]
        out.append(f"| {name} | {r['em']:.2f} | {r['f1']:.2f} | {r['bleu']:.2f} | "
                   f"{raw['question_wins']} | {raw['question_losses']} | "
                   f"{shape['question_wins']} | {shape['question_losses']} |")
    out.extend(["", "## Mem-Gallery regrading of edited text", "",
                "Only changed non-search responses. Entries are credit totals. The difference compares "
                "output-only formatting to the original in points.", "",
                "| System | Changed | Raw | Requested | Output only | Gains | Losses | Gap | 95% interval |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name, r in report["semantic"]["methods"].items():
        a, b, c = r["received"]
        stats = r["surface"]
        out.append(f"| {name} | {r['n']} | {a:.1f} | {b:.1f} | {c:.1f} | "
                   f"{stats['question_wins']} | {stats['question_losses']} | "
                   f"{stats['delta']:+.2f} | {interval(stats)} |")
    out.extend(["", "## MEMLENS literal and typed comparisons", "",
                "The first four columns give counts out of 789. The closed comparison excludes one missing "
                "full-system response. All is the four-judge intersection.", "",
                "| System | Raw | Normalized | Refusal | Typed | Closed correct | Closed answered | Typed only | All only |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name, r in report["lens_literal"]["methods"].items():
        a, b, c, d = r["credited"]
        agreement = r["agreement"][1]
        out.append(f"| {name} | {a} | {b} | {c} | {d} | {r['closed_credited']} | "
                   f"{r['closed'][0]['answered']} | {agreement['only_first']} | {agreement['only_second']} |")
    return out


def option_score(row: list | None, model: int) -> int:
    """A service failure or invalid choice stays in the zero-credit denominator."""
    if row is None:
        return 0
    if (not isinstance(row, list) or len(row) != 7 or any(type(v) is not int for v in row)
            or row[0] not in (0, 1) or row[1] not in range(3) or (row[0] and not row[1])
            or row[2] not in (0, 1) or row[3] not in range((3, 1)[model])
            or row[4] not in range(1, 10001) or row[5] not in range(4097) or row[6] not in range(1, 4)):
        raise ValueError("Inconsistent option-only decision or usage")
    return row[0]


def option_macro(values: list[float], cells: list[int], draws: int = 5000) -> dict:
    """Resample questions within cells, keeping repetitions and rotations together."""
    bins: list[list[float]] = [[] for _ in range(12)]
    for x, cell in zip(values, cells, strict=True):
        if type(cell) is not int or cell not in range(12) or not isfinite(x) or abs(x) > 1:
            raise ValueError("Unexpected cell or item score")
        bins[cell].append(x)
    if not all(bins) or draws < 40:
        raise ValueError("Need twelve nonempty cells and enough draws")
    rng = Random(SEED)
    boot = sorted(100*sum(sum(rng.choices(v, k=len(v)))/len(v) for v in bins)/12 for _ in range(draws))
    return {"macro": percent(mean(v) for v in bins), "mean": percent(values),
            "ci": [boot[draws//40], boot[-1-draws//40]], "cells": [percent(v) for v in bins]}


def shortcuts(data: list, rows: list, links: list, fresh: list) -> dict:
    """Compare the language-only diagnostic to the full archive and fresh navigation runs."""
    if (len(data) != 399 or len(rows) != 371 or len(links) != 28 or len(fresh) != 28
            or any(len(row) != 3 or type(row[0]) is not bool or any(len(x) != 4 for x in row[1:])
                   for row in data)):
        raise ValueError("Unexpected question, arm or order count")
    ids = [i for i, _ in links]
    if ids != sorted(set(ids)) or any(i not in range(371) for i in ids):
        raise ValueError("Unexpected May control mapping")
    images = [i for i, v in enumerate(data) if v[0]]
    if len(images) != 8 or max(images) >= 371 or set(images).intersection(ids):
        raise ValueError("Unexpected image-conditioned questions")
    cells = [r[1] for r in rows]
    results = {}
    for m, (key, column) in enumerate((("primary", 10), ("second", 19))):
        blocks = [r[1+m] for r in data]
        outcomes = [[option_score(z, m) for z in block] for block in blocks]
        control = [mean(x) for x in outcomes[:371]]
        archive = []
        for row in rows:
            if len(row[column]) != 3 or any(len(v) != 4 for v in row[column]):
                raise ValueError("Incomplete full-system layout")
            archive.append(mean(x or 0 for run in row[column] for x in run))
        actual = [a-b for a, b in zip(archive, control, strict=True)]
        calls = [x for row in blocks for x in row if x is not None]
        strict = [mean(v[0] if v and v[1] == 2 else 0 for v in r) for r in blocks[:371]]
        usage = {
            "successful": len(calls), "missing": 1596-len(calls),
            "valid": sum(v[1] != 0 for v in calls), "letter": sum(v[1] == 2 for v in calls),
            "capped": sum(v[2] for v in calls), "capped_correct": sum(v[0]*v[2] for v in calls),
            "aliases": [sum(v[3] == i for v in calls) for i in range((3, 1)[m])],
            "input": sum(v[4] for v in calls), "output": sum(v[5] for v in calls),
            "attempts_successful": sum(v[6] for v in calls),
        }
        july = [control[i] for i in ids]
        may = [mean(x) for x in outcomes[371:]]
        c_diff = [a-b for a, b in zip(may, july, strict=True)]
        v_diff = [mean(x or 0 for x in r[m][0])-mean(x or 0 for x in r[m][1]) for r in fresh]
        change = [x-y for x, y in zip(v_diff, c_diff, strict=True)]
        results[key] = {
            "usage": usage, "july": option_macro(control, cells),
            "strict": option_macro(strict, cells)["macro"], "full": option_macro(archive, cells)["macro"],
            "gap": option_macro(actual, cells), "all_four": sum(v == 1 for v in control),
            "correct": sum(sum(x) for x in outcomes[:371]),
            "omitted_queries": {"items": len(images), "correct": sum(sum(outcomes[i]) for i in images)},
            "navigation": {"may": percent(may), "july": percent(july),
                           "may_correct": round(4*sum(may)), "july_correct": round(4*sum(july)),
                           "may_minus_july": difference(c_diff), "full_change": difference(v_diff),
                           "gap_change": difference(change)},
        }
    return results


def shortcut_summary(result: dict) -> list[str]:
    """Keep equal-question and cell-balanced estimates distinct and identify the fresh comparisons."""
    lines = ["", "## MemEye option-only probe", "",
             "July, 371 questions. No conversation or images. Full uses the archive and zero for failures.", "",
             "| Model | Macro | Mean | All four | Full | Gap | 95% interval |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label, r in result.items():
        lines.append(f"| {label} | {r['july']['macro']:.2f} | {r['july']['mean']:.2f} | {r['all_four']} | "
                     f"{r['full']:.2f} | {r['gap']['macro']:+.2f} | {interval(r['gap'])} |")
    lines.extend(["", "## MemEye option-only navigation", "",
                  "Paired changes are May minus July. Change in gap subtracts the option-only change "
                  "from the fresh full change.", "",
                  "| Model | July | May | Change | 95% interval | Full change | Change in gap | 95% interval |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for label, val in result.items():
        nav = val["navigation"]
        delta, gap = nav["may_minus_july"], nav["gap_change"]
        lines.append(f"| {label} | {nav['july']:.2f} | {nav['may']:.2f} | {delta['delta']:+.2f} | "
                     f"{interval(delta)} | {nav['full_change']['delta']:+.2f} | {gap['delta']:+.2f} | "
                     f"{interval(gap)} |")
    return lines


def fixed(rows: list) -> dict:
    """Keep shared inputs together when bounding missing answers."""
    result = {}
    for row in rows:
        known = {}
        for label, covered, score in row[8]:
            if known.setdefault(label, (covered, score)) != (covered, score):
                raise ValueError("Different outcomes for identical inputs")
    histories = [r[0] for r in rows]
    valid = [r for r in rows if all(s[2] is not None for s in r[8][:4])]
    for j, arm in enumerate(FIXED):
        def contrast(group: list) -> dict:
            changes = [(r[8][2][2] or 0)-(r[8][j][2] or 0) for r in group]
            stats = difference(changes, histories=[r[0] for r in group])
            incomplete = [r[8] for r in group if r[8][2][0] != r[8][j][0]]
            stats["bounds"] = [
                stats["delta"] - 100*sum(z[j][2] is None for z in incomplete)/len(group),
                stats["delta"] + 100*sum(z[2][2] is None for z in incomplete)/len(group),
            ]
            return stats

        entries = [r[8][j] for r in rows]
        result[arm] = {
            "complete": sum(e[1] for e in entries),
            "missing": sum(e[2] is None for e in entries),
            "mean": percent(e[2] or 0 for e in entries),
            "solvable_complete": sum(r[8][j][1] for r in rows if r[3] == 5),
            "on_four_way_intersection": percent(r[8][j][2] or 0 for r in valid),
        }
        if j != 2:
            complete = [r for r in rows if None not in (r[8][2][2], r[8][j][2])]
            result[arm].update({"locator_minus": contrast(rows), "valid": contrast(complete)})
    totals = [[], [], []]
    for r in rows:
        left, right = r[8][2], r[8][0]
        if left[0] != right[0]:
            group = 0 if left[1] > right[1] else (1 if left[1] < right[1] else 2)
            totals[group].append((left[2] or 0) - (right[2] or 0))
    late = [r for r in rows if r[9]]
    return {
        "arms": result, "intersection": len(valid), "retrieved_complete": sum(r[6] for r in rows),
        "replay": [[sum(r[7][j][k] for r in rows) for k in range(3)] for j in range(3)],
        "first_coverage": difference([r[8][2][1]-r[8][0][1] for r in rows], histories=histories),
        "groups": dict(Counter(r[3] for r in rows)), "uniform": sum(r[4] or 0 for r in rows),
        "answer_by_coverage": [{"n": len(v), "sum": sum(v), "mean": percent(v)} for v in totals],
        "longer_subset": len(late), "longer_means": [
            percent(r[9][j] or 0 for r in late) for j in range(4)],
    }


def legacy(rows: list) -> dict:
    """Reanalyze official four-order results with strict per-run scoring."""
    report = {}
    for j, arm in enumerate(("base", "full1", "full2", "full3"), 2):
        report[arm] = {
            "valid": sum(None not in r[j][0] for r in rows),
            "same_list": sum(r[j][1] for r in rows), "stable": sum(r[j][2] for r in rows),
            "all_correct": sum(all(r[j][0]) for r in rows),
        }
    balanced = [r for r in rows if r[1]]
    return {
        "runs": report, "strict": difference(
            [mean(all(x[0]) for x in r[3:])-int(all(r[2][0])) for r in rows],
            histories=[r[0] for r in rows],
        ),
        "balanced": difference(
            [question([x[0] for x in r[3:]]) - question([r[2][0]]) for r in balanced],
            histories=[r[0] for r in balanced],
        ),
    }


def controlled(rows: list) -> dict:
    """Seven policies. Each question contributes a single four-rotation mean."""
    def value(arm: list) -> float:
        if len(arm[-1]) != 4 or set(arm[-1]) - {None, 0, 1}:
            raise ValueError("Four binary scores or nulls required")
        return mean(x or 0 for x in arm[-1])

    def compare(group: list, a: int, b: int, strict: bool = False) -> dict:
        diffs = []
        lower = upper = 0
        for r in group:
            left, right = r[3][a], r[3][b]
            diffs.append(int(all(left[-1]))-int(all(right[-1])) if strict
                         else value(left)-value(right))
            if left[0] == right[0]:
                if left != right:
                    raise ValueError("Inconsistent shared-list answers")
                continue
            lower += right[-1].count(None)
            upper += left[-1].count(None)
        stats = difference(diffs, histories=[r[0] for r in group])
        if not strict:
            stats["bounds"] = [stats["delta"] - 25*lower/len(group),
                               stats["delta"] + 25*upper/len(group)]
        return stats

    result = {}
    for j, name in enumerate(POLICIES):
        arm = [r[3][j] for r in rows]
        result[name] = {
            "images": sum(z[1] for z in arm), "covered": sum(z[2] for z in arm),
            "stable": sum(z[3] for z in arm), "strict": sum(all(z[-1]) for z in arm),
            "missing": sum(z[-1].count(None) for z in arm), "mean": percent(value(z) for z in arm),
        }
    valid = [r for r in rows if all(None not in x[-1] for x in r[3][1:3])]
    primary = compare(rows, 1, 2)
    return {
        "arms": result, "primary": primary, "scaled": primary["delta"] * len(rows)/371,
        "valid": compare(valid, 1, 2), "strict": compare(rows, 1, 2, True),
        "valid_direct": compare([r for r in rows if r[1]], 1, 3),
        "secondary": {POLICIES[i] + "_vs_" + POLICIES[j]: compare(rows, i, j)
                      for i, j in ((1, 0), (2, 0), (3, 0), (1, 3), (1, 4),
                                   (4, 5), (4, 6), (4, 0), (6, 0), (5, 0))},
    }


def crossed(rows: list) -> dict:
    """Raw contrasts, sensitivity subsets, test-retest noise and two conditional policies."""
    def effect(group: list) -> dict:
        same, other, changes = [], [], []
        for row in group:
            ax, ay, bx, by, _, _ = row[2]
            same.extend([ax, by])
            other.extend([ay, bx])
            changes.append(((ax or 0) + (by or 0) - (ay or 0) - (bx or 0))/2)
        stats = difference(changes, 10000, [r[0] for r in group])
        stats.update({
            **item_counts([(a or 0)-(b or 0) for a, b in zip(same, other, strict=True)]),
            "matched": percent(v or 0 for v in same), "crossed": percent(v or 0 for v in other),
            "bounds": [stats["delta"]-100*other.count(None)/len(other),
                       stats["delta"]+100*same.count(None)/len(same)],
        })
        return stats

    if any(len(r) != 6 or r[5] != [] for r in rows):
        raise ValueError("Expected a MemEye pair with an empty reserved column")
    result = {"primary": effect(rows)}
    repeat = []
    for _, x, vals, *_ in rows:
        ax, ay, bx, by, ar, br = vals
        for first, later in ((ax if x else ay, ar), (bx if x else by, br)):
            if first is not None and later is not None:
                repeat.append(later-first)
    result["repeat"] = {
        "valid": len(repeat), "changed": sum(v != 0 for v in repeat),
        "mean_absolute": percent(abs(t) for t in repeat), "mean_signed": percent(repeat),
    }
    for k, arm in ((3, "direct"), (4, "rerank")):
        changes, credit, chosen, uniform, order = [], [], [], [], []
        for r in rows:
            ax, ay, bx, by, _, _ = r[2]
            a, b, c, d = r[k]
            if {a, b, c, d} - {0, 0.5, 1}:
                raise ValueError("Invalid choice credit")
            for m, n, u, v in ((ax, ay, a, b), (by, bx, c, d)):
                p = (u+v)/2
                credit.append(p)
                chosen.append(p*(m or 0)+(1-p)*(n or 0))
                uniform.append(((m or 0)+(n or 0))/2)
                if 0.5 not in (u, v):
                    order.append(u == v)
            changes.append((sum(chosen[-2:])-sum(uniform[-2:]))/2)
        gain = difference(changes, 10000, [r[0] for r in rows])
        independent = (mean(credit)-0.5)*result["primary"]["delta"]
        result[arm] = {
            "match_rate": percent(credit), "stable": sum(order), "valid_orders": len(order),
            "chosen": percent(chosen), "random": percent(uniform), "gain": gain,
            "mean_product": independent, "covariance": gain["delta"]-independent,
        }
    return result


def removal(rows: list, old: list) -> dict:
    """Interleaved replication and additive decomposition using fresh draws only."""
    def score(values: list) -> float:
        if len(values) != 2 or set(values) - {None, 0, 0.5, 1}:
            raise ValueError("Expected two question outcomes")
        return mean(v or 0 for v in values)

    def compare(group: list, left: int, right: int) -> dict:
        deltas = [score(row[left])-score(row[right]) for row in group]
        stats = difference(deltas, 10000, [r[0] for r in group])
        complete = [i for i, r in enumerate(group) if None not in r[left]+r[right]]
        lower, upper = (sum(r[k].count(None) for r in group) for k in (right, left))
        stats.update({
            **item_counts([(a or 0)-(b or 0) for r in group
                           for a, b in zip(r[left], r[right], strict=True)]),
            "left": percent(score(r[left]) for r in group),
            "right": percent(score(r[right]) for r in group),
            "bounds": [stats["delta"]-50*lower/len(group), stats["delta"]+50*upper/len(group)],
            "valid_pairs": len(complete),
            "valid_delta": percent(deltas[i] for i in complete) if complete else None,
        })
        return stats

    diff = []
    for row, prior in zip(rows, old, strict=True):
        if row[0] != prior[0]:
            raise ValueError("Pair order mismatch")
        ax, ay, bx, by, _, _ = prior[2]
        previous = score([ax, by])-score([ay, bx])
        diff.append(score(row[1])-score(row[2])-previous)
    results = {
        "matched_minus_omitted": compare(rows, 1, 3), "omitted_minus_crossed": compare(rows, 3, 2),
        "matched_minus_crossed": compare(rows, 1, 2),
        "change_from_previous": difference(diff, 10000, [r[0] for r in rows]),
    }
    third = [r for r in rows if r[4] is not None]
    if third:
        results.update({"matched_minus_third": compare(third, 1, 4),
                        "third_minus_crossed": compare(third, 4, 2),
                        "third_minus_omitted": compare(third, 4, 3),
                        "total_on_third_subset": compare(third, 1, 2)})
    return results


def envelope(changes: list[float], hits: int) -> list[float]:
    """Sharp descriptive endpoints for fixed label-hit count across two presentations."""
    if not changes or any(not isfinite(d) or abs(d) > 1 for d in changes):
        raise ValueError("Invalid outcome gap")
    ordered = sorted(changes * 2)
    n = len(ordered)
    if type(hits) is not int or not 0 <= hits <= n:
        raise ValueError("Invalid hit count")
    center = sum(ordered)/2
    return [100*(sum(c)-center)/n for c in (ordered[:hits], ordered[n-hits:])]


def policy_pair(old: list, new: list) -> dict:
    """Compare the same recorded choices twice, each time on one set of answer outcomes."""
    labels = {"direct": [], "rerank": []}
    gaps: dict[str, list] = {"original": [], "fresh": []}
    groups = []
    for x, y in zip(old, new, strict=True):
        if x[0] != y[0]:
            raise ValueError("Different histories")
        groups.append(x[0])
        ax, ay, bx, by, _, _ = x[2]
        gaps["original"].extend([(ax or 0)-(ay or 0), (by or 0)-(bx or 0)])
        gaps["fresh"].extend((a or 0)-(b or 0) for a, b in zip(y[1], y[2], strict=True))
        for i, arm in enumerate(labels, 3):
            if len(x[i]) != 4 or set(x[i]) - {0, 1}:
                raise ValueError("Requires two valid binary decisions per question")
            labels[arm].extend([mean(x[i][:2]), mean(x[i][2:])])

    def summarize(values: list[float]) -> dict:
        if len(values) != 2*len(groups):
            raise ValueError("Each pair needs both questions")
        return difference([(a+b)/2 for a, b in zip(values[::2], values[1::2], strict=True)],
                          10000, groups)

    diff = [x-y for x, y in zip(labels["direct"], labels["rerank"], strict=True)]
    result = {"hit_difference": summarize(diff), "unequal_credits": sum(d != 0 for d in diff)}
    for wave, gap in gaps.items():
        output = {"value_difference": summarize([a*b for a, b in zip(diff, gap, strict=True)])}
        for arm, credits in labels.items():
            hits = int(2*sum(credits))
            gain = summarize([(c-0.5)*d for c, d in zip(credits, gap, strict=True)])
            bounds = envelope(gap, hits)
            if not bounds[0]-1e-8 <= gain["delta"] <= bounds[1]+1e-8:
                raise ValueError("Infeasible gain")
            output[arm] = {"hits": hits, "gain": gain, "feasible_range": bounds}
        result[wave] = output
    return result


def phrasing(rows: list) -> dict:
    """Use only changed stems for sensitivity and all open stems for the archive comparison."""
    def rates(pairs: list, histories: list) -> dict:
        if any(len(v) != 2 or any(type(s) is not bool for s in v) for v in pairs):
            raise ValueError("Expected paired coverage bits")
        changed = [int(a != b) for a, b in pairs]
        frac = difference(changed, histories=histories)
        return {
            "A": sum(x for x, y in pairs), "B": sum(y for x, y in pairs),
            "discordant": sum(changed), "rate": frac["delta"], "ci": frac["ci"],
            "omit": frac.get("omit"), "net": difference([y-x for x, y in pairs], histories=histories),
        }

    same = [r for r in rows if not r[1]]
    group = [r for r in rows if r[1]]
    if not group or not same or any(
        not r[2] or not r[3] or any(a != b for a, b in r[6]) for r in same
    ):
        raise ValueError("Identical stem check failed")
    hist = [r[0] for r in group]
    all_hist = [r[0] for r in rows]
    return {
        "identical": len(same), "different": len(group),
        "same_order": sum(r[2] for r in group), "same_set": sum(r[3] for r in group),
        "equal_sizes": sum(r[4][0] == r[4][1] for r in group),
        "sizes": [mean(r[4][i] for r in group) for i in (0, 1)],
        "jaccard": mean(r[5] for r in group),
        "comparisons": {k: rates([r[6][i] for r in group], hist)
                        for i, k in enumerate(VIEWS)},
        "archive": {
            "old_units": sum(r[7][0] for r in rows), "old_turns": sum(r[7][1] for r in rows),
            "old_images": sum(r[7][2] for r in rows),
            "images": rates([[r[7][3], r[6][0][0]] for r in rows], all_hist),
            "turns": rates([[r[7][4], r[6][5][0]] for r in rows], all_hist),
        },
    }


def archive_cap(rows: list, multiple: bool) -> dict:
    """Report complete coverage on the actual base plus new IDs after byte deduplication."""
    rotations = 4 if multiple else 1
    if (len(rows) != 371 or {r[0] for r in rows} != set(range(8))
            or any(len(r[1]) != 3 or any(len(v) != rotations for v in r[1]) for r in rows)):
        raise ValueError("Incomplete archived study")
    groups = {}
    for wave in [0, 1, 2, None]:
        tracks = range(3) if wave is None else [wave]
        total = len(rows)*len(tracks)*rotations
        data = [[row[1][t][i] for t in tracks for i in range(rotations)] for row in rows]
        available = [[p for p in items if p is not None] for items in data]
        items = [p for block in available for p in block]
        for n, lengths, bits, feasible in items:
            if (type(n) is not int or not 0 <= n <= 60 or len(lengths) != 4 or len(bits) != 5
                    or any(type(b) is not bool for b in bits)
                    or any(type(k) is not int or not 0 <= k <= min(n, 2) for k in lengths[:3])
                    or not max(lengths[:3]) <= lengths[3] <= n
                    or type(feasible) is not bool or not feasible and any(bits[:4])
                    or bits[0] and not all(bits)
                    or bits[1] and not bits[-1]
                    or n <= 2 and (len(set(lengths)) > 1 or len(set(bits[1:])) > 1)):
                raise ValueError("Invalid archive record")
        policies = ("base", "first", "edges", "last", "all")
        paired = [mean(p[2][2]-p[2][1] for p in t) for t in available if t]
        net = sum(r[2][2]-r[2][1] for r in items)
        missing = total-len(items)
        groups["pooled" if wave is None else str(wave+1)] = {
            "total": total, "observed": len(items), "missing": missing, "questions": len(paired),
            "eligible": sum(r[0] > 2 for r in items),
            "duplicates": sum(r[1][0] < min(2, r[0]) for r in items),
            "counts": {k: sum(r[2][j] for r in items) for j, k in enumerate(policies)},
            "mean": {k: percent([mean(p[2][j] for p in t) for t in available if t])
                     for j, k in enumerate(policies)},
            "all_only": sum(r[2][-1] and not r[2][1] for r in items),
            "recoverable": sum(r[3] and not r[2][1] for r in items),
            "ceiling": percent([mean(p[3] for p in t) for t in available if t]),
            "first_only": sum(r[2][1] and not r[2][2] for r in items),
            "edges_only": sum(r[2][2] and not r[2][1] for r in items),
            "difference": percent(paired),
            "bounds": [100*(net-missing)/total, 100*(net+missing)/total],
        }
    return groups


def reach(rows: list, cap: list, multiple: bool) -> dict:
    """Cross four nested image sets with four budgets. Compare the observed two-slot policy."""
    rotations = 4 if multiple else 1
    if (len(rows) != 371 or len(cap) != len(rows) or len({r[0] for r in rows}) != 8
            or any(len(r[1]) != 3 or any(len(rep) != rotations for rep in r[1]) for r in rows)):
        raise ValueError("Unbalanced reachability analysis")
    sample = []
    for (h, waves), (code, saved) in zip(rows, cap, strict=True):
        if h != code:
            raise ValueError("Unmatched histories")
        available = []
        for w, (rep, prior) in enumerate(zip(waves, saved, strict=True)):
            for item, old in zip(rep, prior, strict=True):
                if item is None:
                    if old is not None:
                        raise ValueError("Lost an archived record")
                    continue
                if old is None or type(item[0]) is not bool or len(item) != 3:
                    raise ValueError("Unknown trace or trigger state")
                active = item[0]
                variants = []
                for i, (observed, blocked, need) in enumerate(item[1:]):
                    if (type(observed) is not bool or type(blocked) is not bool
                            or any(type(level) is not int or level not in range(4) for level in need)
                            or need != sorted(need) or i and blocked or not active and 0 in need):
                        raise ValueError("Unexpected label origin")
                    earliest = max(need, default=-1)
                    feasible = not blocked and len(need) <= 2
                    if observed and not (feasible and earliest <= 0) or not observed and not need:
                        raise ValueError("Delivery contradicts attainable coverage")
                    if i == 0 and (old[2][0] != (not need) or old[2][1] != observed
                                   or old[3] != (feasible and earliest <= 0)):
                        raise ValueError("Two-slot ceiling disagrees with replay")
                    features = {"base": not need, "observed": observed, "active": active, "blocked": blocked}
                    for j, stage in enumerate(("matched", "previews", "sessions", "history")):
                        for limit in (1, 2, 4, "all"):
                            features[f"{stage}_{limit}"] = (
                                not blocked and earliest <= j and (limit == "all" or len(need) <= limit)
                            )
                    features["active_previews_2"] = features["previews_2"] and (not need or active)
                    features["inactive_recovery"] = features["previews_2"] and not observed and not active
                    features["active_recovery"] = features["previews_2"] and not observed and active
                    features["reorder"] = features["matched_2"] and not observed
                    features["beyond_cap"] = len(need) > 2
                    features["outside_preview"] = earliest > 1
                    features["both_constraints"] = len(need) > 2 and earliest > 1
                    variants.append(features)
                if any(a and not variants[1][k] for k, a in variants[0].items()
                       if k in ("base", "observed", "matched_2", "previews_2", "sessions_2", "history_2")):
                    raise ValueError("Content substitution lost coverage")
                available.append((w, variants))
        if not available:
            raise ValueError("No trace for an entire question")
        sample.append((h, available))

    def summarize(index: int) -> dict:
        labels = ("base", "observed", "matched_2", "previews_2", "sessions_2", "history_2", "history_all")
        flat = [v[index] for _, q in sample for _, v in q]
        def average(question: list, k: str) -> float:
            return sum(v[index][k] for w, v in question)/len(question)

        total = {k: sum(v[k] for v in flat) for k in flat[0]}
        rates = {k: percent([average(q, k) for _, q in sample]) for k in flat[0]}
        steps = {}
        for low, high in zip(labels, labels[1:]):
            deltas = [average(q, high)-average(q, low) for _, q in sample]
            if min(deltas) < 0:
                raise ValueError("Coverage is not monotone")
            omissions = [percent([d for d, (code, _) in zip(deltas, sample) if code != h])
                         for h in sorted({s[0] for s in sample})]
            waves = []
            for i in range(3):
                keep = [[v[index] for w, v in q if w == i] for _, q in sample]
                waves.append(percent([sum(p[high]-p[low] for p in block)/len(block)
                                      for block in keep if block]))
            steps[high] = {"records": total[high]-total[low], "points": percent(deltas),
                           "omit": [min(omissions), max(omissions)], "waves": waves}
        return {"observed_traces": len(flat), "counts": total, "percent": rates, "steps": steps}
    return {"id": summarize(0), "content": summarize(1)}


def vote_order(codes: list[int], lists: list[list[int]]) -> list[int]:
    """Pool pending IDs by votes, rank sum, then preview order. This function never sees labels."""
    if (len(lists) != 3 or len(codes) > 60
            or any(type(g) is not int or not -1 <= g < len(codes) for g in codes)
            or any(len(seq) != len(set(seq)) or any(type(j) is not int for j in seq) for seq in lists)
            or set().union(*lists) != set(range(len(codes)))):
        raise ValueError("Invalid local ID or file class")
    votes = Counter()
    ranks = Counter()
    for seq in lists:
        votes.update(seq)
        for rank, j in enumerate(seq):
            ranks[j] += rank
    order = sorted(votes, key=lambda j: (-votes[j], ranks[j], j))
    return unique_prefix(codes, order)


def unique_prefix(codes: list[int], picks: list[int]) -> list[int]:
    """Suppress content already in the base or previously taken in this list."""
    seen = {-1}
    result = []
    for j in picks:
        if codes[j] not in seen:
            result.append(j)
            seen.add(codes[j])
    return result


def repeat_record(row: list, saved: list, stages: list) -> dict:
    """One comparable triple. Reconstruct all observed outcomes before evaluating a new rule."""
    codes, lists, need = row
    order = vote_order(codes, lists)
    if (need != sorted(set(need)) or any(type(j) is not int or j not in range(len(codes)) for j in need)
            or len(saved) != 3 or len(stages) != 3):
        raise ValueError("Invalid union annotations or run count")
    clue = set(need)
    states = [r[1] for r in stages]
    _, blocked, levels = states[0]
    if (len(need) > len(levels)
            or any(b != blocked or sorted(max(v, 1) for v in lev) != sorted(max(v, 1) for v in levels)
                   for _, b, lev in states)
            or not blocked and len(unique_prefix(codes, need)) < len(need)):
        raise ValueError("Incompatible bases, labels or previews")
    legal = not blocked and len(levels) <= 2
    union = legal and len(levels) == len(need)
    preview = legal and max(levels, default=-1) <= 1
    if union and not preview:
        raise ValueError("Matched a label outside the pool")

    def covered(picks: list[int]) -> bool:
        return union and clue.issubset(picks)

    delivered = [unique_prefix(codes, seq[:2]) for seq in lists]
    voted = [order[:len(picks)] for picks in delivered]
    for seq, picks, new, old, (obs, _, lev) in zip(lists, delivered, voted, saved, states, strict=True):
        if (len(seq) != old[0] or len(picks) != old[1][0] or len(new) != len(picks)
                or len(clue.intersection(seq)) != lev.count(0)
                or covered(picks) != old[2][1] or covered(picks) != obs or covered(seq) != old[3]):
            raise ValueError("Observed delivery or single-run bound mismatch")
    success = [covered(p) for p in delivered]
    within = [covered(seq) for seq in lists]
    return {
        "single": mean(success), "same_count": mean(covered(p) for p in voted),
        "up_to_two": covered(order[:2]), "single_limit": mean(within),
        "any_limit": any(within), "union_limit": union, "preview_limit": preview,
        "single_images": mean(len(p) for p in delivered), "pooled_images": len(order[:2]),
        "unstable_coverage": len(set(success)) > 1,
        "unstable_sets": len({frozenset(p) for p in delivered}) > 1,
        "needs_pooling": union and not any(within),
        "unrecovered": preview and not union,
        "changed": sum(set(a) != set(b) for a, b in zip(delivered, voted, strict=True)),
        "better": sum(covered(b) and not covered(a) for a, b in zip(delivered, voted, strict=True)),
        "worse": sum(covered(a) and not covered(b) for a, b in zip(delivered, voted, strict=True)),
    }


def repeats(rows: list, cap: list, pools: list, multiple: bool) -> dict:
    """Weight complete orders within question, then questions equally. Never pool across orders."""
    rotations = 4 if multiple else 1
    if len(rows) != 371 or {r[0] for r in rows} != set(range(8)):
        raise ValueError("Missing history or question")
    counts = Counter()
    sample = []
    flat = []
    for (h, orders), (h1, old), (h2, reach_data) in zip(rows, cap, pools, strict=True):
        if (not h == h1 == h2 or len(orders) != rotations or len(old) != 3 or len(reach_data) != 3
                or any(len(wave) != rotations for wave in old+reach_data)):
            raise ValueError("Unpaired order")
        included = []
        for j, entry in enumerate(orders):
            scores = [r[j] for r in old]
            origins = [r[j] for r in reach_data]
            if any((x is None) != (y is None) for x, y in zip(scores, origins, strict=True)):
                raise ValueError("Missingness mismatch")
            if None in scores:
                if type(entry) is not int or entry != -1:
                    raise ValueError("Expected absent trace")
                counts["missing"] += 1
            elif type(entry) is int and entry in (-2, -3):
                counts["base" if entry == -2 else "previews"] += 1
            elif isinstance(entry, list):
                included.append(repeat_record(entry, scores, origins))
            else:
                raise ValueError("Unrecognized exclusion")
        if included:
            flat.extend(included)
            sample.append((h, {k: mean(p[k] for p in included) for k in included[0]}))
    if not sample:
        raise ValueError("No eligible orders")
    fields = ("single", "same_count", "up_to_two", "single_limit", "any_limit",
              "union_limit", "preview_limit")
    flags = ("unstable_coverage", "unstable_sets", "needs_pooling", "unrecovered",
             "changed", "better", "worse")
    delta = [row["same_count"] - row["single"] for _, row in sample]
    net = sum(p["better"]-p["worse"] for p in flat)/3
    total = rotations*len(rows)
    skipped = total-len(flat)
    return {
        "orders": total, "triples": len(flat), "excluded": dict(counts),
        "mean_pct": {k: percent(row[k] for _, row in sample) for k in fields},
        "images": {k: mean(row[k] for _, row in sample) for k in ("single_images", "pooled_images")},
        "counts": {k: sum(row[k] for row in flat) for k in flags},
        "paired": difference(delta, 10000, [h for h, _ in sample]),
        "bounds": [100*(net-skipped)/total, 100*(net+skipped)/total],
    }


def at_count(stats: list, old: list, source: list) -> dict:
    """Independent combinatorial formula for exactly zero, one or two slots."""
    n, collisions, multiplicity, total, good = stats
    k = old[1][0]
    actual, blocked, levels = source[1]
    missing = len(levels)
    possible = not blocked and max(levels, default=-1) <= 1
    if (any(type(x) is not int or x < 0 for x in stats) or not 0 <= k <= n <= 60
            or collisions > comb(n, 2) or multiplicity > n or comb(multiplicity, 2) > collisions
            or bool(multiplicity) != (possible and missing == 1)
            or actual != old[2][1] or old[2][0] != (not missing)):
        raise ValueError("Inconsistent file classes or observed coverage")
    legal = comb(n, k) - (collisions if k == 2 else 0)
    if not possible or missing > k:
        successes = 0
    elif missing == 0:
        successes = legal
    elif missing == k:
        successes = 1
    else:
        successes = n - multiplicity
    at_k = successes > 0
    at_two = possible and missing <= 2
    if (total != legal or good != successes or not legal or successes > legal
            or at_k != (possible and missing <= k) or not actual <= at_k <= at_two):
        raise ValueError("Disagreement with independent subset counts")
    return {
        "base": not missing, "uniform": successes / legal, "observed": actual,
        "same_count": at_k, "two_slots": at_two,
        "choice_gap": at_k and not actual, "count_gap": at_two and not at_k,
        "none_added": at_two and not at_k and k == 0, "one_added": at_two and not at_k and k == 1,
        "over_uniform": actual - successes / legal, "added": k,
        "can_help": at_k and not (missing == 0), "helped": actual and missing > 0,
    }


def slot_contrast(questions: list[tuple[int, dict]]) -> dict:
    """Compare slot and selection gaps within questions before changing history weights."""
    groups = sorted({h for h, _ in questions})
    if len(groups) < 2:
        raise ValueError("Need at least two histories for a deletion check")
    pairs = [(h, q["count_gap"] - q["choice_gap"]) for h, q in questions]
    within = [percent(d for h, d in pairs if h == g) for g in groups]
    leave = [percent(d for h, d in pairs if h != g) for g in groups]
    return {"delta": percent(d for _, d in pairs), "equal": mean(within),
            "omit": [min(leave), max(leave)], "within": [min(within), max(within)],
            "choice_larger": sum(x < -1e-9 for x in within), "histories": len(groups)}


def slot_summary(rows: list, cap: list, pools: list, multiple: bool) -> dict:
    """Split a two-slot opportunity into count and selection terms with identical question weights."""
    rotations = 4 if multiple else 1
    if len(rows) != 371 or {r[0] for r in rows} != set(range(8)):
        raise ValueError("Expected eight histories and 371 questions")
    questions, raw = [], []
    for (h, data), (h1, old), (h2, sources) in zip(rows, cap, pools, strict=True):
        if (not h == h1 == h2 or any(len(block) != 3 for block in (data, old, sources))
                or any(len(seq) != rotations for seq in data+old+sources)):
            raise ValueError("Inconsistent histories or runs")
        records = []
        for wave in range(3):
            for entry, trace, pool in zip(data[wave], old[wave], sources[wave], strict=True):
                if entry is None and trace is None and pool is None:
                    continue
                if entry is None or trace is None or pool is None:
                    raise ValueError("Missing record on only one side")
                records.append(at_count(entry, trace, pool))
        if not records:
            raise ValueError("Question fully missing")
        questions.append((h, {k: mean(r[k] for r in records) for k in records[0]}))
        raw.extend(records)
    rates = {k: percent(record[k] for _, record in questions) for k in raw[0] if k != "added"}
    names = ("choice_gap", "count_gap", "over_uniform")
    total = rotations*len(rows)*3
    missing = total-len(raw)
    bounds, omitted = {}, {}
    for k in names:
        low = -1 if k == "over_uniform" else 0
        value = sum(row[k] for row in raw)
        bounds[k] = [100*(value+missing*t)/total for t in (low, 1)]
        leave = [percent(r[k] for h, r in questions if h != out) for out in range(8)]
        omitted[k] = [min(leave), max(leave)]
    return {
        "percent": rates, "traces": len(raw), "missing": missing, "bounds": bounds, "omit": omitted,
        "mean_additions": mean(record["added"] for _, record in questions),
        "count_minus_choice": slot_contrast(questions),
        "counts": {k: sum(r[k] for r in raw) for k in rates if k not in ("uniform", "over_uniform")},
    }


def filled(item: list, prior: list) -> dict:
    """Reconstruct a no-displacement comparison at the available number of new slots."""
    n, k, legal, successes, incidences, picks = item
    original = prior[2][1]
    if (any(type(v) is not int for v in (n, k, legal, successes, incidences))
            or not 0 <= k <= n <= 60 or not 0 <= k <= 2-prior[1][0]
            or not 0 <= successes <= legal <= comb(n, k)
            or not legal or len(picks) != 3 or not 0 <= incidences <= k*legal
            or (k <= 1 and legal != comb(n, k)) or original and (successes != legal or incidences)
            or (n and prior[1][0] < 2 and not k)):
        raise ValueError("Invalid conditional fill counts")
    data = {"observed": original, "uniform": successes/legal, "limit": bool(successes),
            "uniform_hits": incidences/legal, "extra": k, "before": prior[1][0],
            "eligible": k > 0}
    for name, (covered, hits) in zip(("source", "key", "earliest"), picks, strict=True):
        if (type(covered) is not bool or type(hits) is not int or not 0 <= hits <= k
                or not original <= covered <= bool(successes) or not covered and successes == legal
                or hits > incidences or incidences-hits > k*(legal-1)
                or covered and not original and not hits):
            raise ValueError("Impossible selection or relevance count")
        data[name] = covered
        data[name+"_hits"] = hits
    return data


def fill_summary(rows: list, cap: list, multiple: bool) -> dict:
    """Average over available orders and runs within each question before paired comparisons."""
    orders = 4 if multiple else 1
    if len(rows) != 371 or {r[0] for r in rows} != set(range(8)):
        raise ValueError("Incomplete augmentation replay")
    questions, flat = [], []
    for (h, waves), (tag, saved) in zip(rows, cap, strict=True):
        if h != tag or len(waves) != 3 or len(saved) != 3 or any(len(r) != orders for r in waves+saved):
            raise ValueError("Augmentation group mismatch")
        records = []
        for group, prior in zip(waves, saved, strict=True):
            for row, previous in zip(group, prior, strict=True):
                if row is None or previous is None:
                    if row is not previous:
                        raise ValueError("Unmatched missing record")
                    continue
                records.append(filled(row, previous))
        if not records:
            raise ValueError("No observations for a question")
        questions.append((h, {k: mean(r[k] for r in records) for k in records[0]}))
        flat.extend(records)
    def average(key: str) -> float:
        return mean(record[key] for _, record in questions)

    pairs = [rec["source"]-rec["uniform"] for _, rec in questions]
    total = 3*orders*len(rows)
    missing = total-len(flat)
    raw = sum(v["source"]-v["uniform"] for v in flat)
    methods = ("source", "key", "earliest", "uniform")
    extra = average("extra")
    return {
        "traces": len(flat), "absent": missing,
        "coverage": {k: 100*average(k) for k in (*methods, "observed", "limit")},
        "added": extra, "initial": average("before"), "filled_traces": sum(r["eligible"] for r in flat),
        "total_added": sum(r["extra"] for r in flat),
        "new_clue_pct": {k: 100*average(k+"_hits")/extra if extra else None for k in methods},
        "gains": {k: sum(v[k]-v["observed"] for v in flat) for k in (*methods, "limit")},
        "source_minus_uniform": difference(pairs, 10000, [h for h, _ in questions]),
        "all_orders_bounds": [100*(raw+missing*i)/total for i in (-1, 1)],
    }


def check_omissions(rows: list, policies: list, outcomes: list) -> dict:
    """Join the documented panel to the base before using any new answer grade."""
    counts = Counter()
    grouped, order = {}, []
    for row, policy in zip(rows, policies, strict=True):
        h, query, ready, base, clues, candidates, facts, ties, selected = row
        missing = set(clues).difference(base)
        if (type(query) is not bool or type(ready) is not bool or h != policy[0]
                or [len(base), len(candidates), len(missing), len(missing.intersection(candidates))] != policy[2:6]
                or any(len(set(s)) != len(s) for s in (base, clues, candidates, ties, selected))):
            raise ValueError("Unmatched omission or preview list")
        present = not query and len(missing) == 1 and missing.issubset(candidates)
        if (bool(ties) != present or bool(facts) != present
                or (present and (set(ties) != set(candidates)
                                 or {r[0] for r in facts} != set(base + candidates)))):
            raise ValueError("Missing ordinal candidate evidence")
        counts["open"] += 1
        counts["no_query_image"] += not query
        counts["one_missing"] += not query and len(missing) == 1
        counts["in_preview"] += present
        if selected:
            if (not present or not ready or len(selected) != 2 or selected[0] not in missing
                    or selected[1] in clues + base or selected[1] not in candidates):
                raise ValueError("Invalid paired inputs")
            order.append([grouped.setdefault(h, len(grouped)), len(base)])
    if order != [r[:2] for r in outcomes]:
        raise ValueError("Unexpected order of natural omissions")
    return {**counts, "eligible": len(order), "histories": len(grouped)}


def context_block(values: list[list[float]], histories: list[int], draws: int = 10000) -> dict:
    """Resample pairs with at least one eligible direction and keep weights per question."""
    if (not values or len(histories) != len(values)
            or any(len(v) not in (1, 2) or any(not isfinite(x) or abs(x) > 2 for x in v) for v in values)):
        raise ValueError("Expected one or two questions per retained pair")
    if all(len(v) == 2 for v in values):
        return {**difference([mean(v) for v in values], draws, histories), **item_counts([x for v in values for x in v])}
    groups = defaultdict(list)
    for h, v in zip(histories, values, strict=True):
        groups[h].extend(v)
    flat = [x for v in values for x in v]
    rng = Random(SEED)
    nums = [(sum(v), len(v)) for v in values]
    samples = []
    for _ in range(draws):
        batch = rng.choices(nums, k=len(nums))
        samples.append(100*sum(a for a, _ in batch)/sum(n for _, n in batch))
    samples.sort()
    out = {"units": len(nums), "delta": percent(flat), "ci": [samples[draws//40], samples[-1-draws//40]],
           "groups": len(groups), **item_counts(flat)}
    if len(groups) > 1:
        loo = [100*(sum(flat)-sum(block))/(len(flat)-len(block)) for block in groups.values()]
        out["omit"] = [min(loo), max(loo)]
    if len(groups) <= 12:
        totals = [sum(block) for block in groups.values()]
        out["flip_p"] = sum(abs(sum(a*b for a, b in zip(totals, signs, strict=True))) >= abs(sum(flat))-1e-9
                            for signs in product((-1, 1), repeat=len(groups)))/2**len(groups)
    return out


def context_study(rows: list, links: list, previous: list, source: list) -> dict:
    """Hold question, target bytes, label and position fixed. P and B are both freshly read."""
    rubric = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1.}
    seen, pairs, reader, judge = set(), [], [], []
    for pair, link, old in zip(rows, links, previous, strict=True):
        if len(pair) != 2 or len(link) != 2 or pair[0][1] != pair[1][1] or pair[0][3] != pair[1][3]:
            raise ValueError("Unmatched pair or position")
        block = []
        for j, (row, meta) in enumerate(zip(pair, link, strict=True)):
            q, slot, present, p_size, b_size, missing, outcomes = row
            if (any(type(x) is not int or x < 0 for x in (q, slot, p_size, b_size, missing))
                    or q in seen or q >= len(source) or meta[:2] != [q, present] or type(present) is not bool
                    or not slot < p_size <= b_size <= 13 or len(outcomes) != 4
                    or any(old[k][j] not in (0., .5, 1.) for k in (1, 3))):
                raise ValueError("Stale context index or invalid study dimensions")
            seen.add(q)
            h, query, _, base, labels = source[q][:5]
            if (query or len(base)+int(not present) != b_size or p_size > len(base)
                    or len(set(labels)-set(base)) != missing+int(not present)):
                raise ValueError("Base counts do not match the omission records")
            if block and h != block[0]["group"]:
                raise ValueError("Question pair crosses histories")
            raw = []
            for grade, use, score in outcomes:
                if (not use or not score or use[0] != 1 or score[0] not in (0, 1)
                        or (grade is not None and (score[0] != 1 or type(grade) not in (float, int)
                                                   or grade not in rubric))):
                    raise ValueError("Invalid usage or score in the context study")
                reader.append(use)
                judge.append(score)
                raw.append(grade)
            z = [rubric.get(x, 0.) for x in raw]
            a, b = z[0]-z[1], z[2]-z[3]
            # P+ and B- have positive signs in the interaction. Missing terms are independent requests.
            lo = a-b-sum(raw[k] is None for k in (1, 2))
            hi = a-b+sum(raw[k] is None for k in (0, 3))
            block.append(dict(group=h, history=old[0], present=present, scores=z, paired=a, base=b, interaction=a-b,
                              drift=a-(old[1][j]-old[3][j]), complete=missing == 0, same_size=p_size == b_size,
                              failures=raw.count(None), low=lo, high=hi))
        pairs.append(block)
    if not pairs:
        raise ValueError("Empty study")
    flat = [q for pair in pairs for q in pair]
    groups = {(q["history"], q["group"]) for q in flat}
    if len(groups) != len({a for a, b in groups}) or len(groups) != len({b for a, b in groups}):
        raise ValueError("Inconsistent assignment of histories")

    def summary(present: bool | None) -> dict:
        active = [[q for q in pair if present is None or q["present"] is present] for pair in pairs]
        blocks = [block for block in active if block]
        records = [q for block in blocks for q in block]
        history = [block[0]["history"] for block in blocks]
        result = {name: context_block([[q[name] for q in block] for block in blocks], history)
                  for name in ("paired", "base", "interaction", "drift")}
        return {
            **result, "pairs": len(blocks), "questions": len(records),
            "scores": [percent(q["scores"][k] for q in records) for k in range(4)],
            "complete_base_plus": sum(q["complete"] for q in records),
            "same_size": sum(q["same_size"] for q in records),
        }

    valid = [q["interaction"] for q in flat if not q["failures"]]
    return {
        "all": summary(None), "present": summary(True), "absent": summary(False),
        "valid_questions": len(valid), "complete_delta": percent(valid) if valid else None,
        "failure_bounds": [percent(q[key] for q in flat) for key in ("low", "high")],
        "missing_grades": sum(q["failures"] for q in flat),
        "reader": request_totals(reader), "judge": request_totals(judge),
    }


def context_summary(study: dict) -> list[str]:
    out = ["## How restoration changes with the surrounding evidence", "",
           "| Initial target | Questions | P+ | P- | B+ | B- | P gain | B gain | Difference | Paired 95% interval |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for label in ("all", "present", "absent"):
        x = study[label]
        marks = " | ".join(f"{z:.2f}" for z in x["scores"])
        d = x["interaction"]
        out.append(f"| {label} | {x['questions']} | {marks} | {x['paired']['delta']:+.2f} | "
                   f"{x['base']['delta']:+.2f} | {d['delta']:+.2f} | {interval(d)} |")
    return out + ["", "P uses the paired context. B uses each question's own base text and surrounding images. "
                  "The same question, target and slot are used in each context. Removing the target also removes "
                  "its label. Resample the original pairs together, then give each retained question equal weight. "
                  "All four arms are new. The difference is P gain minus B gain.", ""]


def alternative_scores(rows: list, design: list, original: list) -> dict:
    """One new reading of each arm. Average alternatives within question before comparing."""
    rubric = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1.}
    histories, reader, judge, outcomes, counts = [], [], [], [], []
    ordinal = {}
    eligible = [r for r in design if r[-1]]
    for i, (row, record, previous) in enumerate(zip(rows, eligible, original, strict=True)):
        idx, ids, arms = row
        h, query, ready, base, required, previews, facts, tie, chosen = record
        if (type(idx) is not int or idx != i or any(type(k) is not int for k in ids)
                or len(ids) < 2 or ids[:2] != chosen or len(arms) != len(ids)+1
                or query or not ready or previous[:2] != [ordinal.setdefault(h, len(ordinal)), len(base)]
                or set(required).difference(base) != {ids[0]} or set(tie) != set(previews)):
            raise ValueError("Invalid alternative panel")
        # Independent check of all eligible view IDs and their distance/tie order.
        info = {k: v for k, *v in facts}
        t = info[ids[0]]
        seen = {tuple(info[k][1:3]) for k in base}
        if not t[4] or tuple(t[1:3]) in seen or ids[0] not in previews:
            raise ValueError("Invalid target")
        seen.add(tuple(t[1:3]))
        candidates = [k for k in tie if k not in required and info[k][4] and info[k][:2] == t[:2]
                      and tuple(info[k][1:3]) not in seen]
        if (ids[1:] != sorted(candidates, key=lambda k: abs(info[k][3]-t[3]))
                or len({tuple(info[k][1:3]) for k in ids}) != len(ids)):
            raise ValueError("Missing, stale or repeated alternatives")
        histories.append(previous[0])
        counts.append(len(ids)-1)
        raw = []
        for grade, read, score in arms:
            if (not read or not score or read[0] != 1 or score[0] not in (0, 1)
                    or (grade is not None and (type(grade) not in (int, float)
                                               or grade not in rubric or score[0] != 1))):
                raise ValueError("Invalid grade or missing request")
            reader.append(read)
            judge.append(score)
            raw.append(grade)
        outcomes.append(raw)

    def contrast(x: list, y: list) -> dict:
        return difference([a-b for a, b in zip(x, y, strict=True)], 10000, histories)

    def delta(row: list, missing: float) -> float:
        return rubric.get(row[0], missing)-mean(rubric.get(g, 1-missing) for g in row[1:-1])

    credit = [[rubric.get(v, 0.) for v in r] for r in outcomes]
    target = [r[0] for r in credit]
    foils = [r[1:-1] for r in credit]
    nearest = [f[0] for f in foils]
    average = [mean(f) for f in foils]
    omitted = [r[-1] for r in credit]
    valid = [delta(r, 0.) for r in outcomes if None not in r[:-1]]
    multiple = [f for f in foils if len(f) > 1]
    return {
        "questions": len(rows), "alternatives": sum(counts), "pool": dict(sorted(Counter(counts).items())),
        "multiple": len(multiple), "varying": sum(max(f) != min(f) for f in multiple),
        "scores": {name: percent(v) for name, v in zip(
            ("matched", "mean", "omitted", "nearest"), (target, average, omitted, nearest), strict=True)},
        "primary": contrast(target, average), "matched_nearest": contrast(target, nearest),
        "matched_omitted": contrast(target, omitted), "nearest_mean": contrast(nearest, average),
        "selection_range": [percent(t-func(f) for t, f in zip(target, foils, strict=True)) for func in (max, min)],
        "missing_grades": sum(r.count(None) for r in outcomes), "complete": len(valid),
        "complete_delta": percent(valid) if valid else None,
        "failure_bounds": [percent(delta(r, v) for r in outcomes) for v in (0., 1.)],
        "raw_delta": percent((r[0] or 0)-mean(v or 0 for v in r[1:-1]) for r in outcomes),
        "reader": request_totals(reader), "judge": request_totals(judge),
    }


def shared_grades(rows: list, original: list, repeats: list) -> tuple[list, list]:
    """Post-hoc summary of the identical three inputs across the first, repeat and all-view batches."""
    rubric = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1.}
    grouped, histories = [], []
    for i, ((index, _, arms), old, draws) in enumerate(zip(rows, original, repeats, strict=True)):
        if (index != i or draws[:4] != [i, *old[:3]] or len(old[-1]) != 3 or len(draws[-1]) != 3
                or any(len(arm) != 3 for arm in draws[-1]) or len(arms) < 3):
            raise ValueError("Different input order across batches")
        latest = [arms[j][0] for j in (0, 1, -1)]
        grades = [old[-1], *[[arm[k][0] for arm in draws[-1]] for k in range(3)], latest]
        if any(g is not None and (type(g) not in (int, float) or g not in rubric) for row in grades for g in row):
            raise ValueError("Unrecognized shared grade")
        grouped.append([[rubric.get(x, 0.) for x in row] for row in grades])
        histories.append(old[0])
    return grouped, histories


def shared_reads(rows: list, original: list, repeats: list) -> dict:
    grouped, histories = shared_grades(rows, original, repeats)

    def compare(j: int) -> dict:
        d = [[a[0]-a[j] for a in row] for row in grouped]
        return {
            **difference([mean(v) for v in d], 10000, histories),
            "draws": [percent(v[k] for v in d) for k in range(5)],
            "omit_draw": [percent(mean(v[:k]+v[k+1:]) for v in d) for k in range(5)],
        }

    return {
        "scores": [[percent(q[k][j] for q in grouped) for j in range(3)] for k in range(5)],
        "matched_nearest": compare(1), "matched_omitted": compare(2),
    }


def delivery_interventions(t: dict) -> dict:
    """Join the natural tests to retrieval and ordinary, unforced delivery before scoring."""
    grades, panel_histories = shared_grades(t["alternatives"], t["natural"], t["natural_repeat"])
    groups = {"all": [], "partial": []}
    ordinal = {}
    total = Counter()
    for record, replay, (code, runs) in zip(t["omission_design"], t["fixed"], t["open_cap"], strict=True):
        h, _, _, base, clues, *_, chosen = record
        if (h != replay[0] or h != code or type(replay[6]) is not bool or len(runs) != 3
                or any(row[0][2][0] != set(clues).issubset(base) for row in runs)):
            raise ValueError("Mismatched original delivery")
        label = "all" if replay[6] else "partial"
        if not set(clues).issubset(base):
            total[label] += 1
        if not chosen:
            continue
        j = sum(map(len, groups.values()))
        if (set(clues)-set(base) != {chosen[0]} or j >= len(grades)
                or ordinal.setdefault(h, len(ordinal)) != panel_histories[j]
                or len(base) != t["natural"][j][1] or chosen != t["alternatives"][j][1][:2]):
            raise ValueError("Could not link omission to the three matched inputs")
        repaired = [r[0][2][1] for r in runs]
        groups[label].append((h, repaired, grades[j]))
    if sum(map(len, groups.values())) != len(grades):
        raise ValueError("Missing omission")
    result = {}
    for label, rows in groups.items():
        if not rows:
            result[label] = {"base_incomplete": total[label], "questions": 0}
            continue
        histories, repaired, answers = zip(*rows, strict=True)
        def contrast(a: int, b: int) -> dict:
            effects = [mean(v[a]-v[b] for v in draws) for draws in answers]
            return difference(effects, 10000, list(histories))
        result[label] = {
            "base_incomplete": total[label], "questions": len(rows),
            "per_run": [sum(w) for w in zip(*repaired, strict=True)],
            "frequency_0_to_3": [sum(sum(v) == n for v in repaired) for n in range(4)],
            "scores": [percent(mean(v[i] for v in draws) for draws in answers) for i in range(3)],
            "matched_nearest": contrast(0, 1), "matched_omitted": contrast(0, 2),
            "nearest_omitted": contrast(1, 2),
        }
    return result


def delivery_summary(study: dict) -> list[str]:
    out = [
        "## Which natural omissions follow complete retrieval?", "",
        "Mean of five draws per question. The original three runs in the fourth column are separate.",
        "", "| Retrieval | Base incomplete | Tested | Repaired by run | Target vs nearest | Target vs empty |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, title in (("all", "Complete"), ("partial", "Incomplete")):
        g = study[key]
        if g["questions"]:
            runs = ", ".join(map(str, g["per_run"]))
            cells = [f"{g[k]['delta']:+.2f} {interval(g[k])}" for k in ("matched_nearest", "matched_omitted")]
            out.append(f"| {title} | {g['base_incomplete']} | {g['questions']} | {runs} | "
                       f"{cells[0]} | {cells[1]} |")
    return out + ["", "Post hoc split. Intervals resample questions, keeping all 15 answers together.", ""]


def alternative_summary(result: dict) -> list[str]:
    out = ["## All eligible alternatives for natural omissions", "",
           "| New readout | Questions | J difference | Paired 95% interval |",
           "| --- | ---: | ---: | --- |"]
    for label, key in [("Target minus mean alternative", "primary"),
                       ("Target minus nearest alternative", "matched_nearest"),
                       ("Target minus omission", "matched_omitted"),
                       ("Nearest minus mean alternative", "nearest_mean")]:
        measure = result[key]
        out.append(f"| {label} | {measure['units']} | {measure['delta']:+.2f} | {interval(measure)} |")
    for label, key in [("Target minus nearest", "matched_nearest"), ("Target minus omission", "matched_omitted")]:
        measure = result["shared"][key]
        out.append(f"| {label} (all five draws, post hoc) | {measure['units']} | "
                   f"{measure['delta']:+.2f} | {interval(measure)} |")
    low, high = result["selection_range"]
    return out + ["", f"Each question has equal weight across {result['alternatives']} alternatives. "
                  f"Scores vary on {result['varying']} of {result['multiple']} questions with several choices. "
                  f"Choosing a comparator after seeing the scores gives a range of {low:+.2f} to {high:+.2f}. "
                  "These extremes include variation in generation and grading.", ""]


def natural(rows: list) -> dict:
    """One real, incomplete base per question. Only a single new view differs across full panels."""
    if len(rows) != 56 or Counter(r[0] for r in rows) != dict(enumerate((25, 6, 1, 3, 1, 19, 1))):
        raise ValueError("Unexpected history counts")
    for h, size, found, raw in rows:
        if (type(h) is not int or type(size) is not int or not 2 <= size <= 12
                or type(found) is not bool or len(raw) != 3
                or any(x is not None and (type(x) not in (int, float)
                       or x not in (0, .25, .5, .75, 1)) for x in raw)):
            raise ValueError("Malformed natural panel")
    names = ("matched", "foil", "omitted")
    rubric = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1.}

    def comparison(i: int, j: int, indices: list[int]) -> dict:
        values = [[rows[n][3][k] for k in (i, j)] for n in indices]
        diffs = [rubric.get(a, 0.)-rubric.get(b, 0.) for a, b in values]
        valid = [rubric[a]-rubric[b] for a, b in values if None not in (a, b)]
        bounds = [
            percent(rubric.get(a, t)-rubric.get(b, 1-t) for a, b in values)
            for t in (0, 1)
        ]
        return {
            **difference(diffs, 10000, [rows[n][0] for n in indices]),
            "valid": len(valid), "complete_pair_delta": percent(valid) if valid else None,
            "bounds": bounds, "raw_delta": percent((a or 0)-(b or 0) for a, b in values),
        }

    def transitions(i: int, j: int) -> list[list[int]]:
        """Rows are starting credit, columns are ending credit, in steps of one half."""
        counts = [[0] * 3 for _ in range(3)]
        for _, _, _, raw in rows:
            a, b = (int(2 * rubric.get(raw[k], 0.)) for k in (i, j))
            counts[a][b] += 1
        return counts

    all_rows = list(range(len(rows)))
    by_selection = {}
    for found in (False, True):
        subset = [i for i, r in enumerate(rows) if r[2] is found]
        if subset:
            by_selection["selected" if found else "missed"] = comparison(0, 1, subset)
    changes = [rubric.get(raw[0], 0.)-rubric.get(raw[1], 0.) for _, _, _, raw in rows]
    weights = [mean(x for x, row in zip(changes, rows, strict=True) if row[0] == group) for group in range(7)]
    return {
        "scores": {k: percent(rubric.get(row[3][i], 0.) for row in rows) for i, k in enumerate(names)},
        "failures": {k: sum(r[3][i] is None for r in rows) for i, k in enumerate(names)},
        "primary": comparison(0, 1, all_rows), "matched_minus_omitted": comparison(0, 2, all_rows),
        "foil_minus_omitted": comparison(1, 2, all_rows),
        "omitted_to_matched": transitions(2, 0), "foil_to_matched": transitions(1, 0),
        "by_selection": by_selection, "history_mean": percent(weights),
        "base_counts": [min(r[1] for r in rows), max(r[1] for r in rows)],
    }


def repeat_components(left: list[int], right: list[int]) -> tuple[int, int, int, int]:
    """Counts of unequal credit. 18 times excess disagreement is an exact signed integer."""
    if len(left) != 3 or len(right) != 3:
        raise ValueError("Three fresh outcomes required per arm")
    between = sum(a != b for a, b in product(left, right))
    within = sum(a != b for row in (left, right) for a, b in combinations(row, 2))
    return between, within, 2*between-3*within, sum(left)-sum(right)


def pooled_reassignment(pairs: list[tuple[list[int], list[int]]]) -> float:
    """Exploratory exact upper tail under within-question exchangeability of the six scores."""
    if not pairs:
        raise ValueError("No comparisons")
    distribution = Counter({0: 1})
    observed = 0
    for left, right in pairs:
        observed += repeat_components(left, right)[2]
        values = left + right
        local: Counter[int] = Counter()
        for selected in combinations(range(6), 3):
            a = [v for i, v in enumerate(values) if i in selected]
            b = [v for i, v in enumerate(values) if i not in selected]
            local[repeat_components(a, b)[2]] += 1
        combined: Counter[int] = Counter()
        for old, new in product(distribution, local):
            combined[old+new] += distribution[old]*local[new]
        distribution = combined
    return sum(n for value, n in distribution.items() if value >= observed) / distribution.total()


def repeat_interval(values: list[int], divisor: int, histories: list[int]) -> dict:
    """Bootstrap questions. Keep all fresh draws and all comparisons for a question together."""
    if not values or len(values) != len(histories) or divisor <= 0:
        raise ValueError("Unexpected interval inputs")
    n = len(values)
    rng = Random(20261229)
    boot = sorted(sum(rng.choices(values, k=n)) for _ in range(10000))
    groups: dict[int, list[int]] = defaultdict(list)
    for h, value in zip(histories, values, strict=True):
        groups[h].append(value)
    leave = [100*(sum(values)-sum(g))/(divisor*(n-len(g))) for g in groups.values() if len(g) < n]
    return {
        "units": n, "delta": 100*sum(values)/(n*divisor),
        "ci": [100*boot[i]/(n*divisor) for i in (250, 9749)],
        "omit": [min(leave), max(leave)] if leave else None,
        "per_history": [100*sum(g)/(len(g)*divisor) for g in groups.values()],
    }


def natural_repeats(rows: list, original: list) -> dict:
    """Do not pool the exploratory starting sample with the three new draws."""
    if len(original) != 56 or len(rows) != len(original):
        raise ValueError("Every original question must have a fresh panel")
    if Counter(r[0] for r in original) != dict(enumerate((25, 6, 1, 3, 1, 19, 1))):
        raise ValueError("Natural history counts changed")
    # Work in half credits until the final normalization.
    grades = {0: 0, .25: 1, .5: 1, .75: 2, 1: 2}
    observed, histories, valid, normal = [], [], [], []
    n_high = n_missing = equal_pairs = diff_raw = diff_score = 0
    for i, (row, old) in enumerate(zip(rows, original, strict=True)):
        if (type(row) is not list or len(row) != 5 or type(row[0]) is not int or row[0] != i
                or row[1:4] != old[:3] or type(row[1]) is not int or type(row[2]) is not int
                or not 2 <= row[2] <= 12 or type(row[3]) is not bool):
            raise ValueError("Fresh panel does not match the original question")
        cells = row[4]
        if (type(cells) is not list or len(cells) != 3
                or any(type(a) is not list or len(a) != 3 for a in cells)):
            raise ValueError("Expected three arms by three fresh draws")
        flat = [draw for arm in cells for draw in arm]
        codes: set[int] = set()
        known = []
        for draw in flat:
            if type(draw) is not list or len(draw) != 3:
                raise ValueError("Expected grade, response code and limit flag")
            raw, label, above = draw
            if (type(above) is not bool or label is None and (raw is not None or above)
                    or raw is not None and (type(raw) not in (int, float) or raw not in grades)
                    or label is not None and (type(label) is not int or not 0 <= label <= len(codes))):
                raise ValueError("Invalid repeat response or question-local answer code")
            if label is not None:
                codes.add(label)
            if raw is not None:
                known.append(draw)
            n_high += above
            n_missing += raw is None
        for (a, a_id, _), (b, b_id, _) in combinations(known, 2):
            if a_id == b_id:
                equal_pairs += 1
                diff_raw += a != b
                diff_score += grades[a] != grades[b]
        observed.append([[grades.get(draw[0], 0) for draw in arm] for arm in cells])
        histories.append(row[1])
        valid.append(len(known) == 9)
        normal.append(not any(draw[2] for draw in flat))

    def compare(j: int) -> dict:
        pairs = [(arm[0], arm[j]) for arm in observed]
        stats = [repeat_components(a, b) for a, b in pairs]
        between, within, excess, change = [list(v) for v in zip(*stats, strict=True)]
        directions = {"improved": [], "declined": []}
        for (a, b), (_, _, _, first) in zip(pairs, original, strict=True):
            if None in (first[0], first[j]):
                continue
            before, after = grades[first[j]], grades[first[0]]
            if {before, after} == {0, 2}:
                tag = "improved" if after == 2 else "declined"
                good, bad = (a, b) if after == 2 else (b, a)
                directions[tag].append((sum(good) > sum(bad), min(good) > max(bad)))

        def restrict(keep: list[bool]) -> dict:
            n = sum(keep)
            if not n:
                return {"n": 0}
            return {"n": n, **{label: 100*sum(x for x, ok in zip(seq, keep, strict=True) if ok)/(n*den)
                               for label, seq, den in [("change", change, 6), ("excess", excess, 18)]}}

        return {
            "between": repeat_interval(between, 9, histories), "within": repeat_interval(within, 6, histories),
            "excess": repeat_interval(excess, 18, histories), "change": repeat_interval(change, 6, histories),
            "unequal": [sum(between), sum(within)], "reassignment": pooled_reassignment(pairs),
            "complete": restrict(valid), "without_overage": restrict(normal),
            "initial_switches": {k: {"n": len(v), "same_direction": sum(m for m, _ in v),
                                     "all_pairs": sum(strict for _, strict in v)}
                                 for k, v in directions.items()},
        }

    return {
        "questions": len(rows), "draws": 3, "missing": n_missing, "above_limit": n_high,
        "identical_answers": {"pairs": equal_pairs, "different_raw": diff_raw, "different_J": diff_score},
        "arms": {name: {
            "J": 100*sum(sum(panel[k]) for panel in observed)/(len(rows)*6),
            "disagreement": 100*sum(a != b for panel in observed for a, b in combinations(panel[k], 2))
                            / (len(rows)*3),
        } for k, name in enumerate(("matched", "foil", "omitted"))},
        "matched_vs_omitted": compare(2), "matched_vs_foil": compare(1),
    }


def importance(rows: list, earlier: list) -> dict:
    """Compare deletions on the same question. Give every question one vote, regardless of labels."""
    if len(rows) != 55 or len(earlier) != 56 or len({r[0] for r in rows}) != len(rows):
        raise ValueError("Unexpected question count or reuse")
    if Counter(len(r[1])-1 for r in rows) != {2: 26, 3: 13, 4: 15, 5: 1}:
        raise ValueError("Changed clue counts")
    outputs, histories, raw_changes, complete, low, high = [], [], [], [], [], []
    overlap, special = [], []
    rubric = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1.}
    for index, grades, positions, previous in rows:
        if (type(index) is not int or not 0 <= index < len(earlier)
                or len(positions) != len(grades)-1 or len(set(positions)) != len(positions)
                or any(type(j) is not int or not 0 <= j <= earlier[index][1] for j in positions)
                or any(x is not None and (type(x) not in (float, int) or x not in rubric) for x in grades)):
            raise ValueError("Invalid ordering, grade or context")
        history, size, _, old = earlier[index]
        histories.append(history)
        full, missing, *present = [rubric.get(x, 0.) for x in grades]
        outputs.append([full, missing, mean(present)])
        raw_changes.append((grades[1] or 0.) - mean(v or 0. for v in grades[2:]))
        if None not in grades:
            complete.append(missing-mean(present))
        low.append(missing-mean(rubric.get(x, 1.) for x in grades[2:]))
        high.append(rubric.get(grades[1], 1.)-mean(present))
        if previous is not None:
            j, included, omitted = previous
            if (type(j) is not int or not 0 <= j < len(positions)
                    or included not in (0., .5, 1.) or omitted not in (0., .5, 1.)
                    or old[0] is None or old[2] is None):
                raise ValueError("Unmatched deletion comparison")
            overlap.append((j > 0, included-omitted, rubric[old[0]]-rubric[old[2]]))
            if j:
                special.append((history, missing-present[j-1]))
    if (len(set(histories)) != 7 or len(overlap) != 47 or len(special) != 33
            or not all(0 <= h <= 6 for h in histories)):
        raise ValueError("Incorrect overlap with earlier studies")
    contrasts = [m-p for _, m, p in outputs]
    trials = list(zip(histories, contrasts, strict=True))
    by_history = [mean(v for h, v in trials if h == g) for g in range(7)]
    pairs = {}
    for flag, name in ((False, "same"), (True, "different"), (None, "all")):
        rows_for_flag = [(a, b) for different, a, b in overlap if flag is None or flag == different]
        pairs[name] = {"n": len(rows_for_flag), "constructed": percent(a for a, _ in rows_for_flag),
                       "natural": percent(b for _, b in rows_for_flag)}
    return {
        "primary": difference(contrasts, 10000, histories),
        "score": {name: percent(r[j] for r in outputs)
                  for j, name in enumerate(("full", "drop_missed", "drop_delivered"))},
        "cost_missed": difference([f-m for f, m, _ in outputs], 10000, histories),
        "cost_delivered": difference([f-p for f, _, p in outputs], 10000, histories),
        "raw_delta": percent(raw_changes), "complete": len(complete),
        "complete_delta": percent(complete) if complete else None,
        "bounds": [percent(low), percent(high)],
        "failures": sum(row[1].count(None) for row in rows),
        "histories": [v*100 for v in by_history], "history_mean": percent(by_history),
        "without_cards": percent(d for h, d in trials if h != 0),
        "without_health": percent(d for h, d in trials if h != 5),
        "without_both": percent(d for h, d in trials if h not in (0, 5)),
        "previous": pairs,
        "specific": difference([d for _, d in special], 10000, [h for h, _ in special]),
    }


def extension(rows: list, prior: list, natural_rows: list) -> dict:
    """Delete one clue at a time, averaging separately within each question and clue class."""
    if (len(rows) != 48 or len(prior) != 55 or len(natural_rows) != 56
            or Counter(len(r[4])-1 for r in rows) != {3: 16, 4: 20, 5: 8, 6: 1, 7: 1, 8: 2}
            or Counter(r[2] for r in rows) != {1: 12, 2: 23, 3: 12, 5: 1}
            or Counter(r[0] for r in rows) != {0: 2, 1: 6, 2: 6, 4: 4, 5: 9, 6: 14, 7: 7}
            or sum(r[3] is False for r in rows) != 9):
        raise ValueError("Unexpected extension sample, history or target counts")
    rubric = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1.}
    blocks, raw_changes, low, high, complete = [], [], [], [], []
    for h, size, k, found, grades, positions in rows:
        if (type(h) is not int or type(found) is not bool or type(size) is not int
                or not 1 <= size <= 18 or type(k) is not int or not 1 <= k < len(positions)
                or len(positions) != len(grades)-1 or len(set(positions)) != len(positions)
                or any(type(i) is not int or not 0 <= i < size for i in positions)
                or any(x is not None and (type(x) not in (float, int) or x not in rubric) for x in grades)):
            raise ValueError("Invalid extension row")
        absent, delivered = grades[1:1+k], grades[1+k:]
        a = mean(rubric.get(x, 0.) for x in absent)
        b = mean(rubric.get(x, 0.) for x in delivered)
        blocks.append((h, rubric.get(grades[0], 0.), a, b))
        raw_changes.append(mean(x or 0. for x in absent)-mean(x or 0. for x in delivered))
        low.append(a-mean(rubric.get(x, 1.) for x in delivered))
        high.append(mean(rubric.get(x, 1.) for x in absent)-b)
        if None not in grades:
            complete.append(a-b)

    def summarize(pairs: list[tuple[int, float]]) -> dict:
        """Keep shared histories intact when comparing the two batches jointly."""
        out = difference([d for _, d in pairs], 10000, [h for h, _ in pairs])
        out["history_mean"] = mean(out.get("group_delta", [out["delta"]]))
        return out

    # Both study designs number their histories lexicographically. The older sample
    # leaves out history zero. Confirm this mapping during export from the source.
    previous = []
    for index, grades, _, _ in prior:
        h = natural_rows[index][0]
        d = rubric.get(grades[1], 0.) - mean(rubric.get(x, 0.) for x in grades[2:])
        previous.append((h + 1, d))
    if Counter(h for h, _ in previous) != {1: 24, 2: 6, 3: 1, 4: 3, 5: 1, 6: 19, 7: 1}:
        raise ValueError("Incorrect history alignment")
    changes = [(h, a-b) for h, _, a, b in blocks]
    subsets = {"single": [r[2] == 1 for r in rows], "multiple": [r[2] > 1 for r in rows],
               "within_previews": [r[3] for r in rows], "outside_previews": [not r[3] for r in rows]}
    return {
        "primary": summarize(changes), "pooled": summarize(previous + changes),
        "score": {name: percent(r[i] for r in blocks)
                  for i, name in enumerate(("full", "drop_missed", "drop_delivered"), 1)},
        "cost_missed": summarize([(h, f-a) for h, f, a, b in blocks]),
        "cost_delivered": summarize([(h, f-b) for h, f, a, b in blocks]),
        "subsets": {name: summarize([p for p, flag in zip(changes, mask, strict=True) if flag])
                    for name, mask in subsets.items()},
        "raw_delta": percent(raw_changes), "complete": len(complete),
        "complete_delta": percent(complete) if complete else None,
        "bounds": [percent(low), percent(high)], "failures": sum(r[4].count(None) for r in rows),
    }


def list_inputs(fixed_rows: list, choice_rows: list) -> dict:
    """Get candidate equal-size lists. A failed open selection keeps the base and is ineligible."""
    studies = {"open": [], "append": [], "replace": []}
    for row in fixed_rows:
        if row[1]:
            arms = row[8]
            if type(row[2]) is not bool or (not row[2] and arms[4] != arms[0]):
                raise ValueError("Unrecognized direct-selection fallback")
            selected = arms[2:5] if row[2] else arms[2:4]
            inputs = [(i, c, [y]) for i, c, y in selected]
            if any(i == arms[0][0] for i, _, _ in inputs):
                raise ValueError("Expected a replacement")
            studies["open"].append((row[0], inputs))
    for h, valid, _, arms in choice_rows:
        if len(arms) != 7 or (not valid and (arms[2] != arms[3] or arms[5] != arms[6])):
            raise ValueError("Unrecognized choice fallback")
        for name, selected in (("append", arms[1:4]), ("replace", arms[4:])):
            extra = selected[0][1]-arms[0][1]
            if (extra not in ((1, 2) if name == "append" else (0,))
                    or len({a[1] for a in selected}) != 1):
                raise ValueError("Unequal image counts")
            studies[name].append((h, [(a[0], a[2], a[-1]) for a in selected]))
    if [len(v) for v in studies.values()] != [120, 109, 109]:
        raise ValueError("Unexpected trigger counts")
    return studies


def list_policy(study: list, strict: bool = False) -> dict:
    """Condition on a finite set of ordered inputs and average over distinct lists, not policies."""
    if not study:
        raise ValueError("No questions in the comparison")
    columns = defaultdict(list)
    histories = []
    for h, raw_lists in study:
        menus = {}
        for key, covered, grades in raw_lists:
            n = len(grades)
            levels = (0., 1.) if n == 4 else (0., .5, 1.)
            if (covered not in (0, 1) or n not in (1, 4) or (strict and n != 4)
                    or any(v is not None and (type(v) not in (int, float) or v not in levels)
                           for v in grades)):
                raise ValueError("Expected coverage and shared scores on one or four orders")
            record = (covered, tuple(grades))
            if menus.setdefault(key, record) != record:
                raise ValueError("Identical list, conflicting measurements")
        if not menus or len({len(g) for _, g in menus.values()}) != 1:
            raise ValueError("Missing lists or inconsistent score counts")
        observed, potential, coverage = [], [], []
        for covered, grades in menus.values():
            coverage.append(int(covered))
            if strict:
                observed.append(float(all(grades)))
                potential.append(float(0 not in grades))
            else:
                observed.append(mean(0. if x is None else x for x in grades))
                potential.append(mean(1. if x is None else x for x in grades))
        n = len(menus)
        best = max(coverage)
        winners = [i for i, c in enumerate(coverage) if c == best]
        opt = [observed[i] for i in winners]
        delta = mean(opt) - mean(observed)
        lo, hi = delta, delta
        for i in range(n):
            # A shared failure has one coefficient, even if several policies picked that input.
            weight = (1/len(opt) if i in winners else 0.) - 1/n
            slack = (potential[i]-observed[i]) * weight
            lo += min(slack, 0.)
            hi += max(slack, 0.)
        mixed = bool(best and min(coverage) == 0)
        if mixed:
            diff = mean(opt) - mean(s for s, c in zip(observed, coverage, strict=True) if c == 0)
            if abs(delta - (1 - mean(coverage))*diff) > 1e-10:
                raise ValueError("Within-question decomposition failed")
            columns["mixed_difference"].append(diff)
            columns["mixed_history"].append(h)
        elif abs(delta) > 1e-10:
            raise ValueError("Coverage constant but choice changed")
        histories.append(h)
        values = {
            "coverage": mean(coverage), "maximum": best, "uniform": mean(observed),
            "preferred": mean(opt), "changes": delta, "lo": lo, "hi": hi,
            "min": min(opt), "max": max(opt), "width": max(opt)-min(opt),
            "covered_width": best*(max(opt)-min(opt)),
            "uncovered_width": (1-best)*(max(opt)-min(opt)),
            "all_min": min(observed), "all_max": max(observed), "lists": n,
            "ties": len(opt) > 1, "failures": sum(g.count(None) for _, g in menus.values()),
        }
        for label, value in values.items():
            columns[label].append(value)
    score = difference(columns["changes"], 10000, histories)
    score["history_mean"] = mean(score.get("group_delta", [score["delta"]]))
    return {
        "effect": score,
        "mixed": (difference(columns["mixed_difference"], 10000, columns["mixed_history"])
                  if columns["mixed_difference"] else None),
        "lists": sum(columns["lists"]), "ties": sum(columns["ties"]),
        "failures": sum(columns["failures"]), "best_count": sum(columns["maximum"]),
        "different_scores": sum(x > 0 for x in columns["width"]),
        "missing_bounds": [percent(columns[v]) for v in ("lo", "hi")],
        "maximizers": [percent(columns[v]) for v in ("min", "max")],
        "unrestricted": [percent(columns[v]) for v in ("all_min", "all_max")],
        **{k: percent(columns[k]) for k in ("coverage", "maximum", "uniform", "preferred",
                                           "width", "covered_width", "uncovered_width")},
    }


def menus(fixed_rows: list, choice_rows: list) -> dict:
    """Full clue delivery as an offline criterion at equal counts among evaluated lists."""
    studies = list_inputs(fixed_rows, choice_rows)
    results = {k: list_policy(v) for k, v in studies.items()}
    results["strict"] = {k: list_policy(v, True) for k, v in studies.items() if k != "open"}
    return results


def slot_partition(status: list, change: float, fixed_row: list | None = None) -> dict:
    """Preserve both denominators. A negative observed contribution stays negative."""
    index, base, locator, preview, same_file, same_rgb = status
    if (type(index) is not int or index not in range(371)
            or any(type(t) is not bool for t in status[1:])
            or not base <= same_file <= same_rgb or locator and not (base or preview)
            or change not in (-1, -0.5, 0, 0.5, 1)):
        raise ValueError("Impossible swap image location or score difference")
    if fixed_row is not None:
        k, delivery = fixed_row[1], fixed_row[8]
        if ((not k and base != locator) or delivery[0][1] > base or delivery[2][1] > locator):
            raise ValueError("Inconsistent delivery of a required image")
    return {
        "all": True, "base": base, "absent": not base,
        "recovered": not base and locator, "unselected": not base and not locator and preview,
        "outside": not base and not preview, "retained": base and locator, "dropped": base and not locator,
        "still_absent": not base and not locator, "change": change,
    }


def partition_summary(values: list[dict]) -> dict:
    """Score contributions always divide by the total number of directions."""
    out = {}
    for group in values[0]:
        if group == "change":
            continue
        selected = [v["change"] for v in values if v[group]]
        out[group] = {
            "questions": len(selected), "credit": sum(selected),
            "positive": sum(x > 0 for x in selected), "negative": sum(x < 0 for x in selected),
            "conditional": percent(selected) if selected else None,
            "contribution": 100*sum(selected)/len(values),
        }
    for groups in (("base", "absent"), ("base", "recovered", "unselected", "outside"),
                   ("retained", "dropped", "recovered", "still_absent")):
        if any(sum(out[k][key] for k in groups) != out["all"][key] for key in ("credit", "questions")):
            raise ValueError("Non-exhaustive target partition")
    return out


def attribution(
    rows: list, deletion: list, swap: list, fixed: list | None = None,
) -> dict:
    """Decompose two existing contrasts by the original status of each changed image."""
    if len(rows) != 109:
        raise ValueError("Expected the full MemEye paired cohort")
    seen, codes, omission, previous, pairs = set(), [], [], [], []
    aliases, pixel_matches = 0, 0
    for targets, fresh, old in zip(rows, deletion, swap, strict=True):
        h, same, _, omit, *_ = fresh
        ax, ay, bx, by, _, _ = old[2]
        if (h != old[0] or len(targets) != 2 or len(same) != 2 or len(omit) != 2
                or any(t not in (0, 0.5, 1) for t in same+omit)
                or any(t not in (None, 0, 0.5, 1) for t in (ax, ay, bx, by))):
            raise ValueError("Missing paired outcomes or inconsistent pair order")
        codes.append(h)
        paired = []
        cross = [(ax or 0)-(ay or 0), (by or 0)-(bx or 0)]
        for i, status in enumerate(targets):
            q, base, _, _, file_hit, pixel_hit = status
            if type(q) is not int or q not in range(371) or q in seen:
                raise ValueError("Unexpected or reused question")
            seen.add(q)
            source = fixed[q] if fixed is not None else None
            if source is not None and source[0] != h+1:
                raise ValueError("Different history in fixed and crossed questions")
            d = slot_partition(status, same[i]-omit[i], source)
            omission.append(d)
            previous.append(slot_partition(status, cross[i]))
            paired.append(0 if base else d["change"])
            aliases += file_hit and not base
            pixel_matches += pixel_hit and not base
        pairs.append(mean(paired))
    if Counter(codes) != dict(enumerate((20, 20, 23, 16, 7, 23))):
        raise ValueError("Changed history grouping")
    stats = difference(pairs, 10000, codes)
    return {
        "omission": partition_summary(omission), "swap": partition_summary(previous),
        "absent_pairs": {k: stats[k] for k in ("delta", "ci", "flip_p", "group_delta")},
        "absent_histories": history_pool(pairs, codes),
        "absent_same_file": aliases, "absent_same_pixels": pixel_matches,
    }


def replay_ranked(item: list) -> dict:
    """Select first, then enumerate legal equal-count ID sets and score on the target flags."""
    before, missing, candidates = item
    if (type(before) is not int or not 0 <= before <= 2 or len(candidates) > 60
            or type(missing) is not int or missing < 0):
        raise ValueError("Invalid delivered or preview count")
    classes = set()
    for key, cost, rank, target in candidates:
        if (any(type(n) is not int for n in (key, cost, rank)) or not 0 <= key <= len(classes)
                or cost < 1 or rank < 0 or (rank and cost > rank) or type(target) is not bool):
            raise ValueError("Invalid content group, distance, exact rank or target flag")
        classes.add(key)
    if sum(r[3] for r in candidates) > missing:
        raise ValueError("More eligible targets than missing IDs")
    k = min(2-before, len(classes))
    policies = {
        "near": sorted(candidates, key=lambda t: t[1]),
        "hit": sorted(candidates, key=lambda t: (not t[2], t[2])),
        "order": candidates,
    }
    result = {"initial": before, "observed": not missing, "eligible": len(candidates), "added": k}
    for name, ordered in policies.items():
        keep = {}
        for key, _, _, target in ordered:
            if len(keep) == k:
                break
            keep.setdefault(key, target)
        n = sum(keep.values())
        result[name] = n == missing
        result[name+"_hits"] = n
    legal = successes = hits = 0
    for subset in combinations(candidates, k):
        if len({v[0] for v in subset}) != k:
            continue
        legal += 1
        correct = sum(t[3] for t in subset)
        successes += correct == missing
        hits += correct
    result.update(legal=legal, successful=successes, limit=bool(successes), incidences=hits,
                  uniform=successes/legal, uniform_hits=hits/legal)
    return result


def check_ranked(
    corpus: int, index: int, code: int, data: list[dict], prior: dict,
) -> None:
    """Check repeated lists, row order and counts against the earlier independent exports."""
    if corpus == 0:
        h, saved = prior["open_fill"][index]
        group, archive = prior["open_cap"][index]
        for d, (a,), (b,) in zip(data, saved, archive, strict=True):
            counts = [d[k] for k in ("eligible", "added", "legal", "successful", "incidences")]
            if (code != h or group != h or a[:5] != counts or a[5][2] != [d["order"], d["order_hits"]]
                    or d["observed"] != b[2][1] or d["initial"] != b[1][0]):
                raise ValueError("Changed open fill trace")
    else:
        name = "gallery_reach" if corpus == 1 else "lens_reach"
        row = prior[name][index]
        record = row[8] if corpus == 1 else row[7][0]
        d, = data
        if (code != row[0] or [d["observed"], d["initial"]] != [record[0], record[3]]
                or d["limit"] > gallery_target(record)["previews"]):
            raise ValueError("Changed cross-benchmark target or additions")


def proximity(rows: list, prior: dict | None = None) -> dict:
    """One fixed fill rule. Pair within trace, then aggregate by question within each corpus."""
    if (len(rows) != 2134 or any(type(c) is not int or c not in range(3) for c, *_ in rows)
            or [(r[0], r[1]) for r in rows] != sorted({(r[0], r[1]) for r in rows})):
        raise ValueError("Unexpected or duplicate preview groups")
    if prior is not None:
        expected = [(0, j) for j in range(371)]
        expected.extend((1, j) for j, r in enumerate(prior["gallery_reach"]) if r[8])
        expected.extend((2, j) for j, r in enumerate(prior["lens_reach"]) if r[7] and r[7][0])
        if expected != [(r[0], r[1]) for r in rows]:
            raise ValueError("Different question cohorts")
    results = {}
    methods = ("near", "hit", "order", "uniform")
    for corpus, (tag, n, size, groups) in enumerate((
        ("memeye", 371, 371, 8), ("gallery", 1130, 1711, 20), ("lens", 633, 789, 4),
    )):
        codes, draws, changes = [], [], []
        for c, j, h, runs in rows:
            if c != corpus:
                continue
            if (type(j) is not int or j not in range(size) or type(h) is not int
                    or h not in range(groups) or len(runs) != (3 if not c else 1)):
                raise ValueError("Unexpected group, row or run count")
            replayed = [replay_ranked(item) for item in runs]
            if prior is not None:
                check_ranked(c, j, h, replayed, prior)
            codes.append(h)
            changes.append(mean(d["near"]-d["uniform"] for d in replayed))
            draws.extend(replayed)
        if len(codes) != n or len(set(codes)) != groups:
            raise ValueError("Incomplete fill cohort")
        extra = sum(r["added"] for r in draws)
        if tag == "lens":
            paired = difference(changes, 10000)
            omit = [percent(v for h, v in zip(codes, changes, strict=True) if h != i) for i in range(groups)]
            contrast = {"delta": paired["delta"], "ci": paired["ci"], "omit": [min(omit), max(omit)]}
        else:
            contrast = history_pool(changes, codes)
        results[tag] = {
            "questions": n, "traces": len(draws), "total_added": extra,
            "filled_traces": sum(r["added"] > 0 for r in draws),
            "legal_sets": sum(r["legal"] for r in draws),
            "coverage": {k: percent(d[k] for d in draws) for k in (*methods, "observed", "limit")},
            "gains": {k: sum(d[k]-d["observed"] for d in draws) for k in (*methods, "limit")},
            "new_clue_pct": {k: 100*sum(d[k+"_hits"] for d in draws)/extra for k in methods},
            "near_minus_uniform": contrast,
        }
    return results


def gallery_target(row: list) -> dict:
    """Derive exact-ID delivery ceilings from the earliest pool containing each missing label."""
    delivered, blocked, first, k, eligible, duplicates, sole, legal, good = row
    if (type(delivered) is not bool or type(blocked) is not bool
            or any(type(v) is not int or v < 0 for v in (k, eligible, duplicates, sole, legal, good))
            or not 0 <= k <= min(2, eligible) or any(type(v) is not int or v not in range(4) for v in first)
            or first != sorted(first) or not 0 <= duplicates <= comb(eligible, 2)
            or legal != comb(eligible, k) - (duplicates if k == 2 else 0) or not legal):
        raise ValueError("Invalid Gallery list counts or candidate access")
    limits = [not blocked and len(first) <= 2 and all(v <= j for v in first) for j in range(4)]
    fixed = limits[1] and len(first) <= k
    if len(first) == 1 and limits[1]:
        if not 1 <= sole <= eligible:
            raise ValueError("Incorrect required file class")
    elif sole:
        raise ValueError("Spurious file class")
    expected = 0
    if not first:
        expected = legal
    elif fixed:
        expected = eligible-sole if k == 2 and len(first) == 1 else 1
    if (good != expected or fixed != bool(good) or not 0 <= good <= legal
            or (not first and not delivered) or (delivered and not (fixed and limits[0]))
            or (not first and blocked)):
        raise ValueError("Inconsistent Gallery result")
    return {
        "base": not first, "observed": delivered, "uniform": good/legal, "at_count": fixed,
        "matches": limits[0], "previews": limits[1], "sessions": limits[2], "history": limits[3],
        "choice": int(fixed)-int(delivered), "slots": int(limits[1])-int(fixed),
        "gap": int(limits[1])-int(limits[0]), "blocked": blocked, "added": k,
    }


def gallery_reach(rows: list, scores: list) -> dict:
    """Keep empty annotations out of nonempty coverage rates. Preserve the historical error taxonomy."""
    if len(rows) != 1711 or len(scores) != len(rows):
        raise ValueError("Incomplete Gallery data")
    groups = defaultdict(list)
    states, errors, types = Counter(), Counter(), Counter()
    for r, s in zip(rows, scores, strict=True):
        h, vs, annotated, hit, failed, overlap, shares, state, clue, answer = r
        base, full = s[-3:-1]
        if (len(s) not in (4, 9) or h != s[-1] or vs != s[0] or type(h) is not int or h not in range(20)
                or not all(type(x) is bool for x in r[1:7]) or type(state) is not int or state not in range(5)
                or base not in (0, .5, 1) or full not in (0, .5, 1)
                or vs != (state != 0) or vs and (clue is None or .5 in (base, full))
                or (state >= 3) != (answer is not None)
                or (state == 4 and answer != clue)
                or (not annotated and (hit or clue is not None)) or shares and clue is None):
            raise ValueError("Misaligned target, history or grade")
        states[state] += 1
        if clue is None:
            label = "text" if annotated else "no_clue"
        else:
            v = gallery_target(clue)
            label = "delivered" if v["base"] else ("hit" if hit else "not_recalled")
            if failed and (v["added"] or v["matches"] != v["base"]):
                raise ValueError("A failed resolution changed the base")
            for name in ("all", "vs" if vs else "other"):
                groups[name].append((h, v, base, full))
            if not overlap:
                groups["no_overlap"].append((h, v, base, full))
            if not failed:
                groups["no_failures"].append((h, v, base, full))
            if answer is not None:
                a = gallery_target(answer)
                if v["added"] != a["added"] or (failed and a["matches"] != a["base"]):
                    raise ValueError("Inconsistent answer targets")
                groups["clue_aligned"].append((h, v, base, full))
                groups["answer"].append((h, a, base, full))
        types[label] += 1
        if base < 1:
            errors[label] += 1

    def summarize(group: list) -> dict:
        strata = {}
        for label, prior, delivered in (
            ("complete", True, True), ("gain", False, True), ("incomplete", False, False),
        ):
            pairs = [(b, f) for _, v, b, f in group if (v["base"], v["observed"]) == (prior, delivered)]
            strata[label] = {"n": len(pairs), "base": sum(b for b, _ in pairs),
                             "full": sum(f for _, f in pairs), "wins": sum(f > b for b, f in pairs),
                             "losses": sum(f < b for b, f in pairs)}
        return {
            "n": len(group), "counts": {k: sum(x[1][k] for x in group) for k in group[0][1]},
            "gap": history_pool([v["gap"] for _, v, _, _ in group], [g[0] for g in group]),
            "strata": strata,
            "base_success_without_ids": sum(not v["base"] and b == 1 for _, v, b, _ in group),
            "full_success_without_ids": sum(not v["observed"] and f == 1 for _, v, _, f in group),
        }

    if (states != {0: 1405, 1: 2, 2: 1, 3: 3, 4: 300}
            or len(groups["all"]) != 1130 or len(groups["vs"]) != 306
            or len(groups["no_overlap"]) != 1123 or len(groups["no_failures"]) != 1125
            or sum(errors.values()) != 202 or errors["hit"] != 51 or errors["not_recalled"] != 8):
        raise ValueError("Changed target counts or mismatch with archived taxonomy")
    return {
        "states": [states[j] for j in range(5)], "errors": dict(errors), "types": dict(types),
        "failed": sum(r[4] for r in rows), "overlap": sum(r[5] for r in rows),
        "shared_clue": sum(r[6] for r in rows),
        **{k: summarize(v) for k, v in groups.items()},
    }


def lens_reach(rows: list, scores: list) -> dict:
    """Condition image targets on answer-session membership, retaining two alternative definitions."""
    if len(rows) != 789 or len(scores) != len(rows):
        raise ValueError("Incomplete MEMLENS diagnostic")
    assignments, values = defaultdict(list), defaultdict(list)
    answer_ids, context_ids, sizes = Counter(), Counter(), Counter()
    counts = [0, 0, 0]
    by_type = [[0, 0] for _ in range(4)]
    omissions = Counter()
    for row, grades in zip(rows, scores, strict=True):
        kind, (sessions, background), extra, repeated, preview, failed, lengths, measures = row
        full, base = grades[0], grades[-1] if len(grades) == 2 else grades[2]
        if (type(kind) is not int or kind not in range(5) or len(grades) not in (2, 4)
                or any(type(k) is not int or k < 0 for k in sessions+background)
                or len(set(sessions+background)) != len(sessions)+len(background)
                or (kind == 4) != (not sessions) or base not in (0, 1) or full not in (0, 1, None)
                or (kind == 4 and lengths[0] != 0)
                or (full is None) != (not measures) or (preview and not repeated)
                or any(type(x) is not bool for x in row[2:6]) or len(lengths) != 3
                or any(type(n) is not int or n < 0 for n in lengths) or lengths[0] > min(lengths[1:])):
            raise ValueError("Invalid MEMLENS input or target")
        answer_ids.update(sessions)
        context_ids.update(sessions+background)
        for j, size in enumerate(lengths):
            counts[j] += size > 0
        if not lengths[0]:
            omissions[kind] += 1
            assignments["empty"].append((base, full))
        if not measures:
            if not lengths[0] or failed:
                raise ValueError("Unexpected trace failure")
            assignments["trace_failure"].append((base, 0))
            continue
        if (len(measures) != 3 or any(bool(n) != bool(m) or (m and len(m[2]) > n)
                                     for n, m in zip(lengths, measures, strict=True))):
            raise ValueError("Target format or length mismatch")
        targets = [gallery_target(m) if m is not None else None for m in measures]
        if len({v["added"] for v in targets if v is not None}) > 1:
            raise ValueError("Inconsistent delivered list")
        for name, v in zip(("primary", "session", "marked"), targets, strict=True):
            if v:
                if failed and (v["added"] or v["matches"] != v["base"]):
                    raise ValueError("Failed resolution changed the base")
                values[name].append(v)
                if lengths[0] and name != "primary":
                    values[name+"_aligned"].append(v)
        if not lengths[0]:
            continue
        v = targets[0]
        if any(t[k] > v[k] for k in ("base", "observed", "matches", "previews", "sessions", "history")
               for t in targets[1:]):
            raise ValueError("Broader target easier to complete on the same input")
        sizes[lengths[0]] += 1
        by_type[kind][int(lengths[0] > 1)] += 1
        values["single" if lengths[0] == 1 else "multiple"].append(v)
        values["kind_"+str(kind)].append(v)
        if not repeated:
            values["distinct"].append(v)
        if not failed:
            values["successful"].append(v)
        assignments["complete" if v["base"] else ("gain" if v["observed"] else "incomplete")].append((base, full))
        for k in background:
            assignments[k].append(v["gap"])

    selected = values["primary"]
    if (counts != [634, 699, 691] or len(selected) != 633 or len(answer_ids) != 2145
            or max(answer_ids.values()) != 1 or len(context_ids) != 5998):
        raise ValueError("Unexpected MEMLENS evidence universe")
    n, total = len(selected), sum(row["gap"] for row in selected)

    def credit(pairs: list) -> dict:
        return {"n": len(pairs), "base": sum(b for b, f in pairs), "full": sum(f for b, f in pairs),
                "wins": sum(f > b for b, f in pairs), "losses": sum(f < b for b, f in pairs)}

    def removed(blocks: list) -> dict:
        results = [100*(total-sum(xs))/(n-len(xs)) for xs in blocks]
        return {"groups": len(blocks), "max_size": max(map(len, blocks)), "range": [min(results), max(results)]}

    gaps = [x["gap"] for x in selected]
    rng = Random(SEED)
    boot = sorted(100*sum(rng.choices(gaps, k=n))/n for _ in range(10000))
    return {
        "targets": counts, "extra": sum(r[2] for r in rows),
        "sizes": {str(k): v for k, v in sorted(sizes.items())}, "by_type": by_type,
        "empty_types": [omissions[i] for i in range(5)],
        "answer_sessions": len(answer_ids), "all_sessions": len(context_ids),
        "recurring": sum(v > 1 for v in context_ids.values()), "max_reuse": max(context_ids.values()),
        "failed": sum(r[5] for r in rows), "repeated": sum(r[3] for r in rows),
        "preview": sum(r[4] for r in rows),
        "ci": [boot[250], boot[9749]], "gap": percent(gaps),
        "omit_type": removed([[v["gap"] for v in values[f"kind_{k}"]] for k in range(4)]),
        "omit_background": removed([v for k, v in assignments.items() if type(k) is int and len(v) > 1]),
        "credit": {k: credit(v) for k, v in assignments.items() if type(k) is str},
        "bounds": {key: [100*(sum(v[key] for v in selected)+m)/counts[0] for m in (0, 1)]
                   for key in ("observed", "gap")},
        "sets": {k: {"n": len(v), **{z: sum(t[z] for t in v) for z in v[0]}} for k, v in values.items()},
    }


# Group, actual number of added images, minimum legal cost, actual completeness.
AllocationRecord = tuple[int, int, int | None, bool]


def preview_cost(blocked: bool, levels: list[int]) -> int | None:
    """Minimum new image count under the two-preview rule. None means impossible."""
    if type(blocked) is not bool or any(type(i) is not int or i not in range(4) for i in levels):
        raise ValueError("Invalid preview access levels")
    if blocked or len(levels) > 2 or any(i > 1 for i in levels):
        return None
    return len(levels)


def allocate(records: list[AllocationRecord]) -> dict[str, int]:
    """Maximize complete lists at the recorded total, keeping all original base images."""
    if not records:
        raise ValueError("Empty allocation batch")
    for group, k, cost, complete in records:
        if (type(group) is not int or group < 0 or type(k) is not int or k not in range(3)
                or cost is not None and (type(cost) is not int or cost not in range(3))
                or type(complete) is not bool or cost == 0 and not complete
                or complete and (cost is None or cost > k)):
            raise ValueError("Infeasible recorded allocation")
    counts = Counter(cost for _, _, cost, _ in records)
    budget = sum(k for _, k, _, _ in records)
    spent = sum(k for _, k, _, done in records if done)
    required = sum(cost for _, _, cost, done in records if done and cost is not None)
    observed = sum(done for _, _, _, done in records)
    pending = Counter(cost for _, _, cost, done in records if not done)

    def gain(funds: int, candidates: Counter) -> int:
        singles = min(funds, candidates[1])
        return singles + min((funds - singles) // 2, candidates[2])

    ceiling = counts[0] + counts[1] + counts[2]
    pooled = counts[0] + gain(budget, counts)
    retain = observed + gain(budget - required, pending)
    freeze = observed + gain(budget - spent, pending)
    if not observed <= freeze <= retain <= pooled <= ceiling:
        raise ValueError("Inconsistent constrained delivery bounds")
    return {"n": len(records), "base": counts[0], "one": counts[1], "two": counts[2],
            "budget": budget, "needed": counts[1] + 2 * counts[2], "ceiling": ceiling,
            "observed": observed, "pooled": pooled, "retain": retain, "freeze": freeze,
            "spent_complete": spent, "required_complete": required}


def grouped_allocation(records: list[AllocationRecord]) -> dict[str, int]:
    """Count attainable completions with separate group budgets in the same execution."""
    full = allocate(records)
    parts = defaultdict(list)
    for record in records:
        parts[record[0]].append(record)
    local = [allocate(rows) for rows in parts.values()]
    return {**full, "groups": len(local),
            "local": sum(v["pooled"] for v in local), "local_retain": sum(v["retain"] for v in local)}


def allocation_checks(tables: dict[str, list]) -> dict[str, list[dict[str, int]]]:
    """Never move capacity between releases, runs, rotations, or benchmarks."""
    batches: dict[str, list[dict[str, int]]] = {}
    for split, rotations in (("open", 1), ("mc", 4)):
        batches[split] = []
        for run, rotation in product(range(3), range(rotations)):
            records: list[AllocationRecord] = []
            for (h, xs), (group, ys) in zip(tables[split + "_reach"], tables[split + "_cap"], strict=True):
                x, y = xs[run][rotation], ys[run][rotation]
                if group != h or (x is None) != (y is None):
                    raise ValueError("Unaligned allocation rows")
                if x is None:
                    continue
                actual, blocked, levels = x[1]
                records.append((h, y[1][0], preview_cost(blocked, levels), actual))
            main = grouped_allocation(records)
            missing = len(tables[split + "_reach"]) - len(records)
            batches[split].append({"run": run + 1, "rotation": rotation + 1, **main, "missing": missing,
                                   "worst_spare": main["budget"] - main["needed"] - 2 * missing})

    def external(group: int, row: list) -> AllocationRecord:
        result = gallery_target(row)
        return group, row[3], preview_cost(row[1], row[2]), result["observed"]

    gallery = [external(r[0], r[8]) for r in tables["gallery_reach"] if r[8]]
    lens = [external(r[0], r[7][0]) for r in tables["lens_reach"] if r[7] and r[7][0]]
    batches["gallery"] = [grouped_allocation(gallery)]
    batches["lens"] = [grouped_allocation(lens)]
    return batches


def allocation_summary(batches: dict[str, list[dict[str, int]]]) -> list[str]:
    """Report unweighted counts per batch to avoid silently pooling different budgets."""
    lines = [
        "", "## Reassigning the observed number of additions (Appendix R.4)", "",
        "These are label-based bounds on complete lists. Each row has an independent budget. "
        "Base coverage plus one-image and two-image repairs gives the ceiling. "
        "Need is the cost of reaching that ceiling. Local keeps separate budgets by history "
        "for MemEye, conversation for Mem-Gallery and task type for MEMLENS. Retain protects "
        "observed complete status. Freeze keeps all additions on those lists. Both apply to the pooled budget.",
        "",
        "| Batch | Lists | Budget | Need | One | Two | Base | Sent | Pooled | Retain | Freeze | Local | Ceiling |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split, name in (("open", "Open"), ("mc", "Choice"), ("gallery", "Mem-Gallery"), ("lens", "MEMLENS 32K")):
        for row in batches[split]:
            suffix = f" {row['run']}.{row['rotation']}" if "run" in row else ""
            fields = ("n", "budget", "needed", "one", "two", "base", "observed",
                      "pooled", "retain", "freeze", "local", "ceiling")
            lines.append("| " + name + suffix + " | " + " | ".join(str(row[k]) for k in fields) + " |")
    lines.extend(["", "MemEye labels give run and rotation. For unavailable choice traces, charge two slots and "
                  "credit no budget. The minimum remaining balance over the twelve batches is "
                  f"{min(row['worst_spare'] for row in batches['mc'])} images."])
    return lines


def budget_cutoff(costs: list[list[int]], total: int) -> tuple[int, int, int]:
    """Use only the proposed costs and one total. Return cutoff, slots left, tie size."""
    if any(len(row) > 2 or any(type(v) is not int or v <= 0 for v in row)
           or row != sorted(row) for row in costs):
        raise ValueError("Expected at most two sorted costs per list")
    ordered = sorted(v for row in costs for v in row)
    if type(total) is not int or not 0 <= total <= len(ordered):
        raise ValueError("Infeasible total count")
    if total == 0:
        return 0, 0, 0
    limit = ordered[total - 1]
    return limit, total - ordered.index(limit), ordered.count(limit)


def pooled_readout(rows: list[list]) -> dict:
    """Evaluate the fixed-count and pooled rank policies, integrating over boundary ties."""
    for k, missing, sent, choices in rows:
        if (type(k) is not int or not 0 <= k <= len(choices) or type(sent) is not bool
                or any(type(target) is not bool for _, target in choices)
                or missing is None and (sent or any(flag for _, flag in choices))
                or missing is not None and (type(missing) is not int or missing < 0
                    or missing < sum(flag for _, flag in choices) or missing == 0 and not sent
                    or sent and missing > k)):
            raise ValueError("Invalid recorded count or required image state")
    total = sum(row[0] for row in rows)
    costs = [[v for v, _ in choices] for _, _, _, choices in rows]
    limit, slots, tied = budget_cutoff(costs, total)
    n = fixed = observed = base = not_scored = 0
    pooled = spent = unscored = 0.
    for k, missing, sent, choices in rows:
        expected = sum(1. if v < limit else slots / tied if v == limit else 0. for v, _ in choices)
        spent += expected
        if missing is None:
            not_scored += k
            unscored += expected
            continue
        n += 1
        base += missing == 0
        observed += sent
        fixed += sum(target for _, target in choices[:k]) == missing
        required = [v for v, target in choices if target]
        if len(required) == missing and all(v <= limit for v in required):
            d = required.count(limit)
            pooled += comb(slots, d) / comb(tied, d)
    if not n or abs(spent - total) > 1e-7:
        raise ValueError("No annotated lists or inconsistent expected spend")
    return {"total": len(rows), "n": n, "budget": total, "unscored_sent": not_scored,
            "unscored_pooled": unscored, "cutoff": limit, "tie_slots": slots, "tie_size": tied,
            "base": base, "sent": observed, "fixed": fixed, "pooled": pooled}


def rank_allocation(tables: dict[str, list]) -> dict:
    """Use all available lists before evaluating the nonempty targets in the coverage study."""
    available = [(0, i) for i in range(len(tables["open_reach"]))]
    available.extend((1, i) for i in range(len(tables["gallery_reach"])))
    available.extend((2, i) for i, row in enumerate(tables["lens_reach"]) if row[7])
    if [(r[0], r[1]) for r in tables["proposals"]] != available:
        raise ValueError("Include every available list, even with an empty target")
    groups: dict[int, list] = defaultdict(list)
    for corpus, idx, group, runs in tables["proposals"]:
        if (any(type(v) is not int or v < 0 for v in (corpus, idx, group))
                or len(runs) != (3 if corpus == 0 else 1)):
            raise ValueError("Invalid allocation index or repeat count")
        for wave, (k, need, sent, _) in enumerate(runs):
            if corpus == 0:
                h, saved = tables["open_reach"][idx]
                entry = saved[wave][0][1]
                actual_k = tables["open_cap"][idx][1][wave][0][1][0]
                if group != h or (need, sent, k) != (len(entry[2]), entry[0], actual_k):
                    raise ValueError("Changed MemEye target, coverage or count")
            else:
                record = tables["gallery_reach" if corpus == 1 else "lens_reach"][idx]
                state = record[8] if corpus == 1 else record[7][0]
                if (group != record[0] or (state is None) != (need is None)
                        or state and (need, sent, k) != (len(state[2]), state[0], state[3])):
                    raise ValueError("Changed target, coverage or count")
        groups[corpus].append((group, runs))
    results = {}
    for code, name in enumerate(("open", "gallery", "lens")):
        def evaluate(retained: list) -> dict:
            batches = [pooled_readout(list(items)) for items in zip(*retained, strict=True)]
            n = sum(b["n"] for b in batches)
            rates = {key: 100 * sum(b[key] for b in batches) / n for key in ("base", "sent", "fixed", "pooled")}
            return {"batches": batches, "rates": rates}

        data = groups[code]
        results[name] = evaluate([runs for _, runs in data])
        if code == 0:
            leaves = [evaluate([runs for g, runs in data if g != omit])["rates"] for omit in sorted({g for g, _ in data})]
            for policy in ("fixed", "pooled"):
                diffs = [r["sent"] - r[policy] for r in leaves]
                results[name]["omit_" + policy] = [min(diffs), max(diffs)]
    return results


def rank_summary(report: dict) -> list[str]:
    """Display expected coverage and show which budgets include unscored questions."""
    lines = [
        "", "## Ranking with the same total number of additions (Appendix R.8)", "",
        "Use the rank and distance rule at the recorded count per question or at a common total per run. "
        "Include lists with empty targets in the allocation. Only nonempty targets enter coverage. "
        "Unscored columns give additions to empty-target questions. Integrate cutoff ties without replacement.",
        "",
        "| Study | Lists | Scored | Budget | Unscored sent | Unscored pooled | Base % | Sent % | Fixed % | Pooled % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("open", "MemEye open"), ("gallery", "Mem-Gallery"), ("lens", "MEMLENS 32K")):
        r = report[key]
        totals = [sum(b[k] for b in r["batches"]) for k in ("total", "n", "budget", "unscored_sent", "unscored_pooled")]
        cells = [*map(str, totals[:4]), f"{totals[4]:.2f}", *(f"{r['rates'][v]:.2f}" for v in ("base", "sent", "fixed", "pooled"))]
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    x = report["open"]
    lines.extend(["", "MemEye sent minus fixed and pooled after omitting one history and recomputing each cutoff "
                  f"(percentage points) {interval(x, 'omit_fixed')} and {interval(x, 'omit_pooled')}."])
    return lines


def completion_credit(tables: dict[str, list], multiple: bool) -> dict:
    """Apportion the question-weighted difference by realized delivery. No causal interpretation."""
    part = "mc" if multiple else "open"
    start = len(tables["open"]) if multiple else 0
    labels = ("already", "no_new", "partial", "completed")
    records = Counter()
    raw = Counter()
    weight = Counter()
    first = Counter()
    individual, histories = [], []
    missing = different = 0
    changed_base_credit = []
    low = high = 0
    rotations = 4 if multiple else 1
    rows = tables[part]
    trace = tables["completion_trace"]
    if len(trace) != len(tables["open"]) + len(tables["mc"]) or not rows:
        raise ValueError("Unbalanced completion trace")
    for row, (h, need, same, counts), (h1, saved), (h2, access), (h3, triples) in zip(
        rows, trace[start:start+len(rows)], tables[part+"_cap"], tables[part+"_reach"], tables[part+"_repeat"],
        strict=True,
    ):
        full, base = row[10], row[20]
        if (not row[0] == h == h1 == h2 == h3 or type(need) is not int or need < 0
                or type(same) is not bool or multiple and not same or len(triples) != rotations
                or not len(counts) == len(saved) == len(access) == len(full) == 3
                or len(base) != (1 if multiple else 2)
                or any(len(r) != rotations for r in full+base+counts+saved+access)):
            raise ValueError("Incompatible completion records")
        different += not same
        sums = Counter()
        for j, triple in enumerate(triples):
            originals = [r[j] for r in base]
            if None in originals or multiple and originals[0] not in (0, 1):
                raise ValueError("Missing or invalid calibrated answer")
            reference = mean(originals)
            count = sum(r[j] is not None for r in full)
            if not count:
                raise ValueError("Cannot allocate credit without a recorded draw for each order")
            unit = 1 / (rotations*count)
            for i, wave in enumerate(full):
                value, added, state, origin = wave[j], counts[i][j], saved[i][j], access[i][j]
                if value is None:
                    if (not multiple or added is not None or state is not None
                            or origin is not None or triple != -1):
                        raise ValueError("Unmatched missing record")
                    missing += 1
                    # Compare raw unchanged minus newly complete. Keep the observed base answer.
                    options = [(v-reference)*sign for v in (0, 1) for sign in ((1, -1) if need else (1,))]
                    low += min(options)
                    high += max(options)
                    continue
                if (type(added) is not int or state is None or origin is None
                        or not 0 <= added <= min(need, state[1][0])
                        or state[2][0] != (need == 0) or state[2][1] != (added == need)
                        or len(origin[1][2]) != need or origin[1][0] != (added == need)
                        or multiple and value not in (0, 1)):
                    raise ValueError("Scores and delivered clues disagree")
                if isinstance(triple, list):
                    files, lists, required = triple
                    picks = unique_prefix(files, lists[i][:2])
                    if added != len(set(required).intersection(picks)):
                        raise ValueError("New clue count differs from the three-run replay")
                kind = "already" if not need else (
                    "completed" if added == need else "partial" if added else "no_new")
                records[kind] += 1
                weight[kind] += unit
                raw[kind] += value-reference
                first[kind] += (value-originals[0])*unit
                sums[kind] += (value-reference)*unit
        if abs(sum(sums.values()) - (question(full)-question(base))) > 1e-9:
            raise ValueError("Contributions do not reproduce the question contrast")
        individual.append(sums)
        if not same:
            changed_base_credit.append(sum(sums.values()))
        histories.append(h)
    groups = {}
    for k in labels:
        units = sum(d[k] for d in individual)
        groups[k] = {"records": records[k], "weight": weight[k], "raw_net": raw[k],
                     "credit": units, "points": 100*units/len(rows), "first_base": first[k]}
    margins = [sum(d.values()) - 2*d["completed"] for d in individual]
    margin = sum(raw.values()) - 2*raw["completed"]
    return {
        "groups": groups, "questions": len(rows), "records": sum(records.values()), "missing": missing,
        "other_base_differs": different, "other_base_net": changed_base_credit,
        "credit": sum(g["credit"] for g in groups.values()),
        "unchanged_minus_completed": difference(margins, histories=histories),
        "raw_margin": margin, "raw_bounds": [margin+low, margin+high],
    }


def completion_summary(result: dict) -> list[str]:
    out = [
        "", "## Net answer credit by change in clue coverage", "",
        "Average available runs within each order, then orders within each question. "
        "Units sum over questions. The rows describe joint outcomes, not effects of selection.", "",
        "| Score | Delivery | Draws | Net units | Points | First base only (units) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("mc", "Choice EM"), ("open", "Open J")):
        for k, name in (("already", "Already complete"), ("no_new", "Incomplete, no new clue"),
                        ("partial", "Incomplete, some new clues"), ("completed", "Newly complete")):
            g = result[key]["groups"][k]
            out.append(f"| {label} | {name} | {g['records']:,} | {g['credit']:+.3f} | {g['points']:+.2f} | "
                       f"{g['first_base']:+.3f} |")
    mc = result["mc"]
    lo, hi = mc["raw_bounds"]
    out.extend(["", f"Equal weight per recorded choice draw gives a net margin of {mc['raw_margin']:+.0f} "
                f"for unchanged completeness over newly complete. Filling {mc['missing']} missing draws "
                f"bounds the margin at [{lo:+.0f}, {hi:+.0f}]. This is a missingness check.", ""])
    return out


def delivery_path(tables: dict[str, list]) -> dict:
    """Follow each open question from retrieved turns to the base and all three append runs."""
    cells = {"all": [0, 0], "partial": [0, 0]}
    missing: dict[str, list] = {k: [] for k in cells}
    changes: dict[str, list] = {k: [] for k in ("gain", "loss", "stay_incomplete", "stay_complete")}
    for scores, fixed_row, cap, reach_row in zip(
        tables["open"], tables["fixed"], tables["open_cap"], tables["open_reach"], strict=True,
    ):
        if not scores[0] == fixed_row[0] == cap[0] == reach_row[0]:
            raise ValueError("Misaligned open histories")
        hit = fixed_row[6]
        base, swapped = fixed_row[8][0], fixed_row[8][2]
        if (any(type(v) is not bool for v in (hit, base[1], swapped[1]))
                or swapped[1] != fixed_row[7][0][2]
                or (base[0] != swapped[0]) != bool(fixed_row[1])):
            raise ValueError("Inconsistent fixed-count replay")
        if fixed_row[1]:
            category = ("gain" if swapped[1] else "loss") if base[1] != swapped[1] else (
                "stay_complete" if base[1] else "stay_incomplete")
            changes[category].append((swapped[2] or 0) - (base[2] or 0))
        name = "all" if hit else "partial"
        cells[name][int(not base[1])] += 1
        costs, actual = [], []
        for (state,), (access,), replay in zip(cap[1], reach_row[1], fixed_row[7], strict=True):
            observed, blocked, levels = access[1]
            cost = preview_cost(blocked, levels)
            if (not (base[1] == replay[0] == state[2][0] == (not levels))
                    or type(observed) is not bool or observed != state[2][1]
                    or (observed and (cost is None or cost > state[1][0]))
                    or (base[1] and not observed)):
                raise ValueError("Unexpected base, target access or append status")
            costs.append(cost)
            actual.append(observed)
        if len(actual) != 3 or len(set(costs)) != 1 or fixed_row[1] != cap[1][0][0][1][0]:
            raise ValueError("Expected three comparable open runs")
        if not base[1]:
            delta = question(scores[10]) - question(scores[20])
            fixed_delta = (swapped[2] or 0) - (base[2] or 0)
            missing[name].append((scores[0], costs[0], actual, delta, fixed_delta))

    def summarize(items: list) -> dict:
        if not items:
            return {"questions": 0}
        groups, costs, actual, deltas, replaced = zip(*items, strict=True)
        return {
            "questions": len(items), "repairable": sum(c is not None for c in costs),
            "per_run": [sum(run) for run in zip(*actual, strict=True)],
            "frequency_0_to_3": [sum(sum(a) == n for a in actual) for n in range(4)],
            "full_minus_base": difference(list(deltas), histories=list(groups)),
            "replacement_minus_base": difference(list(replaced), histories=list(groups)),
        }

    return {
        "base_complete_incomplete": cells,
        "base_misses": {key: summarize(val) for key, val in missing.items()},
        "changed": {k: {"questions": len(v), "credit": sum(v)} for k, v in changes.items()},
    }


def path_summary(path: dict) -> list[str]:
    """Keep reverse completions and separate repeated and unique repairs visible."""
    out = ["## From retrieval to delivery on MemEye", "",
           "| All clues in retrieved turns | Base complete | Base incomplete | Repairable omissions "
           "| Repaired by run | Repaired in all three |",
           "| --- | ---: | ---: | ---: | --- | ---: |"]
    for key, name in (("all", "Yes"), ("partial", "No")):
        present, absent = path["base_complete_incomplete"][key]
        row = path["base_misses"][key]
        recovered = ", ".join(map(str, row.get("per_run", []))) or "none"
        always = row.get("frequency_0_to_3", [0]*4)[3]
        out.append(f"| {name} | {present} | {absent} | {row.get('repairable', 0)} | {recovered} | {always} |")
    return out + ["", "Repairable uses at most two distinct additional files from previews. "
                  "The following fixed-count contrast replaces images instead.", ""]


def view_group(rows: list) -> dict:
    """One answer per condition. Split position ties and keep failures in the denominator."""
    if not rows or len({r[0] for r in rows}) != 1:
        raise ValueError("Empty or mixed transfer stratum")
    group = rows[0][0]
    if type(group) is not int or group not in (0, 1, 2):
        raise ValueError("Unknown stratum")
    bands = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1.} if group == 0 else {0: 0., 1: 1.}
    choices, raw, credits, histories = [], [], [], []
    for _, h, size, targets, distance, letters, marks, over in rows:
        if (type(h) is not int or not 0 <= h < (7 if group == 0 else 4)
                or type(size) is not int or not 0 <= size <= 12
                or (group == 0 and (targets is not None or distance is not None))
                or (group != 0 and (type(targets) is not int or not 1 <= targets <= size+1
                                    or type(distance) is not int or distance < 0))
                or len(letters) != 2 or len(marks) != 3 or len(over) != 3
                or any(a is not None and (type(a) is not int or a not in range(4)) for a in letters)
                or any(m is not None and (type(m) not in (float, int) or m not in bands) for m in marks)
                or any(type(o) is not bool for o in over)):
            raise ValueError("Unsupported intervention metadata, selection or outcome")
        # In the first order M is A, in the second it is B.
        choices.append([int(x == i) if x in (0, 1) else .5 for i, x in enumerate(letters)])
        raw.append(marks)
        credits.append([bands.get(v, 0.) for v in marks])
        histories.append(h)
    n = len(rows)

    def estimate(values: list[float]) -> dict:
        return difference(values, 10000, histories if group == 0 else None, seed=20261230)

    def effect(i: int, j: int) -> dict:
        changes = [a[i]-a[j] for a in credits]
        valid = [d for a, d in zip(raw, changes, strict=True) if a[i] is not None and a[j] is not None]
        return {**estimate(changes), "valid": len(valid), "complete": percent(valid) if valid else None,
                "bounds": [percent(bands.get(a[i], k)-bands.get(a[j], 1-k) for a in raw) for k in (0, 1)]}

    gap = [m-f for m, f, _ in credits]
    weights = [mean(pair) for pair in choices]
    gains = [(p-.5)*d for p, d in zip(weights, gap, strict=True)]
    tags = ("both", "other")
    splits = {}
    for target, name in zip((True, False), tags, strict=True):
        values = [d for p, d in zip(weights, gap, strict=True) if (p == 1) == target]
        splits[name] = {"n": len(values), "delta": percent(values) if values else None}
    conditions = {}
    for h in sorted(set(histories)):
        subset = [d for d, k in zip(gap, histories, strict=True) if k == h]
        conditions[str(h)] = {"n": len(subset), "delta": percent(subset)}
    hit = estimate(weights)
    uniform = percent((m+f)/2 for m, f, _ in credits)
    gain = estimate(gains)
    removed = [d for d, row in zip(gap, rows, strict=True) if not any(row[-1][:2])]
    return {
        "questions": n, "categories": conditions, "base_range": [min(r[2] for r in rows), max(r[2] for r in rows)],
        "scores": [percent(column) for column in zip(*credits, strict=True)],
        "missing": [sum(v is None for v in column) for column in zip(*raw, strict=True)],
        "above_limit": sum(sum(r[-1]) for r in rows), "within_limit": percent(removed) if removed else None,
        "matched_foil": effect(0, 1), "matched_empty": effect(0, 2), "foil_empty": effect(1, 2),
        "raw_delta": percent((m or 0)-(f or 0) for m, f, _ in raw),
        "screen": {"hit": hit["delta"], "ci": hit["ci"], "uniform": uniform, "selected": uniform + gain["delta"],
                   "gain": gain, "splits": splits, "uniform_baseline_product": (mean(weights)-.5)*percent(gap),
                   "both_wrong": weights.count(0), "order_rates": [percent(t) for t in zip(*choices, strict=True)],
                   "ties": sum(x == 2 for r in rows for x in r[5]),
                   "invalid": sum(x in (3, None) for r in rows for x in r[5])},
    }


def standardize_views(rows: list) -> dict:
    """Post hoc MEMLENS comparison at the task weights of the actual omissions."""
    groups = defaultdict(list)
    by_task = Counter()
    for flag, task, _, _, _, _, scores, _ in rows:
        if flag in (1, 2):
            groups[flag, task].append((scores[0] or 0.) - (scores[1] or 0.))
            if flag == 1:
                by_task[task] += 1
    tasks = sorted(by_task)
    if not tasks or not all(groups[2, t] for t in tasks):
        raise ValueError("Each missed task needs observed comparison items")
    n = sum(by_task.values())
    arrays = [(groups[1, t], groups[2, t]) for t in tasks]

    def weighted(index: int) -> float:
        return 100*sum(len(pair[0])*mean(pair[index]) for pair in arrays)/n

    missed, present = weighted(0), weighted(1)
    rng = Random(20261230)
    present_draws, contrasts = [], []
    for _ in range(10000):
        left, right = 0., 0.
        for a, b in arrays:
            left += sum(rng.choices(a, k=len(a)))
            right += len(a)*sum(rng.choices(b, k=len(b)))/len(b)
        present_draws.append(100*right/n)
        contrasts.append(100*(right-left)/n)
    present_draws.sort()
    contrasts.sort()
    return {"tasks": tasks, "weights": [by_task[k] for k in tasks], "missed": missed, "present": present,
            "present_ci": [present_draws[250], present_draws[9749]], "gap": present-missed,
            "ci": [contrasts[250], contrasts[9749]], "overlap_n": sum(len(b) for _, b in arrays),
            "unweighted": percent(d for _, b in arrays for d in b)}


def reader_change(rows: list, earlier: list) -> dict:
    """Compare the matched contrast on the same questions with three earlier readings."""
    eye = [r for r in rows if r[0] == 0]
    grades = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1., None: 0.}
    history, changes = [], []
    for i, (row, archive) in enumerate(zip(eye, earlier, strict=True)):
        if archive[:3] != [i, row[1], row[2]]:
            raise ValueError("New reader and earlier inputs misaligned")
        current = grades[row[6][0]] - grades[row[6][1]]
        before = [mean(grades[g[0]] for g in arm) for arm in archive[4][:2]]
        history.append(row[1])
        changes.append(current - (before[0] - before[1]))
    return difference(changes, 10000, history, seed=20261230)


def view_transfer(rows: list, original: list, earlier: list) -> dict:
    """Never pool constructed removals with a naturally incomplete calibrated base."""
    if Counter(r[0] for r in rows) != {0: 56, 1: 46, 2: 213}:
        raise ValueError("Changed stratum sizes")
    if [(r[1], r[2]) for r in rows if r[0] == 0] != [(r[0], r[1]) for r in original]:
        raise ValueError("MemEye strata no longer match the earlier questions")
    return {name: view_group([r for r in rows if r[0] == group])
            for group, name in enumerate(("eye", "miss", "present"))} | {
                "standardized": standardize_views(rows), "reader_change": reader_change(rows, earlier)}


def view_summary(result: dict) -> list[str]:
    lines = ["## Independent readings of alternative images (Table 6)", "",
             "All scores are percentages. M supplies the target, F a different view from the same session, "
             "O neither. The first two rows report the planned paired 97.5% intervals for M minus F. "
             "The final row starts with complete lists and is descriptive (95%).", "",
             "| Panel | n | M | F | O | M minus F | Interval | Wins/losses |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    order = [("eye", "MemEye GPT-6-luna"), ("miss", "MEMLENS missed"), ("present", "MEMLENS present")]
    for name, label in order:
        block = result[name]
        v = block["matched_foil"]
        m, f, o = block["scores"]
        kind = "ci" if name == "present" else "ci_97_5"
        lines.append(f"| {label} | {block['questions']} | {m:.2f} | {f:.2f} | {o:.2f} | "
                     f"{v['delta']:+.2f} | {interval(v, kind)} | {v['wins']}/{v['losses']} |")
    lines.extend(["", "Paired order screening is conditional on a label-built shortlist. "
                  "Uniform and selected are expected credits over the measured choices and answers.", "",
                  "| Panel | Target hit | Uniform | Selected | Difference | 95% interval |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for name, label in order:
        screen = result[name]["screen"]
        v = screen["gain"]
        lines.append(f"| {label} | {screen['hit']:.2f} | {screen['uniform']:.2f} | {screen['selected']:.2f} | "
                     f"{v['delta']:+.2f} | {interval(v)} |")
    mix = result["standardized"]
    lines.extend(["", f"Post hoc, reweight the {mix['overlap_n']} originally complete MEMLENS cases in "
                  f"overlapping tasks to the task mix of actual misses. Their estimated M minus F "
                  f"is {mix['present']:+.2f}. The reweighted difference from misses is "
                  f"{mix['gap']:+.2f} {interval(mix)}. Other case differences remain."])
    return lines + [""]


def support_profile(values: list[tuple[int, float, float]]) -> dict:
    """Regress measured answer differences on prior support differences. Cluster by history."""
    if not values or any(type(h) is not int or not isfinite(s) or abs(s) > 1
                         or not isfinite(d) or abs(d) > 1 for h, s, d in values):
        raise ValueError("Invalid signed support or difference")
    histories = defaultdict(list)
    for h, s, d in values:
        histories[h].append((s, d))

    def moments(block: list[tuple]) -> tuple:
        return (len(block), sum(s for s, _ in block), sum(d for _, d in block),
                sum(s*s for s, _ in block), sum(s*d for s, d in block))

    def summarize(blocks: list[tuple]) -> tuple[float, float | None]:
        n, x, y, xx, xy = (sum(column) for column in zip(*blocks, strict=True))
        denom = n*xx-x*x
        return 100*y/n, (100*(n*xy-x*y)/denom if denom > 1e-12 else None)

    blocks = [moments(histories[k]) for k in sorted(histories)]
    k = len(blocks)
    if k < 2:
        raise ValueError("Need multiple histories")
    overall = summarize(blocks)
    rng = Random(20261230)
    draws = [summarize(rng.choices(blocks, k=k)) for _ in range(10000)]
    omit = [summarize(blocks[:i]+blocks[i+1:]) for i in range(k)]

    def interval_for(i: int) -> dict:
        v = sorted(r[i] for r in draws if r[i] is not None)
        m = len(v)
        o = [t[i] for t in omit if t[i] is not None]
        result = {"delta": overall[i], "valid": m, "undefined": len(draws)-m,
                  "omit": [min(o), max(o)] if o else None, "valid_omit": len(o)}
        for divisor, name in ((40, "ci"), (80, "ci_97_5")):
            result[name] = ([v[m//divisor], v[-1-m//divisor]] if m >= 9500 and overall[i] is not None else None)
        return result

    return {"questions": len(values), "histories": k, "gap": interval_for(0), "slope": interval_for(1)}


def evidence_support(rows: list) -> dict:
    """Support is assessed before answering. Its association with utility is descriptive."""
    votes = {0: 1., 1: 0., 2: .5, 3: .5, None: .5}
    profiles = defaultdict(list)
    mixes, tasks = defaultdict(list), defaultdict(list)
    grades, em, f1, support = [], [], [], []
    bounds, valid, capped = [], [], []
    by_model = [Counter(), Counter()]
    both = []
    paired_inputs = 0
    for h, category, size, q_images, distance, arms, observations in rows:
        if (any(type(z) is not int for z in (h, category, size, q_images, distance))
                or not 0 <= h < 20 or not 0 <= category < len(GALLERY_TYPES) or GALLERY_TYPES[category] == "VS"
                or not 0 <= size <= 12 or q_images < 0 or distance < 0 or len(arms) != 3 or len(observations) != 3):
            raise ValueError("Unexpected gallery fields")
        for arm in arms:
            if len(arm) != 2 or any(x is not None and (type(x) is not int or x not in votes) for x in arm):
                raise ValueError("Invalid support vote")
            for i, v in enumerate(arm):
                by_model[i][v] += 1
            if all(v in (0, 1, 2) for v in arm):
                both.append(arm)
        if any(r is not None and (len(r) != 3 or type(r[2]) is not bool or
                                  (r[:2] != [None, None] and (type(r[0]) is not int or r[0] not in (0, 1)
                                   or type(r[1]) not in (float, int) or not 0 <= r[1] <= 1))) for r in observations):
            raise ValueError("Invalid answer outcomes")
        capped.append([r is not None and r[2] for r in observations])
        observations = [r if r is not None and r[0] is not None else None for r in observations]
        m, f, o = [mean(votes[v] for v in arm) for arm in arms]
        s = m-f
        values = [r[0] if r is not None else 0 for r in observations]
        overlap = [r[1] if r is not None else 0. for r in observations]
        d = values[0]-values[1]
        support.append([m, f, o])
        em.append(values)
        f1.append(overlap)
        grades.append([r is None for r in observations])
        bounds.append([d-int(observations[1] is None), d+int(observations[0] is None)])
        if None not in observations[:2]:
            valid.append(d)
        profiles["em"].append((h, s, d))
        profiles["f1"].append((h, s, overlap[0]-overlap[1]))
        profiles["empty"].append((h, m-o, values[0]-values[2]))
        for i in (0, 1):
            profiles[f"judge_{i}"].append((h, votes[arms[0][i]]-votes[arms[1][i]], d))
        category_name = "unique" if m == 1 and f == o == 0 else "available" if max(f, o) == 1 else "other"
        mixes[category_name].append(d)
        tasks[GALLERY_TYPES[category]].append(d)
        paired_inputs += int(q_images > 0)

    def column(values: list) -> list[float]:
        return [percent(c) for c in zip(*values, strict=True)]

    def group(values: list) -> dict:
        return {"n": len(values), "delta": percent(values) if values else None,
                "wins": values.count(1), "losses": values.count(-1)}

    def agreement() -> dict:
        counts = [[sum(a == i and b == j for a, b in both) for j in range(3)] for i in range(3)]
        if not both:
            return {"n": 0, "matrix": counts, "percent": None, "kappa": None}
        observed = mean(a == b for a, b in both)
        expected = sum(sum(r)*sum(c) for r, c in zip(counts, zip(*counts, strict=True), strict=True))/len(both)**2
        return {"n": len(both), "matrix": counts, "percent": 100*observed,
                "kappa": (observed-expected)/(1-expected) if expected < 1 else None}

    return {
        "profiles": {name: support_profile(v) for name, v in profiles.items()},
        "em": column(em), "f1": column(f1), "support": column(support), "query_images": paired_inputs,
        "valid": group(valid), "missing": [sum(v) for v in zip(*grades, strict=True)],
        "length": [sum(v) for v in zip(*capped, strict=True)], "bounds": column(bounds),
        "agreement": agreement(), "vote_counts": [[c[v] for v in votes] for c in by_model],
        "groups": {key: group(mixes[key]) for key in ("unique", "available", "other")},
        "tasks": {key: group(v) for key, v in tasks.items()},
        "sign": {name: group([d for _, s, d in profiles["em"] if (s > 0)-(s < 0) == k])
                 for k, name in enumerate(("negative", "zero", "positive"), -1)},
    }


def support_summary(result: dict) -> list[str]:
    block = result["profiles"]["em"]
    lines = ["## Prior support and answer utility on Mem-Gallery", "",
             f"{block['questions']} natural omissions across {block['histories']} conversations. "
             "Each auditor received the reference and one input before new answers. "
             "The reader received no reference. Both primary intervals resample conversations.", "",
             "| Estimate | Points | 97.5% interval | Valid draws |", "| --- | ---: | ---: | ---: |"]
    for key, name in (("gap", "M minus F, whole-answer EM"), ("slope", "EM slope per unit of support")):
        v = block[key]
        value = f"{v['delta']:+.2f}" if v["delta"] is not None else "undefined"
        limits = interval(v, "ci_97_5") if v["ci_97_5"] is not None else "undefined"
        lines.append(f"| {name} | {value} | {limits} | {v['valid']} |")
    return lines + ["", "The slope is an association. Both human agreement and performance on new histories remain unknown.", ""]


def link_answers(codes: list, first: list, repeats: list, views: list) -> list:
    """Join only observations of the same question, preserving the order M/F/O and the five reading jobs."""
    recent = [row for row in views if row[0] == 0]
    result = []
    for i, (prior, repeated, new, labels) in enumerate(zip(first, repeats, recent, codes, strict=True)):
        if (repeated[:4] != [i, *prior[:3]] or new[1:3] != prior[:2]
                or len(labels) != 3 or any(len(arm) != 5 for arm in labels)):
            raise ValueError("Unexpected natural-omission linkage")
        known = set()
        repeat_codes = {}
        records = []
        for a, group in enumerate(labels):
            draws = repeated[4][a]
            values = [prior[3][a], *(v[0] for v in draws), new[6][a]]
            for j, (value, label) in enumerate(zip(values, group, strict=True)):
                if (type(label) is not int or not 0 <= label <= len(known)
                        or type(value) not in (float, int) or value not in (0, .25, .5, .75, 1)):
                    raise ValueError("Bad answer identity or raw score")
                known.add(label)
                if 1 <= j <= 3 and repeat_codes.setdefault(label, len(repeat_codes)) != draws[j-1][1]:
                    raise ValueError("Changed identity among the fresh draws")
                records.append((a, j, label, value))
        result.append(records)
    return result


def answer_identity(codes: list, first: list, repeats: list, views: list) -> dict:
    """Exact response identity can detect wording variation, not semantic errors."""
    records = link_answers(codes, first, repeats, views)
    bands = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1.}
    groups = defaultdict(list)
    for i, observations in enumerate(records):
        for a, j, code, value in observations:
            groups[i, code].append((a, j, value))

    def counts(selected: tuple) -> dict:
        subset = [[v for v in group if v[1] in selected] for group in groups.values()]
        many = [v for v in subset if len(v) > 1]
        return {"observations": sum(map(len, subset)), "distinct": sum(bool(v) for v in subset),
                "repeated": len(many), "cross_arm": sum(len({a for a, _, _ in v}) > 1 for v in many),
                "raw_conflict": sum(len({s for _, _, s in v}) > 1 for v in many),
                "credit_conflict": sum(len({bands[s] for _, _, s in v}) > 1 for v in many)}

    def compare(a: int) -> dict:
        contrasts = [repeat_components(r[0][1:4], r[a][1:4]) for r in codes]
        histories = [g[0] for g in first]
        return {name: repeat_interval([r[j] for r in contrasts], den, histories)
                for j, (name, den) in enumerate([("between", 9), ("within", 6), ("excess", 18)])}

    return {"all": counts((0, 1, 2, 3, 4)), "first": counts((0,)), "repeats": counts((1, 2, 3)),
            "new": counts((4,)), "strings_foil": compare(1), "strings_omission": compare(2)}


def agreement_table(values: list[tuple[float, float | None]]) -> dict:
    """Three effective-credit categories, excluding missing grades in the agreement calculation."""
    matrix = [[0]*3 for _ in range(3)]
    for old, new in values:
        if new is not None:
            matrix[int(2*old)][int(2*new)] += 1
    n = sum(map(sum, matrix))
    equal = sum(matrix[i][i] for i in range(3))
    chance = sum(sum(row)*sum(col) for row, col in zip(matrix, zip(*matrix, strict=True), strict=True))
    return {"table": matrix, "n": n, "missing": len(values)-n, "same": equal,
            "agreement": 100*equal/n if n else None,
            "kappa": (n*equal-chance)/(n*n-chance) if n*n != chance else None}


def paired_grades(records: list, scores: list, histories: list[int]) -> dict:
    """Keep original input frequencies and use a common imputation for each identical answer."""
    bands = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1.}
    all_votes, unique, rows = [], [], []
    for response, raw in zip(records, scores, strict=True):
        if (set(range(len(raw))) != {r[2] for r in response}
                or any(v is not None and (type(v) not in (int, float) or v not in bands) for v in raw)):
            raise ValueError("Invalid number of distinct grades or bad grade")
        seen, items = {}, {}
        for a, j, code, prior in response:
            pair = bands[prior], bands.get(raw[code])
            if seen.setdefault(code, pair) != pair:
                raise ValueError("Conflicting earlier effective scores for one string")
            items[a, j] = code, *pair
            all_votes.append(pair)
        unique.extend(seen.values())
        rows.append(items)

    def compare(draws: list[int], alt: int) -> dict:
        original, current, valid, shifts = [], [], [], []
        lower, upper = 0., 0.
        for group in rows:
            old = new = 0.
            weights = Counter()
            for a, sign in [(0, 1), (alt, -1)]:
                for j in draws:
                    code, prior, now = group[a, j]
                    old += sign*prior/len(draws)
                    if now is None:
                        weights[code] += sign
                    else:
                        new += sign*now/len(draws)
            if not weights:
                valid.append(new)
            original.append(old)
            current.append(new)
            shifts.append(new-old)
            lower += new+sum(min(0, v) for v in weights.values())/len(draws)
            upper += new+sum(max(0, v) for v in weights.values())/len(draws)
        return {"old": percent(original), "new": difference(current, 10000, histories, seed=20261230),
                "change": difference(shifts, 10000, histories, seed=20261230),
                "complete": {"n": len(valid), "delta": percent(valid) if valid else None},
                "bounds": [100*lower/len(rows), 100*upper/len(rows)]}

    def readers(which: int) -> dict:
        def contrast(group: dict) -> float:
            def gap(j: int) -> float:
                return (group[0, j][which] or 0)-(group[1, j][which] or 0)
            return gap(4)-mean(gap(j) for j in (1, 2, 3))
        return difference([contrast(row) for row in rows], 10000, histories, seed=20261230)

    return {
        "observed": agreement_table(all_votes), "unique": agreement_table(unique),
        "reader_gap_original": readers(1), "reader_gap_alternative": readers(2),
        **{name: {"foil": compare(draws, 1), "omitted": compare(draws, 2)}
           for name, draws in (("initial", [0]), ("repeated", [1, 2, 3]), ("second", [4]))},
    }


def grader_summary(measures: dict) -> list[str]:
    lines = ["## Independent judge on the 56 natural MemEye omissions", "",
             "| Reader batch | Original M minus F | New M minus F | Change | Interval for change |",
             "| --- | ---: | ---: | ---: | --- |"]
    for k, label in (("initial", "DeepSeek first"), ("repeated", "DeepSeek repeats"), ("second", "GPT-6-luna")):
        r = measures[k]["foil"]
        ci = interval(r["change"], "ci_97_5") if k != "initial" else "descriptive"
        lines.append(f"| {label} | {r['old']:+.2f} | {r['new']['delta']:+.2f} | "
                     f"{round(r['change']['delta'], 10)+0.:+.2f} | {ci} |")
    return lines + ["", "J differences are in points. Qwen3-VL-Plus rescored fixed answers. "
                    "The two 97.5% intervals resample whole questions.", ""]


def grade_stress(terms: list[tuple[int, float, float]], denominator: int) -> dict:
    """Sharp finite-panel bounds with ties linked. Costs count distinct question/answer pairs."""
    if (denominator < 1 or sum(w for w, _, _ in terms) != 0
            or any(type(w) is not int or x not in (0., .5, 1.) or y not in (0., .5, 1.)
                   for w, x, y in terms)):
        raise ValueError("Expected a balanced contrast and two complete grades per answer")
    active = [(w, x, y) for w, x, y in terms if w]
    fixed = [(w, x) for w, x, y in active if x == y]
    free = [(w, x, y) for w, x, y in active if x != y]
    points = 100/denominator
    anchored = sum(w*x for w, x in fixed)
    low = anchored+sum(min(w, 0) for w, _, _ in free)
    high = anchored+sum(max(w, 0) for w, _, _ in free)
    # A released agreement can take either endpoint. Count the fewest releases
    # that allow a nonpositive (or nonnegative) contrast, including equality.
    reduction = sorted((w*x-min(w, 0) for w, x in fixed), reverse=True)
    increase = sorted((max(w, 0)-w*x for w, x in fixed), reverse=True)
    bands = []
    for i in range(len(fixed)+1):
        if i:
            low -= reduction[i-1]
            high += increase[i-1]
        bands.append([points*low, points*high])
        if low <= 0 <= high:
            break
    return {"active": len(active), "agreed": len(fixed), "disputed": len(free),
            "original": points*sum(w*x for w, x, _ in active),
            "alternative": points*sum(w*y for w, _, y in active),
            "free_disagreements": bands[0], "release_to_zero": len(bands)-1, "path": bands}


def stress_test(records: list, alternative: list) -> dict:
    """Calculate the reader contrast jointly, without breaking repeats shared across readers."""
    bands = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1.}
    if any(v is None for r in alternative for v in r):
        return {"available": False}

    def estimate(draws: list[int], normalizer: int, foil: int) -> dict:
        terms = []
        for observations, votes in zip(records, alternative, strict=True):
            weights = Counter()
            grades = {}
            for arm, j, code, earlier in observations:
                if arm in (0, foil):
                    weights[code] += draws[j] * (1 if arm == 0 else -1)
                    pair = bands[earlier], bands[votes[code]]
                    if grades.setdefault(code, pair) != pair:
                        raise ValueError("Conflicting grades for a repeated response")
            terms.extend((w, *grades[c]) for c, w in weights.items())
        return grade_stress(terms, normalizer*len(records))

    plans = {"first": ([1, 0, 0, 0, 0], 1), "repeated": ([0, 1, 1, 1, 0], 3),
             "second": ([0, 0, 0, 0, 1], 1), "reader_gap": ([0, -1, -1, -1, 3], 3)}
    return {"available": True, **{
        name: {k: estimate(w, d, i) for k, i in (("foil", 1), ("omission", 2))}
        for name, (w, d) in plans.items()}}


def stress_summary(check: dict) -> list[str]:
    if not check["available"]:
        return ["Answer sensitivity omitted because the grading panel is incomplete.", ""]
    lines = ["## Sensitivity to shared grading errors", "",
             "Retain joint grades, allow any credit for disputed answers, and then release the fewest "
             "agreements needed to lose the sign. Count a repeated answer once per question. "
             "These are bounds on fixed samples, without resampling.", "",
             "| M minus F | Nonzero weights | Disputed | Bounds in points | Extra agreements |",
             "| --- | ---: | ---: | --- | ---: |"]
    for k, label in (("first", "DeepSeek first"), ("repeated", "DeepSeek repeats"),
                     ("second", "GPT-6-luna"), ("reader_gap", "New reader minus repeats")):
        r = check[k]["foil"]
        lines.append(f"| {label} | {r['active']} | {r['disputed']} | "
                     f"{interval(r, 'free_disagreements')} | {r['release_to_zero']} |")
    return lines+[""]


def check_score_logs(logs: list, open_rows: list, mc_rows: list) -> dict:
    """Keep the main grids unchanged. Replay every verified replacement in a separate copy."""
    result = {}
    for split, source in enumerate((open_rows, mc_rows)):
        orders = 1 if split == 0 else 4
        expected = {(i, j) for i, block in enumerate(source[0][2:], 2) for j in range(len(block))}
        rows = json.loads(json.dumps(source))
        files = [f for f in logs if f[0] == split]
        if len(files) != len(expected) or {(f[1], f[2]) for f in files} != expected:
            raise ValueError("Incomplete or duplicate file audit")
        repaired = changed = 0
        for _, col, repeat, lines, distinct, nulls, numeric, entries in files:
            scores = [r[col][repeat] for r in rows]
            if (distinct != len(rows)*orders or lines < distinct or len(entries) > min(lines-distinct, numeric)
                    or numeric > sum(v.count(0) for v in scores) or nulls != sum(v.count(None) for v in scores)
                    or len({(k, i) for k, i, _ in entries}) != len(entries)):
                raise ValueError("Inconsistent terminal status counts")
            for k, i, replacement in entries:
                if (not 0 <= k < len(rows) or not 0 <= i < orders or scores[k][i] != 0
                        or type(replacement) not in (float, int) or replacement not in (0, 1, .5)
                        or (split and replacement == .5)):
                    raise ValueError("Invalid recovered score")
                scores[k][i] = replacement
                repaired += 1
                changed += int(replacement != 0)

        def paired(data: list) -> dict:
            def means(index: int) -> list[float]:
                groups = defaultdict(list)
                for row in data:
                    groups[row[1]].extend(v for v in pooled(row[index]) if v is not None)
                return [mean(percent(g) for g in groups.values()), percent(question(r[index]) for r in data)]

            full, base = means(10), means(20)
            return {"full": full, "base": base, "gap": [a-b for a, b in zip(full, base, strict=True)]}

        result[("open", "mc")[split]] = {
            "files": len(files), "lines": sum(f[3] for f in files), "records": sum(f[4] for f in files),
            "null": sum(f[5] for f in files), "numeric_failures": sum(f[6] for f in files),
            "recovered": repaired, "changed": changed, "archived": paired(source), "verified": paired(rows),
        }
    if len(logs) != sum(v["files"] for v in result.values()):
        raise ValueError("Unknown score file split")
    return result


def query_timings(rows: list) -> dict:
    """Measure observed successful queries, including time in the service but excluding judging."""
    def describe(values: list) -> dict:
        if not values:
            raise ValueError("Empty timing block")
        output = {"n": len(values)}
        for k, name in enumerate(("evidence", "query")):
            times = sorted(v[k] for v in values)
            n = len(times)
            output[name] = {"median": (times[n//2]+times[(n-1)//2])/2, "p95": times[(95*n-1)//100]}
        output["input"] = mean(1000*v[2]+v[3] for v in values)
        output["output"] = mean(1000*v[4]+v[5] for v in values)
        return output

    result = {}
    for study, data, count, cut in (("open", rows[:371], 5, 2), ("gallery", rows[371:], 2, 1)):
        if (not data or any(len(row) != count for row in data)
                or any(len(v) != 6 or not 0 <= v[0] <= v[1] or not isfinite(v[1])
                       or any(type(x) is not int or x < 0 for x in v[2:]) or max(v[3], v[5]) > 999
                       for row in data for v in row)):
            raise ValueError("Unexpected stage duration or token use")
        result[study] = {
            "runs": [describe([r[i] for r in data]) for i in range(count)],
            "base": describe([v for r in data for v in r[:cut]]),
            "full": describe([v for r in data for v in r[cut:]]),
        }
    return result


def archive_summary(retry: dict, durations: dict) -> list[str]:
    out = ["## Timing and retry sensitivity", "",
           "Times are observed seconds from query entry through answer, excluding indexing and grading. "
           "Gallery timings use the original mixed protocol.", "",
           "| Data | Run | Median assembly | Median query | 95th percentile query | Reader input | Reader output |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, labels in [("open", ["Base 1", "Base 2", "Full 1", "Full 2", "Full 3"]),
                        ("gallery", ["Base", "Full"])]:
        for label, record in zip(labels, durations[key]["runs"], strict=True):
            out.append(f"| {key} | {label} | {record['evidence']['median']:.2f} | "
                       f"{record['query']['median']:.2f} | {record['query']['p95']:.2f} | "
                       f"{record['input']:.0f} | {record['output']:.0f} |")
    check = retry["open"]
    return out + ["", f"Reinstating {check['recovered']} verified grades changes {check['changed']} scores. "
                  f"The full minus base macro J difference moves from {check['archived']['gap'][0]:+.2f} "
                  f"to {check['verified']['gap'][0]:+.2f} points.", ""]


def request_totals(entries: list) -> dict:
    """Only returned usage is observable. Work in failed HTTP sends is unknown."""
    sums = [0]*7
    for values in entries:
        if (len(values) != 7 or any(type(x) is not int or x < 0 for x in values)
                or max(values[3], values[5]) > 999):
            raise ValueError("Invalid usage totals")
        sums = [a+b for a, b in zip(sums, values, strict=True)]
    calls, attempts, pi, pr, ci, cr, retries = sums
    return {"calls": calls, "attempts_known": attempts, "input": 1000*pi+pr, "output": 1000*ci+cr,
            "prior_failures": retries}


def open_policies(rows: list, archive: list, fixed_rows: list) -> dict:
    """Primary test on every question, with joint imputations for identical input messages."""
    if not rows:
        raise ValueError("Empty policy panel")
    credits = {0: 0., .25: .5, .5: .5, .75: 1., 1: 1., None: 0.}
    readers, judges, scores, raw, cover, histories, cells = [], [], [], [], [], [], []
    for row, old, check in zip(rows, archive, fixed_rows, strict=True):
        h, cell, size, pool, missing, visible, arms, proposals = row
        if ([h, cell] != old[:2] or h != check[0] or (missing == 0) != check[8][0][1]
                or not (0 <= h < 8 and 0 <= cell < 12 and 0 <= size <= 12 and 1 <= pool <= 60
                        and 0 <= visible <= missing and visible <= pool)
                or len(arms) != 3 or len(proposals) != 2):
            raise ValueError("Unmatched base list, question or retrieval")
        histories.append(h)
        cells.append(cell)
        known = {}
        for i, arm in enumerate(arms):
            code, added, text, hits, mark, read, judge = arm
            if (not 0 <= text <= added <= 2 or not 0 <= hits <= min(added, visible)
                    or (added == 0) != (code == 0) or (not i and added != 0)
                    or (mark is not None and (type(mark) not in (int, float) or mark not in credits))
                    or read[0] != 1 or judge[0] not in (0, 1) or (mark is not None and not judge[0])):
                raise ValueError("Invalid reader condition")
            if code in known:
                if known[code] != arm:
                    raise ValueError("Identical inputs cannot have independent outcomes")
            else:
                if code != len(known):
                    raise ValueError("Noncanonical condition code")
                known[code] = arm
                readers.append(read)
                judges.append(judge)
            if i:
                ok, count, match, fallback, metadata = proposals[i-1]
                if (any(type(v) is not bool for v in [ok, match, fallback])
                        or (i == 1 and not match) or (not ok and count) or (not match and (count or fallback))
                        or not added <= count <= pool or metadata[0] != int(i == 2)+match+fallback):
                    raise ValueError("Invalid choice or request history")
        raw.append([a[4] for a in arms])
        scores.append([credits[a[4]] for a in arms])
        cover.append([int(missing == a[3]) for a in arms])
    n = len(rows)
    names = ("base", "direct", "locator")
    arms = {}
    for a, name in enumerate(names):
        obs = [row[6][a] for row in rows]
        counts = Counter(o[1] for o in obs)
        data = {"J": percent(s[a] for s in scores), "missing": sum(x[a] is None for x in raw),
                "coverage": sum(s[a] for s in cover), "zero_one_two": [counts[i] for i in range(3)],
                "images": sum(o[1] for o in obs), "turns": sum(o[2] for o in obs),
                "new_targets": sum(o[3] for o in obs), "reader": request_totals([o[5] for o in obs]),
                "judge": request_totals([o[6] for o in obs])}
        if a:
            choices = [r[7][a-1] for r in rows]
            data.update({"failed": sum(not c[0] for c in choices), "matches": sum(c[1] for c in choices),
                         "matched": sum(c[2] for c in choices), "fallback": sum(c[3] for c in choices),
                         "selector": request_totals([c[4] for c in choices]),
                         "vs_base": difference([s[a]-s[0] for s in scores], 10000, histories, seed=20261230)})
        arms[name] = data
    gaps = [s[2]-s[1] for s in scores]
    complete = [d for d, x in zip(gaps, raw, strict=True) if None not in x[1:]]
    lower, upper = sum(gaps), sum(gaps)
    for r, x in zip(rows, raw, strict=True):
        if r[6][2][0] != r[6][1][0]:
            lower -= x[1] is None
            upper += x[2] is None

    def subset(ids: list[int]) -> dict:
        if not ids:
            return {"n": 0, "delta": None}
        return {"n": len(ids), "delta": percent(gaps[i] for i in ids),
                "coverage": [sum(cover[i][a] for i in ids) for a in range(3)],
                "J": [percent(scores[i][a] for i in ids) for a in range(3)]}

    same = [i for i, r in enumerate(rows) if r[6][1][1] == r[6][2][1]]
    shared = [r[6][1][0] == r[6][2][0] for r in rows]
    crossed = [[sum(r[6][1][1] == d and r[6][2][1] == loc for r in rows)
                for loc in range(3)] for d in range(3)]
    return {
        "n": n, "arms": arms, "trigger_matrix": crossed, "shared": sum(shared),
        "locator_minus_direct": difference(gaps, 10000, histories, seed=20261230),
        "delivery": difference([x[2]-x[1] for x in cover], 10000, histories, seed=20261230),
        "complete": {"n": len(complete), "delta": percent(complete) if complete else None},
        "bounds": [100*lower/n, 100*upper/n], "distinct_reader": request_totals(readers),
        "distinct_judge": request_totals(judges), "same_count": subset(same),
        "same_count_changed": subset([i for i in same if not shared[i]]),
        "cells": [subset([i for i, c in enumerate(cells) if c == cell]) for cell in range(12)],
        "history": [subset([i for i, h in enumerate(histories) if h == k]) for k in range(8)],
        "base_incomplete": subset([i for i, r in enumerate(rows) if r[4]]),
        "base_complete": subset([i for i, r in enumerate(rows) if not r[4]]),
        "different": subset([i for i, v in enumerate(shared) if not v]),
        "by_coverage": {str(d): subset([i for i, c in enumerate(cover) if c[2]-c[1] == d])
                        for d in (-1, 0, 1)},
    }


def open_policy_summary(study: dict) -> list[str]:
    out = ["## Independent selection on all open MemEye questions", "",
           "| Policy | Added 0 / 1 / 2 | Images added | Complete lists | J | Selector input tokens | Reader input tokens |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for label in ("base", "direct", "locator"):
        arm = study["arms"][label]
        choices = " / ".join(map(str, arm["zero_one_two"]))
        out.append(f"| {label} | {choices} | {arm['images']} | {arm['coverage']} | {arm['J']:.2f} | "
                   f"{arm.get('selector', {}).get('input', 0)} | {arm['reader']['input']} |")
    est = study["locator_minus_direct"]
    return out + ["", f"Locator minus Direct on {study['n']} questions gives a J difference of "
                  f"{est['delta']:+.2f} {interval(est)} (paired 95%). "
                  f"The two policies share {study['shared']} reader inputs. "
                  "Per-arm token totals count shared requests in each applicable arm. "
                  "See distinct_reader for actual usage across all arms.", ""]


def replay_macro(data: list, draws: int = 10000) -> dict:
    """Each row is a whole question with both conditions averaged over the same orders."""
    if draws < 80 or draws % 80 or not data:
        raise ValueError("Incomplete stratified resampling")
    cells = [[] for _ in range(12)]
    for row in data:
        if not 0 <= row[1] < 12:
            raise ValueError("Invalid paired cell")
        cells[row[1]].append(row)
    if not all(cells):
        raise ValueError("Missing paired cell")

    def summarize(rows: list) -> dict:
        if not rows:
            return {"n": 0}
        a, b = [percent(r[i] for r in rows) for i in (3, 4)]
        return {"n": len(rows), "base": a, "full": b, "delta": b-a,
                "histories": len({r[0] for r in rows})}

    def retain(remaining: Callable[[tuple], bool]) -> dict:
        """Preserve all twelve weights. Return bounds if a cell empties."""
        vals = [[v[4]-v[3] for v in cell if remaining(v)] for cell in cells]
        effect = sum(mean(v) for v in vals if v)
        empty = [i for i, v in enumerate(vals) if not v]
        return {"n": sum(len(v) for v in vals), "empty": empty,
                "delta": None if empty else effect*100/12,
                "bounds": [(effect+s*len(empty))*100/12 for s in (-1, 1)]}

    summaries = [summarize(group) for group in cells]
    groups = sorted({r[0] for r in data})
    if not 1 <= len(groups) <= 8:
        raise ValueError("Unexpected number of histories")
    samples = [[r[4]-r[3] for r in cell] for cell in cells]
    weighted = [sum(sum(v[4]-v[3] for v in group if v[0] == h)/len(group)
                    for group in cells) for h in groups]
    obs = sum(weighted)
    flips = sum(abs(sum(s*w for s, w in zip(signs, weighted, strict=True))) >= abs(obs)-1e-9
                for signs in product((-1, 1), repeat=len(groups)))
    rng = Random(20261230)
    boot = sorted(100/12*sum(sum(rng.choices(v, k=len(v)))/len(v) for v in samples)
                  for _ in range(draws))
    question_effect = difference([r[4]-r[3] for r in data], draws=10000,
                                 histories=[r[0] for r in data], seed=20261230)
    return {
        "n": len(data), "cells": summaries,
        "base": mean(v["base"] for v in summaries), "full": mean(v["full"] for v in summaries),
        "delta": obs*100/12, "ci_97_5": [boot[draws//80], boot[-1-draws//80]],
        "flip_p": flips/(2**len(groups)),
        "drop_history": [retain(lambda r, h=h: r[0] != h) for h in groups],
        "drop_later_duplicates": retain(lambda r: not r[2]),
        "complete_pairs": retain(lambda r: r[5]),
        "extremes": [100/12*sum(mean(r[i] for r in cell) for cell in cells) for i in (6, 7)],
        "by_question": {**summarize(data), **question_effect},
        "by_history": [summarize([r for r in data if r[0] == h]) for h in groups],
    }


def replay_split(rows: list, archive: list, multiple: bool) -> dict:
    """Verify message sharing, redo the grade mapping and keep all four rotations together."""
    bands = {0: 0., 1: 1.} if multiple else {0: 0., .25: .5, .5: .5, .75: 1., 1: 1.}
    data, readers, judges = [], [], []
    changes = {k: [] for k in ("unchanged", "changed", "original", "detail_only")}
    totals = [0, 0, 0]
    assigned = [[], []]
    valid = 0
    for (h, cell, later, orders), old in zip(rows, archive, strict=True):
        if ([h, cell] != old[:2] or type(later) is not bool or type(h) is not int or type(cell) is not int
                or not 0 <= h < 8 or len(orders) != (4 if multiple else 1)):
            raise ValueError("Unpaired question or incomplete rotations")
        estimates = []
        for part in orders:
            add, zoom, raised, *requests = part
            if (any(type(x) is not int or not 0 <= x <= 2 for x in part[:3])
                    or len(requests) != (2 if any(part[:3]) else 1)):
                raise ValueError("Unexpected shared request")
            totals = [a+b for a, b in zip(totals, part[:3], strict=True)]
            for raw, reader, judge in requests:
                if ((raw is not None and (type(raw) not in (int, float) or raw not in bands))
                        or reader[0] != 1 or not 0 <= reader[-1] <= 1 or not 0 <= judge[-1] <= 1
                        or judge[0] not in (0, 1) or (multiple and any(judge))
                        or (raw is not None and not multiple and not judge[0])):
                    raise ValueError("Invalid paired grade or usage")
                readers.append(reader)
                judges.append(judge)
            a, b = requests[0], requests[-1]
            for j, req in enumerate([a, b]):
                assigned[j].append(req[1])
            u, v = bands.get(a[0], 0.), bands.get(b[0], 0.)
            complete = a[0] is not None and b[0] is not None
            valid += complete
            # A failed shared request has zero contrast under every common imputation.
            lo = hi = v-u
            if len(requests) == 2:
                lo -= int(a[0] is None)
                hi += int(b[0] is None)
                changes["changed"].append(v-u)
                changes["original" if add else "detail_only"].append(v-u)
            else:
                changes["unchanged"].append(v-u)
            estimates.append((u, v, complete, lo, hi))
        cols = list(zip(*estimates, strict=True))
        data.append((h, cell, later, mean(cols[0]), mean(cols[1]), all(cols[2]), mean(cols[3]), mean(cols[4])))
    return {
        **replay_macro(data), "valid_order_pairs": valid, "changes": totals,
        "conditional": {key: {"orders": len(v), "delta": percent(v) if v else None}
                        for key, v in changes.items()},
        "distinct_reader": request_totals(readers), "distinct_judge": request_totals(judges),
        "reader_per_arm": [request_totals(v) for v in assigned],
    }


def paired_backbone(study: list, opened: list, choices: list) -> dict:
    out = {}
    for k, (label, rows, old, n) in enumerate((
        ("open", study[:len(opened)], opened, 612), ("mc", study[len(opened):], choices, 2434),
    )):
        result = replay_split(rows, old, bool(k))
        if (result["distinct_reader"]["calls"] != n or len(rows) != 371
                or result["drop_later_duplicates"]["n"] != 369):
            raise ValueError("Changed frozen panel")
        out[label] = result
    return out


def replay_summary(study: dict) -> list[str]:
    out = ["## GPT-6-luna on paired, frozen inputs", "",
           "| Measure | Questions | Base | Full | Gap | 97.5% interval | History flip | Equal-question gap |",
           "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |"]
    for k, name in (("mc", "Choice EM"), ("open", "Open J")):
        r = study[k]
        out.append(f"| {name} | {r['n']} | {r['base']:.2f} | {r['full']:.2f} | "
                   f"{r['delta']:+.2f} | {interval(r, 'ci_97_5')} | {r['flip_p']:.4f} | "
                   f"{r['by_question']['delta']:+.2f} |")
    return out + ["", "Fresh readings of both arms, with equal weights for the 12 cells in the main comparison. "
                  "Resample questions within cell, retaining all order pairs. The last column gives equal "
                  "weight to each question. The full scores here are separate from the three archived runs.", ""]


def reanalyze(tables: dict[str, list]) -> dict[str, Any]:
    if {k: len(v) for k, v in tables.items()} != FIELDS:
        raise ValueError("Unexpected row counts")
    for a, b in zip(tables["mc"], tables["legacy"], strict=True):
        if a[0] != b[0] or a[20][0] != b[2][0] or a[10] != [z[0] for z in b[3:]]:
            raise ValueError("Archived order scores disagree")
    natural_answers = link_answers(tables["answer_ids"], tables["natural"], tables["natural_repeat"], tables["views"])
    return {
        "grade_stress": stress_test(natural_answers, tables["review_grades"]),
        "review_grades": paired_grades(
            natural_answers,
            tables["review_grades"], [r[0] for r in tables["natural"]]),
        "paired_backbone": paired_backbone(tables["paired_backbone"], tables["open"], tables["mc"]),
        "open_policies": open_policies(tables["open_policies"], tables["open"], tables["fixed"]),
        "answer_ids": answer_identity(tables["answer_ids"], tables["natural"], tables["natural_repeat"], tables["views"]),
        "score_logs": check_score_logs(tables["score_logs"], tables["open"], tables["mc"]),
        "timings": query_timings(tables["timings"]),
        "delivery_path": delivery_path(tables),
        "delivery_interventions": delivery_interventions(tables),
        "completion_credit": {part: completion_credit(tables, part == "mc") for part in ("open", "mc")},
        "support": evidence_support(tables["support"]),
        "views": view_transfer(tables["views"], tables["natural"], tables["natural_repeat"]),
        "open": grid(tables["open"]), "mc": grid(tables["mc"]),
        "navigation": navigation(tables["mc"], tables["mc_reference"], tables["navigation"]),
        "shortcuts": shortcuts(tables["shortcuts"], tables["mc"], tables["mc_reference"], tables["navigation"]),
        "mc_revision": release_bounds(tables["mc"], tables["mc_reference"]),
        "judges": judges(tables["judges"]), "gallery": gallery(tables["gallery"]),
        "gallery_format": gallery_format(tables["gallery_format"], tables["gallery"]),
        "gallery_direct": gallery_direct(tables["gallery_direct"], tables["gallery"], tables["gallery_format"]),
        "lens": lens(tables["lens"]), "fixed": fixed(tables["fixed"]),
        "legacy": legacy(tables["legacy"]), "controlled": controlled(tables["controlled"]),
        "memeye": crossed(tables["memeye"]),
        "memeye_removal": removal(tables["memeye_removal"], tables["memeye"]),
        "memeye_choice": policy_pair(tables["memeye"], tables["memeye_removal"]),
        "phrasing": phrasing(tables["phrasing"]),
        "open_cap": archive_cap(tables["open_cap"], False),
        "mc_cap": archive_cap(tables["mc_cap"], True),
        "open_reach": reach(tables["open_reach"], tables["open_cap"], False),
        "mc_reach": reach(tables["mc_reach"], tables["mc_cap"], True),
        "open_repeat": repeats(tables["open_repeat"], tables["open_cap"], tables["open_reach"], False),
        "mc_repeat": repeats(tables["mc_repeat"], tables["mc_cap"], tables["mc_reach"], True),
        "allocation": allocation_checks(tables), "rank_allocation": rank_allocation(tables),
        "open_slots": slot_summary(tables["open_slots"], tables["open_cap"], tables["open_reach"], False),
        "mc_slots": slot_summary(tables["mc_slots"], tables["mc_cap"], tables["mc_reach"], True),
        "open_fill": fill_summary(tables["open_fill"], tables["open_cap"], False),
        "mc_fill": fill_summary(tables["mc_fill"], tables["mc_cap"], True),
        "omission_design": check_omissions(tables["omission_design"], tables["open_policies"], tables["natural"]),
        "natural": natural(tables["natural"]),
        "contexts": context_study(tables["contexts"], tables["attribution"], tables["memeye_removal"],
                                  tables["omission_design"]),
        "alternatives": {
            **alternative_scores(tables["alternatives"], tables["omission_design"], tables["natural"]),
            "shared": shared_reads(tables["alternatives"], tables["natural"], tables["natural_repeat"]),
        },
        "natural_repeat": natural_repeats(tables["natural_repeat"], tables["natural"]),
        "attribution": attribution(tables["attribution"], tables["memeye_removal"], tables["memeye"], tables["fixed"]),
        "proximity": proximity(tables["proximity"], tables),
        "lens_judges": lens_judges(tables["lens_judges"], tables["lens"], tables["lens_reach"]),
        "surface": surface(tables["surface"], tables["gallery_format"], tables["gallery"]),
        "semantic": semantic(tables["semantic"], tables["gallery"]),
        "lens_literal": lens_literal(tables["lens_literal"], tables["lens_judges"], tables["lens"]),
        "lens_reach": lens_reach(tables["lens_reach"], tables["lens"]),
        "gallery_reach": gallery_reach(tables["gallery_reach"], tables["gallery"]),
        "menus": menus(tables["fixed"], tables["controlled"]),
        "extension": extension(tables["extension"], tables["importance"], tables["natural"]),
        "importance": importance(tables["importance"], tables["natural"]),
        "macro": {f"{split}_{label}": macro_audit(tables[split], second)
                  for split in ("open", "mc") for label, second in (("primary", False), ("second", True))},
    }


def validate(folder: Path) -> None:
    """Detect accidental modifications. The checksums have no external trust anchor."""
    names = {"outcomes.json", "README.md", "reproduce.py", "diagnose.py", "intervene.py"}
    for line in (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        if name not in names or sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected package entry or checksum")
        names.remove(name)
    if names:
        raise ValueError("Missing package checksums")


def interval(est: dict, key: str = "ci") -> str:
    """Ordinary intervals, adjusted intervals and simultaneous bands use different fields."""
    low, high = est[key]
    if not low <= high or not all(isfinite(v) for v in (low, high)):
        raise ValueError("Invalid uncertainty interval")
    return f"[{low:.2f}, {high:.2f}]"


def slot_scorecard_rows(report: dict) -> list[tuple[str, list[float]]]:
    """Use question-weighted MemEye rates and the two other studies' own denominators."""
    rows = []
    for split, title in (("open", "MemEye open"), ("mc", "MemEye choice")):
        r = report[split + "_slots"]["percent"]
        vals = [r[key] for key in ("observed", "same_count", "two_slots", "choice_gap", "count_gap")]
        rows.append((title, vals))
    gallery = report["gallery_reach"]["all"]
    lens = report["lens_reach"]["sets"]["primary"]
    for title, counts, n in (("Mem-Gallery", gallery["counts"], gallery["n"]), ("MEMLENS 32K", lens, lens["n"])):
        cells = [counts[k] for k in ("observed", "at_count", "previews", "choice", "slots")]
        if type(n) is not int or n <= 0 or any(type(v) is not int or not 0 <= v <= n for v in cells):
            raise ValueError("Invalid count or sample size")
        rows.append((title, [100 * v / n for v in cells]))
    for _, (observed, at_count, previews, choice, extra) in rows:
        if not (0 <= observed <= at_count <= previews <= 100 and choice >= 0 and extra >= 0
                and abs(at_count - observed - choice) < 1e-7 and abs(previews - at_count - extra) < 1e-7):
            raise ValueError("Inconsistent fixed-count and two-slot ceilings")
    return rows


def comparison_summary(report: dict) -> list[str]:
    """Give the study arms only. Prior scores must be read from the cited sources."""
    mc = report["mc"]["systems"]
    gallery = report["gallery_direct"]["all"]
    grades = [data["all"] for data in report["lens_judges"]["judges"].values()]
    if not grades or {g["n"] for g in grades} != {report["lens"]["full_minus_calibrated"]["units"]}:
        raise ValueError("All judges must use the full MEMLENS question set")
    n = grades[0]["n"]
    if (type(n) is not int or n <= 0 or any(len(g["credits"]) != 3 or any(
            type(x) is not int or not 0 <= x <= n for x in g["credits"]) for g in grades)):
        raise ValueError("Expected integer credits on the full question set")

    def span(arm: int) -> str:
        values = [100 * g["credits"][arm] / n for g in grades]
        return f"{min(values):.2f} to {max(values):.2f}"

    return [
        "",
        "## Scores from this study (Table 2)",
        "",
        "Check the prior column against the papers in Appendix M.1. "
        "The MemEye release and readers differ. MEMLENS ranges cover substitute judges only.",
        "",
        "| Benchmark and metric | Base | InfiniSense |",
        "| --- | ---: | ---: |",
        f"| MemEye DeepSeek macro EM | {mc['base']['macro']:.2f} | {mc['primary/InfiniSense']['macro']:.2f} |",
        f"| MemEye GPT-6-luna macro EM | unavailable | {mc['second/InfiniSense']['macro']:.2f} |",
        f"| Paired replay EM | {report['paired_backbone']['mc']['base']:.2f} | "
        f"{report['paired_backbone']['mc']['full']:.2f} |",
        f"| Mem-Gallery direct EM | {gallery['base']['em']:.2f} | {gallery['full']['em']:.2f} |",
        f"| MEMLENS 32K accuracy | {span(1)} | {span(0)} |",
    ]


def scorecard(report: dict) -> str:
    """Render the paper's main quantities from unrounded outputs, without a reference answer file."""
    out = [
        "# InfiniSense numerical checks",
        "",
        "Read percentages as scores or delivery rates and differences as points. "
        "Each contrast uses its own inputs. Question sets overlap. "
        "The JSON report retains full precision and additional checks.",
        "",
        *path_summary(report["delivery_path"]),
        *completion_summary(report["completion_credit"]),
        *open_policy_summary(report["open_policies"]),
        *replay_summary(report["paired_backbone"]),
        *view_summary(report["views"]),
        *alternative_summary(report["alternatives"]),
        *delivery_summary(report["delivery_interventions"]),
        *context_summary(report["contexts"]),
        *support_summary(report["support"]),
        *grader_summary(report["review_grades"]),
        *stress_summary(report["grade_stress"]),
        *archive_summary(report["score_logs"], report["timings"]),
        "## Answer changes on MemEye (Figure 3)",
        "",
        "| Change | Unit | Count | J difference | Paired 95% interval |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    fixed = report["fixed"]
    for label, unit, measure in (
        ("Equal-count Locator minus base", "question", fixed["arms"]["base"]["locator_minus"]),
        ("Paired view minus omission", "pair", report["memeye_removal"]["matched_minus_omitted"]),
        ("Paired view minus third image", "pair", report["memeye_removal"]["matched_minus_third"]),
        ("Missed view minus alternative (first)", "question", report["natural"]["primary"]),
        ("Missed view minus omission (first)", "question", report["natural"]["matched_minus_omitted"]),
        ("Missed view minus alternative (repeat)", "question", report["natural_repeat"]["matched_vs_foil"]["change"]),
        ("Missed view minus omission (repeat)", "question", report["natural_repeat"]["matched_vs_omitted"]["change"]),
    ):
        out.append(f"| {label} | {unit} | {measure['units']} | {measure['delta']:+.2f} | {interval(measure)} |")
    replay = fixed["replay"]
    if len({r[0] for r in replay}) != 1:
        raise ValueError("No common base for the replays")
    out.extend([
        "",
        f"All clues reach the reader on {replay[0][0]} base questions. "
        "The three equal-count replays give " + ", ".join(str(r[2]) for r in replay) + ". "
        "Only the first replay supplies the new answers for the first row.",
        "",
        "## Was the distinguishing view absent? (Appendix U.4)",
        "",
        "| Target in the base | Questions | Net credit | Within group | All questions |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    parts = report["attribution"]["omission"]
    for status, name in (("base", "Present"), ("absent", "Absent"), ("all", "All")):
        v = parts[status]
        out.append(f"| {name} | {v['questions']} | {v['credit']:.1f} | "
                   f"{v['conditional']:.2f} | {v['contribution']:.2f} |")
    out.extend([
        "",
        f"The final column divides each signed credit total by {parts['all']['questions']} and multiplies by 100. "
        "This splits the constructed contrast. It does not estimate a gain on actual lists.",
        "",
        "## Main system results (Table 1)",
        "",
        "Each of the twelve cells has equal weight. EM averages across option orders. J uses the rubric.",
        "",
        "| System | DeepSeek EM | DeepSeek J | Second EM | Second J |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    columns = [(arm, split) for arm in ("primary", "second") for split in ("mc", "open")]
    for name in SYSTEMS:
        if name == "InfiniSense":
            base = [report[split]["systems"]["base"]["macro"] for split in ("mc", "open")]
            out.append(f"| Calibrated base | {base[0]:.1f} | {base[1]:.1f} | — | — |")
        values = [report[split]["systems"][f"{arm}/{name}"]["macro"] for arm, split in columns]
        out.append(f"| {name} | " + " | ".join(f"{v:.1f}" for v in values) + " |")
    for key, label in (("base", "Base"), ("full", "Full")):
        em, credit = [report["paired_backbone"][split][key] for split in ("mc", "open")]
        out.append(f"| {label} (replay) | — | — | {em:.1f} | {credit:.1f} |")
    out.extend([
        "",
        "The second backbone is GPT-6-luna. The following bands compare the full system to the "
        "highest-scoring external baseline, simultaneous within each column (Appendix X).",
        "",
        "| Backbone | Metric | Comparator | Difference | Joint 95% band |",
        "| --- | --- | --- | ---: | ---: |",
    ])
    for arm, split in columns:
        comparisons = report["macro"][f"{split}_{arm}"]["comparisons"]
        top = min(SYSTEMS[:-1], key=lambda name: comparisons[name]["delta"])
        gap = comparisons[top]
        metric = "J" if split == "open" else "EM"
        out.append(f"| {arm} | {metric} | {top} | {gap['delta']:+.2f} | {interval(gap, 'joint')} |")
    release = report["mc_revision"]
    out.extend([
        "",
        "## MemEye multiple-choice release sensitivity",
        "",
        f"Keep responses on {release['unchanged']} identical questions, counting failures as zero. "
        f"All {release['changed']} revised questions receive either zero or full credit in the earlier "
        f"release. Of these, {release['reassigned']} changed cell. The ranges are logical bounds "
        "conditional on the fixed responses. They do not predict a rerun.",
        "",
        "| Backbone | Current EM per question | Earlier macro range | Earlier range per question |",
        "| --- | ---: | ---: | ---: |",
    ])
    for key, name in (("primary", "DeepSeek"), ("second", "GPT-6-luna")):
        current = report["mc"]["systems"][key+"/InfiniSense"]["question_mean"]
        bounds = release[key]
        out.append(f"| {name} | {current:.2f} | {interval(bounds, 'macro')} | {interval(bounds, 'questions')} |")
    out.extend(navigation_summary(report["navigation"]))
    out.extend(shortcut_summary(report["shortcuts"]))
    out.extend(comparison_summary(report))
    out.extend([
        "",
        "## Mem-Gallery earlier mixed scores (appendix)",
        "",
        "| System | All | VS | Non-VS |",
        "| --- | ---: | ---: | ---: |",
    ])
    for key, record in report["gallery"]["systems"].items():
        label = {"full": "InfiniSense", "base": "Calibrated base"}.get(key, key)
        out.append(f"| {label} | {record['all']:.1f} | {record['VS']:.1f} | {record['other']:.1f} |")
    out.extend(format_summary(report["gallery_format"]))
    out.extend(direct_summary(report["gallery_direct"]))
    lens_case = report["lens"]
    total = lens_case["full_minus_calibrated"]["units"]
    full, earlier, base, _ = lens_case["correct"]
    if total != lens_case["full_minus_earlier"]["units"] or total <= 0 or not all(
        0 <= c <= total and int(c) == c for c in (full, earlier, base)
    ):
        raise ValueError("Inconsistent MemLens denominators or correct counts")
    out.extend([
        "",
        "## MemLens 32K scores",
        "",
        "This comparison uses a separate judgment rubric and only variants of the same system.",
        "",
        "| System | Correct | Questions | Score |",
        "| --- | ---: | ---: | ---: |",
    ])
    for label, count in (("InfiniSense", full), ("Calibrated base", base), ("Earlier version", earlier)):
        out.append(f"| {label} | {count:.0f} | {total} | {100*count/total:.2f} |")
    out.extend(judge_summary(report["lens_judges"]))
    out.extend(checks_summary(report))
    out.extend([
        "",
        "## Full system minus calibrated base",
        "",
        "These differences weight questions equally. The model can add images and crops.",
        "",
        "| Task | Questions | Difference | Question 95% interval |",
        "| --- | ---: | ---: | ---: |",
    ])
    for label, v in (
        ("MemEye choice", report["mc"]["full_minus"]["base"]),
        ("MemEye open", report["open"]["full_minus"]["base"]),
        ("Mem-Gallery", report["gallery"]["full_minus_base"]),
        ("MemLens 32K", lens_case["full_minus_calibrated"]),
    ):
        out.append(f"| {label} | {v['units']} | {v['delta']:+.2f} | {interval(v)} |")
    out.extend([
        "",
        "## How many additions are needed (Table 3)",
        "",
        "Sent and the two preview ceilings are complete coverage (%). Choice and count are consecutive "
        "gaps in points, computed before rounding. k preserves the number sent on each trace.",
        "",
        "| Benchmark | Sent | Best at k | Best up to two | Choice | Count |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, vals in slot_scorecard_rows(report):
        out.append("| " + label + " | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    out.extend([
        "",
        "## Count minus choice on MemEye (Table 3 sensitivity)",
        "",
        "Each contrast uses the same histories for both gaps. Ranges show the smallest and largest observed differences.",
        "",
        "| Format | Question weights | Equal histories | Omit one history | Individual histories | Choice larger |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for title, key in (("Open", "open_slots"), ("Choice", "mc_slots")):
        item = report[key]["count_minus_choice"]
        out.append(f"| {title} | {item['delta']:+.2f} | {item['equal']:+.2f} | {interval(item, 'omit')} | "
                   f"{interval(item, 'within')} | {item['choice_larger']}/{item['histories']} |")
    out.extend(allocation_summary(report["allocation"]))
    out.extend(rank_summary(report["rank_allocation"]))
    out.extend([
        "",
        "## Complete delivery on MemEye (Figure 4 and appendix)",
        "",
        "The first two rows are recorded. The others give upper bounds with up to two additions.",
        "",
        "| Pool | Open | Choice |",
        "| --- | ---: | ---: |",
    ])
    for name, field in (
        ("Base", "base"), ("Delivered", "observed"), ("Matches", "matched_2"),
        ("Previews", "previews_2"), ("Retrieved sessions", "sessions_2"), ("History", "history_2"),
    ):
        values = [report[split+"_reach"]["id"]["percent"][field] for split in ("open", "mc")]
        out.append(f"| {name} | {values[0]:.2f} | {values[1]:.2f} |")
    coverage = report["open_reach"]["id"]["percent"]
    levels = [coverage[key] for key in ("observed", "matched_2", "previews_2", "sessions_2", "history_2")]
    out.extend(["", "Figure 4, successive gains after observed delivery (points) "
                + ", ".join(f"{b - a:+.2f}" for a, b in zip(levels, levels[1:])) + "."])
    out.extend([
        "",
        "## Delivery with and without unused slots (Table 4)",
        "",
        "Rank and Pool use the same addition budget. Uniform and Nearby use extra slots. Target definitions "
        "differ across tasks. The final column divides "
        "targets added by the number of images added by the rank and distance rule.",
        "",
        "| Task | Questions | Sent | Rank | Pool | Uniform | Nearby | Added images | Target share (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tag, label in (("memeye", "MemEye open"), ("gallery", "Mem-Gallery"), ("lens", "MemLens 32K")):
        v = report["proximity"][tag]
        values = v["coverage"]
        rank = report["rank_allocation"]["open" if tag == "memeye" else tag]["rates"]
        out.append(f"| {label} | {v['questions']:,} | {values['observed']:.2f} | {rank['fixed']:.2f} | "
                   f"{rank['pooled']:.2f} | {values['uniform']:.2f} | {values['near']:.2f} | "
                   f"{v['total_added']:,} | {v['new_clue_pct']['near']:.2f} |")
    out.extend([
        "",
        "## Restoring or exchanging one view (Table 5)",
        "",
        "All rows use MemEye J. The first resamples pairs and retains the original 97.5% "
        "adjusted interval. The other rows resample questions and give 95% intervals. "
        "Other denotes the competing view in a pair, a same-session alternative on a miss, "
        "or the within-question average over all eligible alternatives in the final batch.",
        "",
        "| Context | Units | Clue | Other | Empty | Clue minus empty | Interval |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    case = report["memeye_removal"]
    matched, crossed = case["matched_minus_omitted"], case["omitted_minus_crossed"]
    if matched["right"] != crossed["left"] or matched["units"] != crossed["units"]:
        raise ValueError("Inconsistent omission scores")
    natural = report["natural"]
    scores, misses, primary = natural["scores"], natural["matched_minus_omitted"], natural["primary"]
    repeats = report["natural_repeat"]
    draws = repeats["arms"]
    repeated = repeats["matched_vs_omitted"]["change"]
    final = report["alternatives"]["scores"]
    again = report["alternatives"]["matched_omitted"]
    out.extend([
        f"| Pairs | {matched['units']} | {matched['left']:.2f} | {crossed['right']:.2f} | "
        f"{matched['right']:.2f} | {matched['delta']:+.2f} | {interval(matched, 'ci_97_5')} |",
        f"| Actual misses | {misses['units']} | {scores['matched']:.2f} | {scores['foil']:.2f} | "
        f"{scores['omitted']:.2f} | {misses['delta']:+.2f} | {interval(misses)} |",
        f"| Misses, repeat | {repeats['questions']} | {draws['matched']['J']:.2f} | {draws['foil']['J']:.2f} | "
        f"{draws['omitted']['J']:.2f} | {repeated['delta']:+.2f} | {interval(repeated)} |",
        f"| Misses, all alternatives | {again['units']} | {final['matched']:.2f} | {final['mean']:.2f} | "
        f"{final['omitted']:.2f} | {again['delta']:+.2f} | {interval(again)} |",
        "",
        f"For the first draw the primary contrast is Match minus Other, {primary['delta']:+.2f} "
        f"points with a 95% interval of {interval(primary)}.",
        "",
    ])
    for label, before in (("omitted", "Omission"), ("foil", "Alternative view")):
        cells = natural[label + "_to_matched"]
        contrast = primary if label == "foil" else misses
        if (len(cells) != 3 or any(len(row) != 3 for row in cells)
                or any(type(v) is not int or v < 0 for row in cells for v in row)
                or sum(sum(row) for row in cells) != contrast["units"]):
            raise ValueError("Inconsistent credit transition totals")
        change = sum((j-i)*v for i, row in enumerate(cells) for j, v in enumerate(row))
        if abs(50*change/contrast["units"] - contrast["delta"]) > 1e-7:
            raise ValueError("Credit transitions disagree with reported change")
        out.extend([f"### {before} to matched view on actual misses", "",
                    "| Starting credit | End at 0 | End at 0.5 | End at 1 |",
                    "| --- | ---: | ---: | ---: |"])
        for start, (zero, half, full) in zip(("0", "0.5", "1"), cells, strict=True):
            out.append(f"| {start} | {zero} | {half} | {full} |")
        out.append("")
    repeated = report["natural_repeat"]
    out.extend([
        "### Three new draws per condition on the same questions", "",
        "Do not combine these answers with the original transitions above. Across compares two different "
        "inputs. Within compares repeated draws of each input. Excess subtracts within from across.", "",
        "| Contrast | Across | Within | Excess | 95% interval | Mean J change | 95% interval |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, label in (("omitted", "Missing view vs omission"), ("foil", "Missing view vs alternative")):
        panel = repeated["matched_vs_" + key]
        between, within, excess, change = (panel[k] for k in ("between", "within", "excess", "change"))
        if (repeated["questions"] != misses["units"] or repeated["draws"] != 3
                or abs(between["delta"]-within["delta"]-excess["delta"]) > 1e-7):
            raise ValueError("Inconsistent repeat counts or disagreement decomposition")
        out.append(f"| {label} | {between['delta']:.2f} | {within['delta']:.2f} | "
                   f"{excess['delta']:+.2f} | {interval(excess)} | {change['delta']:+.2f} | {interval(change)} |")
    out.append("")
    out.extend([
        "These checks start at numerical outcomes. Use the README for row definitions, "
        "missingness, group dependence and exclusions. This package cannot validate individual "
        "judgments, rerun hosted inference, measure latency or reconstruct the search index.",
    ])
    return "\n".join(out)+"\n"


def write_reports(report: dict, output: Path, summary: Path | None = None) -> None:
    """Render both views before creating new files. Never replace an input or previous report."""
    paths = [output] if summary is None else [output, summary]
    if len({p.resolve() for p in paths}) != len(paths) or any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("Choose distinct new report filenames")
    if any(not p.parent.is_dir() for p in paths):
        raise FileNotFoundError("Choose an existing output directory")
    files = {output: json.dumps(report, indent=2, allow_nan=False)+"\n"}
    if summary is not None:
        files[summary] = scorecard(report)
    for path, text in files.items():
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New JSON report file")
    parser.add_argument("--summary", type=Path, help="Also write a new Markdown scorecard")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    validate(folder)
    tables = json.loads((folder / "outcomes.json").read_text(encoding="ascii"))
    report = reanalyze(tables)
    write_reports(report, args.output, args.summary)


if __name__ == "__main__":
    main()
