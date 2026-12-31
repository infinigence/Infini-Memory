"""Audit local InfiniSense evaluations without calling a model or exporting private records."""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path, PurePosixPath, PureWindowsPath
from statistics import mean
from typing import Any

from multimodal_memory.evaluation.artifacts import digest
from multimodal_memory.evaluation.datasets import mem_gallery, memeye, memlens
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.evaluation.rescore import read_rescored
from multimodal_memory.models import Observation
from multimodal_memory.runtime.config import Settings

if __package__:
    from .infinisense.diagnose import diagnose, rank_previews, summarize
    from .infinisense.reproduce import grouped_allocation, pooled_readout
else:
    from infinisense.diagnose import diagnose, rank_previews, summarize
    from infinisense.reproduce import grouped_allocation, pooled_readout

CELLS = tuple(f"X{x}/Y{y}" for y in range(1, 4) for x in range(1, 5))
INPUT_FIELDS = ("dataset", "split", "public_sha256", "cases_sha256", "scoring_sha256")
RATES = (
    "retrieval_complete", "base_complete", "observed", "possible_at_count",
    "possible_at_capacity", "choice_miss", "requires_more", "fixed_count_complete",
    "uniform_at_count", "retrieved_incomplete_base_complete",
)
type Record = dict[str, Any]
type Journal = dict[str, Record]


def read_run(folder: Path, *, predictions: bool = False) -> tuple[Record, Journal]:
    """Read the last checkpoint for each input without modifying a possibly live journal."""
    config = json.loads((folder / "run_config.json").read_bytes())
    if not isinstance(config, dict) or config.pop("fingerprint", None) != digest(config):
        raise ValueError("Run configuration fingerprint mismatch")
    if config["partition"] is not None or config["protocol"] != "visual-hybrid-v1":
        raise ValueError("Expected an unpartitioned visual-hybrid-v1 evaluation")
    records = {}
    name = "predictions.jsonl" if predictions else "scores.jsonl"
    with (folder / name).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("status") not in {"ok", "insufficient_evidence", "service_error"}:
                raise ValueError("Unexpected evaluation status")
            if not isinstance(row.get("id"), str) or not row["id"]:
                raise ValueError("Missing evaluation ID")
            records[row["id"]] = row
    if not records or type(config["target_questions"]) is not int or len(records) != config["target_questions"]:
        raise ValueError("Incomplete evaluation journal")
    return config, records


def matched_settings(base: Record, full: Record) -> Settings:
    """Require a common dataset and reader with only the two agents switched on."""
    if any(base[key] != full[key] for key in INPUT_FIELDS):
        raise ValueError("Different paired inputs or scoring rules")
    baseline = Settings.model_validate(base["settings"])
    settings = Settings.model_validate(full["settings"])
    ignore = {"strategy_version", "referent_enabled", "zoom_enabled"}
    if (baseline.referent_enabled or baseline.zoom_enabled or not settings.referent_enabled
            or not settings.zoom_enabled or settings.retrieval_keys != "index"
            or not settings.referent_append or settings.referent_pick != "matcher"
            or settings.zoom_box != "agent" or settings.supplement_detail != "low"
            or settings.curator_enabled or settings.timeline_enabled
            or settings.ocr_enabled or settings.subagent_enabled
            or baseline.model_dump(exclude=ignore) != settings.model_dump(exclude=ignore)):
        raise ValueError("Use matched calibrated base and full InfiniSense settings")
    return settings


def samples(data: Path, dataset: str, split: str) -> Iterator[tuple[EvaluationSample, set[str] | None]]:
    """For MEMLENS use only marked turns inside answer sessions, kept out of retrieval."""
    if dataset == "memeye":
        for sample in memeye.load_samples(data, split):
            yield sample, None
    elif dataset == "mem-gallery" and split == "all":
        for sample in mem_gallery.load_samples(data):
            yield sample, None
    elif dataset == "memlens" and split == "32k":
        marked = {}
        for item in json.loads((data / "dataset_32k.json").read_bytes()):
            sessions = set(map(str, item["answer_session_ids"]))
            labels = set()
            for sid, turns in zip(item["haystack_session_ids"], item["haystack_sessions"], strict=True):
                for i, turn in enumerate(turns):
                    if type(turn.get("has_answer", False)) is not bool:
                        raise ValueError("Invalid MEMLENS answer marker")
                    if str(sid) in sessions and turn.get("has_answer"):
                        labels.add(f"{sid}/{i}")
            if {key.rsplit("/", 1)[0] for key in labels} != sessions:
                raise ValueError("Missing marked turn in an answer session")
            marked[str(item["question_id"])] = labels
        for sample in memlens.load_samples(data, split):
            yield sample, marked[sample.id]
    else:
        raise ValueError("Use MemEye open/mcq, Mem-Gallery all or MEMLENS 32k")


def source_digests(
    sample: EvaluationSample, data: Path, original: str | None,
) -> tuple[str, dict[str, str]]:
    """Recompute the build and evaluation digests even when the dataset has moved."""
    observations = [o.model_dump(mode="json") for o in sample.observations]
    cases = {case.id: case.model_dump(mode="json") for case in sample.cases}
    if len(cases) != len(sample.cases):
        raise ValueError("Duplicate case ID")
    if original:
        root = PureWindowsPath(original) if PureWindowsPath(original).drive else PurePosixPath(original)
        if not root.is_absolute():
            raise ValueError("--original-data must be the absolute dataset path used for evaluation")
        for images in ([o["media"] for o in observations] + [c["query"]["images"] for c in cases.values()]):
            for image in images:
                image["path"] = str(root / Path(image["path"]).relative_to(data))
    return digest(observations), {key: digest(case) for key, case in cases.items()}


def validate_sources(config: Record, public: dict[str, str], cases: dict[str, str]) -> None:
    """Bind every scope and private scoring case to the original run."""
    if (len(cases) != config["target_questions"] or digest(public) != config["public_sha256"]
            or digest(cases) != config["cases_sha256"]):
        raise ValueError("Dataset fingerprint mismatch. For relocated files, check --original-data")


def delivery(
    case: EvaluationCase, turns: dict[str, Observation], trace: Record, settings: Settings,
) -> Record:
    """Reconstruct the base and preview pool without consulting labels or answer scores."""
    if (trace["scope"] != case.query.scope.model_dump(mode="json")
            or trace["strategy_version"] != settings.strategy_version):
        raise ValueError("Trace scope or strategy differs from the evaluation")
    hits = [turns[h["observation_id"]] for h in trace["hits"]]
    retrieved = {image.id for turn in hits for image in turn.media}
    sessions = {turn.session_id for turn in hits}
    content = {}
    previews = []
    for turn in turns.values():
        if not case.query.scope.allows(turn):
            raise ValueError("Unexpected partial history")
        for image in turn.media:
            if content.setdefault(image.id, image.sha256) != image.sha256:
                raise ValueError("Image ID has conflicting file contents")
            if turn.session_id in sessions and len(previews) < settings.referent_candidates:
                previews.append(image.id)
    images = trace["image_ids"]
    if (not isinstance(images, list) or not set(images) <= content.keys()
            or len({content[i] for i in images}) != len(images)):
        raise ValueError("Unknown or repeated delivered image")
    added, matches = [], []
    if settings.referent_enabled:
        refs = trace["referent"]
        if refs.get("candidates", 0) != len(previews):
            raise ValueError("Preview count disagrees with the recorded pool")
        if "failed" in refs or not hits:
            if "added" in refs or "matches" in refs:
                raise ValueError("Inactive Locator supplied a selection")
        else:
            added, matches = refs["added"], refs["matches"]
            if (not isinstance(matches, list) or len(set(matches)) != len(matches)
                    or not set(matches) <= set(previews)):
                raise ValueError("Invalid match in the recorded preview pool")
    elif "referent" in trace:
        raise ValueError("Unexpected Locator trace for a base run")
    if not isinstance(added, list) or len(added) > len(images) or images[len(images)-len(added):] != added:
        raise ValueError("Locator additions must be a suffix of the delivered list")
    base = images[:len(images)-len(added)]
    if len(base) + len(case.query.images) > settings.max_images:
        raise ValueError("Base exceeds the configured number of images")
    capacity = settings.referent_slots if settings.referent_enabled and settings.referent_append else 0
    if len(added) > capacity or not set(added) <= set(previews):
        raise ValueError("Addition outside the available slots or previews")
    if settings.referent_pick == "matcher":
        # The live policy truncates before deduplicating files. It does not backfill aliases.
        seen = {content[i] for i in base}
        expected = []
        for image in [m for m in matches if m not in base][:capacity]:
            if content[image] not in seen:
                seen.add(content[image])
                expected.append(image)
        if expected != added:
            raise ValueError("Locator additions disagree with matched IDs and file order")
    return dict(base=base, candidates=list(dict.fromkeys(previews)), content=content,
                selected=added, capacity=capacity, retrieved=sorted(retrieved))


def rank_controls(
    case: EvaluationCase, turns: dict[str, Observation], trace: Record, row: Record, required: set[str],
) -> tuple[list, dict[str, float]]:
    """Rank from public inputs, then attach labels to the proposals for aggregate scoring."""
    positions = {key: n for n, key in enumerate(turns)}
    history = [(turn.session_id, [m.id for m in turn.media]) for turn in turns.values()]
    hits = [positions[h["observation_id"]] for h in trace["hits"]]
    excluded = {m.sha256 for m in case.query.images}
    k = len(row["selected"])
    _, costs, proposals = rank_previews(history, hits, row["base"], row["content"], excluded, 2)
    # Rank at the same total must include questions without annotated images.
    price = {name: value for name, value, _ in costs}
    missing = required.difference(row["base"])
    budget = [k, len(missing) if required else None, bool(required) and required.issubset(trace["image_ids"]),
              [[price[key], key in missing] for key in proposals["near"]]]
    if not required:
        return budget, {}
    # Fill spare slots after the actual additions, skipping repeated files in rank order.
    shown = trace["image_ids"]
    _, remaining, fills = rank_previews(history, hits, shown, row["content"], excluded, 2-k)
    check = diagnose(shown, [key for key, *_ in remaining], sorted(required), fills["near"],
                     content=row["content"], capacity=2-k)
    return budget, {"nearby_fill": check["observed"], "uniform_fill": check["uniform"]}


def indicators(row: Record, failed: bool) -> Record:
    """Measure actual delivery and a fixed-count replacement, without estimating new answers."""
    required = set(row["required"])
    base, added = row["base"], row["selected"]
    check = diagnose(**{key: value for key, value in row.items() if key != "retrieved"})
    complete = required.issubset(row["retrieved"])
    gap = complete and not required.issubset(base)
    fixed = required <= set(base[:len(base)-len(added)] + added) if len(added) <= len(base) else None
    had_all = required.issubset(base)
    return {
        "retrieval_complete": complete, "base_complete": had_all,
        "retrieved_incomplete_base_complete": not complete and had_all,
        "delivery_gap": gap, "repairable_gap": gap and check["possible_at_capacity"],
        "repaired_gap": gap and check["observed"], "observed": check["observed"],
        "fixed_count_gained": not had_all and fixed is True,
        "fixed_count_lost": had_all and fixed is False,
        "fixed_count_changed": bool(added) and fixed is not None,
        "possible_at_count": check["possible_at_count"],
        "possible_at_capacity": check["possible_at_capacity"],
        "uniform_at_count": check["uniform"],
        "choice_miss": check["choice_miss"], "requires_more": check["requires_more"],
        "fixed_count_complete": fixed, "locator_failed": failed, "added": len(added),
    }


def budget_summary(proposals: list[list], allocations: list[tuple]) -> Record:
    """Keep each run and option order separate when reassigning the same total budget."""
    result = {"oracle": grouped_allocation(allocations)}
    if proposals:
        # Query duplicates can leave fewer eligible proposals than the observed count.
        if any(k > len(choices) for k, _, _, choices in proposals):
            result["rank_unavailable"] = "Too few distinct non-query files for the recorded count"
        else:
            result["rank"] = pooled_readout(proposals)
    return result


def effective_score(record: Record, sample_id: str, binary: bool) -> float | None:
    """Validate the score scale while keeping failed calls separate from actual zeroes."""
    if record["sample_id"] != sample_id:
        raise ValueError("Unexpected sample ID")
    score = record["score"]
    if score is None or record["status"] == "service_error":
        return None
    if type(score) not in (int, float) or score not in ((0, 1) if binary else (0, 0.5, 1)):
        raise ValueError("Invalid effective score")
    return score


def paired_base(
    case: EvaluationCase, sample_id: str, baselines: list[Journal], binary: bool,
) -> tuple[list[str] | None, float | None]:
    """Use a common pre-append list and average the baseline answers for one order."""
    images = None
    scores = []
    for baseline in baselines:
        source = baseline[case.id]
        value = effective_score(source, sample_id, binary)
        if value is None or source["status"] != "ok":
            raise ValueError("Paired analysis requires a scored base for each input")
        trace = source["trace"]
        if ("referent" in trace or "zoom" in trace
                or trace["scope"] != case.query.scope.model_dump(mode="json")
                or (images is not None and trace["image_ids"] != images)):
            raise ValueError("Paired base runs must deliver the same ordered images")
        images = trace["image_ids"]
        scores.append(value)
    return images, mean(scores) if scores else None


def audit(
    data: Path, folders: list[Path], original: str | None = None, *, bases: tuple[Path, ...] = (),
    rescores: tuple[Path, ...] = (), base_rescores: tuple[Path, ...] = (),
) -> Record:
    """Pool scores within orders and delivery indicators within questions."""
    data = data.resolve()
    paths = [*folders, *bases, *rescores, *base_rescores]
    if not folders or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Supply distinct run directories")
    if (rescores or base_rescores) and (len(rescores) != len(folders) or len(base_rescores) != len(bases)):
        raise ValueError("Supply one scoring round per run, including every base")
    configs, runs = zip(*(read_run(path, predictions=bool(rescores)) for path in folders), strict=True)
    config = configs[0]
    dataset, split = config["dataset"], config["split"]
    settings = Settings.model_validate(config["settings"])
    # Source revisions may differ across archived repeats. Require identical inputs and policy.
    for other in configs[1:]:
        if (any(other[key] != config[key] for key in INPUT_FIELDS)
                or Settings.model_validate(other["settings"]) != settings):
            raise ValueError("Incompatible datasets, scoring rules or settings across repeats")
    judge = settings.judge_model
    if rescores:
        if original or split == "mcq":
            raise ValueError("Use frozen scoring rounds with the original data path and a judged split")
        cases = [(sample.id, case) for sample, _ in samples(data, dataset, split) for case in sample.cases]
        judged = [read_rescored(source, out, cases)
                  for source, out in zip(folders + list(bases), rescores + base_rescores, strict=True)]
        judge = judged[0][0]
        if any(name != judge for name, _ in judged):
            raise ValueError("Cannot pool scores from different judges")
        runs = tuple(records for _, records in judged[:len(folders)])
    baselines = []
    if bases and dataset != "memeye":
        raise ValueError("Paired answer credit requires MemEye")
    for index, path in enumerate(bases):
        other, baseline = read_run(path, predictions=bool(rescores))
        matched_settings(other, config)
        if rescores:
            baseline = judged[len(folders) + index][1]
        if any(r["status"] == "ok" and r["trace"]["strategy_version"] != other["settings"]["strategy_version"]
               for r in baseline.values()):
            raise ValueError("Base strategy differs from the evaluation")
        baselines.append(baseline)
    public, cases = {}, {}
    counts = [Counter(inputs=0, missing_trace=0, no_image_target=0, audited=0, unscored=0)
              for _ in runs]
    groups = defaultdict(list)
    base_groups = defaultdict(list)
    coverage = defaultdict(list)
    paired = []
    allocations = defaultdict(list)
    proposals = defaultdict(list)
    group_ids = {}
    two_slots = settings.referent_enabled and settings.referent_append and settings.referent_slots == 2
    compare_rank = two_slots and settings.referent_candidates == 60 and split != "mcq"
    binary = dataset == "memlens" or split == "mcq"
    for sample, marked in samples(data, dataset, split):
        source, hashes = source_digests(sample, data, original)
        if sample.id in public or cases.keys() & hashes.keys():
            raise ValueError("Duplicate history or case")
        public[sample.id] = source
        cases.update(hashes)
        turns = {o.id: o for o in sorted(sample.observations, key=lambda o: (o.sequence, o.id))}
        if len(turns) != len(sample.observations):
            raise ValueError("Duplicate observation ID")
        for case in sample.cases:
            labels = case.evidence_ids if marked is None else marked
            if not set(labels) <= turns.keys():
                raise ValueError("Unknown clue turn")
            required = {image.id for key in labels for image in turns[key].media}
            question, order = case.id.rsplit("/", 1) if split == "mcq" else (case.id, "open")
            group = case.category if dataset == "memlens" else sample.id
            group_id = group_ids.setdefault(group, len(group_ids))
            scores = []
            base_images, before = paired_base(case, sample.id, baselines, binary)
            if dataset == "memeye":
                if case.category not in CELLS:
                    raise ValueError("Unknown MemEye cell")
                if before is not None:
                    base_groups[case.category].append(before)
            for index, (run, count) in enumerate(zip(runs, counts, strict=True)):
                record = run[case.id]
                score = effective_score(record, sample.id, binary)
                count["inputs"] += 1
                if score is None:
                    count["unscored"] += 1
                else:
                    scores.append(score)
                    if dataset == "memlens":
                        count["correct"] += int(score)
                if record["status"] != "ok":
                    count["missing_trace"] += 1
                    continue
                trace = record["trace"]
                row = delivery(case, turns, trace, settings)
                if before is not None and base_images != row["base"]:
                    raise ValueError("Full input does not extend the first base list")
                batch = (index, order)
                if compare_rank:
                    budget, fills = rank_controls(case, turns, trace, row, required)
                    proposals[batch].append(budget)
                if not required:
                    count["no_image_target"] += 1
                    continue
                row["required"] = sorted(required)
                facts = indicators(row, "failed" in trace.get("referent", {}))
                if two_slots:
                    cost = len(required.difference(row["base"])) if facts["possible_at_capacity"] else None
                    allocations[batch].append((group_id, len(row["selected"]), cost, facts["observed"]))
                if compare_rank:
                    facts.update(fills)
                count["audited"] += 1
                count["fixed_count_eligible"] += facts["fixed_count_complete"] is not None
                count.update({k: int(v) for k, v in facts.items() if type(v) in (bool, int)})
                coverage[question].append(facts)
                if before is not None and score is not None:
                    paired.append(dict(row, question=question, order=order,
                                       run=str(index), credit=[before, score]))
            if dataset == "memeye" and scores:
                groups[case.category].append(mean(scores))
    if any(run.keys() != cases.keys() for run in (*runs, *baselines)):
        raise ValueError("Run and dataset case IDs differ")
    validate_sources(config, public, cases)
    rates = {}
    for key in RATES + (("nearby_fill", "uniform_fill") if compare_rank else ()):
        observed = [[v[key] for v in draws if v[key] is not None] for draws in coverage.values()]
        values = [mean(group) for group in observed if group]
        rates[key] = 100 * mean(values) if values else None
    result = {
        "dataset": dataset, "split": split, "runs": counts,
        "reader": settings.reader_model, "strategy": settings.strategy_version,
        "preview_limit": settings.referent_candidates,
        "addition_limit": settings.referent_slots if settings.referent_enabled and settings.referent_append else 0,
        "questions_with_coverage": len(coverage), "coverage_pct": rates,
    }
    if allocations:
        batches = [
            {"run": run + 1, "order": order, **budget_summary(proposals[run, order], batch)}
            for (run, order), batch in sorted(allocations.items())
        ]
        result["allocation"] = batches
        if all("rank" in batch for batch in batches):
            for name in ("fixed", "pooled"):
                rates[f"rank_{name}"] = 100 * sum(b["rank"][name] for b in batches) / sum(
                    b["rank"]["n"] for b in batches
                )
    if dataset == "memeye":
        result["memeye"] = {
            "metric": "EM" if split == "mcq" else "J",
            "judge": None if split == "mcq" else judge,
            **macro_scores(groups),
        }
        if bases:
            result["memeye"]["base"] = macro_scores(base_groups)
        if split == "open":
            # Only questions with the same gap in every run enter the repeat histogram.
            result["gap_repairs_across_runs"] = Counter(
                str(sum(v["repaired_gap"] for v in draws)) for draws in coverage.values()
                if len(draws) == len(runs) and all(v["delivery_gap"] for v in draws)
            )
    if dataset == "memlens":
        result["memlens"] = {
            "judge": judge,
            "accuracy_pct_missing_as_zero": [100 * c["correct"] / c["inputs"] for c in counts],
        }
    if bases:
        result["paired_credit"] = summarize(paired) if paired else None
    return result


def macro_scores(groups: dict[str, list[float]]) -> Record:
    """Weight each cell equally after averaging available repeats within an input."""
    cells = {k: 100 * mean(groups[k]) if groups.get(k) else None for k in CELLS}
    return {"scored_inputs": sum(map(len, groups.values())), "cells_pct": cells,
            "macro_pct": mean(cells.values()) if None not in cells.values() else None}


def main() -> None:
    """Write aggregate statistics only. The requested output must be a new file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Local dataset directory")
    parser.add_argument("--original-data", help="Original absolute dataset directory if moved")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Repeat directories for one policy")
    parser.add_argument("--base-runs", type=Path, nargs="+", default=(),
                        help="Matched MemEye bases with the same ordered images for score changes")
    parser.add_argument("--rescores", type=Path, nargs="+", default=(),
                        help="One frozen --rescore-output directory for each run, in order")
    parser.add_argument("--base-rescores", type=Path, nargs="+", default=(),
                        help="Matching frozen judge rounds for the base runs")
    parser.add_argument("--output", type=Path, required=True, help="New aggregate JSON file")
    args = parser.parse_args()
    try:
        result = audit(args.data, args.runs, args.original_data, bases=tuple(args.base_runs),
                       rescores=tuple(args.rescores), base_rescores=tuple(args.base_rescores))
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
