"""Answer Mem-Gallery from frozen evidence, using the benchmark's concise response prompts.

Run without --execute first. Rebuild both readers' inputs locally from original
turns, not archived answers. No benchmark answer, clue ID or score is passed
to retrieval, the reader, or its scheduling logic. The public runner supplies
format instructions for AR, CD and VS. No output transformation is applied.
"""

import argparse
import json
import logging
import re
import string
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, cast

from openai import APIError
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.adapters.openai import (
    OpenAIClient,
    _failure_details,
    build_reader_messages,
)
from multimodal_memory.detail_crops import Crop, DetailEvidence, apply_crops
from multimodal_memory.evaluation.artifacts import digest, write_json
from multimodal_memory.evaluation.datasets import mem_gallery
from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.indexing.chunking import chunk_observations
from multimodal_memory.indexing.retrieval_keys import key_store
from multimodal_memory.models import (
    Evidence,
    MediaRef,
    MemoryQuery,
    MemoryScope,
    MemoryUnit,
    SearchHit,
)
from multimodal_memory.ports import MemoryRepository
from multimodal_memory.runtime.config import Settings, load_settings
from multimodal_memory.runtime.retry import ServiceError, call_with_retry
from multimodal_memory.timeline import append_frames
from multimodal_memory.zoom import ZoomView, _enlarge, apply_zoom


if __package__:
    from ._replay import add_arguments, check_paths, checkpoints, dispatch
    from .audit_runs import delivery, matched_settings, read_run, source_digests, validate_sources
    from .infinisense.reproduce import history_pool
else:
    from _replay import add_arguments, check_paths, checkpoints, dispatch
    from audit_runs import delivery, matched_settings, read_run, source_digests, validate_sources
    from infinisense.reproduce import history_pool

PROMPT_HASH = "dc158f92b6bc17d2b1bc3f3f46a816a3e3a8b0c748bd2a47bc34ec2cf4ee69e0"


class PublicPrompts(BaseModel):
    """Template texts from YuanchenBei/Mem-Gallery at a93959e1e978."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    dialogue: str
    sys: str
    ar: str
    cd: str
    vs: str

    @classmethod
    def load(cls) -> "PublicPrompts":
        """Load the pinned public template snapshot shipped with this tool."""
        prompts = cls.model_validate_json(Path(__file__).with_name("gallery_prompts.json").read_bytes())
        if digest(prompts.model_dump()) != PROMPT_HASH:
            raise ValueError("Public prompts changed")
        return prompts

    def question(self, text: str, kind: str) -> str:
        """Use generic speaker labels and no profile, image caption or explanation."""
        prompt = {"AR": self.ar, "CD": self.cd, "VS": self.vs}.get(kind.upper())
        return self.dialogue.format(observation=text, speaker_a="user", speaker_b="assistant",
                                    format_constraint="\n\n" + prompt if prompt else "")


class FixedOrder:
    """Return the recorded supplement choices first, without recomputing retrieval."""

    def __init__(self, units: tuple[MemoryUnit, ...]) -> None:
        self.source = units
        self.images: list[str] = []
        self.texts: list[str] = []

    def units(self, scope: MemoryScope) -> tuple[MemoryUnit, ...]:
        """Return only the current history and check its scope in the original policy."""
        return self.source

    def rerank(self, query: MemoryQuery, hits: Sequence[SearchHit]) -> list[SearchHit]:
        """Only the chosen prefix is known. The original policy verifies the resulting list."""
        ranked = []
        for hit in hits:
            photo = hit.unit.image
            order = self.images if photo else self.texts
            label = photo.id if photo else hit.unit.observation.id
            rank = order.index(label) if label in order else len(order)
            ranked.append(hit.model_copy(update={"score": float(-rank)}))
        return ranked


def verify_evidence(evidence: Evidence, trace: dict, crops: Sequence[Crop], audit: dict) -> None:
    """Reject differences in image order, selected turns, omissions, truncation or split pixels."""
    actual = {
        "image_ids": [m.id for m in evidence.images],
        "evidence_ids": list(evidence.citations),
        "omitted_images": list(evidence.omitted_images),
        "truncated": evidence.truncated,
        "detail_crops": [c.metadata() for c in crops],
    }
    for name, value in actual.items():
        if trace[name] != value:
            raise ValueError(f"Evidence mismatch in {name}")
    for key in ("added_sources", "added_characters", "candidate_sources"):
        if trace["text_supplement"][key] != audit[key]:
            raise ValueError(f"Text supplement mismatch in {key}")
    if evidence.image_keys:
        raise ValueError("Retrieval keys cannot appear as reader evidence")


def zoom_views(settings: Settings, media: dict[str, MediaRef], audit: dict) -> list[ZoomView]:
    """Cut only the recorded pixel boxes and use the project's original resampling rule."""
    views = []
    records = audit.get("views", [])
    boxes = audit.get("boxes", {})
    if (len(records) != len(boxes) or {r["source_id"] for r in records} != boxes.keys()
            or ("failed" in audit and records)):
        raise ValueError("Zoom views disagree with recorded boxes")
    for record in records:
        source = media[record["source_id"]]
        url = encode_media(source, settings.image_max_edge, settings.image_bytes)[0]
        with Image.open(source.path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        x, y, end_x, end_y = record["box"]
        if not (all(type(n) is int for n in record["box"])
                and 0 <= x < end_x <= image.width and 0 <= y < end_y <= image.height
                and (end_x - x) * (end_y - y) <= settings.zoom_max_area * image.width * image.height
                and boxes[source.id] == record["box"] and source.id in audit["targets"]):
            raise ValueError("Wrong region or source")
        data, scale = _enlarge(image.crop((x, y, end_x, end_y)), settings)
        view = ZoomView(source_id=source.id, source_url=url, box=(x, y, end_x, end_y), scale=scale, url=data)
        if record != view.metadata():
            raise ValueError("Different scale or provenance")
        views.append(view)
    return views


def messages(query: MemoryQuery, kind: str, prompts: PublicPrompts, evidence: Evidence, policy: DetailEvidence,
             zoom: dict) -> list[dict[str, Any]]:
    """Use the same multimodal serialization and change only the two instruction blocks."""
    cfg = policy.settings
    media = {image.id: image for image in evidence.images}
    result = build_reader_messages(query, evidence, cfg)
    result[0]["content"] = prompts.sys
    content = result[1]["content"]
    tail = len(content) - 1 - 2 * len(query.images)
    if tail <= 0 or not content[tail].get("text", "").startswith("Available observation IDs:"):
        raise ValueError("Reader question layout changed")
    content[tail]["text"] = prompts.question(query.text, kind)
    sources = {
        i: encode_media(media[i], cfg.image_max_edge, cfg.image_bytes)[0]
        for i in zoom.get("targets", [])
    }
    expected = [i for i, url in sources.items() if url in policy.added_image_urls and cfg.zoom_raise_detail]
    if zoom.get("raised", []) != expected:
        raise ValueError("Raised images disagree with zoom targets and low-detail supplements")
    raised = {sources[i] for i in expected}
    views = zoom_views(cfg, media, zoom)
    images = apply_crops(result, policy.crops, low_detail_urls=policy.added_image_urls - raised)
    final = apply_zoom(images, views)
    count = sum(part["type"] == "image_url" for part in final[1]["content"])
    if count != len(media) + len(query.images) + len(views) + len(policy.crops):
        raise ValueError("Missing or duplicated image in assembled prompt")
    return final


def requests(
    cfg: Settings, data: Path, base_dir: Path, full_dir: Path, original: str | None,
) -> Iterator[tuple[str, str, list[dict]]]:
    """Rebuild the paired requests one question at a time. Never pass labels to the reader."""
    a_cfg, base = read_run(base_dir, predictions=True)
    b_cfg, full = read_run(full_dir, predictions=True)
    if a_cfg["dataset"] != "mem-gallery" or a_cfg["split"] != "all" or base.keys() != full.keys():
        raise ValueError("Expected two full Mem-Gallery runs")
    settings = matched_settings(a_cfg, b_cfg).model_copy(update={"root": cfg.root})
    if (cfg.reader_model, cfg.reasoning_effort, cfg.max_completion_tokens, cfg.base_url) != (
        settings.reader_model, settings.reasoning_effort, settings.max_completion_tokens, settings.base_url,
    ):
        raise ValueError("Reader configuration differs from the frozen runs")
    prompts = PublicPrompts.load()
    primary = BudgetedEvidence(settings)
    primary.reserved_image_slots = settings.supplement_image_slots
    store = key_store(settings)
    public, cases = {}, {}
    for sample in mem_gallery.load_samples(data):
        source, hashes = source_digests(sample, data, original)
        if sample.id in public or cases.keys() & hashes.keys():
            raise ValueError("Duplicate history or question")
        public[sample.id] = source
        cases.update(hashes)
        turns = {o.id: o for o in sample.observations}
        keys: dict[str, str] = {}
        for obs in sample.observations:
            for img in obs.media:
                entry = store.get(img.sha256)
                if entry is None:
                    raise ValueError("Archived retrieval key unavailable")
                keys[img.sha256] = entry
        units = chunk_observations(sample.observations, settings, keys)
        lookup = {u.id: u for u in units}
        order = FixedOrder(units)
        policy = DetailEvidence(settings, cast(MemoryRepository, order), order)
        for case in sample.cases:
            q, query = case.id, case.query
            if any(run[q]["status"] != "ok" or run[q]["sample_id"] != sample.id
                   or run[q]["trace"]["scope"] != query.scope.model_dump(mode="json")
                   for run in (base, full)):
                raise ValueError("Missing or inconsistent reader trace")
            a, b = base[q]["trace"], full[q]["trace"]
            if a["strategy_version"] != a_cfg["settings"]["strategy_version"]:
                raise ValueError("Base strategy differs from the evaluation")
            if a["hits"] != b["hits"]:
                raise ValueError("Different ranked units")
            hits = [SearchHit(unit=lookup[r["unit_id"]], score=r["score"]) for r in a["hits"]]
            if [h.unit.observation.id for h in hits] != [r["observation_id"] for r in a["hits"]]:
                raise ValueError("Wrong original turn")
            raw = primary.assemble(query, hits)
            order.images = a["image_ids"][len(raw.images):]
            order.texts = a["text_supplement"]["added_sources"]
            evidence = policy.assemble(query, hits)
            selection = delivery(case, turns, b, settings)
            if selection["base"] != a["image_ids"] or "referent" in a or "zoom" in a:
                raise ValueError("Inconsistent pre-Locator images")
            extra = selection["selected"]
            matches = b["referent"].get("matches", [])
            targets = [m for m in matches if m in b["image_ids"]][:settings.zoom_images]
            if b["zoom"]["targets"] != targets:
                raise ValueError("Zoom targets disagree with the delivered matches")
            augmented, added = append_frames(evidence, extra, sample.observations)
            if added != extra:
                raise ValueError("Invalid appended source")
            pair = []
            for arm, trace in ((evidence, a), (augmented, b)):
                verify_evidence(arm, trace, policy.crops, policy.text_audit)
                msg = messages(query, case.category, prompts, arm, policy, trace.get("zoom", {}))
                pair.append({"model": cfg.reader_model, "reasoning_effort": cfg.reasoning_effort,
                             "max_completion_tokens": cfg.max_completion_tokens, "messages": msg})
            yield q, case.answer, pair
    validate_sources(a_cfg, public, cases)


def infer(client: OpenAIClient, request: dict) -> dict:
    """Keep the entire reader string. Retry only transient service failures."""
    attempts = 0

    def send() -> dict:
        nonlocal attempts
        attempts += 1
        try:
            reply = client.client.chat.completions.create(**request)
        except APIError as error:
            detail = _failure_details(error)
            transient = detail.category in ("transport", "rate_limit", "server_error")
            raise ServiceError("Gallery reader failed", retryable=transient,
                               congested=transient, details=detail) from None
        if not reply.choices:
            raise ServiceError("Missing response")
        answer = reply.choices[0]
        if answer.finish_reason not in ("stop", "length") or getattr(answer.message, "refusal", None):
            raise ServiceError("No valid direct answer")
        usage = reply.usage
        return {"text": answer.message.content or "", "finish": answer.finish_reason,
                "model": reply.model, "input": usage.prompt_tokens if usage else None,
                "output": usage.completion_tokens if usage else None, "attempts": attempts}

    return call_with_retry(send, 3, client.reader_controller)


def normalize(text: str) -> str:
    """Mem-Gallery exact-match normalization. Preserve decimals, underscores and ID order."""
    text = re.sub(r"(?<=\d)\.(?=\d)", "DOTPLACEHOLDER", text.lower())
    text = text.replace("_", "UNDERSCOREPLACEHOLDER")
    text = re.sub(r"\b(a|an|the|and)\b", " ", text)
    text = text.translate(str.maketrans({symbol: " " for symbol in string.punctuation}))
    return " ".join(text.replace("DOTPLACEHOLDER", ".").replace("UNDERSCOREPLACEHOLDER", "_").split())


def read_answer(answers: Path, key: str) -> str:
    """Reject stale or invalid checkpoints before scheduling any more requests."""
    reply = json.loads((answers / f"{key}.json").read_bytes())
    if (reply["key"] != key or reply["ok"] is not True or reply["finish"] not in ("stop", "length")
            or not isinstance(reply["text"], str)):
        raise ValueError("Invalid direct-answer checkpoint")
    return reply["text"]


def score(layout: dict[str, list[str]], references: dict[str, str], output: Path) -> dict:
    """Read only complete matching checkpoints. An empty or capped blank response scores zero."""
    if not layout or layout.keys() != references.keys():
        raise ValueError("Missing direct-answer inputs or references")
    totals = Counter(base=0, full=0, wins=0, losses=0)
    # The native adapter prefixes each question ID with the dialogue file stem.
    histories = defaultdict(list)
    for question, pair in layout.items():
        credit = []
        for key in pair:
            text = read_answer(output / "answers", key)
            credit.append(int(bool(text.strip()) and normalize(text) == normalize(references[question])))
        base, full = credit
        totals.update(base=base, full=full, wins=full > base, losses=full < base)
        histories[question.partition("/")[0]].append(full-base)
    result = {"questions": len(layout), "matches": dict(totals),
              "em_pct": {key: 100 * totals[key] / len(layout) for key in ("base", "full")}}
    if len(histories) >= 2:
        blocks = [histories[k] for k in sorted(histories)]
        result["paired_em_points"] = history_pool(
            [change for block in blocks for change in block],
            [i for i, block in enumerate(blocks) for _ in block],
        )
    return result


def run(
    cfg: Settings, data: Path, base: Path, full: Path, output: Path, *,
    original: str | None = None, execute: bool = False, workers: int = 4,
) -> dict:
    """Check every request before inference. Reuse identical payloads only within a question."""
    if not 1 <= workers <= cfg.reader_concurrency:
        raise ValueError("Invalid reader concurrency")
    data, output = data.resolve(), output.resolve()
    check_paths(output, data, base, full)
    layout, references = {}, {}
    for question, reference, pair in requests(cfg, data, base, full, original):
        if question in layout:
            raise ValueError("Repeated question")
        layout[question] = [digest([question, payload]) for payload in pair]
        references[question] = reference
    if not layout:
        raise ValueError("Empty comparison")
    shared = sum(a == b for a, b in layout.values())
    report = {"questions": len(layout), "shared": shared, "requests": 2 * len(layout) - shared,
              "layout_sha256": digest(layout)}
    manifest = {
        "layout": layout, "model": cfg.reader_model, "effort": cfg.reasoning_effort,
        "max_completion_tokens": cfg.max_completion_tokens,
        "service": digest(cfg.base_url), "prompt_digest": PROMPT_HASH,
        "requests": report["requests"],
    }
    answers = output / "answers"
    with checkpoints(output, manifest, execute):
        missing = set()
        for key in {key for pair in layout.values() for key in pair}:
            if (answers / f"{key}.json").is_file():
                read_answer(answers, key)
            else:
                missing.add(key)
        if execute and missing:
            client = OpenAIClient(cfg)

            def jobs() -> Iterator[tuple[str, dict]]:
                for question, _, pair in requests(cfg, data, base, full, original):
                    for key, payload in zip(layout[question], pair, strict=True):
                        if digest([question, payload]) != key:
                            raise ValueError("Reader input changed during replay")
                        if key in missing:
                            missing.remove(key)
                            yield key, payload

            def save(job: tuple[str, dict]) -> None:
                key, payload = job
                reply = infer(client, payload)
                write_json(answers / f"{key}.json", {"key": key, "ok": True, **reply})

            try:
                dispatch(save, jobs(), workers)
            finally:
                client.close()
        report["pending"] = len(missing)
        if not missing:
            report.update(score(layout, references, output))
    return report


def main() -> None:
    """Validate locally by default. Only --execute sends outstanding requests to the endpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        report = run(load_settings(args.config), args.data, args.base, args.full, args.output,
                     original=args.original_data, execute=args.execute, workers=args.workers)
    except (KeyError, OSError, TypeError, ValueError, ServiceError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
