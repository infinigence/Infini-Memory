"""Native MEMLENS conversations; private task annotations only reach the judge."""

import json
from collections.abc import Iterator
from pathlib import Path

from multimodal_memory.evaluation.datasets.common import resolve_media
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.models import MemoryQuery, MemoryScope, Observation


def load_samples(
    root: Path, split: str = "32k", *, sample_ids: set[str] | None = None
) -> Iterator[EvaluationSample]:
    """Read a fixed context release, optionally selecting the official agent subset.

    Official BLIP captions are deliberately excluded: this pipeline indexes raw
    pixels with qwen3-vl-embedding and does not use a second extraction model.
    """
    if split not in {"all", "32k", "64k", "128k", "256k", "agent-195"}:
        raise ValueError("MEMLENS split must be 32k/64k/128k/256k/agent-195")
    context = split if split.endswith("k") else "32k"
    selected: set[str] | None = None
    if split == "agent-195":
        subset = json.loads((root / "agent_subset_195.json").read_text())
        selected = set(subset["question_ids"] if isinstance(subset, dict) else subset)
    requested = None if sample_ids is None else frozenset(sample_ids)
    seen: set[str] = set()
    for raw in json.loads((root / f"dataset_{context}.json").read_text()):
        sample_id = str(raw["question_id"])
        if selected is not None and sample_id not in selected:
            continue
        if sample_id in seen:
            raise ValueError("Duplicate MEMLENS question ID")
        seen.add(sample_id)
        if requested is not None and sample_id not in requested:
            continue
        observations = []
        sessions: set[str] = set()
        for sid, date, turns in zip(
            raw["haystack_session_ids"], raw["haystack_dates"],
            raw["haystack_sessions"], strict=True,
        ):
            sid = str(sid)
            if sid in sessions:
                raise ValueError("Duplicate MEMLENS session ID")
            sessions.add(sid)
            for index, turn in enumerate(turns):
                observations.append(Observation(
                    corpus_id="memlens", sample_id=sample_id,
                    id=f"{sid}/{index}", session_id=sid,
                    sequence=len(observations), timestamp=str(date),
                    speaker=str(turn["role"]), text=str(turn["content"]),
                    media=tuple(resolve_media(
                        root, image["file"], Path(image["file"]).stem,
                        relative_to=root,
                    ) for image in turn.get("images", [])),
                ))
        case = EvaluationCase(
            id=sample_id,
            query=MemoryQuery(
                text=raw["question"], timestamp=str(raw.get("question_date", "")),
                scope=MemoryScope(corpus_id="memlens", sample_id=sample_id),
            ),
            answer=str(raw["answer"]), category=raw["question_type"],
            question_subtype=raw.get("question_subtype", ""),
            old_answer=raw.get("old_answer") or raw.get("question_content", {}).get("old_answer", ""),
            evidence_ids=tuple(map(str, raw.get("answer_session_ids", []))),
        )
        yield EvaluationSample(id=sample_id, observations=tuple(observations), cases=(case,))
    if selected is not None and seen != selected:
        raise ValueError("MEMLENS subset contains unavailable questions")

    if requested is not None and not requested <= seen:
        raise ValueError("Selected MEMLENS sample IDs unavailable in split")
