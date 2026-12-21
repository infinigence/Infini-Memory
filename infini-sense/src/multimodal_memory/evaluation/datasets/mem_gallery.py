"""Native Mem-Gallery adapter; QA clues and answers remain private."""

import json
from collections.abc import Iterator
from pathlib import Path

from multimodal_memory.evaluation.datasets.common import as_list, resolve_media
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.models import MemoryQuery, MemoryScope, Observation


def load_samples(
    root: Path, *, sample_ids: set[str] | None = None
) -> Iterator[EvaluationSample]:
    """Load each native scenario without question-conditioned memory construction."""
    directory = (
        root / "data/dialog" if (root / "data/dialog").is_dir() else root / "dialog"
    )
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise ValueError("No Mem-Gallery dialogues")
    requested = None if sample_ids is None else frozenset(sample_ids)
    if requested is not None and not requested <= {path.stem for path in paths}:
        raise ValueError("Selected Mem-Gallery sample IDs unavailable")
    for path in paths:
        if requested is not None and path.stem not in requested:
            continue
        raw = json.loads(path.read_text())
        sample_id = path.stem
        observations = []
        for session in raw["multi_session_dialogues"]:
            for turn in session["dialogues"]:
                ids = as_list(turn.get("image_id"))
                # Dataset image_caption is extra annotation; default index uses pixels and raw dialogue only.
                media = tuple(
                    resolve_media(
                        root,
                        image,
                        str(ids[i]) if i < len(ids) else Path(image).stem,
                        relative_to=path.parent,
                    )
                    for i, image in enumerate(as_list(turn.get("input_image")))
                )
                observations.append(
                    Observation(
                        corpus_id="mem-gallery",
                        sample_id=sample_id,
                        id=str(turn["round"]),
                        session_id=str(session["session_id"]),
                        sequence=len(observations),
                        timestamp=str(session.get("date", "")),
                        speaker="dialogue",
                        text=f"User: {turn.get('user', '')}\nAssistant: {turn.get('assistant', '')}",
                        media=media,
                    )
                )
        cases = []
        for index, qa in enumerate(raw["human-annotated QAs"]):
            images = tuple(
                resolve_media(root, i, Path(i).stem, relative_to=path.parent)
                for i in as_list(qa.get("question_image"))
            )
            query = MemoryQuery(
                text=qa["question"],
                images=images,
                scope=MemoryScope(corpus_id="mem-gallery", sample_id=sample_id),
            )
            cases.append(
                EvaluationCase(
                    id=f"{sample_id}/{qa.get('question_id', index)}",
                    query=query,
                    answer=str(qa["answer"]),
                    category=str(qa.get("point", "")),
                    evidence_ids=tuple(map(str, as_list(qa.get("clue")))),
                )
            )
        if len({o.id for o in observations}) != len(observations):
            raise ValueError("Duplicate dialogue round IDs")
        yield EvaluationSample(
            id=sample_id, observations=tuple(observations), cases=tuple(cases)
        )
