"""Native MemEye tasks; answers, clues and option keys remain private.

MemEye ships each of its eight tasks twice: ``<Task>.json`` with rotated
multiple-choice options and ``<Task>_Open.json`` with open-ended answers. The
two histories are nearly identical but not byte-equal, so every file is its own
sample and both splits can share one vector store. Each MCQ rotation becomes
one case, matching the official debiased exact match averaged over rotations.
"""

import json
from collections.abc import Iterator
from pathlib import Path

from multimodal_memory.evaluation.datasets.common import as_list, resolve_media
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.models import MemoryQuery, MemoryScope, Observation

TASKS = (
    "Brand_Memory_Test",
    "Card_Playlog_Test",
    "Cartoon_Entertainment_Companion",
    "Home_Renovation_Interior_Design",
    "Multi-Scene_Visual_Case_Archive_Assistant",
    "Outdoor_Navigation_Route_Memory_Assistant",
    "Personal_Health_Dashboard_Assistant",
    "Social_Chat_Memory_Test",
)
SPLITS = ("mcq", "open")


def sample_names(split: str) -> tuple[str, ...]:
    """Map the eight base tasks to the file stems of one split."""
    if split not in SPLITS:
        raise ValueError("MemEye split must be mcq or open")
    return TASKS if split == "mcq" else tuple(f"{task}_Open" for task in TASKS)


def point_label(point: object) -> str:
    """Render the official [[X...], [Y...]] coordinates as a category label."""
    if (
        not isinstance(point, list)
        or len(point) != 2
        or not all(isinstance(axis, list) and axis for axis in point)
    ):
        raise ValueError("MemEye point must be [[X...], [Y...]]")
    return "/".join("+".join(map(str, axis)) for axis in point)


def load_samples(
    root: Path, split: str = "open", *, sample_ids: set[str] | None = None
) -> Iterator[EvaluationSample]:
    """Load the base tasks of one split; concatenated ablation files are ignored."""
    names = sample_names(split)
    directory = root / "data/dialog"
    requested = None if sample_ids is None else frozenset(sample_ids)
    if requested is not None and not requested <= set(names):
        raise ValueError("Selected MemEye sample IDs unavailable in split")
    for sample_id in names:
        if requested is not None and sample_id not in requested:
            continue
        path = directory / f"{sample_id}.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        observations = []
        for session in raw["multi_session_dialogues"]:
            for turn in session["dialogues"]:
                ids = as_list(turn.get("image_id"))
                # image_caption is extra annotation; the index uses pixels and dialogue only.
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
                        corpus_id="memeye",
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
        if len({o.id for o in observations}) != len(observations):
            raise ValueError("Duplicate MemEye round IDs")
        cases = []
        for qa in raw["human-annotated QAs"]:
            question_id = str(qa["question_id"])
            images = tuple(
                resolve_media(root, i, Path(i).stem, relative_to=path.parent)
                for i in as_list(qa.get("question_image"))
            )
            scope = MemoryScope(corpus_id="memeye", sample_id=sample_id)
            shared = {
                "category": point_label(qa.get("point")),
                "evidence_ids": tuple(map(str, as_list(qa.get("clue")))),
            }
            if split == "open":
                cases.append(
                    EvaluationCase(
                        id=f"{sample_id}/{question_id}",
                        query=MemoryQuery(text=qa["question"], images=images, scope=scope),
                        answer=str(qa["answer"]),
                        **shared,
                    )
                )
                continue
            rotations = qa.get("options")
            if not isinstance(rotations, list) or not rotations:
                raise ValueError("MemEye MCQ needs rotated options")
            for index, rotation in enumerate(rotations):
                options = {str(k): str(v) for k, v in rotation.items() if k != "answer"}
                if rotation.get("answer") not in options:
                    raise ValueError("MemEye rotation answer is not an option")
                cases.append(
                    EvaluationCase(
                        id=f"{sample_id}/{question_id}/r{index}",
                        query=MemoryQuery(
                            text=qa["question"], images=images, scope=scope, options=options
                        ),
                        answer=str(rotation["answer"]),
                        question_subtype=f"rotation-{index}",
                        **shared,
                    )
                )
        if len({c.id for c in cases}) != len(cases):
            raise ValueError("Duplicate MemEye question IDs")
        yield EvaluationSample(
            id=sample_id, observations=tuple(observations), cases=tuple(cases)
        )
