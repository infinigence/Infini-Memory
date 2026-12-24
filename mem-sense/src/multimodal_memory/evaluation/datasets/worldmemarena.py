"""Native WorldMemArena checkpoint timelines with explicit session visibility."""

import json
from collections.abc import Iterator
from pathlib import Path

from multimodal_memory.evaluation.datasets.common import resolve_media
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.models import MemoryQuery, MemoryScope, Observation


def load_samples(root: Path, split: str = "all") -> Iterator[EvaluationSample]:
    """Retain raw roles/attachments; ideal memory points only reach the judge."""
    selected = None
    if split == "small":
        subset = json.loads((root / "small_ids.json").read_text())
        selected = set(
            subset
            if isinstance(subset, list)
            else subset.get("sample_ids", subset.get("small_ids", []))
        )
        if not selected:
            raise ValueError("Empty official small subset")
    elif split != "all":
        raise ValueError("Unsupported WorldMemArena split")
    found = set()
    for path in sorted(
        [*root.glob("agent/**/*.json"), *root.glob("lifelong/**/*.json")]
    ):
        raw = json.loads(path.read_text())
        if "qa_checkpoints" not in raw:
            continue
        sample_id = raw["sample_id"]
        if selected is not None and sample_id not in selected:
            continue
        if sample_id in found:
            raise ValueError("Duplicate native sample ID")
        found.add(sample_id)
        observations = []
        ends = {}
        for session in raw["sessions"]:
            sid = session["_v2_session_id"]
            if sid in ends:
                raise ValueError("Duplicate native session ID")
            for index, turn in enumerate(session["dialogue"]):
                media = []
                notes = []
                for attachment in turn.get("attachments", []):
                    if attachment.get("file_path"):
                        media.append(
                            resolve_media(
                                root,
                                attachment["file_path"],
                                attachment["image_id"],
                                relative_to=path.parent,
                            )
                        )
                    else:
                        notes.append(
                            f"attachment={attachment.get('image_id', '')}: {attachment.get('caption', '')}"
                        )
                observations.append(
                    Observation(
                        corpus_id="worldmemarena",
                        sample_id=sample_id,
                        id=f"{sid}/{index}",
                        session_id=sid,
                        sequence=len(observations),
                        timestamp=turn.get("timestamp") or "",
                        speaker=turn["role"],
                        text=turn.get("content", "") + "\n" + "\n".join(notes),
                        media=tuple(media),
                    )
                )
            ends[sid] = len(observations) - 1
        gold = {
            mp["memory_id"]: mp.get("memory_content", "")
            for block in raw.get("memory_points", [])
            for mp in block.get("memory_points", [])
        }
        cases = []
        previous = -1
        for checkpoint in raw["qa_checkpoints"]:
            covered = tuple(checkpoint["covered_sessions"])
            if not covered or any(s not in ends for s in covered):
                raise ValueError("Invalid checkpoint sessions")
            cutoff = max(ends[s] for s in covered)
            if cutoff < previous:
                raise ValueError("Checkpoint timeline is not monotonic")
            previous = cutoff
            scope = MemoryScope(
                corpus_id="worldmemarena",
                sample_id=sample_id,
                max_sequence=cutoff,
                allowed_session_ids=covered,
            )
            for index, qa in enumerate(checkpoint["questions"]):
                cases.append(
                    EvaluationCase(
                        id=f"{sample_id}/{checkpoint['checkpoint_id']}/{index}",
                        query=MemoryQuery(text=qa["question"], scope=scope),
                        answer=qa["answer"],
                        category=qa["question_type"],
                        evidence_ids=tuple(
                            e["image_id"]
                            for e in qa.get("evidence", [])
                            if e.get("image_id")
                        ),
                        evidence_text=tuple(
                            gold[e["memory_id"]]
                            for e in qa.get("evidence", [])
                            if e.get("memory_id") in gold
                        ),
                    )
                )
        yield EvaluationSample(
            id=sample_id, observations=tuple(observations), cases=tuple(cases)
        )
    if selected is not None and found != selected:
        raise ValueError("Official small subset incomplete")
    if not found:
        raise ValueError("No WorldMemArena samples")
