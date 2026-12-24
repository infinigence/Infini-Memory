"""Private dataset and scoring fields never enter the memory service."""

from typing import Literal

from pydantic import Field

from multimodal_memory.models import Contract, MemoryQuery, Observation


class EvaluationCase(Contract):
    """Frozen public query plus private reference and rubric annotations."""

    id: str
    query: MemoryQuery
    answer: str
    category: str = ""
    evidence_ids: tuple[str, ...] = ()
    evidence_text: tuple[str, ...] = ()
    question_subtype: str = ""
    old_answer: str = ""


class EvaluationSample(Contract):
    """An isolated native conversation or lifelong sample."""

    id: str
    observations: tuple[Observation, ...]
    cases: tuple[EvaluationCase, ...]


class JudgeScore(Contract):
    """Validated dataset-specific score and explanation."""

    score: float = Field(ge=0, le=1)
    raw_score: float = Field(ge=0, le=1)
    label: str = ""
    reasoning: str = ""


class RunConfig(Contract):
    """Evaluation identity, scope and complete configuration fingerprint."""

    dataset: Literal["mem-gallery", "memlens", "worldmemarena", "memeye"]
    split: Literal[
        "all", "small", "32k", "64k", "128k", "256k", "agent-195", "mcq", "open"
    ] = "all"
    protocol: str = "visual-hybrid-v1"
    target_questions: int
    fingerprint: str
    settings: dict
