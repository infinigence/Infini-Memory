"""Pinned MEMLENS task rubrics, isolated from the memory system."""

import json
import re
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from multimodal_memory.evaluation.models import EvaluationCase
from multimodal_memory.runtime.retry import ServiceError


class MemLensJudgeResponse(BaseModel):
    """Accept the official numeric field without relaxing binary score validation."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")
    score: int | float = Field(validation_alias=AliasChoices("score", "answer_score"))

    @field_validator("score", mode="before")
    @classmethod
    def binary(cls, value: Any) -> int | float:
        """Reject coercion, booleans and values outside the official binary rubric."""
        if type(value) not in (int, float) or value not in (0, 1):
            raise ValueError("Expected a binary numeric score")
        return value

    @model_validator(mode="before")
    @classmethod
    def consistent_fields(cls, value: Any) -> Any:
        """Never select between contradictory official and local score fields."""
        if isinstance(value, dict) and "score" in value and "answer_score" in value:
            local = cls.binary(value["score"])
            official = cls.binary(value["answer_score"])
            if local != official:
                raise ValueError("Conflicting score fields")
        return value


def parse_memlens_score(result: dict[str, Any]) -> int | float:
    """Parse official or local JSON fields with content-free service errors."""
    try:
        return MemLensJudgeResponse.model_validate(result).score
    except ValidationError:
        raise ServiceError("Invalid MEMLENS binary rubric score") from None

def prepare_memlens_prediction(text: str) -> tuple[str, bool]:
    """Apply upstream special-token parsing, tail policy and word-count guard."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = (
        re.sub(r"<\|[^>]*\|>", "", text)
        .replace("[CONTENT_FILTER_REJECTED]", "")
        .strip()
    )
    if len(text) > 6000:
        text = "[...truncated earlier reasoning...]\n" + text[int(len(text) * 0.7) :]
    return text, len(text.split()) > 500



def judge_prompt(case: EvaluationCase, prediction: str, *, public: bool = False) -> str:
    """Keep the original JSON judge by default and the published prompt for the panel."""
    directory = Path(__file__).parent / "datasets"
    category, subtype = case.category, case.question_subtype
    answer, question = case.answer, case.query.text
    if category == "multi_session_reasoning":
        task = {
            "arithmetic": "MSR_Arithmetic",
            "counting": "MSR_Counting",
            "entity_resolution": "MSR_YesNo"
            if answer.strip() in {"Yes", "No"}
            else "MSR_Counting",
        }.get(subtype, "MSR_Counting")
    elif category == "temporal_reasoning":
        task = {
            "duration_comparison": "TR_DurationComparison",
            "order_ranking": "TR_OrderRanking",
            "temporal_info_extraction": "TR_DateExtraction",
        }.get(subtype, "TR_DateExtraction")
    else:
        task = {
            "knowledge_update": "KU_KnowledgeUpdate",
            "answer_refusal": "AR_AnswerRefusal",
            "information_extraction": "IE_PreviousInfo"
            if subtype == "previnfo"
            else "IE_Entity",
        }.get(category, "IE_Entity")
    templates = json.loads((directory / "memlens.json").read_text())
    prompt = templates["base"].format(
        task_criteria=templates["CRITERIA"][task],
        examples=templates["EXAMPLES"][task],
    )
    reference = (
        "Insufficient information" if category == "answer_refusal" else answer
    )
    if not public:
        prompt += "\n"
    prompt += f"[Current Case]\n<Question>: {question}\n<Standard Answer>: {reference}\n"
    if category == "knowledge_update" and case.old_answer:
        prompt += f"<Old (Outdated) Answer>: {case.old_answer}\n"
    if public:
        return prompt + f"<Student Answer>: {prediction}\n\n[Scoring Rationale]:"
    return (
        prompt
        + f'<Student Answer>: {prediction}\nReturn only JSON {{"score": 0 or 1, "reasoning": "concise rationale"}}.'
    )
