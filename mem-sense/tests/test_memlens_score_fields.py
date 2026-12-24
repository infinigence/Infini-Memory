"""Official MEMLENS JSON fields retain strict binary and conflict boundaries."""

from typing import Any

import pytest

from multimodal_memory.evaluation.memlens_scoring import parse_memlens_score
from multimodal_memory.evaluation.models import EvaluationCase
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.models import MemoryQuery, MemoryScope
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError


@pytest.mark.parametrize("field", ["score", "answer_score"])
@pytest.mark.parametrize("value", [0, 1, 0.0, 1.0])
def test_both_documented_numeric_formats(field: str, value: int | float) -> None:
    assert parse_memlens_score({field: value, "reasoning": "synthetic"}) == value


@pytest.mark.parametrize("field", ["score", "answer_score"])
@pytest.mark.parametrize("value", [True, False, "1", None, .5, 2, -1, float("nan"), float("inf"), [], {}])
def test_no_score_coercion_or_reasoning_inference(field: str, value: Any) -> None:
    with pytest.raises(ServiceError, match="^Invalid MEMLENS binary rubric score$"):
        parse_memlens_score({field: value, "reasoning": "The answer is correct"})


@pytest.mark.parametrize("payload", [
    {}, {"reasoning": "correct"}, {"score": 0, "answer_score": 1},
    {"score": None, "answer_score": 1}, {"score": 1, "answer_score": True},
    {"score": "private content", "answer_score": 1},
])
def test_missing_ambiguous_or_invalid_companion_fails(payload: dict[str, Any]) -> None:
    with pytest.raises(ServiceError) as error:
        parse_memlens_score(payload)
    assert str(error.value) == "Invalid MEMLENS binary rubric score"


def test_matching_numeric_companions_preserve_value() -> None:
    assert parse_memlens_score({"score": 1, "answer_score": 1.0}) == 1


def test_official_response_changes_no_request_or_gallery_boundary() -> None:
    class Client:
        settings = Settings()
        calls: list[tuple[list[dict[str, Any]], str, str]]

        def __init__(self) -> None:
            self.calls = []

        def complete(self, messages: list[dict[str, Any]], model: str, *, operation: str = "reader") -> tuple[dict[str, Any], dict[str, int]]:
            self.calls.append((messages, model, operation))
            return {"answer_score": 1, "reasoning": "synthetic"}, {}

    client = Client()
    case = EvaluationCase(id="synthetic", query=MemoryQuery(text="synthetic question", scope=MemoryScope(corpus_id="memlens", sample_id="s")), answer="synthetic reference")
    scorer = OfficialQAScorer(client)
    result = scorer.score("memlens", case, "synthetic answer")
    assert result.score == result.raw_score == 1
    assert result.reasoning == "synthetic"
    assert len(client.calls) == 1
    assert client.calls[0][1:] == ("deepseek-v4.1-flash-1017", "judge")
    assert '"answer_score"' in client.calls[0][0][0]["content"]
    with pytest.raises(ServiceError, match="Invalid gallery rubric score"):
        scorer.score("mem-gallery", case, "synthetic answer")
