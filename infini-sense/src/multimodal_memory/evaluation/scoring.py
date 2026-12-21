"""Frozen official QA rubrics, outside retrieval and answer generation."""

from pathlib import Path

from multimodal_memory.adapters.openai import OpenAIClient
from multimodal_memory.evaluation.models import EvaluationCase, JudgeScore
from multimodal_memory.evaluation.memlens_scoring import judge_prompt, parse_memlens_score, prepare_memlens_prediction
from multimodal_memory.evaluation.memeye_scoring import JUDGE_BANDS, extract_choice, judge_effective
from multimodal_memory.runtime.retry import ServiceError


class OfficialQAScorer:
    """Dataset scoring varies; the memory system never sees reference labels."""

    def __init__(self, client: OpenAIClient) -> None:
        self.client = client

    def score(self, dataset: str, case: EvaluationCase, prediction: str) -> JudgeScore:
        """Validate a native judge score and preserve the original five-band value."""
        directory = Path(__file__).parent / "datasets"
        if dataset == "memeye" and case.query.options:
            # Official rotated MCQ: exact option-letter match, no judge call.
            choice = extract_choice(prediction, set(case.query.options))
            value = float(choice == case.answer.strip().upper())
            return JudgeScore(score=value, raw_score=value, label=choice)
        if dataset == "memlens":
            prediction, auto_zero = prepare_memlens_prediction(prediction)
            if auto_zero:
                return JudgeScore(score=0, raw_score=0, label="word_limit", reasoning="Official 500-word guard")
            prompt = judge_prompt(case, prediction)
        elif dataset == "mem-gallery":
            prompt = (
                (directory / "gallery.txt")
                .read_text()
                .replace("{{question}}", case.query.text)
                .replace("{{ground_truth}}", case.answer)
                .replace("{{model_output}}", prediction)
            )
        elif dataset == "memeye":
            prompt = (
                (directory / "memeye.txt")
                .read_text(encoding="utf-8")
                .replace("{{question}}", case.query.text)
                .replace("{{ground_truth}}", case.answer)
                .replace("{{model_output}}", prediction)
            )
        elif dataset == "worldmemarena":
            prompt = (
                (directory / "world.txt")
                .read_text()
                .format(
                    question=case.query.text,
                    reference_answer=case.answer,
                    key_memory_points="\n".join(case.evidence_text)
                    or "No evidence available.",
                    response=prediction,
                )
            )
        else:
            raise ValueError("Unknown scoring dataset")
        result, _ = self.client.complete(
            [{"role": "user", "content": prompt}],
            self.client.settings.judge_model,
            operation="judge",
        )
        if dataset == "memlens":
            value = parse_memlens_score(result)
            return JudgeScore(score=value, raw_score=value, reasoning=str(result.get("reasoning", "")))
        if dataset == "mem-gallery":
            value = result.get("score")
            if type(value) not in (int, float) or value not in (0, 0.25, 0.5, 0.75, 1):
                raise ServiceError("Invalid gallery rubric score")
            effective = 0.0 if value <= 0.25 else 0.5 if value == 0.5 else 1.0
            return JudgeScore(
                score=effective,
                raw_score=value,
                reasoning=str(result.get("reasoning", "")),
            )
        if dataset == "memeye":
            value = result.get("score")
            if type(value) not in (int, float) or value not in JUDGE_BANDS:
                raise ServiceError("Invalid MemEye rubric score")
            return JudgeScore(
                score=judge_effective(value),
                raw_score=value,
                reasoning=str(result.get("reasoning", "")),
            )
        label = result.get("evaluation_result", result.get("label"))
        if label not in ("Correct", "Hallucination", "Omission"):
            raise ServiceError("Invalid WorldMemArena label")
        return JudgeScore(
            score=float(label == "Correct"),
            raw_score=float(label == "Correct"),
            label=label,
            reasoning=str(result.get("reasoning", "")),
        )
