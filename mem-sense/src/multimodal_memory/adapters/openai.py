"""Bounded OpenAI-compatible visual generation using OPENAI_API_KEY."""

import json
from os import getenv as get_secret
from typing import Any, Literal

from openai import APIError, OpenAI

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.generation import reader_prompt
from multimodal_memory.models import AnswerResult, Evidence, MemoryQuery
from multimodal_memory.runtime.concurrency import AdaptiveConcurrency
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import (
    ProviderFailureLabel, ServiceError, ServiceFailureDetails, call_with_retry,
)


_PROVIDER_LABELS: dict[str, ProviderFailureLabel] = {
    "content_filter": "content_filter",
    "content_policy_violation": "content_policy_violation",
    "InvalidParameter": "invalid_parameter",
    "invalid_parameter": "invalid_parameter",
    "invalid_request_error": "invalid_request",
    "invalid_api_key": "invalid_api_key",
    "authentication_error": "authentication_error",
    "rate_limit_exceeded": "rate_limit_exceeded",
    "insufficient_quota": "insufficient_quota",
    "server_error": "server_error",
}


def _provider_label(value: object) -> ProviderFailureLabel | None:
    if value is None:
        return None
    return _PROVIDER_LABELS.get(value, "unknown") if isinstance(value, str) else "unknown"


def _failure_details(error: APIError) -> ServiceFailureDetails:
    status = getattr(error, "status_code", None)
    body = error.body
    nested = body.get("error") if isinstance(body, dict) else None
    metadata = nested if isinstance(nested, dict) else {}
    code = _provider_label(error.code if error.code is not None else metadata.get("code"))
    kind = _provider_label(error.type if error.type is not None else metadata.get("type"))
    if status is None:
        category = "transport"
    elif code in ("content_filter", "content_policy_violation") or kind in (
        "content_filter", "content_policy_violation"
    ):
        category = "content_filter"
    elif status in (401, 403):
        category = "authentication"
    elif status == 429:
        category = "rate_limit"
    elif status >= 500:
        category = "server_error"
    elif status in (400, 404, 422):
        category = "invalid_request"
    else:
        category = "unknown"
    return ServiceFailureDetails(
        http_status=status, category=category, provider_code=code, provider_type=kind
    )


class OpenAIClient:
    """Keep retry control in the application and credentials out of run manifests."""

    def __init__(self, settings: Settings) -> None:
        key = get_secret("OPENAI_API_KEY")
        if not key:
            raise ServiceError("OPENAI_API_KEY environment variable is missing")
        self.settings = settings
        self.reader_controller = AdaptiveConcurrency(settings.reader_concurrency)
        self.judge_controller = AdaptiveConcurrency(settings.judge_concurrency)
        self.subagent_controller = AdaptiveConcurrency(settings.subagent_concurrency)
        self.key_controller = AdaptiveConcurrency(settings.retrieval_key_concurrency)
        self.curator_controller = AdaptiveConcurrency(settings.curator_concurrency)
        self.timeline_controller = AdaptiveConcurrency(settings.timeline_concurrency)
        self.referent_controller = AdaptiveConcurrency(settings.referent_concurrency)
        self.zoom_controller = AdaptiveConcurrency(settings.zoom_concurrency)
        self.client = OpenAI(
            api_key=key,
            base_url=settings.base_url,
            max_retries=0,
            timeout=settings.timeout,
        )

    def complete(
        self, messages: list[dict[str, Any]], model: str, *,
        operation: Literal["reader", "judge", "subagent", "key", "curator", "timeline", "referent", "referent_fallback", "zoom"] = "reader",
    ) -> tuple[dict[str, Any], dict[str, int]]:
        """Validate completion and JSON inside the full retry boundary."""

        def request() -> tuple[dict[str, Any], dict[str, int]]:
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_completion_tokens=(
                        self.settings.subagent_max_completion_tokens
                        if operation == "subagent"
                        else self.settings.referent_max_completion_tokens
                        if operation in ("referent", "referent_fallback")
                        else self.settings.max_completion_tokens
                    ),
                    reasoning_effort=(
                        self.settings.retrieval_key_reasoning_effort
                        if operation == "key"
                        else self.settings.curator_reasoning_effort
                        if operation == "curator"
                        else self.settings.timeline_reasoning_effort
                        if operation == "timeline"
                        else self.settings.referent_reasoning_effort
                        if operation == "referent"
                        else self.settings.referent_fallback_reasoning_effort
                        if operation == "referent_fallback"
                        else self.settings.zoom_reasoning_effort
                        if operation == "zoom"
                        else self.settings.reasoning_effort
                    ),
                    response_format={"type": "json_object"},
                )
            except APIError as exc:
                status = getattr(exc, "status_code", None)
                details = _failure_details(exc)
                transient = details.category != "content_filter" and (
                    status is None or status == 429 or status >= 500
                )
                raise ServiceError(
                    f"LLM service failed; HTTP {status}",
                    retryable=transient,
                    congested=transient,
                    details=details,
                ) from None
            try:
                choice = response.choices[0]
                if choice.finish_reason == "content_filter":
                    raise ServiceError(
                        "LLM completion blocked by content filter",
                        details=ServiceFailureDetails(
                            category="content_filter", provider_code="content_filter"
                        ),
                    )
                if getattr(choice.message, "refusal", None):
                    raise ServiceError(
                        "LLM completion refused",
                        details=ServiceFailureDetails(category="content_filter"),
                    )
                if choice.finish_reason != "stop" or not choice.message.content:
                    raise ValueError("incomplete")
                parsed = json.loads(choice.message.content)
                if not isinstance(parsed, dict):
                    raise TypeError("object")
            except (ValueError, IndexError, TypeError):
                raise ServiceError(
                    "Invalid LLM JSON completion", retryable=True
                ) from None
            if operation == "reader":
                try:
                    _validate_reader_shape(parsed)
                except ServiceError as exc:
                    raise ServiceError(str(exc), retryable=True) from None
            usage = response.usage
            return parsed, (
                {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                }
                if usage
                else {}
            )

        return call_with_retry(
            request,
            self.settings.attempts,
            {"judge": self.judge_controller, "reader": self.reader_controller,
             "subagent": self.subagent_controller, "key": self.key_controller,
             "curator": self.curator_controller,
             "timeline": self.timeline_controller,
             "referent": self.referent_controller,
             "referent_fallback": self.referent_controller,
             "zoom": self.zoom_controller}[operation],
        )

    def close(self) -> None:
        """Release HTTP connections."""
        self.client.close()


HISTORY_IMAGE_LABEL = "History image ID: "


def history_image_label(image_id: str, source_id: str | None = None) -> str:
    """Name a history image and, when bound, the observation it is attached to."""
    label = HISTORY_IMAGE_LABEL + image_id
    return label if source_id is None else f"{label} (attached to observation [{source_id}])"


def is_history_image_label(text: str, image_id: str) -> bool:
    """Match plain and observation-bound labels for exactly this image ID."""
    label = HISTORY_IMAGE_LABEL + image_id
    return text == label or text.startswith(label + " (attached to observation [")


def build_reader_messages(
    query: MemoryQuery, evidence: Evidence, settings: Settings,
) -> list[dict[str, Any]]:
    """Build fresh Reader messages in the original image encoding order."""
    content: list[dict[str, Any]] = [{"type": "text", "text": evidence.text}]
    for image in evidence.images:
        source_id = (
            evidence.image_sources.get(image.id) if settings.reader_image_binding else None
        )
        content.extend(
            [
                {"type": "text", "text": history_image_label(image.id, source_id)},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": encode_media(
                            image,
                            settings.image_max_edge,
                            settings.image_bytes,
                        )[0],
                        "detail": "high",
                    },
                },
            ]
        )
        if image.id in evidence.image_keys:
            content.append({
                "type": "text",
                "text": f"Derived description of {image.id}: {evidence.image_keys[image.id]}",
            })
    text = f"Available observation IDs: {json.dumps(list(evidence.citations))}\nQuestion date: {query.timestamp}\nQuestion: {query.text}"
    if query.options:
        text += "\nOptions:\n" + json.dumps(query.options, ensure_ascii=False)
    content.append({"type": "text", "text": text})
    for image in query.images:
        content.extend(
            [
                {"type": "text", "text": f"Question image ID: {image.id}"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": encode_media(
                            image,
                            settings.image_max_edge,
                            settings.image_bytes,
                        )[0],
                        "detail": "high",
                    },
                },
            ]
        )
    return [
        {"role": "system", "content": reader_prompt(settings.reader_prompt_variant)},
        {"role": "user", "content": content},
    ]


def _validate_reader_shape(parsed: dict[str, Any]) -> tuple[str, list[str]]:
    """Apply the original Reader field contract without coercion or semantics."""
    answer = parsed.get("text")
    citations = parsed.get("citations", [])
    if not isinstance(answer, str):
        raise ServiceError("Invalid answer: text must be a string")
    if not answer.strip():
        raise ServiceError("Invalid answer: text must be nonempty")
    if not isinstance(citations, list):
        raise ServiceError("Invalid answer: citations must be a list")
    if any(not isinstance(c, str) for c in citations):
        raise ServiceError("Invalid answer: citations must contain only strings")
    return answer, citations


def parse_reader_answer(
    parsed: dict[str, Any], usage: dict[str, int], evidence: Evidence,
) -> AnswerResult:
    """Validate Reader fields and preserve the original provenance trace."""
    answer, citations = _validate_reader_shape(parsed)
    return AnswerResult(
        text=answer.strip(),
        citations=tuple(c for c in citations if c in evidence.citations),
        usage=usage,
        trace={
            "invalid_citations": [
                c for c in citations if c not in evidence.citations
            ],
            "evidence_ids": list(evidence.citations),
            "image_ids": [i.id for i in evidence.images],
            "omitted_images": list(evidence.omitted_images),
            "truncated": evidence.truncated,
        },
    )


class OpenAIAnswerGenerator:
    """Exactly one generation operation, without planning or review loops."""

    def __init__(self, client: OpenAIClient) -> None:
        self.client = client

    def answer(self, query: MemoryQuery, evidence: Evidence) -> AnswerResult:
        """Build, request and validate one bounded Reader completion."""
        messages = build_reader_messages(query, evidence, self.client.settings)
        parsed, usage = self.client.complete(messages, self.client.settings.reader_model)
        return parse_reader_answer(parsed, usage, evidence)
