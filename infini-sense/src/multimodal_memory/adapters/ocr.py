"""DeepSeek OCR streaming text, separate from the Reader JSON contract."""

import asyncio
from collections import OrderedDict
from concurrent.futures import Future
import hashlib
import json
from threading import RLock
from typing import Literal
from uuid import uuid4

from openai import APIError, AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError, model_validator

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.adapters.openai import _failure_details
from multimodal_memory.models import MediaRef
from multimodal_memory.runtime.concurrency import AdaptiveConcurrency
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError, ServiceFailureDetails, call_with_retry
from os import getenv as get_secret


class OCRResult(BaseModel):
    """Literal extracted text and any usage supplied by the streaming provider."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    text: str = Field(min_length=1)
    usage: dict[str, NonNegativeInt] = Field(default_factory=dict)
    cache_status: Literal["fresh", "hit", "shared"] = "fresh"
    source_usage: dict[str, NonNegativeInt] = Field(default_factory=dict)
    source_call_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def reuse_provenance(self) -> "OCRResult":
        """Reused text has a real origin and no newly reported SDK token usage."""
        if self.cache_status != "fresh" and (self.usage or self.source_call_id is None):
            raise ValueError("Reused OCR requires a source call ID and no new usage")
        return self


_MAX_CACHE_ENTRIES = 128
_MAX_CACHE_TEXT_BYTES = 2 * 1024 * 1024


class DeepSeekOCR:
    """One image per request, independent concurrency and a total time limit."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.controller = AdaptiveConcurrency(settings.ocr_concurrency)
        self._cache: OrderedDict[str, OCRResult] = OrderedDict()
        self._cache_text_bytes = 0
        self._inflight: dict[str, Future[OCRResult]] = {}
        self._cache_lock = RLock()

    def recognize(self, image: MediaRef) -> OCRResult:
        """Validate source pixels and retry only complete, bounded OCR operations."""
        url, _ = encode_media(image, self.settings.image_max_edge, self.settings.image_bytes)
        contract = {"schema": "ocr-content-v1", "model": self.settings.ocr_model,
                    "base_url": self.settings.base_url,
                    "payload_sha256": hashlib.sha256(url.encode()).hexdigest(),
                    "image_max_edge": self.settings.image_max_edge, "image_bytes": self.settings.image_bytes,
                    "prompt": "Free OCR.", "temperature": 0, "stream": True,
                    "stream_options": {"include_usage": True},
                    "max_tokens": self.settings.ocr_max_completion_tokens,
                    "max_characters": self.settings.ocr_max_characters}
        key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached.model_copy(deep=True, update={"cache_status": "hit", "usage": {}})
            pending = self._inflight.get(key)
            leader = pending is None
            if pending is None:
                pending = Future()
                self._inflight[key] = pending
        if not leader:
            return pending.result().model_copy(deep=True, update={"cache_status": "shared", "usage": {}})
        try:
            result = call_with_retry(
                lambda: asyncio.run(self._request(url)), self.settings.ocr_attempts, self.controller,
            )
            result = result.model_copy(deep=True, update={
                "cache_status": "fresh", "source_call_id": uuid4().hex, "source_usage": dict(result.usage),
            })
            retained = len(result.text.encode())
            with self._cache_lock:
                if set(result.usage) >= {"prompt_tokens", "completion_tokens"} and retained <= _MAX_CACHE_TEXT_BYTES:
                    self._cache[key] = result.model_copy(deep=True)
                    self._cache_text_bytes += retained
                    while len(self._cache) > _MAX_CACHE_ENTRIES or self._cache_text_bytes > _MAX_CACHE_TEXT_BYTES:
                        _, removed = self._cache.popitem(last=False)
                        self._cache_text_bytes -= len(removed.text.encode())
                pending.set_result(result.model_copy(deep=True))
                self._inflight.pop(key)
            return result
        except BaseException as exc:
            with self._cache_lock:
                pending.set_exception(exc)
                self._inflight.pop(key)
            raise

    async def _request(self, url: str) -> OCRResult:
        """Cancel even a server that sends indefinite keepalive bytes."""
        key = get_secret("OPENAI_API_KEY")
        if not key:
            raise ServiceError("OPENAI_API_KEY environment variable is missing")
        try:
            async with AsyncOpenAI(
                api_key=key, base_url=self.settings.base_url, max_retries=0,
                timeout=self.settings.ocr_timeout,
            ) as client, asyncio.timeout(self.settings.ocr_timeout):
                stream = await client.chat.completions.create(
                    model=self.settings.ocr_model,
                    messages=[{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": url}},
                        {"type": "text", "text": "Free OCR."},
                    ]}],
                    temperature=0, stream=True, stream_options={"include_usage": True},
                    max_tokens=self.settings.ocr_max_completion_tokens,
                )
                parts: list[str] = []
                characters = 0
                finish: str | None = None
                usage: dict[str, int] = {}
                async with stream:
                    async for chunk in stream:
                        if chunk.usage is not None:
                            usage = {"prompt_tokens": chunk.usage.prompt_tokens,
                                     "completion_tokens": chunk.usage.completion_tokens}
                        if not chunk.choices:
                            continue
                        choice = chunk.choices[0]
                        if choice.finish_reason == "content_filter" or choice.delta.refusal:
                            raise ServiceError("OCR completion refused", details=ServiceFailureDetails(category="content_filter"))
                        text = choice.delta.content or ""
                        characters += len(text)
                        if characters > self.settings.ocr_max_characters:
                            raise ServiceError("OCR output exceeds character budget")
                        parts.append(text)
                        if choice.finish_reason:
                            finish = choice.finish_reason
                text = "".join(parts).strip()
                if finish == "length":
                    raise ServiceError("OCR output exceeds completion token budget")
                if finish != "stop" or not text:
                    raise ServiceError("Incomplete OCR completion", retryable=True)
                return OCRResult(text=text, usage=usage)
        except ValidationError:
            raise ServiceError("Invalid OCR usage metadata") from None
        except TimeoutError:
            raise ServiceError(
                "OCR request deadline exceeded", retryable=True, congested=True,
                details=ServiceFailureDetails(category="transport"),
            ) from None
        except APIError as exc:
            details = _failure_details(exc)
            transient = details.category in ("transport", "rate_limit", "server_error")
            raise ServiceError(
                f"OCR service failed; HTTP {details.http_status}", retryable=transient,
                congested=transient, details=details,
            ) from None
