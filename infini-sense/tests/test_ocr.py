"""Streaming transport, complete-output boundaries and hard OCR cancellation."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from openai import APIStatusError
from PIL import Image

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.ocr import DeepSeekOCR, OCRResult
from multimodal_memory.models import MediaRef
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.ocr_check import check_ocr
from multimodal_memory.runtime.retry import ServiceError


def chunk(text: str = "", finish: str | None = None, usage: object = None) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(
        delta=SimpleNamespace(content=text, refusal=None), finish_reason=finish,
    )], usage=usage)


class Stream:
    """Fake async stream with observable closure and endless keepalive mode."""

    def __init__(self, events: list[SimpleNamespace], *, endless: bool = False) -> None:
        self.events, self.endless, self.closed = events, endless, False

    async def __aenter__(self) -> "Stream":
        return self

    async def __aexit__(self, *args: object) -> None:
        self.closed = True

    async def __aiter__(self) -> AsyncIterator[SimpleNamespace]:
        for event in self.events:
            yield event
        while self.endless:
            await asyncio.sleep(0.005)
            yield SimpleNamespace(choices=[], usage=None)


class SDK:
    """Each async client is owned and closed inside the OCR attempt."""

    def __init__(self, call: AsyncMock) -> None:
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=call))
        self.closed = False

    async def __aenter__(self) -> "SDK":
        return self

    async def __aexit__(self, *args: object) -> None:
        self.closed = True


def adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: Stream, **settings: object,
) -> tuple[DeepSeekOCR, MediaRef, AsyncMock, SDK]:
    path = tmp_path / "public.png"
    Image.new("RGB", (64, 64), "white").save(path)
    call = AsyncMock(return_value=stream)
    sdk = SDK(call)
    monkeypatch.setattr("multimodal_memory.adapters.ocr.get_secret", lambda _: "synthetic")
    monkeypatch.setattr("multimodal_memory.adapters.ocr.AsyncOpenAI", lambda **_: sdk)
    return DeepSeekOCR(Settings(ocr_attempts=1, **settings)), media_ref(path, "fixture"), call, sdk


def test_ocr_stream_text_usage_and_request_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stream = Stream([chunk("Total: "), chunk("42.00", "stop"),
                     SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3))])
    ocr, image, call, sdk = adapter(tmp_path, monkeypatch, stream)
    result = ocr.recognize(image)
    assert result.text == "Total: 42.00" and result.usage == {"prompt_tokens": 12, "completion_tokens": 3}
    assert result.cache_status == "fresh" and result.source_usage == result.usage and result.source_call_id
    params = call.call_args.kwargs
    assert params["model"] == "deepseek-ocr-2" and params["stream"] is True
    assert params["stream_options"] == {"include_usage": True}
    assert params["messages"][0]["content"][1]["text"] == "Free OCR."
    assert params["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "reasoning_effort" not in params and "response_format" not in params
    assert stream.closed and sdk.closed and ocr.controller.inflight == 0


@pytest.mark.parametrize("events,reason", [
    ([chunk("private", "length")], "completion token budget"),
    ([chunk("private", "content_filter")], "refused"),
    ([chunk("", "stop")], "Incomplete"),
    ([chunk("private")], "Incomplete"),
    ([chunk("x" * 101, "stop")], "character budget"),
])
def test_ocr_never_publishes_partial_or_filtered_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, events: list[SimpleNamespace], reason: str,
) -> None:
    stream = Stream(events)
    ocr, image, _, sdk = adapter(tmp_path, monkeypatch, stream, ocr_max_characters=100)
    with pytest.raises(ServiceError, match=reason) as caught:
        ocr.recognize(image)
    assert "private" not in str(caught.value) and stream.closed and sdk.closed
    assert ocr.controller.inflight == 0


def test_total_deadline_cancels_continuous_keepalive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stream = Stream([], endless=True)
    ocr, image, _, sdk = adapter(tmp_path, monkeypatch, stream, ocr_timeout=0.025)
    with pytest.raises(ServiceError, match="deadline") as caught:
        ocr.recognize(image)
    assert caught.value.details.category == "transport"
    assert stream.closed and sdk.closed and ocr.controller.inflight == 0


def test_authentication_error_is_redacted_and_not_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ocr, image, call, sdk = adapter(tmp_path, monkeypatch, Stream([]))
    call.side_effect = APIStatusError("private credential", response=httpx.Response(
        401, request=httpx.Request("POST", "https://example.invalid"),
    ), body={"error": {"code": "invalid_api_key", "message": "private credential"}})
    with pytest.raises(ServiceError) as caught:
        ocr.recognize(image)
    assert caught.value.details.category == "authentication" and not caught.value.retryable
    assert "private" not in str(caught.value) and call.call_count == 1 and sdk.closed


def test_transient_failure_retries_full_operation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ocr, image, _, _ = adapter(tmp_path, monkeypatch, Stream([]))
    ocr.settings = Settings(ocr_attempts=2)
    request = AsyncMock(side_effect=[ServiceError("transport", retryable=True), OCRResult(text="complete")])
    monkeypatch.setattr(ocr, "_request", request)
    monkeypatch.setattr("multimodal_memory.runtime.retry.time.sleep", Mock())
    assert ocr.recognize(image).text == "complete" and request.call_count == 2


def test_corrupted_pixels_fail_before_provider_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ocr, image, call, _ = adapter(tmp_path, monkeypatch, Stream([chunk("complete", "stop")]))
    Path(image.path).write_bytes(b"changed")
    with pytest.raises(ValueError):
        ocr.recognize(image)
    assert not call.called


def test_access_check_requires_correct_fixture_recognition(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DeepSeekOCR, "recognize", lambda *args: OCRResult(text="OCR CHECK\nTotal: 42.00 CNY"))
    assert check_ocr(Settings()).result.text.startswith("OCR CHECK")
    monkeypatch.setattr(DeepSeekOCR, "recognize", lambda *args: OCRResult(text="wrong"))
    with pytest.raises(ServiceError, match="incorrect fixture"):
        check_ocr(Settings())
