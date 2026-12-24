"""OCR identity, bounded reuse, shared failures and accurate new-call usage."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from multimodal_memory.adapters.ocr import DeepSeekOCR, OCRResult
from multimodal_memory.models import MediaRef
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError, ServiceFailureDetails
from test_subagents import setup, sources


def adapter(root: Path) -> tuple[DeepSeekOCR, MediaRef, AsyncMock]:
    template, query, _, _, _ = setup(root, count=1)
    image = template.repository.units(query.scope)[0].image
    ocr = DeepSeekOCR(Settings(ocr_attempts=1))
    request = AsyncMock(return_value=OCRResult(text="invoice 42", usage={"prompt_tokens": 7, "completion_tokens": 2}))
    ocr._request = request
    return ocr, image, request


def test_hit_keeps_origin_without_rebilling_and_copies_usage(tmp_path: Path) -> None:
    ocr, image, request = adapter(tmp_path)
    first = ocr.recognize(image)
    second = ocr.recognize(image.model_copy(update={"id": "different-id"}))
    assert first.cache_status == "fresh" and second.cache_status == "hit"
    assert second.usage == {} and second.source_usage == first.usage
    assert second.source_call_id == first.source_call_id
    assert request.call_count == 1
    first.usage["prompt_tokens"] = 900
    second.source_usage["prompt_tokens"] = 900
    assert ocr.recognize(image).source_usage == {"prompt_tokens": 7, "completion_tokens": 2}


@pytest.mark.parametrize("usage", [{"prompt_tokens": 7, "completion_tokens": 2}, {}])
def test_concurrent_same_payload_shares_one_operation_and_origin(tmp_path: Path, usage: dict[str, int]) -> None:
    ocr, image, _ = adapter(tmp_path)
    entered = Event()
    release = Event()

    async def request(url: str) -> OCRResult:
        entered.set()
        await asyncio.to_thread(release.wait, 5)
        return OCRResult(text="invoice 42", usage=usage)

    ocr._request = AsyncMock(side_effect=request)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(ocr.recognize, image)
        assert entered.wait(5)
        # Both threads encode and access the same in-flight Future before releasing.
        waiter_ready = Event()
        original = ocr._inflight[next(iter(ocr._inflight))].result
        def wait(timeout: float | None = None) -> OCRResult:
            waiter_ready.set()
            return original(timeout)
        ocr._inflight[next(iter(ocr._inflight))].result = wait
        second = pool.submit(ocr.recognize, image)
        assert waiter_ready.wait(5)
        release.set()
        a, b = first.result(), second.result()
    assert a.cache_status == "fresh" and b.cache_status == "shared"
    assert a.source_call_id == b.source_call_id and b.source_usage == usage and b.usage == {}
    assert ocr._request.call_count == 1 and not ocr._inflight
    assert bool(ocr._cache) == bool(usage)
    ocr.recognize(image)
    assert ocr._request.call_count == (1 if usage else 2)


def test_failed_shared_computation_does_not_poison_next_call(tmp_path: Path) -> None:
    ocr, image, _ = adapter(tmp_path)
    entered, release, waiter_ready = Event(), Event(), Event()
    async def failure(url: str) -> OCRResult:
        entered.set()
        await asyncio.to_thread(release.wait, 5)
        raise ServiceError("synthetic failure")
    ocr._request = AsyncMock(side_effect=failure)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(ocr.recognize, image)
        assert entered.wait(5)
        pending = ocr._inflight[next(iter(ocr._inflight))]
        original = pending.result
        def wait(timeout: float | None = None) -> OCRResult:
            waiter_ready.set()
            return original(timeout)
        pending.result = wait
        second = pool.submit(ocr.recognize, image)
        assert waiter_ready.wait(5)
        release.set()
        for result in (first, second):
            with pytest.raises(ServiceError, match="synthetic failure"):
                result.result()
    assert ocr._request.call_count == 1 and not ocr._cache and not ocr._inflight
    ocr._request = AsyncMock(return_value=OCRResult(text="complete", usage={"prompt_tokens": 1, "completion_tokens": 1}))
    assert ocr.recognize(image).cache_status == "fresh"


@pytest.mark.parametrize("field,value", [
    ("ocr_model", "different-model"), ("base_url", "https://different.invalid"),
    ("image_max_edge", 512), ("image_bytes", 65536),
    ("ocr_max_completion_tokens", 1024), ("ocr_max_characters", 5000),
])
def test_effective_request_and_encoding_settings_invalidate_cache(tmp_path: Path, field: str, value: object) -> None:
    ocr, image, request = adapter(tmp_path)
    ocr.recognize(image)
    ocr.settings = ocr.settings.model_copy(update={field: value})
    assert ocr.recognize(image).cache_status == "fresh" and request.call_count == 2


def test_corrupt_source_is_validated_even_on_cache_hit(tmp_path: Path) -> None:
    ocr, image, request = adapter(tmp_path)
    ocr.recognize(image)
    Path(image.path).write_bytes(b"altered")
    with pytest.raises(ValueError, match="Source image content changed"):
        ocr.recognize(image)
    assert request.call_count == 1


def test_different_encoded_pixels_and_separate_instances_do_not_reuse(tmp_path: Path) -> None:
    ocr, image, request = adapter(tmp_path)
    second_image = sources(tmp_path, 1, "other")[0].image
    first = ocr.recognize(image)
    second = ocr.recognize(second_image)
    assert request.call_count == 2 and first.source_call_id != second.source_call_id
    independent = DeepSeekOCR(ocr.settings)
    independent._request = AsyncMock(return_value=OCRResult(text="invoice 42", usage={"prompt_tokens": 7, "completion_tokens": 2}))
    assert independent.recognize(image).cache_status == "fresh"
    assert independent._request.call_count == 1


@pytest.mark.parametrize("usage", [{}, {"prompt_tokens": 7}, {"completion_tokens": 2}])
def test_missing_or_partial_success_usage_is_not_retained(tmp_path: Path, usage: dict[str, int]) -> None:
    ocr, image, request = adapter(tmp_path)
    request.return_value = OCRResult(text="invoice 42", usage=usage)
    for _ in range(2):
        assert ocr.recognize(image).cache_status == "fresh"
    assert request.call_count == 2 and not ocr._cache


def test_entry_limit_and_text_byte_limit_evict_lru(tmp_path: Path) -> None:
    ocr, image, request = adapter(tmp_path)
    base = ocr.settings
    for index in range(129):
        ocr.settings = base.model_copy(update={"ocr_max_completion_tokens": 100 + index})
        ocr.recognize(image)
    assert len(ocr._cache) == 128
    ocr.settings = base.model_copy(update={"ocr_max_completion_tokens": 100})
    assert ocr.recognize(image).cache_status == "fresh" and request.call_count == 130
    ocr2 = DeepSeekOCR(Settings())
    ocr2._request = AsyncMock(return_value=OCRResult(text="汉" * 400000, usage={"prompt_tokens": 1, "completion_tokens": 1}))
    for index in range(2):
        ocr2.settings = ocr2.settings.model_copy(update={"ocr_max_completion_tokens": 100 + index})
        ocr2.recognize(image)
    assert len(ocr2._cache) == 1 and ocr2._cache_text_bytes == 1200000
    ocr2._request = AsyncMock(return_value=OCRResult(text="汉" * 800000, usage={"prompt_tokens": 1, "completion_tokens": 1}))
    ocr2.settings = ocr2.settings.model_copy(update={"ocr_max_completion_tokens": 200})
    ocr2.recognize(image)
    assert len(ocr2._cache) == 1 and ocr2._cache_text_bytes == 1200000


@pytest.mark.parametrize("arguments", [
    {"cache_status": "hit", "usage": {}},
    {"cache_status": "shared", "usage": {"prompt_tokens": 1}, "source_call_id": "origin"},
    {"cache_status": "hit", "source_call_id": ""},
    {"cache_status": "hit", "source_call_id": "origin", "source_usage": {"prompt_tokens": True}},
])
def test_invalid_reuse_provenance_is_rejected(arguments: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        OCRResult(text="complete", **arguments)


def test_reused_ocr_keeps_query_citations_and_counts_only_new_tokens(tmp_path: Path) -> None:
    generator, query, evidence, _, reader = setup(tmp_path, count=2)
    generator.settings = Settings(ocr_enabled=True)
    ocr = DeepSeekOCR(generator.settings)
    ocr._request = AsyncMock(return_value=OCRResult(text="complete", usage={"prompt_tokens": 7, "completion_tokens": 2}))
    generator.ocr = ocr
    first = generator.answer(query, evidence)
    second = generator.answer(query.model_copy(update={"text": "different question"}), evidence)
    assert ocr._request.call_count == 2 and reader.call_count == 2
    assert first.usage == {"prompt_tokens": 34, "completion_tokens": 9}
    assert second.usage == {"prompt_tokens": 20, "completion_tokens": 5}
    assert first.trace["delegation"]["ocr_new_calls"] == 2
    assert second.trace["delegation"]["ocr_new_calls"] == 0
    assert second.trace["delegation"]["ocr_reused_calls"] == 2
    assert second.trace["delegation"]["usage_complete"]
    assert reader.call_args_list[0].args[1] == reader.call_args_list[1].args[1]


def test_shared_origin_missing_usage_remains_unknown_in_trace(tmp_path: Path) -> None:
    generator, query, evidence, _, _ = setup(tmp_path, count=2)
    generator.settings = Settings(ocr_enabled=True)
    generator.ocr = SimpleNamespace(recognize=lambda image: OCRResult(
        text="complete", cache_status="shared", source_call_id="real-origin",
    ))
    result = generator.answer(query, evidence)
    assert not result.trace["delegation"]["usage_complete"]
    assert result.trace["delegation"]["ocr_new_calls"] == 0
    assert result.trace["delegation"]["ocr_reused_calls"] == 2
    assert result.usage == {"prompt_tokens": 20, "completion_tokens": 5}


def test_failed_logical_ocr_calls_do_not_claim_new_sdk_count(tmp_path: Path) -> None:
    generator, query, evidence, _, _ = setup(tmp_path, count=2)
    generator.settings = Settings(ocr_enabled=True)
    def failure(image: MediaRef) -> OCRResult:
        raise ServiceError("synthetic failure", details=ServiceFailureDetails(category="transport"))
    generator.ocr = SimpleNamespace(recognize=failure)
    result = generator.answer(query, evidence)
    trace = result.trace["delegation"]
    assert trace["ocr_new_calls"] == trace["ocr_reused_calls"] == 0
    assert trace["ocr_failed_logical_calls"] == 2 and trace["ocr_failed_new_calls"] is None
    assert not trace["usage_complete"]
