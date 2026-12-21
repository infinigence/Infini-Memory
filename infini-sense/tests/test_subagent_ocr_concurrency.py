"""OCR overlap preserves ordered source provenance and final Reader evidence."""

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from multimodal_memory.adapters.ocr import DeepSeekOCR, OCRResult
from multimodal_memory.models import MediaRef
from multimodal_memory.runtime.retry import ServiceError, ServiceFailureDetails
from test_subagents import setup


def test_out_of_order_ocr_preserves_complete_worker_and_reader_inputs(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=4, ocr_enabled=True)
    units = generator.repository.units(query.scope)
    source_ids = [unit.image.id for unit in units]

    def serial(image: MediaRef) -> OCRResult:
        if image.id == source_ids[1]:
            raise ServiceError("synthetic unavailable", details=ServiceFailureDetails(category="transport"))
        return OCRResult(text="OCR for " + image.id, usage={"prompt_tokens": 7, "completion_tokens": 2})

    generator.settings = generator.settings.model_copy(update={"ocr_concurrency": 1})
    generator.ocr = SimpleNamespace(recognize=serial)
    baseline = generator.answer(query, evidence)
    baseline_messages = calls.call_args.args[0]
    baseline_evidence = reader.call_args.args[1]
    calls.reset_mock()
    reader.reset_mock()
    completed: list[str] = []
    barrier = Barrier(4)
    lock = Lock()

    def parallel(image: MediaRef) -> OCRResult:
        barrier.wait(timeout=5)
        time.sleep((4 - source_ids.index(image.id)) * 0.01)
        with lock:
            completed.append(image.id)
        return serial(image)

    generator.settings = generator.settings.model_copy(update={"ocr_concurrency": 4})
    generator.ocr = SimpleNamespace(recognize=parallel)
    candidate = generator.answer(query, evidence)
    assert completed[0] == source_ids[-1] and set(completed) == set(source_ids)
    assert calls.call_count == reader.call_count == 1
    assert calls.call_args.args[0] == baseline_messages
    assert reader.call_args.args[1] == baseline_evidence
    assert candidate.usage == baseline.usage
    before, after = baseline.trace["delegation"], candidate.trace["delegation"]
    for field in ("ocr_failures", "ocr_calls", "ocr_usage", "subagent_usage", "reader_usage",
                  "batches", "processed_images", "notes_sha256", "notes_characters", "usage_complete"):
        assert before[field] == after[field]
    rows = json.loads(calls.call_args.args[0][1]["content"][0]["text"])["memories"]
    assert [row["image_id"] for row in rows] == source_ids
    assert rows[1]["ocr_unavailable"] and rows[1]["ocr"] == ""


def test_shared_ocr_adapter_keeps_global_capacity_across_queries(tmp_path: Path) -> None:
    generator, query, evidence, _, reader = setup(tmp_path, count=4, ocr_enabled=True, ocr_concurrency=2)
    adapter = DeepSeekOCR(generator.settings)
    active = 0
    peak = 0
    started = 0
    completed: list[str] = []
    lock = Lock()
    first_pair = Barrier(2)

    async def request(url: str) -> OCRResult:
        nonlocal active, peak, started
        with lock:
            active += 1
            peak = max(peak, active)
            first = started < 2
            started += 1
        if first:
            await asyncio.to_thread(first_pair.wait, 5)
        await asyncio.sleep(0.01)
        with lock:
            active -= 1
            completed.append(url)
        return OCRResult(text="literal OCR", usage={"prompt_tokens": 7, "completion_tokens": 2})

    adapter._request = request
    generator.ocr = adapter
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda text: generator.answer(query.model_copy(update={"text": text}), evidence),
                                ("one question", "another question")))
    assert peak == adapter.controller.peak == 2
    assert active == adapter.controller.inflight == 0
    assert len(completed) == 4 and reader.call_count == 2
    assert len(set(completed)) == 4
    assert all(completed.count(url) == 1 for url in set(completed))
    assert all(result.trace["delegation"]["ocr_calls"] == 4 for result in results)
    assert sum(result.trace["delegation"]["ocr_new_calls"] for result in results) == 4
    assert sum(result.trace["delegation"]["ocr_reused_calls"] for result in results) == 4


def test_definitive_parallel_failure_waits_for_started_calls_and_stops_reader(tmp_path: Path) -> None:
    generator, query, evidence, calls, reader = setup(tmp_path, count=4, ocr_enabled=True)
    source_ids = [unit.image.id for unit in generator.repository.units(query.scope)]
    barrier = Barrier(4)
    completed: list[str] = []
    lock = Lock()

    def recognize(image: MediaRef) -> OCRResult:
        barrier.wait(timeout=5)
        if image.id == source_ids[0]:
            raise ServiceError("synthetic refusal", details=ServiceFailureDetails(category="content_filter"))
        time.sleep(0.01)
        with lock:
            completed.append(image.id)
        return OCRResult(text="literal OCR")

    recognize_call = Mock(side_effect=recognize)
    generator.ocr = SimpleNamespace(recognize=recognize_call)
    with pytest.raises(ServiceError, match="synthetic refusal"):
        generator.answer(query, evidence)
    assert recognize_call.call_count == 4
    assert set(completed) == set(source_ids[1:])
    assert not calls.called and not reader.called


@pytest.mark.parametrize("count,concurrency", [(1, 4), (4, 1)])
def test_single_image_or_serial_setting_needs_no_extra_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int, concurrency: int,
) -> None:
    generator, query, evidence, _, _ = setup(tmp_path, count=count, ocr_enabled=True, ocr_concurrency=concurrency)
    generator.ocr = SimpleNamespace(recognize=Mock(return_value=OCRResult(text="literal OCR")))
    forbidden = Mock(side_effect=AssertionError("Unexpected thread pool"))
    monkeypatch.setattr("multimodal_memory.subagents.ThreadPoolExecutor", forbidden)
    result = generator.answer(query, evidence)
    assert result.trace["delegation"]["ocr_calls"] == count
    assert generator.ocr.recognize.call_count == count and not forbidden.called
