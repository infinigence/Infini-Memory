"""Regression contract: idle backoff releases scarce API concurrency slots."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any
import pytest
from multimodal_memory.runtime.concurrency import AdaptiveConcurrency
from multimodal_memory.runtime import retry

def test_healthy_request_can_run_during_other_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    controller = AdaptiveConcurrency(1)
    sleeping = Event()
    finish_sleep = Event()
    healthy = Event()
    attempts = 0

    def sleep(seconds: float) -> None:
        assert seconds == 0.5
        sleeping.set()
        assert finish_sleep.wait(3)

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise retry.ServiceError('temporary JSON', retryable=True)
        return 'recovered'

    def other() -> str:
        controller.acquire()
        try:
            healthy.set()
            return 'healthy'
        finally:
            controller.release(success=True)
    monkeypatch.setattr(retry.time, 'sleep', sleep)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(retry.call_with_retry, operation, 2, controller)
        assert sleeping.wait(2)
        snapshot = controller.snapshot()
        second = pool.submit(other)
        passed = healthy.wait(0.3)
        finish_sleep.set()
        assert first.result(timeout=2) == 'recovered' and second.result(timeout=2) == 'healthy'
    assert snapshot['inflight'] == 0
    assert passed
    assert attempts == 2 and controller.snapshot()['inflight'] == 0 and (controller.peak == 1)

@pytest.mark.parametrize('with_controller', [False, True])
def test_backoff_durations_attempts_and_capacity(monkeypatch: pytest.MonkeyPatch, with_controller: bool) -> None:
    controller = AdaptiveConcurrency(2) if with_controller else None
    durations = []
    attempts = 0

    def sleep(seconds: float) -> None:
        durations.append(seconds)
        if controller:
            assert controller.inflight == 0

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        if controller:
            assert controller.inflight == 1
        if attempts < 8:
            raise retry.ServiceError('synthetic', retryable=True)
        return 'ok'
    monkeypatch.setattr(retry.time, 'sleep', sleep)
    assert retry.call_with_retry(operation, 8, controller) == 'ok'
    assert durations == [0.5, 1, 2, 4, 8, 15, 15] and attempts == 8
    if controller:
        assert controller.inflight == 0 and controller.failures == 0

@pytest.mark.parametrize('error', [retry.ServiceError('fatal'), ValueError('ordinary'), KeyboardInterrupt(), SystemExit(2)])
def test_terminal_errors_preserve_identity_without_sleep(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    controller = AdaptiveConcurrency(1)

    def fail() -> Any:
        raise error

    def sleep(seconds: float) -> None:
        raise AssertionError('unexpected backoff')
    monkeypatch.setattr(retry.time, 'sleep', sleep)
    with pytest.raises(type(error)) as caught:
        retry.call_with_retry(fail, 4, controller)
    assert caught.value is error and controller.inflight == 0

def test_exhausted_last_attempt_does_not_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    controller = AdaptiveConcurrency(1)
    delays = []
    attempts = 0
    error = retry.ServiceError('retry', retryable=True)
    monkeypatch.setattr(retry.time, 'sleep', delays.append)

    def fail() -> None:
        nonlocal attempts
        attempts += 1
        raise error
    with pytest.raises(retry.ServiceError) as caught:
        retry.call_with_retry(fail, 3, controller)
    assert caught.value is error and delays == [0.5, 1] and (attempts == 3) and (controller.inflight == 0)

def test_backoff_interruption_does_not_hold_a_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    controller = AdaptiveConcurrency(1)
    inside = []

    def sleep(seconds: float) -> None:
        inside.append(controller.inflight)
        raise KeyboardInterrupt()

    def fail() -> None:
        raise retry.ServiceError('retry', retryable=True)
    monkeypatch.setattr(retry.time, 'sleep', sleep)
    with pytest.raises(KeyboardInterrupt):
        retry.call_with_retry(fail, 2, controller)
    assert inside == [0] and controller.inflight == 0

def test_congestion_uses_original_controller_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    controller = AdaptiveConcurrency(4)
    attempts = 0
    snapshots = []
    real_acquire = controller.acquire

    def acquire() -> float:
        if snapshots:
            controller.cooldown = 0
        return real_acquire()
    real_release = controller.release

    def release(**kwargs: Any) -> None:
        real_release(**kwargs)
        snapshots.append(controller.snapshot())
    monkeypatch.setattr(controller, 'acquire', acquire)
    monkeypatch.setattr(controller, 'release', release)

    def sleep(seconds: float) -> None:
        raise AssertionError('congestion must use shared cooldown')
    monkeypatch.setattr(retry.time, 'sleep', sleep)

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise retry.ServiceError('429', retryable=True, congested=True)
        return 'ok'
    assert retry.call_with_retry(operation, 2, controller) == 'ok'
    assert snapshots[0]['limit'] == 2 and snapshots[0]['congestion_events'] == 1
    assert controller.inflight == 0 and controller.failures == 1
