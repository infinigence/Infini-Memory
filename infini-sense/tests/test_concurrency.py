"""Adaptive slot limits and congestion burst semantics."""

from multimodal_memory.runtime.concurrency import AdaptiveConcurrency


def test_success_recovers_capacity_and_burst_shrinks_once() -> None:
    controller = AdaptiveConcurrency(8, 4)
    for _ in range(8):
        controller.acquire()
        controller.release(success=True)
    assert controller.limit == 5
    controller.acquire()
    controller.acquire()
    controller.release(success=False, congested=True, delay=10)
    assert controller.limit == 2
    controller.release(success=False, congested=True, delay=10)
    assert controller.limit == 2
    assert controller.snapshot()["inflight"] == 0
