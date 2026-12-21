"""Controlled valid thread schedules distinguish FIFO from newcomer bypass."""
from concurrent.futures import ThreadPoolExecutor
from threading import Condition,Event,current_thread
import pytest
from multimodal_memory.runtime.concurrency import FairNativeAdmission
from multimodal_memory.runtime.concurrency import AdaptiveConcurrency


class DelayedWakeCondition(Condition):
    """Let a notified old waiter lose the CPU while retaining its pending request."""
    def __init__(self) -> None:
        super().__init__();self.waiting=Event();self.notified=Event();self.resume=Event();self.old_name: str|None=None;self.delayed=False
    def wait(self, timeout: float|None=None) -> bool:
        old=current_thread().name==self.old_name
        if old:self.waiting.set()
        result=super().wait(timeout)
        if old and not self.delayed:
            self.delayed=True;self.release();self.notified.set()
            try:assert self.resume.wait(2)
            finally:self.acquire()
        return result


@pytest.mark.parametrize('kind',[AdaptiveConcurrency,FairNativeAdmission])
def test_old_waiter_admission_under_newcomer_barging_schedule(kind: type[AdaptiveConcurrency]) -> None:
    controller=kind(1,1);condition=DelayedWakeCondition();controller.condition=condition
    controller.acquire();entered_old=Event();entered_new=Event();order=[]
    def enter(old: bool) -> None:
        if old:condition.old_name=current_thread().name
        controller.acquire();order.append('old' if old else 'new');(entered_old if old else entered_new).set();controller.release(success=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first=pool.submit(enter,True);assert condition.waiting.wait(2)
        controller.release(success=True);assert condition.notified.wait(2)
        second=pool.submit(enter,False)
        try:
            if kind is AdaptiveConcurrency:assert entered_new.wait(2) and not entered_old.is_set()
            else:assert not entered_new.wait(.05)
        finally:condition.resume.set()
        first.result(timeout=2);second.result(timeout=2)
    assert order==(['new','old'] if kind is AdaptiveConcurrency else ['old','new'])
    assert controller.snapshot()['inflight']==0 and controller.snapshot()['peak']==1


def test_interrupted_waiter_is_removed_and_later_request_can_enter(monkeypatch: pytest.MonkeyPatch) -> None:
    controller=FairNativeAdmission(1,1);controller.acquire()
    original=controller.condition.wait
    def interrupted(timeout: float|None=None) -> bool:raise InterruptedError('synthetic interrupted wait')
    monkeypatch.setattr(controller.condition,'wait',interrupted)
    with pytest.raises(InterruptedError):controller.acquire()
    assert not controller._pending
    monkeypatch.setattr(controller.condition,'wait',original);controller.release(success=True)
    with ThreadPoolExecutor(max_workers=1) as pool:pool.submit(controller.acquire).result(timeout=2)
    controller.release(success=True);assert controller.snapshot()['inflight']==0


def test_original_aimd_and_shared_cooldown_capacity_are_preserved() -> None:
    controllers=[AdaptiveConcurrency(8),FairNativeAdmission(8)]
    for controller in controllers:
        assert controller.limit==4
        for _ in range(8):controller.acquire();controller.release(success=True)
        assert controller.limit==5
        controller.acquire();controller.release(success=False,congested=True,delay=.05)
        assert controller.limit==2
        waited=controller.acquire();assert waited>=.04;controller.release(success=True)
    assert controllers[0].snapshot()==controllers[1].snapshot()


def test_fifo_can_fill_multiple_slots_without_waiting_for_release() -> None:
    controller=FairNativeAdmission(4,4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in [pool.submit(controller.acquire) for _ in range(4)]:result.result(timeout=2)
    assert controller.snapshot()['inflight']==controller.snapshot()['peak']==4
    for _ in range(4):controller.release(success=True)
    assert not controller._pending


def test_only_native_adapter_uses_fair_admission() -> None:
    """Reader and Judge retain the original controller while native uses FIFO."""
    from multimodal_memory.adapters import openai
    from multimodal_memory.adapters.rerank import DashScopeReranker
    from multimodal_memory.runtime.config import Settings
    assert openai.AdaptiveConcurrency is AdaptiveConcurrency
    settings=Settings();controller=DashScopeReranker(settings).controller
    assert isinstance(controller,FairNativeAdmission)
    assert controller.maximum==settings.rerank_concurrency
    assert controller.limit==min(4,settings.rerank_concurrency)
