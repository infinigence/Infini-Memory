"""Run original SDK adapters with the repaired retry function and real limiters."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Event, Lock
from types import SimpleNamespace
from typing import Any
import pytest
from multimodal_memory.adapters import openai as llm, rerank as rank
from multimodal_memory.models import MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.concurrency import AdaptiveConcurrency
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError

@pytest.mark.parametrize('adapter', ['reader', 'judge', 'rerank'])
def test_actual_adapter_releases_during_invalid_response_backoff(adapter: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from multimodal_memory.runtime import retry
    sleeping = Event()
    release = Event()
    healthy = Event()
    calls = []
    lock = Lock()
    settings = Settings(attempts=2, reader_concurrency=1, judge_concurrency=1, rerank_concurrency=1)

    def sleep(seconds: float) -> None:
        assert seconds == 0.5
        sleeping.set()
        assert release.wait(3)
    monkeypatch.setattr(retry, 'time', SimpleNamespace(sleep=sleep))
    if adapter in ('reader', 'judge'):
        monkeypatch.setattr(llm, 'get_secret', lambda name: 'synthetic-test-key')
        monkeypatch.setattr(llm, 'call_with_retry', retry.call_with_retry)
        client = llm.OpenAIClient(settings)

        def sdk(**kwargs: Any) -> Any:
            with lock:
                calls.append(deepcopy(kwargs))
                number = len(calls)
            if kwargs['messages'][0]['content'] == 'healthy':
                healthy.set()
            content = 'invalid json' if number == 1 else '{"text":"same","citations":[]}'
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=content, refusal=None))], usage=None)
        monkeypatch.setattr(client.client.chat.completions, 'create', sdk)
        controller = client.reader_controller if adapter == 'reader' else client.judge_controller

        def invoke(text: str) -> Any:
            return client.complete([{'role': 'user', 'content': text}], 'deepseek-v4.1-flash-1017', operation=adapter)
    else:
        monkeypatch.setattr(rank, 'get_secret', lambda name: 'synthetic-test-key')
        monkeypatch.setattr(rank, 'call_with_retry', retry.call_with_retry)
        client = rank.DashScopeReranker(settings)
        controller = client.controller
        source = Observation(id='o', corpus_id='synthetic', sample_id='s', session_id='one', sequence=0, text='original')
        hits = [SearchHit(unit=MemoryUnit(id='u', observation=source, text='original'), score=0)]

        def sdk(**kwargs: Any) -> Any:
            with lock:
                calls.append({k: deepcopy(v) for k, v in kwargs.items() if k != 'api_key'})
                number = len(calls)
            if kwargs['query']['text'] == 'healthy':
                healthy.set()
            result = [] if number == 1 else [{'index': 0, 'relevance_score': 0.75}]
            return SimpleNamespace(status_code=200, output={'results': result})
        monkeypatch.setattr(rank.dashscope.TextReRank, 'call', sdk)

        def invoke(text: str) -> Any:
            return client.rerank(MemoryQuery(text=text, scope=MemoryScope(corpus_id='synthetic', sample_id='s')), hits)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(invoke, 'retry')
            assert sleeping.wait(2)
            assert controller.inflight == 0
            second = pool.submit(invoke, 'healthy')
            passed = healthy.wait(1)
            release.set()
            before, after = (first.result(timeout=2), second.result(timeout=2))
        assert passed and len(calls) == 3 and (calls[0] == calls[2])
        assert before == after and controller.inflight == 0 and (controller.peak == 1)
        assert controller.failures == 0
        assert all((call['model'] == ('qwen3-vl-rerank' if adapter == 'rerank' else 'deepseek-v4.1-flash-1017') for call in calls))
    finally:
        release.set()
        if adapter != 'rerank':
            client.close()
