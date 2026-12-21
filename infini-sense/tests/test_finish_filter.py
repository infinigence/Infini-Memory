"""Terminal SDK completion filters must not become retries or partial answers."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai.types.chat import ChatCompletion

from multimodal_memory.adapters.openai import OpenAIAnswerGenerator, OpenAIClient
from multimodal_memory.evaluation.artifacts import load_records
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
from multimodal_memory.evaluation.runner import evaluate_samples
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.models import AnswerResult, MemoryQuery, MemoryScope, MemoryUnit, Observation
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError
from multimodal_memory.service import MemoryService


def completion(reason: str, content: str | None) -> ChatCompletion:
    """Construct a real SDK response type without an HTTP request."""
    return ChatCompletion.model_validate({
        'id':'synthetic','created':0,'model':'deepseek-v4.1-flash-1017','object':'chat.completion',
        'choices':[{'index':0,'finish_reason':reason,
                    'message':{'role':'assistant','content':content,'refusal':None}}],
        'usage':{'prompt_tokens':10,'completion_tokens':2,'total_tokens':12},
    })


def client_fixture(monkeypatch: pytest.MonkeyPatch, responses: object) -> tuple[OpenAIClient, Mock, Mock]:
    """Observe calls and retries; SDK, credentials and sleep are isolated."""
    call=Mock(side_effect=responses) if isinstance(responses,list) else Mock(return_value=responses)
    sdk=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=call)),close=Mock())
    sleep=Mock()
    monkeypatch.setattr('multimodal_memory.adapters.openai.get_secret',lambda _:'synthetic-key')
    monkeypatch.setattr('multimodal_memory.adapters.openai.OpenAI',lambda **_:sdk)
    monkeypatch.setattr('multimodal_memory.runtime.retry.time.sleep',sleep)
    return OpenAIClient(Settings(attempts=4)),call,sleep


@pytest.mark.parametrize('content',[None,'','{"text":"private partial answer","citations":[]}'])
@pytest.mark.parametrize('operation',['reader','judge'])
def test_filter_stops_after_single_call_with_redacted_category(
    monkeypatch: pytest.MonkeyPatch, content: str | None, operation: str
) -> None:
    client,call,sleep=client_fixture(monkeypatch,completion('content_filter',content))
    messages=[{'role':'user','content':'unchanged public input'}]
    try:
        with pytest.raises(ServiceError) as caught:
            client.complete(messages,'deepseek-v4.1-flash-1017',operation=operation)
        assert call.call_count==1 and not sleep.called
        assert call.call_args.kwargs['messages']==messages
        assert call.call_args.kwargs['model']=='deepseek-v4.1-flash-1017'
        assert not caught.value.retryable and not caught.value.congested
        assert caught.value.details is not None
        assert caught.value.details.model_dump()=={
            'http_status':None,'category':'content_filter','provider_code':'content_filter','provider_type':None,
        }
        assert 'private' not in str(caught.value)+caught.value.details.model_dump_json()
    finally:
        client.close()


@pytest.mark.parametrize('first',[
    completion('length','{"text":'),completion('stop','not valid JSON'),
    completion('stop',None),completion('stop','[]'),
])
def test_existing_incomplete_json_recovery_is_unchanged(monkeypatch: pytest.MonkeyPatch, first: ChatCompletion) -> None:
    client,call,sleep=client_fixture(monkeypatch,[first,completion('stop','{"text":"ok"}')])
    try:
        assert client.complete([],'deepseek-v4.1-flash-1017')==({'text':'ok'},{'prompt_tokens':10,'completion_tokens':2})
        assert call.call_count==2 and sleep.call_count==1
    finally:
        client.close()


def test_reader_trace_preserves_filter_and_discards_partial_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    client,call,_=client_fixture(monkeypatch,completion('content_filter','{"text":"private partial answer"}'))
    source=Observation(corpus_id='synthetic',sample_id='a',id='source',session_id='s',sequence=0,text='public history')
    unit=MemoryUnit(id='unit',observation=source,text=source.text)
    service=MemoryService(SimpleNamespace(units=lambda _:(unit,)),OpenAIAnswerGenerator(client),Settings(mode='lexical'))
    try:
        answer=service.query(MemoryQuery(text='history',scope=MemoryScope(corpus_id='synthetic',sample_id='a')))
        assert answer.status=='service_error' and answer.text==''
        assert answer.trace['service_failure']['category']=='content_filter'
        assert 'private' not in answer.model_dump_json() and call.call_count==1
    finally:
        client.close()


def test_judge_filter_persists_null_score_without_changing_reader(
    monkeypatch: pytest.MonkeyPatch,tmp_path: Path
) -> None:
    client,call,_=client_fixture(monkeypatch,completion('content_filter',None))
    query=MemoryQuery(text='history',scope=MemoryScope(corpus_id='mem-gallery',sample_id='a'))
    sample=EvaluationSample(id='a',observations=(),cases=(EvaluationCase(id='case',query=query,answer='reference'),))
    service=SimpleNamespace(settings=Settings(workers=1),repository=SimpleNamespace(units=lambda _:(),clear_views=lambda:None),
                            lexical_views={},query=lambda _:AnswerResult(text='original prediction',trace={'original':True}))
    try:
        metrics=evaluate_samples('mem-gallery',[sample],service,OfficialQAScorer(client),tmp_path,1)
        assert metrics['scored_count']==0 and metrics['failure_count']==1 and call.call_count==1
        prediction=load_records(tmp_path/'predictions.jsonl')['case']
        score=load_records(tmp_path/'scores.jsonl')['case']
        assert prediction['status']=='ok' and prediction['trace']=={'original':True}
        assert score['score'] is None and score['judge_service_failure']['category']=='content_filter'
        assert 'private' not in (tmp_path/'scores.jsonl').read_text()
    finally:
        client.close()
