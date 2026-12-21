"""Reader shape errors share the original transport/JSON retry pool."""
from __future__ import annotations
from copy import deepcopy
from types import SimpleNamespace
from typing import Any
import json
import httpx
from openai import APIStatusError
import pytest
from multimodal_memory.adapters import openai as a
from multimodal_memory.models import Evidence
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError

BAD=[({'text':None},'text must be a string'),({'text':' '},'text must be nonempty'),({'text':'answer','citations':None},'citations must be a list'),({'text':'answer','citations':[True]},'citations must contain only strings')]
GOOD={'text':'answer','citations':['source','unknown','source']}


def completion(payload:Any,*,raw:bool=False,finish:str='stop',refusal:str|None=None)->Any:
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish,message=SimpleNamespace(content=payload if raw else json.dumps(payload),refusal=refusal))],usage=SimpleNamespace(prompt_tokens=11,completion_tokens=3))


def client_for(monkeypatch:pytest.MonkeyPatch,events:list[Any])->tuple[a.OpenAIClient,list[dict[str,Any]]]:
    monkeypatch.setattr(a,'get_secret',lambda _: 'synthetic-no-model-key')
    monkeypatch.setattr('multimodal_memory.runtime.retry.time.sleep',lambda _:None)
    client=a.OpenAIClient(Settings(attempts=4));calls=[]
    def sdk(**kwargs:Any)->Any:
        calls.append(deepcopy(kwargs));event=events[len(calls)-1]
        if isinstance(event,Exception):raise event
        return event
    monkeypatch.setattr(client.client.chat.completions,'create',sdk)
    return client,calls


@pytest.mark.parametrize('payload,message',BAD)
def test_bad_reader_shape_recovers_inside_same_pool(payload:dict[str,Any],message:str,monkeypatch:pytest.MonkeyPatch)->None:
    client,calls=client_for(monkeypatch,[completion(payload),completion(GOOD)])
    try:
        parsed,usage=client.complete([{'role':'user','content':'public'}],client.settings.reader_model)
        assert parsed==GOOD and usage=={'prompt_tokens':11,'completion_tokens':3}
        assert len(calls)==2 and calls[0]==calls[1]
    finally:client.close()


@pytest.mark.parametrize('payload,message',BAD)
def test_exhausted_shape_keeps_original_error_and_exact_total_four(payload:dict[str,Any],message:str,monkeypatch:pytest.MonkeyPatch)->None:
    client,calls=client_for(monkeypatch,[completion(payload)]*4+[completion(GOOD)])
    try:
        with pytest.raises(ServiceError,match=message) as caught:client.complete([{'role':'user','content':'public'}],client.settings.reader_model)
        assert caught.value.retryable is True and caught.value.congested is False and len(calls)==4
    finally:client.close()


@pytest.mark.parametrize('payload',[{'text':'UNKNOWN'}, {'text':'answer'}, {'text':'answer','citations':[]}, {'text':'answer','citations':['unknown','','source','source'],'extra':42}])
def test_first_legal_reader_never_replays_for_semantics(payload:dict[str,Any],monkeypatch:pytest.MonkeyPatch)->None:
    client,calls=client_for(monkeypatch,[completion(payload),completion({'text':'should never be read'})])
    try:
        parsed,usage=client.complete([{'role':'user','content':'public'}],client.settings.reader_model)
        assert parsed==payload and len(calls)==1
        expected=tuple(c for c in payload.get('citations',[]) if c=='source')
        answer=a.parse_reader_answer(parsed,usage,Evidence(citations=('source',)))
        assert answer.text==payload['text'].strip() and answer.citations==expected
        assert answer.trace['invalid_citations']==[c for c in payload.get('citations',[]) if c!='source']
    finally:client.close()


@pytest.mark.parametrize('operation',['judge','subagent'])
@pytest.mark.parametrize('payload,message',BAD)
def test_other_operations_keep_original_json_object_contract(operation:str,payload:dict[str,Any],message:str,monkeypatch:pytest.MonkeyPatch)->None:
    client,calls=client_for(monkeypatch,[completion(payload),completion(GOOD)])
    try:
        parsed,_=client.complete([{'role':'user','content':'public'}],client.settings.reader_model,operation=operation)
        assert parsed==payload and len(calls)==1
    finally:client.close()


@pytest.mark.parametrize('payload,message',BAD)
def test_external_parse_retains_original_nonretryable_guard(payload:dict[str,Any],message:str)->None:
    with pytest.raises(ServiceError,match=message) as caught:a.parse_reader_answer(payload,{},Evidence())
    assert caught.value.retryable is False


@pytest.mark.parametrize('events,expected',[([completion('{',raw=True),completion({'text':None}),completion('[]',raw=True),completion(GOOD)],4),([completion({'text':None}),completion('{',raw=True),completion(GOOD),completion({'text':'never'})],3)])
def test_raw_json_and_shape_have_one_shared_total_pool(events:list[Any],expected:int,monkeypatch:pytest.MonkeyPatch)->None:
    client,calls=client_for(monkeypatch,events)
    try:assert client.complete([{'role':'user','content':'public'}],client.settings.reader_model)[0]==GOOD and len(calls)==expected
    finally:client.close()


@pytest.mark.parametrize('kind',['authentication','invalid_http','content_http_503','content_finish','refusal'])
def test_original_nonretryable_failures_stop_before_shape(kind:str,monkeypatch:pytest.MonkeyPatch)->None:
    if kind in ('content_finish','refusal'):event=completion({},finish='content_filter' if kind=='content_finish' else 'stop',refusal='blocked' if kind=='refusal' else None)
    else:
        status={'authentication':401,'invalid_http':400,'content_http_503':503}[kind]
        body={'error':{'code':'content_filter' if kind=='content_http_503' else 'invalid_api_key' if kind=='authentication' else 'invalid_request_error'}}
        event=APIStatusError('Synthetic HTTP',response=httpx.Response(status,request=httpx.Request('POST','https://synthetic.invalid')),body=body)
    client,calls=client_for(monkeypatch,[event,completion(GOOD)])
    try:
        with pytest.raises(ServiceError) as caught:client.complete([{'role':'user','content':'public'}],client.settings.reader_model)
        assert caught.value.retryable is False and len(calls)==1
    finally:client.close()


def test_transport_json_and_shape_all_share_exact_four(monkeypatch:pytest.MonkeyPatch)->None:
    event=APIStatusError('Synthetic server',response=httpx.Response(503,request=httpx.Request('POST','https://synthetic.invalid')),body={})
    client,calls=client_for(monkeypatch,[event,completion({'text':None}),completion('{',raw=True),completion(GOOD)])
    try:
        assert client.complete([{'role':'user','content':'public'}],client.settings.reader_model)[0]==GOOD
        assert len(calls)==4 and all(c==calls[0] for c in calls)
    finally:client.close()
