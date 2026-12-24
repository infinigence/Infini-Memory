"""Public Reader construction/parse boundaries and unchanged direct transport."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image
import pytest

from multimodal_memory.adapters import openai as adapter
from multimodal_memory.adapters.media import media_ref
from multimodal_memory.models import Evidence, MemoryQuery, MemoryScope
from multimodal_memory.runtime.application import DetailAnswerGenerator
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError


def public_query() -> MemoryQuery:
    return MemoryQuery(text='Public question\u2028text', timestamp='2026-11-06', options={'A':'one','B':'two'},
                       scope=MemoryScope(corpus_id='synthetic',sample_id='s'))


def public_evidence() -> Evidence:
    return Evidence(text='Original public observation',citations=('source',),truncated=True,omitted_images=('omitted',))


def test_message_builder_preserves_sources_pixels_order_and_freshness(tmp_path: Path) -> None:
    history_path, question_path = tmp_path/'history.png', tmp_path/'question.png'
    Image.new('RGB',(96,48),'blue').save(history_path)
    Image.new('RGB',(48,96),'red').save(question_path)
    history=media_ref(history_path,'history');question=media_ref(question_path,'question')
    query=public_query().model_copy(update={'images':(question,)})
    evidence=public_evidence().model_copy(update={'images':(history,)})
    before=deepcopy(query.model_dump()),deepcopy(evidence.model_dump())
    first=adapter.build_reader_messages(query,evidence,Settings())
    content=first[1]['content']
    assert content[0]=={'type':'text','text':evidence.text}
    assert content[1]=={'type':'text','text':'History image ID: history'}
    assert content[2]['image_url']=={'url':adapter.encode_media(history)[0],'detail':'high'}
    assert 'Options:\n'+json.dumps(query.options,ensure_ascii=False) in content[3]['text']
    assert content[4]=={'type':'text','text':'Question image ID: question'}
    assert content[5]['image_url']=={'url':adapter.encode_media(question)[0],'detail':'high'}
    first[1]['content'][0]['text']='changed outgoing copy'
    second=adapter.build_reader_messages(query,evidence,Settings())
    assert second[1]['content'][0]['text']==evidence.text
    assert before==(query.model_dump(),evidence.model_dump())


def test_parse_reader_preserves_filter_default_usage_and_trace() -> None:
    evidence=public_evidence()
    usage={'prompt_tokens':11,'completion_tokens':7}
    parsed=adapter.parse_reader_answer({'text':' answer ','citations':['source','unknown','source'],'extra':'ignored'},usage,evidence)
    assert parsed.text=='answer' and parsed.citations==('source','source') and parsed.usage==usage
    assert parsed.trace=={'invalid_citations':['unknown'],'evidence_ids':['source'],'image_ids':[],
                          'omitted_images':['omitted'],'truncated':True}
    assert adapter.parse_reader_answer({'text':'answer'}, {}, evidence).citations==()


@pytest.mark.parametrize('payload,message', [
    ({'text':None},'Invalid answer: text must be a string'),
    ({'text':'   '},'Invalid answer: text must be nonempty'),
    ({'text':'answer','citations':None},'Invalid answer: citations must be a list'),
    ({'text':'answer','citations':[True]},'Invalid answer: citations must contain only strings'),
])
def test_parse_reader_errors_preserve_public_contract(payload: dict[str,Any], message: str) -> None:
    with pytest.raises(ServiceError,match=message):
        adapter.parse_reader_answer(payload,{},public_evidence())


def test_basic_and_direct_generators_same_request_and_return() -> None:
    calls=[]
    class Client:
        settings=Settings()
        def complete(self,messages: list[dict[str,Any]],model: str,**kwargs: Any) -> Any:
            calls.append((deepcopy(messages),model,kwargs))
            return {'text':' answer ','citations':['source','unknown']},{'prompt_tokens':3,'completion_tokens':2}
    client=Client();evidence=public_evidence();query=public_query()
    basic=adapter.OpenAIAnswerGenerator(client).answer(query,evidence)
    direct=DetailAnswerGenerator(client,SimpleNamespace(crops=(),added_image_urls=frozenset(),text_audit={})).answer(query,evidence)
    assert calls[0]==calls[1] and calls[0][1]==Settings().reader_model and calls[0][2]=={}
    assert direct.text==basic.text and direct.citations==basic.citations and direct.usage==basic.usage
    assert {k:v for k,v in direct.trace.items() if k not in ('text_supplement','detail_crops')}==basic.trace


@pytest.mark.parametrize('operation',['reader','judge','subagent'])
def test_all_operations_keep_json_object_sdk_kwargs(operation: str,monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter,'get_secret',lambda _: 'synthetic-no-provider-key')
    requests=[]
    client=adapter.OpenAIClient(Settings(attempts=1))
    def sdk(**kwargs: Any) -> Any:
        requests.append(deepcopy(kwargs))
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop',message=SimpleNamespace(
            content='{"text":"answer","citations":["source"]}',refusal=None))],usage=None)
    monkeypatch.setattr(client.client.chat.completions,'create',sdk)
    try:
        if operation=='reader':
            DetailAnswerGenerator(client,SimpleNamespace(crops=(),added_image_urls=frozenset(),text_audit={})).answer(public_query(),public_evidence())
        else:
            client.complete([{'role':'user','content':'public'}],client.settings.reader_model,operation=operation)
    finally:
        client.close()
    assert len(requests)==1 and requests[0]['response_format']=={'type':'json_object'}
    assert requests[0]['model']==Settings().reader_model


def test_original_provider_error_propagates_without_extra_call() -> None:
    class Client:
        settings=Settings()
        count=0
        def complete(self,*args: Any,**kwargs: Any) -> Any:
            self.count+=1
            raise ServiceError('synthetic failure')
    client=Client()
    with pytest.raises(ServiceError,match='synthetic failure'):
        DetailAnswerGenerator(client,SimpleNamespace(crops=(),added_image_urls=frozenset(),text_audit={})).answer(public_query(),public_evidence())
    assert client.count==1
