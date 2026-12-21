"""Actual production views retain original packets and declare original-image counting."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image
import pytest

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.openai import OpenAIAnswerGenerator
from multimodal_memory.detail_crops import apply_crops, prepare_crops
from multimodal_memory.generation import reader_prompt
from multimodal_memory.models import Evidence, MemoryQuery, MemoryScope
from multimodal_memory.runtime.application import DetailAnswerGenerator, SupplementedAnswerGenerator
from multimodal_memory.runtime.config import Settings

CLAUSE = " Detail views with the same history image ID belong to one original image; do not count them as separate source images."


class CaptureClient:
    """Capture complete real SDK messages without provider calls."""
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.requests: list[dict[str, Any]] = []

    def complete(self, messages: list[dict[str, Any]], model: str, **kwargs: Any) -> Any:
        assert model == 'deepseek-v4.1-flash-1017' and self.settings.max_completion_tokens == 4096
        self.requests.append(deepcopy({'messages': messages, 'model': model, 'kwargs': kwargs}))
        return {'text': 'synthetic capture', 'citations': []}, {}


@pytest.mark.parametrize('timestamp', ['', '2026-11-04', ' '])
@pytest.mark.parametrize('crop_enabled', [False, True])
def test_actual_packet_only_adds_clause_when_views_are_sent(tmp_path: Path, timestamp: str, crop_enabled: bool) -> None:
    path = tmp_path / 'source.png'
    Image.new('RGB', (1200,600) if crop_enabled else (64,32), 'red').save(path)
    settings = Settings(image_max_edge=512)
    evidence = Evidence(text='literal original Question date: '+CLAUSE, images=(media_ref(path,'source'),), citations=('source',))
    query = MemoryQuery(timestamp=timestamp, text='literal source-image count', options={'A':'first','B':'second'}, scope=MemoryScope(corpus_id='synthetic',sample_id='sample'))
    crops = prepare_crops(evidence.images, settings)
    assert bool(crops) is crop_enabled
    base, actual = CaptureClient(settings), CaptureClient(settings)
    OpenAIAnswerGenerator(base).answer(query, evidence)
    expected = deepcopy(base.requests[0])
    expected['messages'] = apply_crops(expected['messages'], crops, low_detail_urls=frozenset())
    if crop_enabled:
        expected['messages'][0]['content'] += CLAUSE
    before = query.model_dump(mode='json'), evidence.model_dump(mode='json'), [crop.metadata() for crop in crops]
    policy = SimpleNamespace(crops=crops, added_image_urls=frozenset(), text_audit={})
    result = DetailAnswerGenerator(actual, policy).answer(query, evidence)
    assert actual.requests == [expected]
    assert actual.requests[0]['messages'][0]['content'] == reader_prompt(settings.reader_prompt_variant) + (CLAUSE if crop_enabled else '')
    assert before == (query.model_dump(mode='json'), evidence.model_dump(mode='json'), [crop.metadata() for crop in crops])
    assert result.trace['detail_crops'] == [crop.metadata() for crop in crops]


@pytest.mark.parametrize('query_collision', [False, True])
def test_same_encoded_url_keeps_source_binding_and_one_clause(tmp_path: Path, query_collision: bool) -> None:
    images = []
    for name,size in [('first',(1200,600)),('second',(2400,1200))]:
        path = tmp_path / (name+'.png')
        Image.new('RGB',size,'red').save(path)
        images.append(media_ref(path,name))
    settings = Settings(image_max_edge=512)
    evidence = Evidence(images=(images[0],) if query_collision else tuple(images))
    query = MemoryQuery(text='synthetic',images=(images[1],) if query_collision else (),scope=MemoryScope(corpus_id='synthetic',sample_id='sample'))
    crops = prepare_crops(evidence.images, settings)
    policy = SimpleNamespace(crops=crops,added_image_urls=frozenset(),text_audit={})
    base,actual = CaptureClient(settings),CaptureClient(settings)
    OpenAIAnswerGenerator(base).answer(query,evidence)
    expected = deepcopy(base.requests[0])
    expected['messages'] = apply_crops(expected['messages'],crops,low_detail_urls=frozenset())
    expected['messages'][0]['content'] += CLAUSE
    DetailAnswerGenerator(actual,policy).answer(query,evidence)
    assert actual.requests == [expected]


def test_legacy_generator_does_not_append_clause_from_unused_policy_crops(tmp_path: Path) -> None:
    path = tmp_path / 'source.png'
    Image.new('RGB',(1200,600),'red').save(path)
    settings = Settings(image_max_edge=512)
    evidence = Evidence(images=(media_ref(path,'source'),))
    query = MemoryQuery(text='synthetic',scope=MemoryScope(corpus_id='synthetic',sample_id='sample'))
    crops = prepare_crops(evidence.images,settings)
    assert crops
    policy = SimpleNamespace(crops=crops,added_image_urls=frozenset(),text_audit={})
    base,actual = CaptureClient(settings),CaptureClient(settings)
    OpenAIAnswerGenerator(base).answer(query,evidence)
    SupplementedAnswerGenerator(actual,policy).answer(query,evidence)
    assert actual.requests == base.requests


def test_unknown_system_renderer_fails_before_provider(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    from multimodal_memory.runtime import application
    original_builder = application.build_reader_messages
    path = tmp_path / 'source.png'
    Image.new('RGB',(1200,600),'red').save(path)
    settings = Settings(image_max_edge=512)
    evidence = Evidence(images=(media_ref(path,'source'),))
    query = MemoryQuery(text='synthetic',scope=MemoryScope(corpus_id='synthetic',sample_id='sample'))
    crops = prepare_crops(evidence.images,settings)
    client = CaptureClient(settings)
    def unsupported_builder(q: MemoryQuery, e: Evidence, settings: Settings) -> list[dict[str, Any]]:
        messages = original_builder(q, e, settings)
        messages[0]['content'] = 'unregistered synthetic system'
        return messages
    monkeypatch.setattr(application, 'build_reader_messages', unsupported_builder)
    with pytest.raises(AssertionError):
        DetailAnswerGenerator(client,SimpleNamespace(crops=crops,added_image_urls=frozenset(),text_audit={})).answer(query,evidence)
    assert not client.requests
