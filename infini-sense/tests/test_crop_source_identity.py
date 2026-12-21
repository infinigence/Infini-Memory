"""Real Reader source collisions recover with an independent expected full packet."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from PIL import Image
import pytest
from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.openai import OpenAIAnswerGenerator
from multimodal_memory.detail_crops import prepare_crops, apply_crops
from multimodal_memory.models import Evidence, MediaRef, MemoryQuery, MemoryScope
from multimodal_memory.runtime.application import DetailAnswerGenerator
from multimodal_memory.runtime.config import Settings


class Client:
    """Capture actual production transport without provider calls."""
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.requests: list[dict[str, Any]] = []

    def complete(self, messages: list[dict[str, Any]], model: str, **kwargs: Any) -> Any:
        assert model == 'deepseek-v4.1-flash-1017'
        self.requests.append(deepcopy({'messages': messages, 'model': model, 'kwargs': kwargs}))
        return {'text': 'synthetic control', 'citations': []}, {}


def source_pair(root: Path) -> tuple[MediaRef, MediaRef]:
    """Create distinct raw sources with exactly the same delivered JPEG."""
    sources: list[MediaRef] = []
    for name, size in [('first', (1200, 600)), ('second', (2400, 1200))]:
        path = root / (name + '.png')
        Image.new('RGB', size, 'red').save(path)
        sources.append(media_ref(path, name))
    return sources[0], sources[1]


@pytest.mark.parametrize('question_collision', [False, True])
@pytest.mark.parametrize('reverse_sources', [False, True])
def test_actual_reader_recovers_only_correct_history_identity(tmp_path: Path, question_collision: bool, reverse_sources: bool) -> None:
    """Insert views only after the right history ID, preserving the complete packet."""
    first, second = source_pair(tmp_path)
    if reverse_sources:
        first, second = second, first
    settings = Settings(image_max_edge=512)
    query = MemoryQuery(text='Synthetic provenance control', scope=MemoryScope(corpus_id='synthetic', sample_id='synthetic'), images=(second,) if question_collision else ())
    evidence = Evidence(images=(first,) if question_collision else (first, second))
    crops = prepare_crops(evidence.images, settings)
    policy = SimpleNamespace(crops=crops, added_image_urls=frozenset(), text_audit={})
    base = Client(settings)
    OpenAIAnswerGenerator(base).answer(query, evidence)
    expected = deepcopy(base.requests[0])
    expected['messages'][0]['content'] += ' Detail views with the same history image ID belong to one original image; do not count them as separate source images.'
    content = expected['messages'][1]['content']
    anchor = next(index + 1 for index, part in enumerate(content) if part == {'type': 'text', 'text': 'History image ID: ' + first.id})
    assert content[anchor]['image_url']['url'] == crops[0].source_url
    extra = []
    for crop in crops:
        extra.extend([{'type': 'text', 'text': 'Detail of history image ID: ' + first.id + '.'}, {'type': 'image_url', 'image_url': {'url': crop.url, 'detail': 'high'}}])
    content[anchor + 1:anchor + 1] = extra
    client = Client(settings)
    before = query.model_dump(mode='json'), evidence.model_dump(mode='json')
    result = DetailAnswerGenerator(client, policy).answer(query, evidence)
    assert client.requests == [expected]
    assert result.trace['detail_crops'] == [crop.metadata() for crop in crops]
    assert before == (query.model_dump(mode='json'), evidence.model_dump(mode='json'))


@pytest.mark.parametrize('labels', [[], ['first', 'first'], ['wrong', 'other']])
def test_ambiguous_or_unknown_source_labels_remain_rejected(tmp_path: Path, labels: list[str]) -> None:
    """Reject duplicate identities and unlabelled or unknown-source ambiguity."""
    first, _ = source_pair(tmp_path)
    crops = prepare_crops((first,), Settings(image_max_edge=512))
    part = {'type': 'image_url', 'image_url': {'url': crops[0].source_url, 'detail': 'high'}}
    content = [deepcopy(part), deepcopy(part)] if not labels else [piece for label in labels for piece in ({'type': 'text', 'text': 'History image ID: ' + label}, deepcopy(part))]
    messages = [{'role': 'user', 'content': content}]
    before = deepcopy(messages)
    with pytest.raises(ValueError, match='exactly once'):
        apply_crops(messages, crops)
    assert messages == before
