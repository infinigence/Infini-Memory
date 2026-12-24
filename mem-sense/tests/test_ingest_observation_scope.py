"""Validate original ingest observations before chunking can erase scope errors."""

from collections.abc import Sequence
from copy import deepcopy
import json
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from typing import Any

import pytest

import multimodal_memory.service as service_module
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.models import (
    AnswerResult, EmbeddingInput, Evidence, MemoryQuery, MemoryScope, MemoryUnit,
    Observation,
)
from multimodal_memory.runtime.config import Settings
from multimodal_memory.service import MemoryService


class FakeEmbeddingCache:
    """Provide local vectors only when valid input reaches production publish."""

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Return finite synthetic vectors without models or cache storage."""
        self.calls += 1
        return [[1.0, 0.0] for _ in inputs]


class FakePublicationClient:
    """Only emulate staging upload/count; no Qdrant client is constructed."""

    def __init__(self) -> None:
        self.count_calls = 0
        self.upload_calls = 0
        self.staging_count = 0
        self.payloads: list[dict[str, Any]] = []

    def upload_collection(self, collection: str, **kwargs: Any) -> None:
        """Consume the real publish generators and verify equal batch sizes."""
        self.upload_calls += 1
        vectors = list(kwargs['vectors'])
        payloads = list(kwargs['payload'])
        ids = list(kwargs['ids'])
        assert len(vectors) == len(payloads) == len(ids)
        self.staging_count += len(ids)
        self.payloads.extend(payloads)

    def count(self, collection: str, **kwargs: Any) -> SimpleNamespace:
        """Count the simulated staging points without search or storage."""
        self.count_calls += 1
        assert kwargs['exact'] is True
        return SimpleNamespace(count=self.staging_count)


class RecordingRepository(QdrantRepository):
    """Record entry into the original publish method without constructing clients."""

    publish_calls: int

    def publish(self, scope: MemoryScope, units: Sequence[MemoryUnit]) -> str:
        """Delegate the complete publication and manifest write to production."""
        self.publish_calls += 1
        return super().publish(scope, units)


class ForbiddenGenerator:
    """An ingest test must never invoke a Reader."""

    def answer(self, query: MemoryQuery, evidence: Evidence) -> AnswerResult:
        """Fail immediately if generation is accidentally reached."""
        raise AssertionError('Generation forbidden in ingest tests')


class IngestBoundaryHarness:
    """Expose original state and call counters for production service controls."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.scope = MemoryScope(corpus_id='test', sample_id='a', max_sequence=1,
                                 allowed_session_ids=('s1',))
        self.client = FakePublicationClient()
        self.cache = FakeEmbeddingCache()
        repository = RecordingRepository.__new__(RecordingRepository)
        repository.path = tmp_path
        repository.lock = RLock()
        repository.embedder = SimpleNamespace(identity='ingest-scope-test', dimension=2)
        repository.collection = 'synthetic_collection'
        repository.manifest_path = tmp_path / 'synthetic-active.json'
        repository.views = {}
        repository.search_clients = {}
        repository.original_units = {}
        repository.active = {}
        repository.client = self.client
        repository.cache = self.cache
        repository.publish_calls = 0
        key = repository.scope_key(self.scope)
        repository._save_publication(key, {
            'version': 'previous-synthetic-generation', 'count': 1, 'schema': 2,
            'model': 'ingest-scope-test',
            'point_ids': ['00000000-0000-0000-0000-000000000001'],
        })
        self.repository = repository
        self.before_manifest = repository.manifest_path.read_bytes()
        self.before_active = deepcopy(repository.active)
        self.service = MemoryService(repository, ForbiddenGenerator(),
                                     Settings(root=tmp_path, mode='lexical'))
        self.service.lexical_views['previous'] = object()  # type: ignore[assignment]
        self.before_lexical = dict(self.service.lexical_views)
        self.chunk_calls = 0
        original_chunk = service_module.chunk_observations

        def recording_chunk(observations: Sequence[Observation], settings: Settings) -> tuple[MemoryUnit, ...]:
            self.chunk_calls += 1
            return original_chunk(observations, settings)

        monkeypatch.setattr(service_module, 'chunk_observations', recording_chunk)

    def assert_rejected_without_effects(self, observations: Sequence[Observation]) -> None:
        """Reject before all transformations and preserve prior durable state."""
        with pytest.raises(ValueError, match='^Invalid ingestion observation scope$'):
            self.service.ingest(self.scope, observations)
        assert self.chunk_calls == self.repository.publish_calls == 0
        assert self.cache.calls == self.client.upload_calls == self.client.count_calls == 0
        assert self.repository.active == self.before_active
        assert self.repository.manifest_path.read_bytes() == self.before_manifest
        assert not self.repository.manifest_path.with_suffix('.tmp').exists()
        assert self.service.lexical_views == self.before_lexical


def make_observation(**changes: Any) -> Observation:
    """Build a validated original observation; no images or private fields."""
    return Observation.model_validate({'corpus_id': 'test', 'sample_id': 'a', 'id': 'o',
        'session_id': 's1', 'sequence': 0, 'text': '', **changes})


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> IngestBoundaryHarness:
    """Use real ingest and repository publication methods with network-free fakes."""
    return IngestBoundaryHarness(tmp_path, monkeypatch)


@pytest.mark.parametrize('text', ['', ' \n\t '], ids=['empty', 'whitespace'])
@pytest.mark.parametrize('changes', [
    {'sample_id': 'b'}, {'corpus_id': 'other'}, {'sequence': 2}, {'session_id': 's2'},
], ids=['sample', 'corpus', 'max-sequence', 'session'])
def test_invalid_empty_original_is_rejected_before_chunk_or_publish(
    harness: IngestBoundaryHarness, changes: dict[str, Any], text: str,
) -> None:
    """Every visibility dimension remains observable before empty units disappear."""
    harness.assert_rejected_without_effects((make_observation(text=text, **changes),))


@pytest.mark.parametrize('invalid_first', [False, True], ids=['invalid-last', 'invalid-first'])
def test_mixed_batch_rejects_without_partial_publication(
    harness: IngestBoundaryHarness, invalid_first: bool,
) -> None:
    """A valid text observation cannot mask a disappearing invalid original."""
    valid = make_observation(id='valid', text='valid public content')
    invalid = make_observation(id='invalid', sample_id='b')
    observations = (invalid, valid) if invalid_first else (valid, invalid)
    harness.assert_rejected_without_effects(observations)


def test_invalid_nonempty_original_uses_the_same_prepublication_boundary(
    harness: IngestBoundaryHarness,
) -> None:
    """Retained invalid content must also be rejected before cache and publish."""
    harness.assert_rejected_without_effects((make_observation(sample_id='b', text='retained public content'),))


@pytest.mark.parametrize('observations', [
    (), (make_observation(),), (make_observation(text=' \n\t '),),
    (make_observation(id='empty'), make_observation(id='whitespace', text=' \n\t ')),
], ids=['empty-batch', 'empty-observation', 'whitespace-observation', 'all-empty-observations'])
def test_legal_empty_inputs_preserve_empty_generation_publication(
    harness: IngestBoundaryHarness, observations: tuple[Observation, ...],
) -> None:
    """Legitimate empty input keeps the original durable empty generation behavior."""
    version = harness.service.ingest(harness.scope, observations)
    assert harness.chunk_calls == harness.repository.publish_calls == harness.client.count_calls == 1
    assert harness.cache.calls == harness.client.upload_calls == 0
    key = harness.repository.scope_key(harness.scope)
    active = harness.repository.active[key]
    assert active['version'] == version != harness.before_active[key]['version']
    assert active['count'] == 0 and active['point_ids'] == []
    assert json.loads(harness.repository.manifest_path.read_bytes())[key] == active
    assert harness.service.lexical_views == {}


def test_legal_normal_input_preserves_real_publication_and_original_text(
    harness: IngestBoundaryHarness,
) -> None:
    """Normal content still traverses chunk/embed/upload/count and durable selection."""
    original = make_observation(text='normal public content', sequence=1)
    version = harness.service.ingest(harness.scope, (original,))
    assert harness.chunk_calls == harness.repository.publish_calls == 1
    assert harness.cache.calls == harness.client.upload_calls == harness.client.count_calls == 1
    key = harness.repository.scope_key(harness.scope)
    active = harness.repository.active[key]
    assert active['version'] == version and active['count'] == 1
    assert len(active['point_ids']) == 1
    assert harness.client.payloads[0]['unit']['observation'] == original.model_dump(mode='json')
    assert 'normal public content' in harness.client.payloads[0]['unit']['text']
    assert json.loads(harness.repository.manifest_path.read_bytes())[key] == active
    assert harness.service.lexical_views == {}
