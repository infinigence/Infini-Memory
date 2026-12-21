"""Synthetic provenance, budget and thread isolation for additive whole-source text."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from typing import Any

import pytest

from multimodal_memory.text_supplement import TextSupplement
from multimodal_memory.models import Evidence, MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.config import Settings
from multimodal_memory.supplement import VisualSupplement


def hit(key: str, session: str | None = None, text: str = 'Original fact', sequence: int = 0) -> SearchHit:
    """Create literal source text with explicit original identity."""
    source = Observation(corpus_id='synthetic', sample_id='sample', id=key,
                         session_id=session or key, sequence=sequence, speaker='user', text=text)
    return SearchHit(unit=MemoryUnit(id='unit-' + key, observation=source, text=text), score=1)


def query(max_sequence: int | None = None) -> MemoryQuery:
    """Make a synthetic public question in one permitted scope."""
    return MemoryQuery(text='What was recorded?', scope=MemoryScope(
        corpus_id='synthetic', sample_id='sample', max_sequence=max_sequence))


def policy(ranker: Any = None) -> TextSupplement:
    """Use a local deterministic reranker and a repository with no hidden source."""
    if ranker is None:
        ranker = SimpleNamespace(rerank=lambda q, hits: [h.model_copy(update={'score': .5}) for h in reversed(hits)])
    return TextSupplement(Settings(), SimpleNamespace(units=lambda scope: []), ranker)


def test_original_evidence_prefix_and_all_other_fields_are_preserved() -> None:
    original = Evidence(text='ORIGINAL\n[source text truncated]\n', citations=('old',),
                        truncated=True, omitted_images=('unserved',), estimated_tokens=100)
    result = policy().append_text(query(), [hit('old'), hit('new', text='First\nSecond')], original)
    assert result.text.startswith(original.text)
    assert result.text.endswith('First\nSecond\n')
    assert result.citations == ('old', 'new')
    assert result.images == original.images and result.omitted_images == original.omitted_images
    assert result.truncated == original.truncated
    assert result.estimated_tokens - original.estimated_tokens == len(result.text) - len(original.text)


def test_no_missing_nonempty_feasible_source_never_requests_rerank() -> None:
    def forbidden(*args: Any) -> Any:
        raise AssertionError('Reranker must not run')
    candidate = policy(SimpleNamespace(rerank=forbidden))
    original = Evidence(text='Original', citations=('old',))
    assert candidate.append_text(query(), [hit('old'), hit('empty', text='  '),
                                          hit('large', text='x' * 4096)], original) is original


def test_rank_documents_use_whole_source_header_without_images() -> None:
    seen = []
    def rank(q: MemoryQuery, hits: list[SearchHit]) -> list[SearchHit]:
        seen.extend(hits)
        assert q == query()
        return hits
    candidate = policy(SimpleNamespace(rerank=rank))
    source = hit('new', text='literal [fake] header\nunchanged body')
    result = candidate.append_text(query(), [source, hit('other', session='new')], Evidence())
    assert len(seen) == 2 and all(h.unit.image is None for h in seen)
    assert seen[0].unit.observation == source.unit.observation
    assert result.text.startswith(seen[0].unit.text)


def test_ties_keep_original_hit_order_and_each_session_has_one_whole_source() -> None:
    candidate = policy()
    result = candidate.append_text(query(), [hit('a', 'one'), hit('b', 'one'), hit('c', 'two')], Evidence())
    assert result.citations == ('a', 'c')
    assert candidate.text_audit['added_sources'] == ['a', 'c']


def test_at_most_four_sources_and_4096_total_characters() -> None:
    candidate = policy()
    result = candidate.append_text(query(), [hit(str(i), text='x' * 700) for i in range(10)], Evidence())
    assert len(result.citations) == 4 and len(result.text) <= 4096
    result = candidate.append_text(query(), [hit(str(i), text='x' * 2000) for i in range(3)], Evidence())
    assert len(result.citations) == 2 and len(result.text) == 4092
    result = candidate.append_text(query(), [hit(str(i), text='x' * 2050) for i in range(3)], Evidence())
    assert len(result.citations) == 1 and len(result.text) <= 4096


def test_unfittable_block_does_not_claim_session_quota() -> None:
    candidate = policy()
    original = Evidence(text='x' * (candidate.settings.max_characters + 2048 + 4096 - 150))
    result = candidate.append_text(query(), [hit('a', 'shared', 'x' * 200),
                                          hit('b', 'shared', 'short')], original)
    assert result.citations == ('b',)
    assert len(result.text) <= candidate.settings.max_characters + 2048 + 4096


def test_duplicate_units_of_one_observation_only_create_one_candidate() -> None:
    candidate = policy()
    source = hit('a')
    duplicate = source.model_copy(update={'unit': source.unit.model_copy(update={'id': 'another-unit'})})
    result = candidate.append_text(query(), [source, duplicate], Evidence())
    assert result.citations == ('a',) and candidate.text_audit['candidate_sources'] == 1


@pytest.mark.parametrize('fault', ['future', 'sample', 'conflicting'])
def test_out_of_scope_or_conflicting_source_is_rejected(fault: str) -> None:
    source = hit('a', sequence=1 if fault == 'future' else 0)
    inputs = [source]
    if fault == 'sample':
        inputs = [source.model_copy(update={'unit': source.unit.model_copy(update={
            'observation': source.unit.observation.model_copy(update={'sample_id': 'other'})})})]
    if fault == 'conflicting':
        inputs.append(hit('a', text='Different source'))
    with pytest.raises(ValueError):
        policy().append_text(query(0), inputs, Evidence())


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'changed'])
def test_reranker_must_return_all_original_candidates(fault: str) -> None:
    def rank(q: MemoryQuery, hits: list[SearchHit]) -> list[SearchHit]:
        if fault == 'missing':
            return hits[:-1]
        if fault == 'duplicate':
            return [hits[0], hits[0]]
        return [hits[0].model_copy(update={'unit': hits[0].unit.model_copy(update={'text': 'changed'})}), hits[1]]
    with pytest.raises(ValueError):
        policy(SimpleNamespace(rerank=rank)).append_text(query(), [hit('a'), hit('b')], Evidence())


def test_production_supplement_called_once_and_low_detail_urls_survive(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = Evidence(text='Original', citations=('old',))
    def assembled(self: VisualSupplement, q: MemoryQuery, hits: list[SearchHit]) -> Evidence:
        calls.append(q)
        self._current.urls = frozenset({'synthetic-low-detail'})
        return original
    monkeypatch.setattr(VisualSupplement, 'assemble', assembled)
    candidate = policy()
    result = candidate.assemble(query(), [hit('new')])
    assert result.text.startswith(original.text) and len(calls) == 1
    assert candidate.added_image_urls == frozenset({'synthetic-low-detail'})


def test_workers_keep_separate_audit_state() -> None:
    barrier = Barrier(4)
    candidate = policy()
    def run(index: int) -> tuple[tuple[str, ...], list[str]]:
        result = candidate.append_text(query(), [hit(str(index))], Evidence())
        barrier.wait(timeout=5)
        return result.citations, candidate.text_audit['added_sources']
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(run, range(4)))
    assert results == [((str(i),), [str(i)]) for i in range(4)]


def test_production_service_adds_whole_source_and_reads_once() -> None:
    """The actual service composition must expose omitted hits to its Reader."""
    from unittest.mock import Mock

    from multimodal_memory.runtime.application import create_service

    settings = Settings(mode='lexical', max_characters=1024)
    hits = [hit('first', text='x' * 1000), hit('missing', text='Whole second source')]
    repository = SimpleNamespace(units=lambda scope: tuple(h.unit for h in hits))
    client = SimpleNamespace(settings=settings, complete=Mock(return_value=(
        {'text': 'answer', 'citations': ['missing']}, {})))
    service = create_service(repository, client, settings)
    service.fusion = SimpleNamespace(merge=lambda *_: hits)
    service.evidence.reranker.rerank = Mock(side_effect=lambda _, rows: rows)
    result = service.query(query())
    assert isinstance(service.evidence, TextSupplement)
    assert result.status == 'ok' and result.citations == ('missing',)
    assert service.evidence.text_audit['added_sources'] == ['missing']
    assert service.generator.policy is service.evidence
    client.complete.assert_called_once()
    payload = client.complete.call_args.args
    assert payload[1] == 'deepseek-v4.1-flash-1017'
    assert payload[0][1]['content'][0]['text'].endswith('Whole second source\n')


def test_text_audit_clears_when_visual_assembly_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A later failed query cannot retain successful earlier selection counters."""
    candidate = policy()
    candidate.append_text(query(), [hit('earlier')], Evidence())
    assert candidate.text_audit['added_sources'] == ['earlier']

    def failed(*args: Any) -> Evidence:
        raise ValueError('synthetic visual failure')

    monkeypatch.setattr(VisualSupplement, 'assemble', failed)
    with pytest.raises(ValueError, match='synthetic visual failure'):
        candidate.assemble(query(), [])
    assert candidate.text_audit == {}


@pytest.mark.parametrize('remaining', [0, 90, 500])
def test_single_candidate_skips_rank_without_changing_budget(remaining: int) -> None:
    """A sole candidate needs no remote score, including when it does not fit."""
    def forbidden(*args: Any) -> Any:
        raise AssertionError('Singleton selection cannot depend on a remote score')

    candidate = policy(SimpleNamespace(rerank=forbidden))
    original = Evidence(text='x' * (candidate.settings.max_characters + 2048 + 4096 - remaining),
                        citations=('anchor',), estimated_tokens=23)
    source = hit('missing', text='Original words')
    result = candidate.append_text(query(), [source], original)
    block = '\n[missing] role=user; date=; session=missing; sequence=0\nOriginal words\n'
    if len(block) <= remaining:
        assert result.text == original.text + block
        assert result.citations == ('anchor', 'missing')
        assert result.estimated_tokens == original.estimated_tokens + len(block)
    else:
        assert result is original
    assert result.images == original.images and result.omitted_images == original.omitted_images


def test_multi_candidate_keeps_remote_ranking_and_failures() -> None:
    """The short circuit never applies when scores can change selected sources."""
    from multimodal_memory.runtime.retry import ServiceError

    seen: list[str] = []

    def rank(q: MemoryQuery, hits: list[SearchHit]) -> list[SearchHit]:
        seen.extend(h.unit.id for h in hits)
        return [h.model_copy(update={'score': float(h.unit.id == 'b')}) for h in hits]

    candidate = policy(SimpleNamespace(rerank=rank))
    sources = [hit('a', 'same'), hit('b', 'same')]
    assert candidate.append_text(query(), sources, Evidence()).citations == ('b',)
    assert seen == ['a', 'b']

    def failed(*args: Any) -> Any:
        raise ServiceError('Synthetic rank service failure')

    candidate.reranker.rerank = failed
    assert candidate.append_text(query(), sources[:1], Evidence()).citations == ('a',)
    with pytest.raises(ServiceError):
        candidate.append_text(query(), sources, Evidence())
