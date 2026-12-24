"""Fusion preserves channel provenance, ordering and ownership with fewer copies."""
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import patch

import pytest

from multimodal_memory.retrieval.fusion import ReciprocalRankFusion as Fusion
from multimodal_memory.models import MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.config import Settings


def hit(unit: str, parent: str, channel: str = 'vector', rank: float = 1, *, score: float = 3) -> SearchHit:
    """Create bounded independent inputs without a model or stored index."""
    return SearchHit(unit=MemoryUnit(id=unit, text=unit, observation=Observation(
        corpus_id='synthetic', sample_id='s', id=parent, session_id='session', sequence=0,
    )), score=99, channels={channel: {'rank': rank, 'score': score}})


def test_best_rank_keeps_original_channel_data_and_last_hit_unit() -> None:
    first = hit('same', 'source', rank=5, score=10)
    better = hit('same', 'source', rank=2, score=20)
    equal = hit('same', 'source', rank=2, score=30)
    last = hit('same', 'source', 'lexical', rank=3, score=40)
    fusion = Fusion(Settings(vector_weight=2, lexical_weight=3))
    results = fusion.merge([first, better, equal], [last])
    assert len(results) == 1
    result = results[0]
    assert result.unit is last.unit and result is not last
    assert result.channels == {'vector': {'rank': 2, 'score': 20}, 'lexical': {'rank': 3, 'score': 40}}
    assert list(result.channels) == ['vector', 'lexical']
    assert result.score == 2 / 62 + 3 / 63
    assert result.channels is not better.channels and result.channels is not last.channels
    assert result.channels['vector'] is better.channels['vector']
    assert result.channels['lexical'] is last.channels['lexical']
    result.channels['other'] = {'rank': 9, 'score': 9}
    assert 'other' not in first.channels and 'other' not in last.channels
    assert first.score == better.score == equal.score == last.score == 99


def test_id_ties_parent_quota_and_final_limit() -> None:
    inputs = [hit('d', 'second'), hit('c', 'first'), hit('b', 'first'), hit('a', 'first')]
    results = Fusion(Settings(final_limit=3, per_observation=2)).merge(inputs, [])
    assert [r.unit.id for r in results] == ['a', 'b', 'd']
    assert [r.score for r in results] == [1 / 61] * 3


def test_empty_input_empty_channels_and_unknown_channel_weight() -> None:
    fusion = Fusion(Settings(lexical_weight=3))
    assert fusion.merge([], []) == []
    empty = hit('empty', 'empty').model_copy(update={'channels': {}})
    custom = hit('custom', 'custom', 'custom', rank=2)
    results = fusion.merge([empty], [custom])
    assert [r.unit.id for r in results] == ['custom', 'empty']
    assert results[0].score == 3 / 62
    assert results[1].score == 0 and results[1].channels == {}
    assert results[1].channels is not empty.channels


@pytest.mark.parametrize('kind', ['missing_rank', 'zero_denominator'])
def test_losing_candidates_still_validate_rank_before_selection(kind: str) -> None:
    invalid = hit('losing', 's')
    invalid = invalid.model_copy(update={'channels': {'vector': {'score': 1} if kind == 'missing_rank' else {'rank': -60, 'score': 1}}})
    error = KeyError if kind == 'missing_rank' else ZeroDivisionError
    with pytest.raises(error):
        Fusion(Settings(final_limit=1)).merge([hit('a', 's'), invalid], [])


def test_only_returned_hits_are_copied() -> None:
    vector = [hit(str(i), str(i // 3), rank=i+1) for i in range(40)]
    lexical = [hit(str(i), str(i // 3), 'lexical', rank=40-i) for i in range(40)]
    copy = SearchHit.model_copy
    copied: list[SearchHit] = []
    def counted(self: SearchHit, **kwargs: Any) -> SearchHit:
        copied.append(self)
        return copy(self, **kwargs)
    with patch.object(SearchHit, 'model_copy', counted):
        result = Fusion(Settings()).merge(vector, lexical)
    assert len(copied) == len(result) == 27
    assert all(r is not original for r in result for original in [*vector, *lexical])


def test_concurrent_results_have_independent_local_dictionaries() -> None:
    fusion = Fusion(Settings())
    vector, lexical = [hit('same', 's')], [hit('same', 's', 'lexical')]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: fusion.merge(vector, lexical), range(24)))
    assert all(rows == results[0] for rows in results)
    assert len({id(rows[0]) for rows in results}) == 24
    assert len({id(rows[0].channels) for rows in results}) == 24
    assert vector[0].channels == {'vector': {'rank': 1, 'score': 3}}
