"""Cross-process reproducibility and lexical query semantics on synthetic data."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from multimodal_memory.retrieval.lexical import BM25Index
from multimodal_memory.models import MemoryUnit, Observation


def units(texts: list[str]) -> tuple[MemoryUnit, ...]:
    """Build unrelated, strictly scoped original records."""
    return tuple(MemoryUnit(id=f'unit-{i:03d}', text=text, observation=Observation(
        corpus_id='synthetic', sample_id='source', id=f'obs-{i}', session_id='session', sequence=i, text=text,
    )) for i, text in enumerate(texts))


def test_scores_and_order_match_across_python_hash_seeds() -> None:
    """Exercise unequal contributions, ties, CJK, IDs and zero matches."""
    script = '''
import json
from test_bm25_determinism import units
from multimodal_memory.retrieval.lexical import BM25Index
terms = ['amber','birch','cedar','dune','elm','fern','grove','heath','iris','jade','青','42_id']
texts = [' '.join(term for j, term in enumerate(terms) for _ in range((i * 7 + j * 3) % 5 + 1)) for i in range(30)]
texts += ['', 'amber birch 青 42_id', 'amber birch 青 42_id']
index = BM25Index(units(texts))
queries = [' '.join(terms), '青 42_id amber amber', 'unmatched', '', 'amber birch']
print(json.dumps([[h.model_dump(mode='json') for h in index.search(q, 40)] for q in queries], sort_keys=True))
'''
    results = [subprocess.check_output(
        [sys.executable, '-c', script], cwd=Path(__file__).parent,
        env={**os.environ, 'PYTHONHASHSEED': seed}, text=True,
    ) for seed in ('0', '1', '2', '42', '20261030')]
    assert all(value == results[0] for value in results)
    results_parsed = json.loads(results[0])
    assert results_parsed[0] and not results_parsed[2] and not results_parsed[3]


@pytest.mark.parametrize('query', ['amber birch', 'birch amber amber', 'AMBER BIRCH'])
def test_query_order_and_repetition_do_not_change_scores(query: str) -> None:
    index = BM25Index(units(['amber', 'birch birch', 'amber birch', 'unrelated']))
    assert index.search(query, 40) == index.search('amber birch', 40)


def test_identical_documents_use_unit_id_tie_break() -> None:
    documents = units(['amber birch 青 42_id'] * 12)
    index = BM25Index(tuple(reversed(documents)))
    hits = index.search('birch 42_id 青 amber', 5)
    assert [h.unit.id for h in hits] == [u.id for u in documents[:5]]
    assert len({h.score for h in hits}) == 1


def test_empty_and_unmatched_indexes() -> None:
    assert BM25Index(()).search('amber', 40) == []
    assert BM25Index(units(['', 'birch'])).search('amber', 40) == []
    assert BM25Index(units(['amber'])).search('amber', 0) == []
