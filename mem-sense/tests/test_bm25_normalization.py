"""Exact ranking equivalence with the original per-posting normalization."""

import math
from collections import defaultdict

import pytest
from multimodal_memory.models import MemoryUnit, Observation
from multimodal_memory.retrieval.lexical import BM25Index


@pytest.mark.parametrize("text", ["", "amber", "42", "青色", "AMBER amber amber", "absent", "amber_42", "noise"])
@pytest.mark.parametrize("size", [0, 1, 4])
def test_precomputed_length_terms_keep_full_original_scores(text: str, size: int) -> None:
    documents = ["", "amber 青色 42", "amber amber " + "noise " * 50, "amber_42 amber"][:size]
    units = [MemoryUnit(id=f"u{i}", text=word, observation=Observation(
        corpus_id="test", sample_id="a", id=f"o{i}", session_id="s", sequence=i, text=word,
    )) for i, word in enumerate(documents)]
    index = BM25Index(units)
    scores: dict[int, float] = defaultdict(float)
    for term in sorted(set(index.tokenize(text))):
        postings = index.postings.get(term, ())
        idf = math.log(1 + (len(units) - len(postings) + .5) / (len(postings) + .5))
        for number, frequency in postings:
            scores[number] += idf * frequency * 2.2 / (
                frequency + 1.2 * (.25 + .75 * index.lengths[number] / index.average)
            )
    ordered = sorted(scores, key=lambda i: (-scores[i], units[i].id))
    hits = index.search(text, 40)
    assert [hit.unit.id for hit in hits] == [units[i].id for i in ordered]
    assert [hit.score for hit in hits] == [scores[i] for i in ordered]
