"""Joined source text contributes every separator to the existing token proxy."""
from pathlib import Path
from typing import Any

import pytest

from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.models import MediaRef, MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.config import Settings
from test_subagents import setup


def text_hit(index: int, text: str = 'Original memo\n原文') -> SearchHit:
    """Create an original scoped source without a model or repository."""
    observation = Observation(corpus_id='c', sample_id='s', id=f'original-{index}',
                              session_id='history', sequence=index, text=text)
    return SearchHit(unit=MemoryUnit(id=f'unit-{index}', observation=observation, text=text), score=1)


def query() -> MemoryQuery:
    """Keep all literal source IDs eligible."""
    return MemoryQuery(text='Recall the original notes', scope=MemoryScope(corpus_id='c', sample_id='s'))


@pytest.mark.parametrize('count', [0, 1, 2, 5])
def test_empty_single_and_multiple_source_blocks_charge_full_text(count: int) -> None:
    result = BudgetedEvidence(Settings()).assemble(query(), [text_hit(index) for index in range(count)])
    assert result.estimated_tokens == len(result.text)
    assert len(result.citations) == count
    assert result.images == ()


def test_repeated_observation_does_not_add_a_phantom_separator() -> None:
    first, second = text_hit(0), text_hit(1)
    evidence = BudgetedEvidence(Settings()).assemble(query(), [first, first, second, second])
    assert evidence.citations == ('original-0', 'original-1')
    assert evidence.estimated_tokens == len(evidence.text)
    assert evidence.text.count('[original-0]') == evidence.text.count('[original-1]') == 1


def test_truncated_blocks_count_actual_join_without_changing_admission() -> None:
    first = text_hit(0, 'brief')
    second = text_hit(1, 'long original text ' * 100)
    evidence = BudgetedEvidence(Settings(max_characters=160)).assemble(query(), [first, second])
    assert evidence.truncated and evidence.citations == ('original-0', 'original-1')
    assert '[source text truncated]' in evidence.text
    # The patch corrects accounting; original admission still omits this LF.
    assert len(evidence.text) == 161 and evidence.estimated_tokens == 161


def test_query_and_history_pixels_are_counted_after_sha_deduplication(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('multimodal_memory.evidence.encode_media', lambda *_: ('synthetic', 1))
    question_image = MediaRef(id='question', path='/synthetic', sha256='a' * 64, byte_size=1, mime='image/jpeg')
    history_image = question_image.model_copy(update={'id': 'history', 'sha256': 'b' * 64})
    alias = question_image.model_copy(update={'id': 'query-alias'})
    hits = []
    for index, image in enumerate((alias, history_image, history_image)):
        original = text_hit(index)
        observation = original.unit.observation.model_copy(update={'media': (image,)})
        hits.append(original.model_copy(update={'unit': original.unit.model_copy(update={
            'observation': observation, 'image': image,
        })}))
    image_query = query().model_copy(update={'images': (question_image,)})
    result = BudgetedEvidence(Settings()).assemble(image_query, hits)
    assert result.images == (history_image,)
    assert result.estimated_tokens == len(result.text) + 2 * 2048
    assert len(result.citations) == 3


def test_optional_worker_budget_consumes_the_corrected_estimate(tmp_path: Path) -> None:
    generator, worker_query, evidence, _, _ = setup(tmp_path, count=2)
    old = evidence.model_copy(update={'estimated_tokens': generator.settings.max_tokens + 10240 - 1000})
    corrected = old.model_copy(update={'estimated_tokens': old.estimated_tokens + 1})
    actual_tasks = generator._tasks
    budgets: list[int] = []
    quotas: list[int] = []
    def captured(query: MemoryQuery, sources: Any, budget: int) -> Any:
        tasks = actual_tasks(query, sources, budget)
        budgets.append(budget)
        quotas.append(sum(task.note_characters for task in tasks))
        return tasks
    generator._tasks = captured
    generator.answer(worker_query, old)
    generator.answer(worker_query, corrected)
    assert budgets == quotas == [1000, 999]
