"""Partial runs report honest full-target bounds alongside existing metrics."""
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from multimodal_memory.evaluation.metrics import aggregate
from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample, JudgeScore
from multimodal_memory.evaluation.runner import evaluate_samples
from multimodal_memory.models import AnswerResult, MemoryQuery, MemoryScope


def record(identifier: str, score: float | None, *, failed: bool = False) -> dict[str, Any]:
    """Build minimal normalized scores without hiding service failures."""
    return {'id':identifier,'sample_id':identifier,'score':score,'raw_score':score,
            'status':'service_error' if failed else 'ok'}


def test_fractional_scores_failures_and_unattempted_targets_are_distinct() -> None:
    rows=[record('a',1.0),record('b',0.5),record('c',None),record('d',1.0,failed=True)]
    before=deepcopy(rows)
    metrics=aggregate('mem-gallery',rows,5)
    assert metrics['overall_accuracy']==0.75
    assert metrics['failure_count']==2 and metrics['failure_rate']==0.5
    assert metrics['score_denominator']=='successfully_scored_inputs'
    assert metrics['coverage']==0.4
    assert metrics['unscored_questions']==3 and metrics['pending_questions']==1
    assert metrics['micro_accuracy_bounds']=={'lower':0.3,'upper':0.9}
    assert rows==before


@pytest.mark.parametrize('dataset',['mem-gallery','memlens'])
def test_complete_inputs_collapse_bounds_to_existing_micro(dataset: str) -> None:
    metrics=aggregate(dataset,[record('a',1.0),record('b',0.0)],2)
    assert metrics['coverage']==1.0
    assert metrics['unscored_questions']==metrics['pending_questions']==0
    assert metrics['micro_accuracy_bounds']=={'lower':0.5,'upper':0.5}
    assert metrics['overall_accuracy']==metrics['micro_overall_accuracy']==0.5
    assert metrics['score_denominator']=='all_inputs'


def test_world_macro_score_is_not_mislabeled_as_micro_bound() -> None:
    rows=[record('a',1.0),{**record('b',1.0),'sample_id':'a'},record('c',0.0)]
    metrics=aggregate('worldmemarena',rows,3)
    assert metrics['overall_accuracy']==0.5
    assert metrics['micro_overall_accuracy']==pytest.approx(2/3)
    assert metrics['micro_accuracy_bounds']=={'lower':2/3,'upper':2/3}


@pytest.mark.parametrize('rows',[[],[record('a',None,failed=True),record('b',None)]])
def test_no_scores_cover_full_unknown_range(rows: list[dict[str,Any]]) -> None:
    metrics=aggregate('memlens',rows,4)
    assert metrics['coverage']==0 and metrics['unscored_questions']==4
    assert metrics['pending_questions']==4-len(rows)
    assert metrics['micro_accuracy_bounds']=={'lower':0.0,'upper':1.0}


def test_empty_target_does_not_invent_accuracy_bounds() -> None:
    metrics=aggregate('memlens',[],0)
    assert metrics['coverage'] is None and metrics['micro_accuracy_bounds'] is None
    assert metrics['unscored_questions']==metrics['pending_questions']==0


@pytest.mark.parametrize('target',[-1,True,1.5,0])
def test_invalid_target_cannot_produce_misleading_coverage(target: Any) -> None:
    with pytest.raises(ValueError):
        aggregate('memlens',[record('a',1.0)],target)


def test_runner_persists_partial_then_complete_bounds_without_repeating_success(tmp_path: Path) -> None:
    calls=[]
    scope=MemoryScope(corpus_id='mem-gallery',sample_id='a')
    sample=EvaluationSample(id='a',observations=(),cases=tuple(
        EvaluationCase(id=name,query=MemoryQuery(text=name,scope=scope),answer='reference')
        for name in ('good','retry')
    ))
    class Service:
        """Return one recoverable error with an observable successful checkpoint."""
        settings=SimpleNamespace(workers=1)
        lexical_views:dict={}
        repository=SimpleNamespace(units=lambda _:(),clear_views=lambda:None)
        recovering=False

        def query(self,query: MemoryQuery) -> AnswerResult:
            """Count actual Reader attempts rather than existing prediction rows."""
            calls.append(query.text)
            if query.text=='retry' and not self.recovering:
                return AnswerResult(status='service_error',trace={'error':'synthetic'})
            return AnswerResult(text=query.text)

    class Scorer:
        """Use an immutable fractional reference score without a real Judge."""
        def score(self,dataset: str,case: EvaluationCase,prediction: str) -> JudgeScore:
            """Keep original scores identical before and after recovery."""
            value=1.0 if case.id=='good' else 0.5
            return JudgeScore(score=value,raw_score=value)

    service=Service()
    partial=evaluate_samples('mem-gallery',[sample],service,Scorer(),tmp_path,2)
    assert partial['micro_accuracy_bounds']=={'lower':0.5,'upper':1.0}
    assert partial['coverage']==0.5 and partial['unscored_questions']==1
    assert partial['pending_questions']==0
    assert json.loads((tmp_path/'metrics.json').read_text())['micro_accuracy_bounds']==partial['micro_accuracy_bounds']
    service.recovering=True
    complete=evaluate_samples('mem-gallery',[sample],service,Scorer(),tmp_path,2)
    assert complete['micro_accuracy_bounds']=={'lower':0.75,'upper':0.75}
    assert complete['coverage']==1 and complete['unscored_questions']==0
    assert calls==['good','retry','retry']
