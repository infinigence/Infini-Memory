"""Reject JSON booleans and preserve all native numeric scoring bands."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from multimodal_memory.evaluation import scoring as candidate
from multimodal_memory.evaluation.artifacts import load_records
from multimodal_memory.evaluation.models import EvaluationCase,EvaluationSample
from multimodal_memory.evaluation.runner import evaluate_samples
from multimodal_memory.models import AnswerResult,MemoryQuery,MemoryScope
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError


class Client:
    settings=Settings()
    value: object=1

    def complete(self, messages: list, model: str, *, operation: str='reader') -> tuple[dict,dict]:
        assert operation=='judge' and model=='deepseek-v4.1-flash-1017'
        return {'score':self.value},{}


def scorer(monkeypatch: pytest.MonkeyPatch) -> tuple[candidate.OfficialQAScorer,Client,EvaluationCase]:
    client=Client()
    case=EvaluationCase(id='a',query=MemoryQuery(text='question',scope=MemoryScope(corpus_id='c',sample_id='s')),answer='answer')
    return candidate.OfficialQAScorer(client),client,case


@pytest.mark.parametrize('value',[True,False,None,'1',[],{},-1,.1,.6,2,math.nan,math.inf,-math.inf])
def test_invalid_original_json_types_fail(value: object,monkeypatch: pytest.MonkeyPatch) -> None:
    judge,client,case=scorer(monkeypatch)
    client.value=value
    with pytest.raises(ServiceError,match='Invalid gallery rubric score'):
        judge.score('mem-gallery',case,'prediction')


@pytest.mark.parametrize('raw,effective',[(0,0),(0.0,0),(.25,0),(.5,.5),(.75,1),(1,1),(1.0,1)])
def test_numeric_bands_keep_original_mapping(raw: int|float,effective: float,monkeypatch: pytest.MonkeyPatch) -> None:
    judge,client,case=scorer(monkeypatch)
    client.value=raw
    result=judge.score('mem-gallery',case,'prediction')
    assert result.raw_score==raw and result.score==effective


def test_runner_persists_invalid_score_and_reuses_frozen_answer(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    judge,client,case=scorer(monkeypatch)
    calls=[]

    class Repository:
        def units(self,scope: MemoryScope) -> tuple:
            return ()
        def clear_views(self) -> None:
            pass

    class Service:
        settings=SimpleNamespace(workers=1)
        lexical_views: dict={}
        repository=Repository()
        def query(self,query: MemoryQuery) -> AnswerResult:
            calls.append(query)
            return AnswerResult(text='frozen answer')

    sample=EvaluationSample(id='s',observations=(),cases=(case,))
    client.value=True
    failed=evaluate_samples('mem-gallery',[sample],Service(),judge,tmp_path,1)
    assert failed['scored_count']==0 and failed['failure_count']==1
    assert load_records(tmp_path/'scores.jsonl')['a']['score'] is None
    frozen=(tmp_path/'predictions.jsonl').read_bytes()
    client.value=.75
    resumed=evaluate_samples('mem-gallery',[sample],Service(),judge,tmp_path,1)
    assert resumed['scored_count']==1 and resumed['overall_accuracy']==1
    assert len(calls)==1 and (tmp_path/'predictions.jsonl').read_bytes()==frozen
