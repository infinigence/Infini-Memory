"""Deterministic stage attribution, failures and unchanged payloads."""
from types import SimpleNamespace
from typing import Any
import pytest
from multimodal_memory.models import AnswerResult,Evidence,MemoryQuery,MemoryScope,MemoryUnit,Observation,SearchHit
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError
from multimodal_memory.service import MemoryService

QUERY=MemoryQuery(text="public query",scope=MemoryScope(corpus_id="c",sample_id="s"))

class Clock:
    """Advance only when a synthetic operation performs work."""
    def __init__(self)->None:
        self.now=0.0
    def monotonic(self)->float:
        return self.now

def service(clock:Clock,fail:str|None=None,empty:bool=False,no_evidence:bool=False)->MemoryService:
    """Build real orchestration around timed in-memory collaborators."""
    observation=Observation(corpus_id="c",sample_id="s",id="o",session_id="session",sequence=0,text="public source")
    unit=MemoryUnit(id="u",observation=observation,text=observation.text)
    hit=SearchHit(unit=unit,score=1,channels={"vector":{"rank":1.0,"score":1.0}})
    evidence=Evidence(text="source",citations=() if no_evidence else ("o",))
    def operation(stage:str,duration:float,result:Any)->Any:
        clock.now+=duration
        if stage==fail:raise ServiceError("synthetic failure")
        return result
    repo=SimpleNamespace(
        units=lambda q:operation("visible",1,() if empty else (unit,)),
        embed_query=lambda inputs:operation("vector",2,[[1.0]]),
        search=lambda *args:operation("vector",3,[hit]),
    )
    generator=SimpleNamespace(answer=lambda q,e:operation("reader",11,AnswerResult(text="answer",citations=("o",),trace={"reader":"unchanged"},usage={"prompt_tokens":9})))
    svc=MemoryService(repo,generator,Settings(),fusion=SimpleNamespace(merge=lambda *a:operation("fusion",5,[hit])),
        evidence=SimpleNamespace(assemble=lambda q,h:operation("evidence",7,evidence)),
        reranker=SimpleNamespace(rerank=lambda q,h:operation("rerank",6,h)))
    svc.lexical_views[QUERY.scope.model_dump_json()]=SimpleNamespace(units=() if empty else (unit,),search=lambda *a:operation("lexical",4,[hit]))
    return svc

def test_stage_durations_and_output_preserved(monkeypatch:pytest.MonkeyPatch)->None:
    clock=Clock();monkeypatch.setattr("multimodal_memory.service.time.monotonic",clock.monotonic)
    result=service(clock).query(QUERY)
    assert result.status=="ok" and result.text=="answer" and result.citations==("o",)
    assert result.usage=={"prompt_tokens":9} and result.trace["reader"]=="unchanged"
    assert result.timing=={"visible_seconds":1,"vector_seconds":5,"lexical_seconds":4,"fusion_seconds":5,
        "rerank_seconds":6,"evidence_seconds":7,"reader_seconds":11,"trace_seconds":0,"generation_seconds":11,"total_seconds":39}

@pytest.mark.parametrize("stage,elapsed",[
    ("visible",1),("vector",3),("lexical",10),("fusion",15),("rerank",21),("evidence",28),("reader",39),
])
def test_failure_attributes_active_stage_and_keeps_completed_timings(monkeypatch:pytest.MonkeyPatch,stage:str,elapsed:float)->None:
    clock=Clock();monkeypatch.setattr("multimodal_memory.service.time.monotonic",clock.monotonic)
    result=service(clock,fail=stage).query(QUERY)
    assert result.status=="service_error" and result.trace["failure_stage"]==stage
    assert result.timing["total_seconds"]==elapsed
    assert stage+"_seconds" in result.timing
    if stage!="visible":assert result.timing["visible_seconds"]==1
    assert all(v>=0 for v in result.timing.values())

def test_empty_history_has_visible_and_total_cost(monkeypatch:pytest.MonkeyPatch)->None:
    clock=Clock();monkeypatch.setattr("multimodal_memory.service.time.monotonic",clock.monotonic)
    result=service(clock,empty=True).query(QUERY)
    assert result.status=="insufficient_evidence" and result.text=="UNKNOWN"
    assert result.timing=={"visible_seconds":1,"total_seconds":1}

def test_no_evidence_does_not_invent_reader_time(monkeypatch:pytest.MonkeyPatch)->None:
    clock=Clock();monkeypatch.setattr("multimodal_memory.service.time.monotonic",clock.monotonic)
    result=service(clock,no_evidence=True).query(QUERY)
    assert result.status=="insufficient_evidence"
    assert result.timing["reader_seconds"]==0 and result.timing["evidence_seconds"]==7
    assert result.timing["total_seconds"]==28
