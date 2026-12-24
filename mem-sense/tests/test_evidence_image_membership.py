"""Original Evidence rejects attachments that do not belong to their observation."""
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal
import pytest
from PIL import Image
from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.models import Evidence,MemoryQuery,MemoryScope,MemoryUnit,Observation,SearchHit
from multimodal_memory.runtime.application import create_service
from multimodal_memory.runtime.config import Settings
from test_publication_points import Embedder

type Kind=Literal['member','deep_copy','no_image','no_hits','unbound','foreign','changed_id','changed_caption']


def _fixture(path: Path,kind: Kind) -> tuple[MemoryQuery,MemoryUnit,Settings]:
    path.mkdir(parents=True,exist_ok=True)
    first,second=path/'declared.png',path/'other.png'
    Image.new('RGB',(32,32),'red').save(first)
    Image.new('RGB',(32,32),'blue').save(second)
    declared=media_ref(first,'declared','original red')
    image=declared
    source=Observation(corpus_id='synthetic',sample_id='sample',id='source',session_id='session',sequence=0,speaker='user',text='amber original',media=(declared,))
    if kind=='deep_copy':image=declared.model_copy(deep=True)
    elif kind=='no_image':image=None
    elif kind=='unbound':source=source.model_copy(update={'media':()})
    elif kind=='foreign':image=media_ref(second,'other','original blue')
    elif kind=='changed_id':image=declared.model_copy(update={'id':'changed'})
    elif kind=='changed_caption':image=declared.model_copy(update={'caption':'changed caption'})
    unit=MemoryUnit(id='unit',observation=source,text=source.text,image=image)
    query=MemoryQuery(text='amber',scope=MemoryScope(corpus_id='synthetic',sample_id='sample'))
    return query,unit,Settings(mode='lexical',max_images=1,final_limit=1,lexical_limit=1)


@pytest.mark.parametrize('kind',['unbound','foreign','changed_id','changed_caption'])
@pytest.mark.parametrize('boundary',['ordinary','query_duplicate','no_image_budget','no_text_room'])
def test_nonmember_rejected_before_deduplication_or_budget(
    tmp_path: Path,kind: Kind,boundary: str,
) -> None:
    query,unit,settings=_fixture(tmp_path,kind)
    if boundary=='query_duplicate':query=query.model_copy(update={'images':(unit.image,)})
    elif boundary=='no_image_budget':settings=settings.model_copy(update={'max_images':0})
    elif boundary=='no_text_room':settings=settings.model_copy(update={'max_characters':100,'max_tokens':100})
    with pytest.raises(ValueError,match='^Evidence image source violation$'):
        BudgetedEvidence(settings).assemble(query,[SearchHit(unit=unit,score=.5)])


@pytest.mark.parametrize('kind',['member','deep_copy','no_image','no_hits'])
def test_healthy_complete_evidence_preserves_source_and_budget(
    tmp_path: Path,kind: Kind,
) -> None:
    query,unit,settings=_fixture(tmp_path,kind)
    if kind=='no_hits':
        assert BudgetedEvidence(settings).assemble(query,[])==Evidence()
        return
    block='[source] role=user; date=; session=session; sequence=0\namber original\n'
    images=() if unit.image is None else (unit.image,)
    sources={} if unit.image is None else {unit.image.id:unit.observation.id}
    expected=Evidence(text=block,images=images,citations=('source',),estimated_tokens=len(block)+2048*len(images),image_sources=sources)
    assert BudgetedEvidence(settings).assemble(query,[SearchHit(unit=unit,score=.5)])==expected


def test_scope_error_precedes_attachment_error(tmp_path: Path) -> None:
    query,unit,settings=_fixture(tmp_path,'foreign')
    unit=unit.model_copy(update={'observation':unit.observation.model_copy(update={'sample_id':'another'})})
    with pytest.raises(ValueError,match='^Evidence scope violation$'):
        BudgetedEvidence(settings).assemble(query,[SearchHit(unit=unit,score=.5)])


def test_later_unserved_nonmember_is_still_rejected(tmp_path: Path) -> None:
    query,bad,settings=_fixture(tmp_path,'foreign')
    good=bad.model_copy(update={'id':'good','image':bad.observation.media[0]})
    with pytest.raises(ValueError,match='^Evidence image source violation$'):
        BudgetedEvidence(settings).assemble(query,[SearchHit(unit=good,score=1),SearchHit(unit=bad,score=.5)])


class CapturingReaderClient:
    """Count local Reader construction without contacting any model."""
    def __init__(self,settings: Settings) -> None:
        self.settings=settings
        self.calls=0

    def complete(self,messages: list[dict[str,object]],model: str) -> tuple[dict[str,object],dict[str,int]]:
        self.calls+=1
        assert model=='deepseek-v4.1-flash-1017'
        return {'text':'synthetic response','citations':[]},{}


@pytest.mark.parametrize('kind',['member','foreign'])
def test_actual_repository_and_reader_respect_attachment_ownership(
    tmp_path: Path,monkeypatch: pytest.MonkeyPatch,kind: Kind,
) -> None:
    query,unit,settings=_fixture(tmp_path/'source',kind)
    client=CapturingReaderClient(settings)
    with QdrantRepository(tmp_path/'qdrant',Embedder()) as repository:
        repository.publish(query.scope,(unit,))
        service=create_service(repository,client,settings)
        def deny_native(current: MemoryQuery,hits: Sequence[SearchHit]) -> list[SearchHit]:
            raise AssertionError('Filled original image budget must not call native')
        monkeypatch.setattr(service.evidence.reranker,'rerank',deny_native)
        if kind=='foreign':
            with pytest.raises(ValueError,match='^Evidence image source violation$'):
                service.query(query)
            assert client.calls==0
        else:
            result=service.query(query)
            assert result.status=='ok' and client.calls==1
            assert result.trace['image_ids']==['declared']
            assert result.trace['detail_crops']==[]


def test_concurrent_invalid_calls_leave_healthy_evidence_unchanged(tmp_path: Path) -> None:
    query,bad,settings=_fixture(tmp_path,'foreign')
    good=bad.model_copy(update={'image':bad.observation.media[0]})
    policy=BudgetedEvidence(settings)
    expected=policy.assemble(query,[SearchHit(unit=good,score=.5)])
    def call(index: int) -> bool:
        if index%2:
            assert policy.assemble(query,[SearchHit(unit=good,score=.5)])==expected
            return True
        with pytest.raises(ValueError,match='Evidence image source violation'):
            policy.assemble(query,[SearchHit(unit=bad,score=.5)])
        return False
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert sum(executor.map(call,range(64)))==32
