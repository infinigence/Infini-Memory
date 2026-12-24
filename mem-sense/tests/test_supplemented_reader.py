"""Exact SDK message differences and thread-local supplementary image state."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
from collections.abc import Sequence
import pytest
from PIL import Image
from multimodal_memory.supplement import VisualSupplement
from multimodal_memory.runtime.application import SupplementedAnswerGenerator as LowDetailGenerator
from multimodal_memory.adapters.openai import OpenAIAnswerGenerator
from multimodal_memory.adapters.media import media_ref,encode_media
from multimodal_memory.models import Evidence,Observation,MemoryUnit,SearchHit,MemoryQuery,MemoryScope
from multimodal_memory.runtime.config import Settings

def setup(root:Path) -> tuple[Settings,list[SearchHit],MemoryQuery,VisualSupplement]:
    settings=Settings();hits=[]
    for i,color in enumerate(('red','green','blue','yellow')):
        p=root/f'{i}.png';Image.new('RGB',(64,64),color).save(p);image=media_ref(p,str(i))
        o=Observation(corpus_id='c',sample_id='s',id=str(i),session_id='a' if i%2==0 else 'b',sequence=i,text='public',media=(image,))
        hits.append(SearchHit(unit=MemoryUnit(id=str(i),observation=o,text=o.text,image=image),score=1))
    query=MemoryQuery(text='public',scope=MemoryScope(corpus_id='c',sample_id='s'),images=(hits[3].unit.image,))
    policy=VisualSupplement(settings,SimpleNamespace(units=lambda q:[h.unit for h in hits]))
    policy.reranker.rerank=Mock(side_effect=lambda q,h:h)
    return settings,hits,query,policy

def test_exact_message_delta_only_added_images(tmp_path:Path)->None:
    settings,hits,query,policy=setup(tmp_path);evidence=policy.assemble(query,hits[:2])
    captured=[]
    client=SimpleNamespace(settings=settings,complete=lambda messages,model,**kw:(captured.append((deepcopy(messages),model)) or ({'text':'answer','citations':[]},{})))
    OpenAIAnswerGenerator(client).answer(query,evidence)
    LowDetailGenerator(client,policy).answer(query,evidence)
    expected=deepcopy(captured[0])
    changed=0
    for part in expected[0][1]['content']:
        if part.get('type')=='image_url' and part['image_url']['url'] in policy.added_image_urls:
            part['image_url']['detail']='low';changed+=1
    assert changed==1 and captured[1]==expected
    assert captured[1][1]=='deepseek-v4.1-flash-1017'
    client.complete([{'role':'user','content':'judge'}],'deepseek-v4.1-flash-1017',operation='judge')
    assert captured[-1][0]==[{'role':'user','content':'judge'}]

def test_state_clears_on_no_images_and_error(tmp_path:Path)->None:
    import pytest
    settings,hits,query,policy=setup(tmp_path)
    policy.assemble(query,hits[:2]);assert policy.added_image_urls
    policy.assemble(query,[]);assert not policy.added_image_urls
    policy.assemble(query,hits[:2])
    with pytest.raises(ValueError):
        policy.assemble(query.model_copy(update={'scope':query.scope.model_copy(update={'allowed_session_ids':()})}),hits[:2])
    assert not policy.added_image_urls

def test_thread_state_isolated(tmp_path:Path)->None:
    from threading import Barrier
    settings,hits,query,policy=setup(tmp_path);barrier=Barrier(2)
    def run(has_images:bool) -> Evidence:
        result=policy.assemble(query,hits[:2] if has_images else [])
        barrier.wait()
        assert bool(policy.added_image_urls)==has_images
        return result
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(run,[True,False]))
    assert len(results[0].images)==3 and not results[1].images


def test_production_service_pairs_policies_and_uses_one_reader(tmp_path: Path) -> None:
    """Exercise the composition used by evaluate, including the no-image path."""
    from multimodal_memory.runtime.application import create_service

    settings, hits, query, _ = setup(tmp_path)
    settings = settings.model_copy(update={'mode': 'lexical', 'final_limit': 2})
    repository = SimpleNamespace(units=lambda _: tuple(h.unit for h in hits))
    client = SimpleNamespace(settings=settings, complete=Mock(return_value=({'text': 'answer', 'citations': []}, {})))
    service = create_service(repository, client, settings)
    service.evidence.reranker.rerank = Mock(side_effect=lambda q, rows: rows)
    service.fusion = SimpleNamespace(merge=lambda *_: hits[:2])
    result = service.query(query)
    assert result.status == 'ok' and result.text == 'answer'
    client.complete.assert_called_once()
    assert client.complete.call_args.args[1] == 'deepseek-v4.1-flash-1017'
    images = [p['image_url'] for p in client.complete.call_args.args[0][1]['content'] if p.get('type') == 'image_url']
    assert [i['detail'] for i in images] == ['high', 'high', 'low', 'high']
    assert service.generator.policy is service.evidence


def test_original_evidence_is_assembled_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The production composition must not repeat original source assembly."""
    from multimodal_memory.evidence import BudgetedEvidence

    settings, hits, query, policy = setup(tmp_path)
    original = BudgetedEvidence.assemble
    calls = []

    def counted(self: BudgetedEvidence, q: MemoryQuery, rows: Sequence[SearchHit]) -> Evidence:
        calls.append(tuple(h.unit.id for h in rows))
        return original(self, q, rows)

    monkeypatch.setattr(BudgetedEvidence, 'assemble', counted)
    policy.assemble(query, hits[:2])
    assert calls == [('0', '1')]
