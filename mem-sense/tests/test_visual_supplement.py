"""Session quotas never modify original delivery or source identity."""
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image
from multimodal_memory.supplement import VisualSupplement
from multimodal_memory.adapters.media import media_ref
from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.models import MemoryQuery,MemoryScope,Observation,MemoryUnit,SearchHit
from multimodal_memory.runtime.config import Settings

QUERY=MemoryQuery(text='public question',scope=MemoryScope(corpus_id='c',sample_id='s'))

def inputs(path:Path,sessions:Sequence[str])->list[SearchHit]:
    """Bind distinct real pixels to synthetic source sessions."""
    result=[]
    for i,session in enumerate(sessions):
        p=path/f'{i}.png';Image.new('RGB',(64,64),(i*31,40,160)).save(p)
        image=media_ref(p,str(i))
        source=Observation(corpus_id='c',sample_id='s',id=str(i),session_id=session,sequence=i,text='public '+str(i),media=(image,))
        result.append(SearchHit(unit=MemoryUnit(id=str(i),observation=source,text=source.text,image=image),score=1))
    return result

def policy(hits:list[SearchHit],settings:Settings|None=None)->VisualSupplement:
    """Score later items higher with no network access."""
    result=VisualSupplement(settings or Settings(),SimpleNamespace(units=lambda _:[h.unit for h in hits]))
    result.reranker.rerank=Mock(side_effect=lambda q,rows:[h.model_copy(update={'score':float(i)}) for i,h in enumerate(rows)])
    return result

def test_highest_eligible_image_then_distinct_session(tmp_path:Path)->None:
    hits=inputs(tmp_path,['a','b','b','a','a']);p=policy(hits)
    original=BudgetedEvidence(p.settings).assemble(QUERY,hits[:2])
    result=p.assemble(QUERY,hits[:2])
    assert result.images==original.images+(hits[4].unit.image,hits[2].unit.image)
    assert result.text.startswith(original.text) and result.citations[:2]==original.citations
    assert result.estimated_tokens<=p.settings.max_tokens+6144

def test_single_session_adds_only_one_without_removing_originals(tmp_path:Path)->None:
    hits=inputs(tmp_path,['a']*5);p=policy(hits)
    original=BudgetedEvidence(p.settings).assemble(QUERY,hits[:2])
    result=p.assemble(QUERY,hits[:2])
    assert result.images==original.images+(hits[4].unit.image,)
    assert len(p.added_image_urls)==1

def test_rejected_budget_does_not_consume_session_quota(tmp_path:Path,monkeypatch:pytest.MonkeyPatch)->None:
    hits=inputs(tmp_path,['a','b','b','a','a']);p=policy(hits,Settings(max_image_bytes=16384))
    # Only the top extra image fails the byte limit; the next image in its
    # session must remain eligible. This patches only the new selection module.
    monkeypatch.setattr('multimodal_memory.supplement.encode_media',lambda image,*_:(str(image.id),20000 if image.id=='4' else 100))
    result=p.assemble(QUERY,hits[:2])
    assert result.images[2:]==(hits[3].unit.image,hits[2].unit.image)

def test_unretrieved_sessions_and_query_duplicates_are_excluded(tmp_path:Path)->None:
    hits=inputs(tmp_path,['a','b','b','a','unseen']);p=policy(hits)
    q=QUERY.model_copy(update={'images':(hits[3].unit.image,)})
    result=p.assemble(q,hits[:2])
    assert result.images==(hits[0].unit.image,hits[1].unit.image,hits[2].unit.image)

def test_scope_full_budget_and_invalid_rank_results(tmp_path:Path)->None:
    hits=inputs(tmp_path,['a','b','a','b']);p=policy(hits)
    with pytest.raises(ValueError,match='scope'):
        p.assemble(QUERY.model_copy(update={'scope':QUERY.scope.model_copy(update={'max_sequence':1})}),hits[:2])
    p.reranker.rerank.assert_not_called()
    limited=policy(hits,Settings(max_images=2))
    limited.assemble(QUERY,hits[:2]);limited.reranker.rerank.assert_not_called()
    p.reranker.rerank=Mock(side_effect=lambda q,h:h[:-1])
    with pytest.raises(ValueError,match='membership'):p.assemble(QUERY,hits[:2])

def test_concurrent_session_quotas_are_local(tmp_path:Path)->None:
    hits=inputs(tmp_path,['a','b','b','a','a']);p=policy(hits)
    with ThreadPoolExecutor(max_workers=6) as pool:rows=list(pool.map(lambda _:p.assemble(QUERY,hits[:2]),range(12)))
    assert all(row==rows[0] for row in rows)

def test_equal_scores_use_original_order_before_session_constraint(tmp_path:Path)->None:
    hits=inputs(tmp_path,['a','b','b','b','a']);p=policy(hits)
    p.reranker.rerank=Mock(side_effect=lambda q,h:list(reversed(h)))
    result=p.assemble(QUERY,hits[:2])
    assert result.images[2:]==(hits[2].unit.image,hits[4].unit.image)
