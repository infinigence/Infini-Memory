"""Exercise numeric upload using source identities and original Qdrant filtering."""
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient,models
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.models import MemoryScope,MemoryUnit,Observation,EmbeddingInput

class Embedder:
    dimension=4
    identity='test-p11-vector-upload'
    def embed(self,inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        return [[1,2,3,len(item.text)+1] for item in inputs]

def units(sample: str='a') -> list[MemoryUnit]:
    return [MemoryUnit(id=f'u{n}',text=f'source {n}',observation=Observation(corpus_id='test',sample_id=sample,id=f'o{n}',session_id='s1' if n%2 else 's2',sequence=n,text=f'source {n}')) for n in range(5)]

@pytest.mark.parametrize('corruption',['missing','duplicate','foreign','generation','model','metadata','malformed','count'])
def test_corrupt_source_manifest_is_rejected(tmp_path: Path,corruption: str) -> None:
    scope=MemoryScope(corpus_id='test',sample_id='a')
    with QdrantRepository(tmp_path,Embedder()) as repo:
        repo.publish(scope,units());repo.publish(scope.model_copy(update={'sample_id':'b'}),units('b'))
        entry=repo.active[repo.scope_key(scope)]
        if corruption=='missing':repo.client.delete(repo.collection,points_selector=models.PointIdsList(points=entry['point_ids'][:1]))
        elif corruption=='duplicate':entry['point_ids'][1]=entry['point_ids'][0]
        elif corruption=='foreign':entry['point_ids'][0]=repo.active[repo.scope_key(scope.model_copy(update={'sample_id':'b'}))]['point_ids'][0]
        elif corruption=='model':entry['model']='wrong'
        elif corruption=='malformed':entry['point_ids'][0]='wrong'
        elif corruption=='count':entry['count']='5'
        else:repo.client.set_payload(repo.collection,payload={'version':'wrong'} if corruption=='generation' else {'sequence':999},points=entry['point_ids'][:1])
        with pytest.raises(ValueError):repo.units(scope)
        assert not repo.search_clients and not repo.views

def test_upload_failure_and_empty_generation(tmp_path: Path) -> None:
    scope=MemoryScope(corpus_id='test',sample_id='a')
    with QdrantRepository(tmp_path,Embedder()) as repo:
        repo.publish(scope,units())
        with patch.object(QdrantClient,'upload_collection',side_effect=RuntimeError('failed numeric upload')):
            with pytest.raises(RuntimeError):repo.units(scope)
        assert not repo.views and not repo.search_clients
        assert repo.units(scope)==tuple(units())
        repo.clear_views();repo.publish(scope,[])
        assert repo.units(scope)==() and repo.search(scope,[[1,2,3,4]],5)==[]

@pytest.mark.parametrize('vector',[[1,2],[1,float('nan'),2,3],[]])
def test_numeric_upload_keeps_local_vector_validation(tmp_path: Path,vector: list[float]) -> None:
    scope=MemoryScope(corpus_id='test',sample_id='a')
    with QdrantRepository(tmp_path,Embedder()) as repo:
        repo.publish(scope,units())
        records=repo._published_points(scope)
        records[0].vector=vector
        with patch.object(repo,'_published_points',return_value=records):
            with pytest.raises(ValueError):repo.units(scope)
        assert not repo.views and not repo.search_clients
