"""Complete immutable image identity preserves first scoped source matching."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from multimodal_memory.models import Evidence
from multimodal_memory.runtime.retry import ServiceError
from test_subagents import setup


def test_duplicate_complete_image_retains_first_sorted_observation(tmp_path: Path) -> None:
    generator, query, evidence, _, _ = setup(tmp_path, count=3)
    units=generator.repository.units(query.scope)
    first=units[0]
    later=units[1].model_copy(update={
        'image':first.image,'observation':units[1].observation.model_copy(update={'media':(first.image,)}),
    })
    generator.repository=SimpleNamespace(units=lambda _: (later,units[2],first))
    result=generator._sources(query,Evidence(images=(first.image,)))
    assert [source.observation.id for source in result]==['s-o-0','s-o-2']


@pytest.mark.parametrize('field,value',[
    ('id','other-id'),('path','/different/path.png'),('sha256','f'*64),
    ('byte_size',1),('mime','image/jpeg'),('caption','forged caption'),
])
def test_lookup_requires_every_literal_media_field(tmp_path: Path,field: str,value: object) -> None:
    generator,query,evidence,_,_=setup(tmp_path,count=2)
    forged=evidence.images[0].model_copy(update={field:value})
    with pytest.raises(ServiceError,match='outside visible'):
        generator._sources(query,evidence.model_copy(update={'images':(forged,)}))


def test_selected_image_from_future_scope_remains_rejected(tmp_path: Path) -> None:
    generator,query,evidence,_,_=setup(tmp_path,count=3)
    image=generator.repository.units(query.scope)[2].image
    query=query.model_copy(update={'scope':query.scope.model_copy(update={'max_sequence':1})})
    with pytest.raises(ServiceError,match='outside visible'):
        generator._sources(query,evidence.model_copy(update={'images':(image,)}))


def test_concurrent_selection_keeps_per_query_priority(tmp_path: Path) -> None:
    generator,query,evidence,_,_=setup(tmp_path,count=4)
    units=generator.repository.units(query.scope)
    def selected(index: int) -> list[str]:
        return [source.image.id for source in generator._sources(query,Evidence(images=(units[index].image,)))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        result=list(pool.map(selected,list(range(4))*16))
    assert all(ids[0]==units[index%4].image.id and len(ids)==4 for index,ids in enumerate(result))
