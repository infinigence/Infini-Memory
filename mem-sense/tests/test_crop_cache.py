"""Cache hit validation, ownership, resource bounds and concurrency without models."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from PIL import Image

import multimodal_memory.detail_crops as crop_module
from multimodal_memory.detail_crops import CachedCropPreparer
from multimodal_memory.adapters.media import media_ref
from multimodal_memory.detail_crops import prepare_crops
from multimodal_memory.models import MediaRef
from multimodal_memory.models import MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.application import create_service
from multimodal_memory.runtime.config import Settings


def source(root: Path, name: str='image', size: tuple[int,int]=(1024,600)) -> MediaRef:
    """Create deterministic source identity without public benchmark content."""
    path=root/(name+'.png');Image.new('RGB',size,'red').save(path)
    return media_ref(path,name)


def test_hit_preserves_all_bytes_and_stale_source_rejected(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    media=source(tmp_path);settings=Settings(image_max_edge=512);cache=CachedCropPreparer()
    original=crop_module.prepare_crops;calls=[]
    def counted(*args: Any) -> Any:
        calls.append(1);return original(*args)
    monkeypatch.setattr(crop_module,'prepare_crops',counted)
    expected=prepare_crops((media,),settings)
    assert cache.prepare((media,),settings)==cache.prepare((media,),settings)==expected
    assert len(calls)==1 and cache.info().hits==1
    raw=Path(media.path).read_bytes();Path(media.path).write_bytes(raw[:-1]+bytes([raw[-1]^1]))
    with pytest.raises(ValueError,match='Source image content changed'):
        cache.prepare((media,),settings)
    assert cache.info().hits==1


def test_key_binds_settings_path_and_source_identity(tmp_path: Path) -> None:
    media=source(tmp_path);settings=Settings(image_max_edge=512);cache=CachedCropPreparer()
    copy=tmp_path/'copy.png';copy.write_bytes(Path(media.path).read_bytes())
    variants=[(media,settings),(media.model_copy(update={'id':'alias'}),settings),
              (media_ref(copy,media.id),settings),(media,settings.model_copy(update={'image_bytes':131072})),
              (media,settings.model_copy(update={'image_max_edge':256}))]
    for image,config in variants:
        assert cache.prepare((image,),config)==prepare_crops((image,),config)
    assert cache.info().misses==5 and cache.info().hits==0


def test_no_negative_entries_and_original_order(tmp_path: Path) -> None:
    small=source(tmp_path,'small',(100,100));first=source(tmp_path,'first');second=source(tmp_path,'second')
    cache=CachedCropPreparer();settings=Settings(image_max_edge=512)
    assert cache.prepare((small,),settings)==cache.prepare((),settings)==()
    assert cache.info().entries==cache.info().misses==0
    result=cache.prepare((small,first,second),settings)
    assert result==prepare_crops((small,first,second),settings)
    assert all(c.source_id=='first' for c in result)


def test_lru_and_byte_limits_are_bounded_and_clear_releases_results(tmp_path: Path) -> None:
    media=source(tmp_path);settings=Settings(image_max_edge=512);cache=CachedCropPreparer()
    cache.max_entries=8  # Exercise an explicit small LRU boundary.
    for index in range(10):cache.prepare((media.model_copy(update={'id':str(index)}),),settings)
    assert cache.info().entries==8 and cache.info().evictions==2
    before=cache.info();cache.prepare((media.model_copy(update={'id':'2'}),),settings)
    assert cache.info().hits==before.hits+1
    cache.prepare((media.model_copy(update={'id':'next'}),),settings)
    before=cache.info();cache.prepare((media.model_copy(update={'id':'3'}),),settings)
    assert cache.info().misses==before.misses+1
    assert cache.info().payload_bytes<=cache.max_payload_bytes
    cache.clear();assert cache.info().model_dump()=={'hits':0,'misses':0,'evictions':0,'entries':0,'payload_bytes':0}
    cache.max_payload_bytes=1
    cache.prepare((media,),settings);cache.prepare((media,),settings)
    assert cache.info().misses==2 and cache.info().entries==cache.info().payload_bytes==0


def test_failure_not_cached_and_next_valid_request_succeeds(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    cache=CachedCropPreparer();media=source(tmp_path);settings=Settings(image_max_edge=512)
    original=crop_module.prepare_crops
    def fail(*args: Any) -> Any:raise ValueError('synthetic failure')
    monkeypatch.setattr(crop_module,'prepare_crops',fail)
    with pytest.raises(ValueError,match='synthetic failure'):cache.prepare((media,),settings)
    assert cache.info().entries==cache.info().payload_bytes==0
    monkeypatch.setattr(crop_module,'prepare_crops',original)
    assert cache.prepare((media,),settings)==prepare_crops((media,),settings)


def test_concurrent_misses_do_not_corrupt_accounting(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    cache=CachedCropPreparer();media=source(tmp_path);settings=Settings(image_max_edge=512)
    barrier=Barrier(4);original=crop_module.prepare_crops
    def simultaneous(*args: Any) -> Any:
        barrier.wait(timeout=5);return original(*args)
    monkeypatch.setattr(crop_module,'prepare_crops',simultaneous)
    with ThreadPoolExecutor(max_workers=4) as pool:
        result=list(pool.map(lambda _:cache.prepare((media,),settings),range(4)))
    assert all(value==result[0] for value in result)
    assert cache.info().entries==1 and cache.info().misses==4 and cache.info().evictions==0
    assert cache.info().payload_bytes==sum(size for _,size in cache._cache.values())
    assert all(isinstance(key,str) and isinstance(value,tuple) for key,(value,_) in cache._cache.items())


def test_factory_reuses_crops_without_changing_reader_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(mode="lexical", image_max_edge=512)
    media = source(tmp_path)
    observation = Observation(id="original", corpus_id="c", sample_id="s", session_id="s",
                              sequence=0, text="Literal source", media=(media,))
    unit = MemoryUnit(id="u", observation=observation, text=observation.text, image=media)
    query = MemoryQuery(text="Describe this", scope=MemoryScope(corpus_id="c", sample_id="s"))
    client = SimpleNamespace(settings=settings, complete=Mock(return_value=({"text": "answer", "citations": ["original"]}, {})))
    service = create_service(SimpleNamespace(units=lambda _: (unit,)), client, settings)
    service.evidence.reranker.rerank = Mock(side_effect=lambda q, hits: hits)
    service.fusion = SimpleNamespace(merge=lambda *_: [SearchHit(unit=unit, score=1)])
    encode = Mock(wraps=crop_module._encode_image)
    monkeypatch.setattr(crop_module, "_encode_image", encode)
    results = [service.query(query) for _ in range(3)]
    assert all(result.status == "ok" and result.citations == ("original",) for result in results)
    assert client.complete.call_count == 3 and encode.call_count == 2
    assert client.complete.call_args_list[0] == client.complete.call_args_list[1] == client.complete.call_args_list[2]
    assert results[0].trace["detail_crops"] == results[1].trace["detail_crops"] == results[2].trace["detail_crops"]
    assert service.evidence.crop_preparer.info().hits == 2
    assert service.evidence.crop_preparer.info().misses == 1
