"""Byte-accounted cache limits and provenance with real source files."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from collections.abc import Iterator
from multimodal_memory.models import MediaRef
from unittest.mock import Mock

import pytest
from PIL import Image
from multimodal_memory.adapters import media


@pytest.fixture(autouse=True)
def empty_cache() -> Iterator[None]:
    """Keep all isolated cache accounting together."""
    media._RESULTS.clear();media._RESULT_BYTES=0
    yield
    media._RESULTS.clear();media._RESULT_BYTES=0


def source(tmp_path:Path,color:str='red',size:int=64) -> MediaRef:
    """Create validated source bytes with a stable path."""
    path=tmp_path/f'{color}-{size}.bmp';Image.new('RGB',(size,size),color).save(path)
    return media.media_ref(path,path.stem)


def check_bytes()->None:
    """Assert exact ASCII accounting after every mutation."""
    assert media._RESULT_BYTES==sum(len(v[0].encode('ascii')) for v in media._RESULTS.values())
    assert media._RESULT_BYTES<=media._MAX_RESULT_BYTES and len(media._RESULTS)<=media._MAX_RESULTS


@pytest.mark.parametrize('size',[64,1024])
def test_paths_and_parameters_keep_exact_results(tmp_path:Path,monkeypatch:pytest.MonkeyPatch,size:int)->None:
    ref=source(tmp_path,size=size);duplicate=tmp_path/'copy.bmp';duplicate.write_bytes(Path(ref.path).read_bytes())
    other=media.media_ref(duplicate,'other');pure=media._encode_bytes;call=Mock(side_effect=pure)
    monkeypatch.setattr(media,'_encode_bytes',call)
    first=media.encode_media(ref,128,16384)
    assert media.encode_media(other,128,16384)==first==pure(Path(ref.path).read_bytes(),128,16384)
    assert call.call_count==1
    media.encode_media(ref,64,16384);media.encode_media(ref,128,32768)
    assert call.call_count==3
    check_bytes()


def test_both_limits_and_hit_recency(tmp_path:Path,monkeypatch:pytest.MonkeyPatch)->None:
    ref=source(tmp_path)
    monkeypatch.setattr(media,'_MAX_RESULTS',3)
    for edge in (64,65,66):media.encode_media(ref,edge,16384)
    keys=list(media._RESULTS);media.encode_media(ref,64,16384);media.encode_media(ref,67,16384)
    assert keys[0] in media._RESULTS and keys[1] not in media._RESULTS
    check_bytes()
    size=len(next(iter(media._RESULTS.values()))[0])
    monkeypatch.setattr(media,'_MAX_RESULT_BYTES',size*2)
    media.encode_media(ref,68,16384)
    assert len(media._RESULTS)==2
    check_bytes()
    monkeypatch.setattr(media,'_MAX_RESULT_BYTES',1)
    media.encode_media(ref,69,16384)
    assert not media._RESULTS and media._RESULT_BYTES==0


def test_raw_size_no_longer_splits_capacity(tmp_path:Path)->None:
    small=source(tmp_path);large=source(tmp_path,size=1024)
    media.encode_media(small,64,16384);media.encode_media(large,64,16384)
    assert len(media._RESULTS)==2
    assert all(not isinstance(x,bytes) for key in media._RESULTS for x in key)
    check_bytes()


def test_stale_deleted_and_failed_sources_do_not_poison_cache(tmp_path:Path,monkeypatch:pytest.MonkeyPatch)->None:
    ref=source(tmp_path);media.encode_media(ref)
    Image.new('RGB',(64,64),'blue').save(ref.path)
    with pytest.raises(ValueError,match='changed'):media.encode_media(ref)
    Path(ref.path).unlink()
    with pytest.raises(FileNotFoundError):media.encode_media(ref)
    ref=source(tmp_path,color='green');before=dict(media._RESULTS);pure=media._encode_bytes
    monkeypatch.setattr(media,'_encode_bytes',Mock(side_effect=ValueError('failure')))
    with pytest.raises(ValueError):media.encode_media(ref)
    assert dict(media._RESULTS)==before
    monkeypatch.setattr(media,'_encode_bytes',pure);media.encode_media(ref)
    check_bytes()


def test_same_image_parallel_encodes_once(tmp_path:Path,monkeypatch:pytest.MonkeyPatch)->None:
    ref=source(tmp_path);entered=Event();release=Event();pure=media._encode_bytes;calls=[]
    def blocked(raw: bytes, edge: int, budget: int) -> tuple[str, int]:
        calls.append(1);entered.set();assert release.wait(5);return pure(raw, edge, budget)
    monkeypatch.setattr(media,'_encode_bytes',blocked)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(media.encode_media,ref) for _ in range(8)]
        assert entered.wait(5);release.set();values=[f.result(5) for f in futures]
    assert len(calls)==1 and all(v==values[0] for v in values)
    check_bytes()


def test_concurrent_different_images_keep_byte_accounting(tmp_path:Path,monkeypatch:pytest.MonkeyPatch)->None:
    refs=[]
    for i in range(20):
        p=tmp_path/f'{i}.bmp';Image.new('RGB',(64,64),(i,255-i,2*i)).save(p);refs.append(media.media_ref(p,str(i)))
    monkeypatch.setattr(media,'_MAX_RESULTS',5)
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(media.encode_media,refs*2))
    check_bytes();assert len(media._RESULTS)==5


def test_large_output_budget_bypasses_without_lru_mutation(tmp_path:Path)->None:
    ref=source(tmp_path);media.encode_media(ref);before=list(media._RESULTS.items());size=media._RESULT_BYTES
    result=media.encode_media(ref,128,2097152)
    assert result==media._encode_bytes(Path(ref.path).read_bytes(),128,2097152)
    assert before==list(media._RESULTS.items()) and size==media._RESULT_BYTES
