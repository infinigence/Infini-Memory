"""Reject impossible fixed worker contexts before any potentially paid OCR."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from multimodal_memory.adapters.ocr import OCRResult
from multimodal_memory.runtime.retry import ServiceError
from multimodal_memory.subagents import WORKER_PROMPT, WorkerTask
from test_subagents import setup


@pytest.mark.parametrize('field',['text','timestamp','options','source_id'])
def test_fixed_context_rejection_precedes_ocr_and_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str,
) -> None:
    generator,query,evidence,calls,reader=setup(tmp_path,count=2,ocr_enabled=True)
    sources=generator._sources(query,evidence)
    if field=='source_id':
        observation=sources[0].observation.model_copy(update={'id':'x'*20000})
        sources=(sources[0].model_copy(update={'observation':observation}),sources[1])
    else:
        query=query.model_copy(update={field:{'A':'x'*20000} if field=='options' else 'x'*20000})
    task=WorkerTask(sources=sources,note_characters=2048,summary_characters=100)
    recognize=Mock(side_effect=AssertionError('Known invalid context must not start OCR'))
    encoding=Mock(side_effect=AssertionError('Known invalid context must not encode images'))
    generator.ocr=SimpleNamespace(recognize=recognize)
    monkeypatch.setattr('multimodal_memory.subagents.encode_media',encoding)
    with pytest.raises(ServiceError,match='question and provenance'):
        generator._work(query,task)
    assert not recognize.called and not encoding.called and not calls.called and not reader.called


def test_healthy_combined_worker_encodes_each_image_once(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    from multimodal_memory.subagents import encode_media

    generator,query,evidence,calls,_=setup(tmp_path,count=2,ocr_enabled=True)
    sources=generator._sources(query,evidence)
    task=WorkerTask(sources=sources,note_characters=2048,summary_characters=100)
    recognize=Mock(return_value=OCRResult(text='literal OCR',usage={'prompt_tokens':7,'completion_tokens':2}))
    generator.ocr=SimpleNamespace(recognize=recognize)
    encoding=Mock(wraps=encode_media)
    monkeypatch.setattr('multimodal_memory.subagents.encode_media',encoding)
    result=generator._work(query,task)
    assert recognize.call_count==encoding.call_count==2 and calls.call_count==1
    data=json.loads(calls.call_args.args[0][1]['content'][0]['text'])
    assert all(row['ocr']=='literal OCR' for row in data['memories'])
    assert result.citations==tuple(row.observation.id for row in sources)


def test_ocr_only_does_not_apply_worker_context_limit(tmp_path: Path) -> None:
    generator,query,evidence,calls,_=setup(tmp_path,count=1,ocr_enabled=True)
    generator.settings=generator.settings.model_copy(update={'subagent_enabled':False})
    recognize=Mock(return_value=OCRResult(text='literal OCR'))
    generator.ocr=SimpleNamespace(recognize=recognize)
    task=WorkerTask(sources=generator._sources(query,evidence),note_characters=1024,summary_characters=100)
    result=generator._work(query.model_copy(update={'text':'x'*20000}),task)
    assert recognize.call_count==1 and not calls.called and 'literal OCR' in result.note


def test_final_serialized_guard_still_runs_after_ocr(tmp_path: Path) -> None:
    generator,query,evidence,calls,_=setup(tmp_path,count=1,ocr_enabled=True)
    query=query.model_copy(update={'text':'x'*500})
    sources=generator._sources(query,evidence)
    task=WorkerTask(sources=sources,note_characters=1024,summary_characters=100)
    instruction=WORKER_PROMPT+' Keep text to at most 100 characters.'
    question=json.dumps({'question':query.text,'date':query.timestamp,'options':query.options,'question_image_ids':[]},ensure_ascii=False)
    rows=[{**row.provenance(),'text':'','ocr':''} for row in sources]
    fixed=len(instruction)+len(question)+len(json.dumps(rows,ensure_ascii=False))+sum(len('Image ID: '+row.image.id) for row in sources)
    generator.settings=generator.settings.model_copy(update={'subagent_context_characters':fixed})
    recognize=Mock(return_value=OCRResult(text='OCR output'))
    generator.ocr=SimpleNamespace(recognize=recognize)
    with pytest.raises(ServiceError,match='serialized context'):
        generator._work(query,task)
    assert recognize.call_count==1 and not calls.called
