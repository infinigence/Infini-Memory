"""Synthetic selection boundary contracts, before production changes."""
import json
from pathlib import Path
from unittest.mock import Mock
import pytest
from multimodal_memory.evaluation.datasets import memlens, mem_gallery as gallery

def mem_release(root:Path) -> None:
    row={'question_id':'q','question':'Question','answer':'PRIVATE','question_type':'information_extraction','haystack_session_ids':['s'],'haystack_dates':['2026-01-01'],'haystack_sessions':[[{'role':'user','content':'Public','images':[]}]]}
    other={**row,'question_id':'other','haystack_sessions':[[{'role':'user','content':'Other','images':[{'file':'missing.png'}]}]]}
    (root/'dataset_32k.json').write_text(json.dumps([row,other]))

def test_memlens_skips_unselected_media(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mem_release(tmp_path)
    resolver=Mock(side_effect=AssertionError('unselected media loaded'))
    monkeypatch.setattr(memlens,'resolve_media',resolver)
    samples=list(memlens.load_samples(tmp_path,sample_ids={'q'}))
    assert len(samples)==1 and samples[0].id=='q' and samples[0].cases[0].answer=='PRIVATE'
    resolver.assert_not_called()
    assert list(memlens.load_samples(tmp_path,sample_ids=set()))==[]

def test_memlens_global_duplicates_still_rejected(tmp_path: Path) -> None:
    mem_release(tmp_path)
    rows=json.loads((tmp_path/'dataset_32k.json').read_text())
    rows[1]['question_id']='q'
    (tmp_path/'dataset_32k.json').write_text(json.dumps(rows))
    with pytest.raises(ValueError,match='Duplicate'):
        list(memlens.load_samples(tmp_path,sample_ids=set()))

def test_memlens_unknown_selection_and_official_integrity(tmp_path: Path) -> None:
    mem_release(tmp_path)
    with pytest.raises(ValueError,match='unavailable'):
        list(memlens.load_samples(tmp_path,sample_ids={'missing'}))
    (tmp_path/'agent_subset_195.json').write_text('{"question_ids":["q","absent"]}')
    with pytest.raises(ValueError,match='unavailable'):
        list(memlens.load_samples(tmp_path,'agent-195',sample_ids={'q'}))

def gallery_release(root:Path) -> None:
    (root/'dialog').mkdir()
    (root/'dialog/a.json').write_text(json.dumps({'multi_session_dialogues':[],'human-annotated QAs':[]}))
    (root/'dialog/unused.json').write_text('not parsed for unselected sample')

def test_gallery_avoids_unselected_json(tmp_path: Path) -> None:
    gallery_release(tmp_path)
    assert [s.id for s in gallery.load_samples(tmp_path,sample_ids={'a'})]==['a']
    assert list(gallery.load_samples(tmp_path,sample_ids=set()))==[]
    with pytest.raises(ValueError,match='unavailable'):
        list(gallery.load_samples(tmp_path,sample_ids={'absent'}))

def test_defaults_still_load_every_sample(tmp_path: Path) -> None:
    mem_release(tmp_path)
    with pytest.raises(FileNotFoundError):
        list(memlens.load_samples(tmp_path))
    (tmp_path/'dataset_32k.json').unlink()
    gallery_release(tmp_path)
    with pytest.raises(json.JSONDecodeError):
        list(gallery.load_samples(tmp_path))


@pytest.mark.parametrize("dataset", ["memlens", "mem-gallery"])
def test_cli_passes_partition_before_media_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str,
) -> None:
    from multimodal_memory.evaluation import cli
    from multimodal_memory.evaluation.models import EvaluationCase, EvaluationSample
    from multimodal_memory.models import MemoryQuery, MemoryScope
    from multimodal_memory.runtime.config import Settings

    partition = tmp_path / "partition.json"
    partition.write_text(json.dumps({"dataset": dataset, "split": "all",
                                     "groups": {"development": ["chosen"]}}))
    sample = EvaluationSample(id="chosen", observations=(), cases=(EvaluationCase(
        id="case", answer="private", query=MemoryQuery(
            text="public", scope=MemoryScope(corpus_id=dataset, sample_id="chosen")),
    ),))
    loader = Mock(return_value=iter([sample]))
    adapter = memlens if dataset == "memlens" else gallery
    monkeypatch.setattr(adapter, "load_samples", loader)
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings(root=tmp_path))
    monkeypatch.setattr(cli, "configure_logging", lambda _: None)
    monkeypatch.setattr("sys.argv", ["multimodal-memory", "rescore", "--dataset", dataset,
        "--data", str(tmp_path), "--output", str(tmp_path / "output"),
        "--partition", "development", "--partition-manifest", str(partition)])
    with pytest.raises(ValueError, match="Missing frozen prediction"):
        cli.main()
    assert loader.call_count == 1
    assert loader.call_args.kwargs == {"sample_ids": {"chosen"}}


def test_memlens_selection_preserves_full_objects_and_official_order(tmp_path: Path) -> None:
    mem_release(tmp_path)
    rows = json.loads((tmp_path / "dataset_32k.json").read_text())
    rows[1]["haystack_sessions"][0][0]["images"] = []
    rows[0].update(old_answer="old private", question_subtype="private subtype",
                   answer_session_ids=["private provenance"], question_date="2026-03-01")
    (tmp_path / "dataset_32k.json").write_text(json.dumps(rows))
    (tmp_path / "agent_subset_195.json").write_text('{"question_ids":["other","q"]}')
    original = list(memlens.load_samples(tmp_path, "agent-195"))
    selected = list(memlens.load_samples(tmp_path, "agent-195", sample_ids={"q"}))
    assert selected == [s for s in original if s.id == "q"]
    assert [s.id for s in memlens.load_samples(tmp_path, sample_ids={"q", "other"})] == ["q", "other"]
    (tmp_path / "agent_subset_195.json").write_text('{"question_ids":["q"]}')
    with pytest.raises(ValueError, match="unavailable"):
        list(memlens.load_samples(tmp_path, "agent-195", sample_ids={"other"}))
