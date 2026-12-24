"""Single-pass image transforms preserve ownership, crop detail and callers."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from PIL import Image

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.detail_crops import Crop, apply_crops, prepare_crops
from multimodal_memory.models import Evidence, MemoryQuery, MemoryScope
from multimodal_memory.runtime.application import DetailAnswerGenerator, SupplementedAnswerGenerator
from multimodal_memory.runtime.config import Settings


def test_low_detail_only_preserves_original_messages() -> None:
    messages = [{"role": "system", "content": "unchanged"}, {"role": "user", "content": [
        {"type": "text", "text": "original"},
        {"type": "image_url", "image_url": {"url": "selected", "detail": "high"}},
        {"type": "image_url", "image_url": {"url": "other", "detail": "high"}},
    ]}]
    before = deepcopy(messages)
    updated = apply_crops(messages, (), low_detail_urls={"selected"})
    assert messages == before and updated is not messages
    expected = deepcopy(before)
    expected[1]["content"][1]["image_url"]["detail"] = "low"
    assert updated == expected
    assert apply_crops(messages, ()) is messages


@pytest.mark.parametrize("crop_url", ["source", "detail"])
def test_inserted_crops_remain_high_when_urls_are_also_low(crop_url: str) -> None:
    crops = tuple(Crop(source_id="source", source_sha256="a" * 64, source_url="source",
                       source_size=(100, 50), box=(left, 0, left + 50, 50),
                       url=crop_url, byte_size=1) for left in (0, 50))
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "source", "detail": "high"}},
    ]}]
    before = deepcopy(messages)
    updated = apply_crops(messages, crops, low_detail_urls={"source", crop_url})
    assert messages == before
    assert [p["image_url"]["detail"] for p in updated[0]["content"] if p["type"] == "image_url"] == ["low", "high", "high"]
    assert [p["text"] for p in updated[0]["content"] if p["type"] == "text"] == [c.label() for c in crops]


@pytest.mark.parametrize("detail_enabled", [False, True])
def test_generator_explicitly_selects_views_and_copies_messages_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, detail_enabled: bool,
) -> None:
    settings = Settings(image_max_edge=256)
    path = tmp_path / "source.png"
    Image.new("RGB", (1024, 512), "red").save(path)
    source = media_ref(path, "source")
    crops = prepare_crops([source], settings)
    assert len(crops) == 2
    evidence = Evidence(images=(source,))
    query = MemoryQuery(text="Describe this", scope=MemoryScope(corpus_id="c", sample_id="s"))
    original_evidence, original_query = evidence.model_dump(), query.model_dump()
    policy = SimpleNamespace(crops=crops, added_image_urls={crops[0].source_url}, text_audit={"original": []})
    client = SimpleNamespace(settings=settings, complete=Mock(return_value=({"text": "answer", "citations": []}, {})))
    copies = []

    def counted(value: Any) -> Any:
        if isinstance(value, list) and value and isinstance(value[0], dict) and "role" in value[0]:
            copies.append(value)
        return deepcopy(value)

    monkeypatch.setattr("multimodal_memory.detail_crops.deepcopy", counted)
    monkeypatch.setattr("multimodal_memory.runtime.application.deepcopy", counted)
    generator = (DetailAnswerGenerator if detail_enabled else SupplementedAnswerGenerator)(client, policy)
    result = generator.answer(query, evidence)
    client.complete.assert_called_once()
    assert result.status == "ok" and result.text == "answer"
    assert len(copies) == 1
    messages, model = client.complete.call_args.args
    assert model == settings.reader_model == "deepseek-v4.1-flash-1017"
    images = [p["image_url"] for m in messages if isinstance(m.get("content"), list)
              for p in m["content"] if p.get("type") == "image_url"]
    assert [p["detail"] for p in images] == (["low", "high", "high"] if detail_enabled else ["low"])
    assert evidence.model_dump() == original_evidence and query.model_dump() == original_query
    if detail_enabled:
        assert result.trace["detail_crops"] == [c.metadata() for c in crops]
        assert result.trace["text_supplement"] == policy.text_audit
        result.trace["text_supplement"]["original"].append("isolated")
        assert policy.text_audit == {"original": []}
    else:
        assert "detail_crops" not in result.trace



@pytest.mark.parametrize("detail", ["low", "high"])
def test_supplement_detail_controls_only_supplement_images(tmp_path: Path, detail: str) -> None:
    from multimodal_memory.adapters.media import encode_media

    settings = Settings(image_max_edge=256, supplement_detail=detail)
    base_path, added_path = tmp_path / "base.png", tmp_path / "added.png"
    Image.new("RGB", (64, 64), "red").save(base_path)
    Image.new("RGB", (64, 64), "blue").save(added_path)
    base, added = media_ref(base_path, "base"), media_ref(added_path, "added")
    added_url = encode_media(added, settings.image_max_edge, settings.image_bytes)[0]
    evidence = Evidence(images=(base, added))
    query = MemoryQuery(text="Describe", scope=MemoryScope(corpus_id="c", sample_id="s"))
    policy = SimpleNamespace(crops=(), added_image_urls=frozenset({added_url}), text_audit={})
    client = SimpleNamespace(settings=settings, complete=Mock(return_value=({"text": "answer", "citations": []}, {})))
    SupplementedAnswerGenerator(client, policy).answer(query, evidence)
    messages, _ = client.complete.call_args.args
    images = [p["image_url"] for m in messages if isinstance(m.get("content"), list)
              for p in m["content"] if p.get("type") == "image_url"]
    # Base assembly images stay high; only the supplement image follows the setting.
    assert [p["detail"] for p in images] == ["high", detail]
