"""Pixel provenance, bounded transport and production Reader composition."""

import base64
import io
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import numpy as np
from PIL import Image, ImageOps

from multimodal_memory.adapters.media import _encode_bytes, encode_media, media_ref
from multimodal_memory.detail_crops import Crop, DetailEvidence, apply_crops, prepare_crops
from multimodal_memory.models import Evidence, MediaRef, MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.application import create_service
from multimodal_memory.runtime.config import Settings
from multimodal_memory.text_supplement import TextSupplement


def image(root: Path, size: tuple[int, int], name: str = "source", orientation: int = 1) -> MediaRef:
    """Create synthetic pixels with explicit orientation and immutable identity."""
    path = root / (name + ".png")
    exif = Image.Exif()
    exif[274] = orientation
    Image.new("RGB", size, "red").save(path, exif=exif)
    return media_ref(path, name)


def independent_views(source: MediaRef, settings: Settings) -> tuple[Crop, ...]:
    """Rebuild complete upright views with a full-gradient independent pixel reference."""
    source_url, _ = encode_media(source, settings.image_max_edge, settings.image_bytes)
    with Image.open(source.path) as original:
        upright = ImageOps.exif_transpose(original)
        axis = int(upright.height > upright.width)
        length = upright.size[axis]
        lo, hi = max(1, 3 * length // 8), min(length - 1, 5 * length // 8)
        with upright.convert('RGB') as rgb:
            pixels = np.asarray(rgb)
            strip = (pixels[:, lo - 1:hi + 1] if axis == 0 else pixels[lo - 1:hi + 1]).astype(np.int16)
            differences = np.abs(np.diff(strip, axis=1 if axis == 0 else 0))
            energies = differences.sum(axis=(0, 2) if axis == 0 else (1, 2), dtype=np.int64)
        seam = sorted((int(energy), abs(position - length // 2), position)
                      for position, energy in zip(range(lo, hi + 1), energies, strict=True))[0][2]
        boundaries = (0, seam, length)
        result = []
        for low, high in zip(boundaries, boundaries[1:]):
            coordinates = [0, 0, upright.width, upright.height]
            coordinates[axis], coordinates[axis + 2] = low, high
            buffer = io.BytesIO()
            upright.crop(tuple(coordinates)).save(buffer, format="PNG")
            url, size = _encode_bytes(buffer.getvalue(), settings.image_max_edge, settings.image_bytes)
            result.append(Crop(
                source_id=source.id, source_sha256=source.sha256, source_url=source_url,
                source_size=upright.size, box=tuple(coordinates), url=url, byte_size=size,
            ))
    return tuple(result)


@pytest.mark.parametrize("size", [(2049, 1025), (1025, 2049), (2049, 2049)])
def test_exact_complementary_halves_and_transport_limits(tmp_path: Path, size: tuple[int, int]) -> None:
    settings = Settings(image_max_edge=512)
    source = image(tmp_path, size)
    crops = prepare_crops([source], settings)
    assert crops == independent_views(source, settings) and len(crops) == 2
    assert sum((c.box[2] - c.box[0]) * (c.box[3] - c.box[1]) for c in crops) == size[0] * size[1]
    axis = int(size[1] > size[0])
    assert crops[0].box[axis + 2] == crops[1].box[axis]
    for crop in crops:
        assert crop.byte_size <= settings.image_bytes
        payload = base64.b64decode(crop.url.split(",", 1)[1], validate=True)
        assert len(payload) == crop.byte_size
        with Image.open(io.BytesIO(payload)) as encoded:
            assert max(encoded.size) <= 512


def test_threshold_is_inclusive_and_uses_first_eligible_source(tmp_path: Path) -> None:
    settings = Settings(image_max_edge=512)
    below = image(tmp_path, (1023, 500), "below")
    first = image(tmp_path, (1024, 500), "first")
    larger = image(tmp_path, (3000, 2000), "larger")
    assert prepare_crops([below], settings) == ()
    assert {c.source_id for c in prepare_crops([below, first, larger], settings)} == {"first"}
    assert prepare_crops([image(tmp_path, (64, 64), "small")], settings) == ()


@pytest.mark.parametrize("orientation", [1, 6])
def test_high_contrast_middle_uses_upright_low_difference_boundary(tmp_path: Path, orientation: int) -> None:
    pixels = np.zeros((128, 256, 3), dtype=np.uint8)
    pixels[:, 128:] = 255
    exif = Image.Exif()
    exif[274] = orientation
    path = tmp_path / "contrast.png"
    Image.fromarray(pixels).save(path, exif=exif)
    source = media_ref(path, "contrast")
    settings = Settings(image_max_edge=64)
    crops = prepare_crops([source], settings)
    assert crops == independent_views(source, settings)
    axis = int(orientation == 6)
    assert crops[0].box[axis + 2] == crops[1].box[axis] == 127
    assert crops[0].source_sha256 == crops[1].source_sha256 == source.sha256


def test_exif_orientation_and_stale_source(tmp_path: Path) -> None:
    source = image(tmp_path, (1200, 600), orientation=6)
    settings = Settings(image_max_edge=512)
    crops = prepare_crops([source], settings)
    assert crops == independent_views(source, settings)
    assert crops[0].source_size == (600, 1200) and crops[0].box == (0, 0, 600, 600)
    Path(source.path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source image content changed"):
        prepare_crops([source], settings)


def test_insertion_preserves_original_fields_and_input_ownership(tmp_path: Path) -> None:
    crops = prepare_crops([image(tmp_path, (1200, 600))], Settings(image_max_edge=512))
    messages = [{"role": "system", "content": "unchanged"}, {"role": "user", "content": [
        {"type": "text", "text": "History image ID: source"},
        {"type": "image_url", "image_url": {"url": crops[0].source_url, "detail": "low"}},
        {"type": "text", "text": "Original query"},
    ]}]
    before = deepcopy(messages)
    result = apply_crops(messages, crops)
    assert messages == before and result is not messages
    assert [result[1]["content"][i]["image_url"]["detail"] for i in (3, 5)] == ["high", "high"]
    assert result[1]["content"][2]["text"] == "Detail of history image ID: source."
    assert result[1]["content"][4]["text"] == "Detail of history image ID: source."
    assert crops[0].metadata()["source_size"] == [1200, 600]
    assert crops[0].metadata()["box"] == [0, 0, 600, 600]
    assert crops[1].metadata()["box"] == [600, 0, 1200, 600]
    del result[1]["content"][2:6]
    assert result == messages
    assert apply_crops(messages, ()) is messages


@pytest.mark.parametrize("duplicates", [0, 2])
def test_missing_or_ambiguous_source_url_is_rejected(tmp_path: Path, duplicates: int) -> None:
    crops = prepare_crops([image(tmp_path, (1200, 600))], Settings(image_max_edge=512))
    part = {"type": "image_url", "image_url": {"url": crops[0].source_url}}
    with pytest.raises(ValueError, match="exactly once"):
        apply_crops([{"role": "user", "content": [part] * duplicates}], crops)


def test_mismatched_crop_sources_and_count_are_rejected(tmp_path: Path) -> None:
    crops = prepare_crops([image(tmp_path, (1200, 600))], Settings(image_max_edge=512))
    for invalid in (crops[:1], (crops[0], crops[1].model_copy(update={"source_id": "other"}))):
        with pytest.raises(ValueError, match="exactly two views of one source"):
            apply_crops([], invalid)


def test_state_is_thread_local_and_clears_before_assembly_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = image(tmp_path, (1200, 600))
    policy = DetailEvidence(Settings(image_max_edge=512), SimpleNamespace())
    query = MemoryQuery(text="q", scope=MemoryScope(corpus_id="s", sample_id="s"))
    barrier = Barrier(2)

    def original(self: TextSupplement, q: MemoryQuery, hits: list[SearchHit]) -> Evidence:
        if q.text == "fail":
            raise ValueError("synthetic")
        self._current.text_audit = {}
        return Evidence(images=(source,) if q.text == "large" else ())

    monkeypatch.setattr(TextSupplement, "assemble", original)

    def work(text: str) -> int:
        evidence = policy.assemble(query.model_copy(update={"text": text}), [])
        barrier.wait(timeout=5)
        assert len(evidence.images) == int(text == "large")
        return len(policy.crops)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(work, ["large", "small"])) == [2, 0]
    policy.assemble(query.model_copy(update={"text": "large"}), [])
    with pytest.raises(ValueError, match="synthetic"):
        policy.assemble(query.model_copy(update={"text": "fail"}), [])
    assert policy.crops == ()


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "LA", "P", "I;16"])
@pytest.mark.parametrize("orientation", [1, 6])
def test_encoding_matches_full_resolution_lossless_intermediate(tmp_path: Path, mode: str, orientation: int) -> None:
    pixels_image = Image.new(mode, (1101, 733))
    pixels = pixels_image.load()
    for y in range(0, 733, 7):
        for x in range(0, 1101, 7):
            value = (x + y) % 256
            pixels[x, y] = ((value, 255 - value, value // 2, 128)[:len(mode)] if mode in ("RGB", "RGBA")
                            else (value, 128) if mode == "LA" else value)
    exif = Image.Exif()
    exif[274] = orientation
    path = tmp_path / "source.png"
    pixels_image.save(path, exif=exif)
    source, settings = media_ref(path, "original"), Settings(image_max_edge=512)
    assert prepare_crops([source], settings) == independent_views(source, settings)


def test_cmyk_normalizes_before_png_encoding(tmp_path: Path) -> None:
    path = tmp_path / "source.jpg"
    Image.new("CMYK", (1100, 700), (10, 20, 30, 40)).save(path)
    assert len(prepare_crops([media_ref(path, "original")], Settings(image_max_edge=512))) == 2


@pytest.mark.parametrize("history_size", [(1200, 600), (64, 64)])
def test_production_composition_uses_one_reader_and_keeps_source_ids(tmp_path: Path, history_size: tuple[int, int]) -> None:
    settings = Settings(mode="lexical", image_max_edge=512)
    source = image(tmp_path, history_size)
    query_image = image(tmp_path, (2400, 600), "query")
    observation = Observation(id="original", corpus_id="synthetic", sample_id="s", session_id="s",
                              sequence=0, text="Literal source", media=(source,))
    unit = MemoryUnit(id="u", observation=observation, text=observation.text, image=source)
    query = MemoryQuery(text="Describe this", scope=MemoryScope(corpus_id="synthetic", sample_id="s"), images=(query_image,))
    client = SimpleNamespace(settings=settings, complete=Mock(return_value=({"text": "answer", "citations": ["original"]}, {})))
    service = create_service(SimpleNamespace(units=lambda _: (unit,)), client, settings)
    service.evidence.reranker.rerank = Mock(side_effect=lambda q, hits: hits)
    service.fusion = SimpleNamespace(merge=lambda *_: [SearchHit(unit=unit, score=1)])
    result = service.query(query)
    client.complete.assert_called_once()
    assert result.status == "ok" and result.citations == ("original",)
    assert result.trace["evidence_ids"] == ["original"] and result.trace["image_ids"] == [source.id]
    assert service.generator.policy is service.evidence
    crops = service.evidence.crops
    assert len(crops) == (2 if history_size[0] == 1200 else 0)
    assert result.trace["detail_crops"] == [crop.metadata() for crop in crops]
    assert all(crop.source_id == source.id for crop in crops)
    messages, model = client.complete.call_args.args
    parts = [p for m in messages if isinstance(m["content"], list) for p in m["content"]]
    images = [p["image_url"] for p in parts if p["type"] == "image_url"]
    assert model == "deepseek-v4.1-flash-1017" and len(images) == 2 + len(crops)
    assert images[-1]["url"] == encode_media(query_image, settings.image_max_edge, settings.image_bytes)[0]
    assert result.trace["text_supplement"]["crop_preparation_seconds"] >= 0
