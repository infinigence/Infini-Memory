"""Native visual refinement boundaries, source ownership and production composition."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import json

import pytest
from PIL import Image

from multimodal_memory.adapters import rerank
from multimodal_memory.adapters.media import encode_media, media_ref
from multimodal_memory.adapters.visual_geometry import dimensions
from multimodal_memory.adapters.visual_refinement import BoundedVisualReranker, combine_prefix
from multimodal_memory.models import MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.application import create_service
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError


def pool(root: Path, gain: bool = True) -> tuple[list[SearchHit], MemoryQuery]:
    """Create forty original images with one reduced image in the coarse prefix."""
    hits = []
    for i in range(40):
        path = root / f"{i}.png"
        Image.new("RGB", (1024, 512) if gain and i == 0 else (100, 50), (i * 5, 20, 100)).save(path)
        image = media_ref(path, str(i))
        source = Observation(corpus_id="c", sample_id="s", id=str(i), session_id=str(i // 5),
                             sequence=i, text=f"original source {i}", media=(image,))
        hits.append(SearchHit(unit=MemoryUnit(id=str(i), observation=source, text=source.text, image=image),
                              score=0, channels={"vector": {"rank": 1., "score": .1}}))
    query = MemoryQuery(text="original query", scope=MemoryScope(corpus_id="c", sample_id="s"),
                        images=(hits[0].unit.image,) * 2)
    return hits, query


def provider(monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]], changed: bool = True) -> None:
    """Dispatch actual native SDK requests with explicit synthetic relevance scores."""
    monkeypatch.setattr(rerank, "get_secret", lambda _: "synthetic")
    def call(**kwargs: Any) -> Any:
        calls.append(kwargs)
        fine = len(kwargs["documents"]) == 8
        results = []
        for index, document in enumerate(kwargs["documents"]):
            identity = int(document["text"].split()[-1])
            score = .2 + identity * .05 if fine and changed else .9 - identity * .01
            results.append({"index": index, "relevance_score": score})
        return SimpleNamespace(status_code=200, output={"results": results})
    monkeypatch.setattr(rerank.dashscope.TextReRank, "call", call)


@pytest.mark.parametrize("images", [0, 1, 2])
@pytest.mark.parametrize("changed", [False, True])
def test_native_prefix_query_roles_and_original_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, images: int, changed: bool,
) -> None:
    hits, query = pool(tmp_path)
    query = query.model_copy(update={"images": query.images[:images]})
    original = [hit.model_dump() for hit in hits]
    calls: list[dict[str, Any]] = []
    provider(monkeypatch, calls, changed)
    native = BoundedVisualReranker(Settings(image_max_edge=100))
    actual = native.rerank(query, hits)
    expected = [*reversed(range(8)), *range(8, 40)] if changed else list(range(40))
    assert [int(hit.unit.id) for hit in actual] == expected
    assert native.last_plan is not None and native.last_plan.triggered
    assert native.last_plan.fine_pixels <= native.last_plan.coarse_pixels // 2
    assert len(calls) == 3 * max(1, images)
    assert native._fine.controller is native.controller
    for call in calls:
        assert call["model"] == "qwen3-vl-rerank" and call["return_documents"] is False
        assert call["top_n"] == len(call["documents"])
        if images:
            assert dimensions(call["query"]["image"]) == (100, 50)
        else:
            assert call["query"] == {"text": query.text}
        for document in call["documents"]:
            identity = int(document["text"].split()[-1])
            assert dimensions(document["image"]) == (
                (200, 100) if len(call["documents"]) == 8 and identity == 0 else (100, 50)
            )
    assert [hit.model_dump() for hit in hits] == original
    assert all(hit.unit is hits[int(hit.unit.id)].unit for hit in actual)
    if changed:
        assert all(a.score > b.score for a, b in zip(actual, actual[1:]))
        assert actual[0].channels["rerank"]["score"] == pytest.approx(.83)
        assert actual[0].channels["fine_rerank"]["score"] == pytest.approx(.55)
    else:
        assert all("coarse_fine_order" not in hit.channels for hit in actual)


@pytest.mark.parametrize("mode", ["no-gain", "small-batch", "over-budget"])
def test_unqualified_refinement_has_exact_coarse_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    hits, query = pool(tmp_path, gain=mode != "no-gain")
    hits = hits[:16] if mode == "over-budget" else hits
    settings = Settings(image_max_edge=100, rerank_batch_size=4 if mode == "small-batch" else 20)
    calls: list[dict[str, Any]] = []
    provider(monkeypatch, calls)
    native = BoundedVisualReranker(settings)
    actual = native.rerank(query, hits)
    saved = calls[:]
    calls.clear()
    expected = rerank.DashScopeReranker(settings).rerank(query, hits)
    assert actual == expected
    assert sorted(json.dumps(call, sort_keys=True) for call in calls) == sorted(
        json.dumps(call, sort_keys=True) for call in saved
    )
    assert native.last_plan is None or not native.last_plan.triggered


def test_scope_source_and_fine_membership_are_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject corrupt source or prefix membership before accepting any new order."""
    hits, query = pool(tmp_path)
    calls: list[dict[str, Any]] = []
    provider(monkeypatch, calls)
    native = BoundedVisualReranker(Settings(image_max_edge=100))
    wrong = hits[0].model_copy(update={"unit": hits[0].unit.model_copy(update={"image": hits[1].unit.image})})
    with pytest.raises(ValueError):
        native.rerank(query, [wrong])
    with pytest.raises(ValueError):
        native.rerank(query.model_copy(update={"scope": MemoryScope(corpus_id="other", sample_id="s")}), hits)
    assert not calls
    with pytest.raises(ValueError):
        combine_prefix(hits, hits[:7], hits[:8])
    with pytest.raises(ValueError):
        combine_prefix(hits, [wrong, *hits[1:8]], hits[:8])


def test_worker_roles_and_state_reset_after_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One shared native controller preserves each worker's document/query roles."""
    hits, query = pool(tmp_path)
    calls: list[dict[str, Any]] = []
    provider(monkeypatch, calls)
    native = BoundedVisualReranker(Settings(image_max_edge=100, attempts=1))
    sdk = rerank.dashscope.TextReRank.call
    monkeypatch.setattr(rerank.dashscope.TextReRank, "call", lambda **kwargs: SimpleNamespace(status_code=401, code="InvalidApiKey"))
    with pytest.raises(ServiceError):
        native.rerank(query, hits)
    assert native.last_plan is None
    monkeypatch.setattr(rerank.dashscope.TextReRank, "call", sdk)
    def one(index: int) -> tuple[int, ...]:
        current = query if index % 2 else query.model_copy(update={"images": ()})
        actual = native.rerank(current, hits)
        assert native.last_plan is not None and native.last_plan.triggered
        assert native._fine._current.remaining == 0
        return tuple(int(hit.unit.id) for hit in actual)
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(one, range(8))) == [(*reversed(range(8)), *range(8, 40))] * 8


def test_production_factory_uses_bounded_native_and_one_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the actual factory rather than an isolated custom policy."""
    hits, query = pool(tmp_path)
    hits = [hit.model_copy(update={"unit": hit.unit.model_copy(update={
        "observation": hit.unit.observation.model_copy(update={"session_id": "session"})
    })}) for hit in hits]
    settings = Settings(mode="lexical", image_max_edge=100)
    repository = SimpleNamespace(units=lambda scope: tuple(hit.unit for hit in hits if scope.allows(hit.unit.observation)))
    calls: list[dict[str, Any]] = []
    readers = []
    provider(monkeypatch, calls)
    def complete(messages: Any, model: str, **kwargs: Any) -> Any:
        readers.append((messages, model, kwargs))
        return {"text": "synthetic answer", "citations": ["39"]}, {}
    service = create_service(repository, SimpleNamespace(settings=settings, complete=complete), settings)
    assert isinstance(service.evidence.reranker, BoundedVisualReranker)
    selected = [hits[-1].model_copy(update={"unit": hits[-1].unit.model_copy(update={"image": None})})]
    service.fusion = SimpleNamespace(merge=lambda *args: selected)
    result = service.query(query.model_copy(update={"images": ()}))
    assert result.status == "ok" and result.text == "synthetic answer"
    assert len(readers) == 1 and readers[0][1] == "deepseek-v4.1-flash-1017"
    assert service.generator.policy is service.evidence
    assert service.evidence.reranker.last_plan is not None and service.evidence.reranker.last_plan.triggered
