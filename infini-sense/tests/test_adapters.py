"""Boundary tests for service limits, failure categories and media budgets."""

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from multimodal_memory.adapters.dashscope import DashScopeEmbedder
from multimodal_memory.adapters.media import encode_media, media_ref
from multimodal_memory.models import EmbeddingInput
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError, call_with_retry
from PIL import Image


def test_sdk_request_limits_and_response_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "red.png"
    Image.new("RGB", (64, 64), "red").save(path)
    media = media_ref(path, "red")
    monkeypatch.setattr(
        "multimodal_memory.adapters.dashscope.get_secret", lambda name: "fake"
    )

    def response(**kwargs: object) -> SimpleNamespace:
        batch = kwargs["input"]
        assert sum(len(item) for item in batch) <= 20
        assert sum("image" in item for item in batch) <= 5
        return SimpleNamespace(
            status_code=200,
            output={
                "embeddings": [
                    {"index": i, "embedding": [float(item["text"])] * 4}
                    for i, item in reversed(list(enumerate(batch)))
                ]
            },
        )

    call = Mock(side_effect=response)
    monkeypatch.setattr(
        "multimodal_memory.adapters.dashscope.dashscope.MultiModalEmbedding.call", call
    )
    embedder = DashScopeEmbedder(Settings(dimension=4))
    vectors = embedder.embed(
        [EmbeddingInput(text=str(i), image=media) for i in range(17)]
    )
    assert [vector[0] for vector in vectors] == list(range(17))
    assert call.call_count == 4


@pytest.mark.parametrize(
    "status,retryable", [(401, False), (400, False), (429, True), (503, True)]
)
def test_sdk_http_failure_category(
    status: int, retryable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "multimodal_memory.adapters.dashscope.get_secret", lambda name: "fake"
    )
    call = Mock(return_value=SimpleNamespace(status_code=status, code="service-error"))
    monkeypatch.setattr(
        "multimodal_memory.adapters.dashscope.dashscope.MultiModalEmbedding.call", call
    )
    with pytest.raises(ServiceError) as exc:
        DashScopeEmbedder(Settings(attempts=1)).embed([EmbeddingInput(text="hello")])
    assert exc.value.retryable is retryable
    assert call.call_count == 1


@pytest.mark.parametrize(
    "entries",
    [
        [{"index": 0, "embedding": [1]}],
        [{"index": 0, "embedding": [math.nan] * 4}],
        [{"index": 1, "embedding": [1] * 4}],
    ],
)
def test_sdk_rejects_invalid_vectors(
    entries: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "multimodal_memory.adapters.dashscope.get_secret", lambda name: "fake"
    )
    monkeypatch.setattr(
        "multimodal_memory.adapters.dashscope.dashscope.MultiModalEmbedding.call",
        Mock(
            return_value=SimpleNamespace(
                status_code=200, output={"embeddings": entries}
            )
        ),
    )
    with pytest.raises(ServiceError):
        DashScopeEmbedder(Settings(dimension=4, attempts=1)).embed(
            [EmbeddingInput(text="hello")]
        )


def test_media_budget_and_stale_content(tmp_path: Path) -> None:
    path = tmp_path / "a.png"
    Image.new("RGB", (2048, 2048), "red").save(path)
    media = media_ref(path, "a")
    url, size = encode_media(media, 256, 16384)
    assert url.startswith("data:image/jpeg;base64,")
    assert size <= 16384
    Image.new("RGB", (2048, 2048), "blue").save(path)
    with pytest.raises(ValueError, match="changed"):
        encode_media(media)


def test_media_cache_reuses_pixels_and_checks_same_size_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from multimodal_memory.adapters import media

    media._RESULTS.clear()
    media._RESULT_BYTES = 0
    pure = media._encode_bytes
    calls = []

    def counted(raw: bytes, edge: int, budget: int) -> tuple[str, int]:
        calls.append((edge, budget))
        return pure(raw, edge, budget)

    monkeypatch.setattr(media, "_encode_bytes", counted)
    original = tmp_path / "original.bmp"
    duplicate = tmp_path / "duplicate.bmp"
    Image.new("RGB", (128, 128), "red").save(original)
    duplicate.write_bytes(original.read_bytes())
    source = media_ref(original, "original")
    copy = media_ref(duplicate, "duplicate")
    first = encode_media(source, 128, 16384)
    assert encode_media(copy, 128, 16384) == first
    assert calls == [(128, 16384)]
    assert len(media._RESULTS) == 1
    assert encode_media(source, 64, 16384) != first
    assert calls == [(128, 16384), (64, 16384)]
    Image.new("RGB", (128, 128), "blue").save(original)
    assert original.stat().st_size == source.byte_size
    with pytest.raises(ValueError, match="changed"):
        encode_media(source, 128, 16384)
    assert encode_media(copy, 128, 16384) == first
    media._RESULTS.clear()
    media._RESULT_BYTES = 0


def test_media_cache_bounds_items_and_bypasses_large_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from multimodal_memory.adapters import media

    media._RESULTS.clear()
    media._RESULT_BYTES = 0
    monkeypatch.setattr(media, "_MAX_RESULTS", 32)
    for i in range(35):
        path = tmp_path / f"{i}.bmp"
        Image.new("RGB", (32, 32), (i, 0, 0)).save(path)
        encode_media(media_ref(path, str(i)), 64, 16384)
    assert len(media._RESULTS) == 32
    path = tmp_path / "large.bmp"
    Image.new("RGB", (1024, 1024), "red").save(path)
    large = media_ref(path, "large")
    encode_media(large, 256, 16384)
    assert len(media._RESULTS) == 32
    assert any(key[0] == large.sha256 for key in media._RESULTS)
    before = list(media._RESULTS.items())
    encode_media(large, 64, 2097152)
    assert list(media._RESULTS.items()) == before
    assert media._RESULT_BYTES == sum(len(v[0]) for v in media._RESULTS.values())
    media._RESULTS.clear()
    media._RESULT_BYTES = 0


def test_retry_stops_on_authentication_and_recovers_transient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep = Mock()
    monkeypatch.setattr("multimodal_memory.runtime.retry.time.sleep", sleep)
    call = Mock(side_effect=[ServiceError("transient", retryable=True), "success"])
    assert call_with_retry(call, 3) == "success"
    sleep.assert_called_once_with(0.5)
    call = Mock(side_effect=ServiceError("auth"))
    with pytest.raises(ServiceError):
        call_with_retry(call, 3)
    assert call.call_count == 1
