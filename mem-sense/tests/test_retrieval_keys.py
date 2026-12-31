"""Derived retrieval keys find source images without replacing the pixels."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from PIL import Image

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.openai import build_reader_messages
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.evaluation.cli import index_digest
from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.indexing.chunking import chunk_observations
from multimodal_memory.indexing.retrieval_keys import (
    KEY_CHARACTERS,
    RetrievalKeyExtractor,
    key_store,
)
from multimodal_memory.models import (
    AnswerResult,
    EmbeddingInput,
    Evidence,
    MediaRef,
    MemoryQuery,
    MemoryScope,
    MemoryUnit,
    Observation,
)
from multimodal_memory.retrieval.lexical import BM25Index
from multimodal_memory.runtime.application import KeyEvidenceGenerator
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError
from multimodal_memory.service import MemoryService

SCOPE = MemoryScope(corpus_id="c", sample_id="s")


def image(tmp_path: Path, name: str, color: str) -> MediaRef:
    path = tmp_path / f"{name}.png"
    Image.new("RGB", (32, 32), color).save(path)
    return media_ref(path, name)


def observations(tmp_path: Path) -> tuple[Observation, ...]:
    shot = image(tmp_path, "shot", "white")
    return (
        Observation(corpus_id="c", sample_id="s", id="r1", session_id="s1", sequence=0,
                    timestamp="2026-01-01", speaker="dialogue",
                    text="User: Please save this chat screenshot.", media=(shot,)),
        Observation(corpus_id="c", sample_id="s", id="r2", session_id="s1", sequence=1,
                    timestamp="2026-01-01", speaker="dialogue", text="User: Thanks."),
    )


class FakeClient:
    """Counts requests and returns a key or a configured failure."""

    def __init__(self, reply: object = None) -> None:
        self.calls: list[tuple[list, str, str]] = []
        self.reply = reply if reply is not None else {"key": "Chat titled Welcome Daniel; Marcus and Priya"}

    def complete(self, messages: list, model: str, *, operation: str = "reader") -> tuple[dict, dict]:
        self.calls.append((messages, model, operation))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply, {}


class FakeEmbedder:
    dimension = 4
    identity = "fake-keys-v1"

    def __init__(self) -> None:
        self.inputs: list[EmbeddingInput] = []

    def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        self.inputs.extend(inputs)
        return [[1.0, float(len(i.text) % 7), 1.0, 0.0 if i.image else 1.0] for i in inputs]


def test_source_units_and_index_digest_unchanged_when_off(tmp_path: Path) -> None:
    obs = observations(tmp_path)
    settings = Settings(root=tmp_path)
    assert chunk_observations(obs, settings) == chunk_observations(obs, settings, {})
    for unit in chunk_observations(obs, settings):
        assert "kind" not in unit.model_dump(mode="json")
    # Historical builds keep their index file names.
    assert index_digest(settings) == index_digest(Settings(root=tmp_path / "other"))
    assert index_digest(settings) != index_digest(Settings(root=tmp_path, retrieval_keys="index"))
    assert index_digest(Settings(retrieval_keys="index")) == index_digest(Settings(retrieval_keys="evidence"))


def test_key_unit_points_at_source_image_and_keeps_original_units(tmp_path: Path) -> None:
    obs = observations(tmp_path)
    settings = Settings(root=tmp_path)
    shot = obs[0].media[0]
    plain = chunk_observations(obs, settings)
    keyed = chunk_observations(obs, settings, {shot.sha256: "Welcome Daniel chat"})
    assert keyed[: len(plain)] == plain
    (extra,) = keyed[len(plain):]
    assert extra.kind == "retrieval_key" and extra.image == shot
    assert extra.observation == obs[0] and extra.text.endswith("Welcome Daniel chat")
    round_trip = MemoryUnit.model_validate(extra.model_dump(mode="json"))
    assert round_trip == extra
    with pytest.raises(ValueError, match="source image"):
        MemoryUnit(id="x", observation=obs[1], text="k", image=shot, kind="retrieval_key")


def test_lexical_and_vector_index_the_key_text_only(tmp_path: Path) -> None:
    obs = observations(tmp_path)
    shot = obs[0].media[0]
    units = chunk_observations(obs, Settings(root=tmp_path), {shot.sha256: "Welcome Daniel chat"})
    hits = BM25Index(units).search("Daniel", 5)
    assert [h.unit.kind for h in hits] == ["retrieval_key"]
    embedder = FakeEmbedder()
    with QdrantRepository(tmp_path / "db", embedder) as repository:
        repository.publish(SCOPE, units)
        published = repository.units(SCOPE)
    assert {u.kind for u in published} == {"source", "retrieval_key"}
    key_inputs = [i for i in embedder.inputs if "Daniel" in i.text]
    assert key_inputs and all(i.image is None for i in key_inputs)
    assert any(i.image == shot for i in embedder.inputs)


def test_key_hit_delivers_original_text_and_pixels_not_the_key(tmp_path: Path) -> None:
    obs = observations(tmp_path)
    shot = obs[0].media[0]
    units = chunk_observations(obs, Settings(root=tmp_path), {shot.sha256: "Welcome Daniel chat"})
    hits = BM25Index(units).search("Daniel", 5)
    query = MemoryQuery(text="Daniel?", scope=SCOPE)
    evidence = BudgetedEvidence(Settings(root=tmp_path)).assemble(query, hits)
    assert evidence.images == (shot,) and evidence.citations == ("r1",)
    assert "Please save this chat screenshot." in evidence.text
    assert "Daniel" not in evidence.text and not evidence.image_keys


def test_extractor_caches_by_content_and_dedupes(tmp_path: Path) -> None:
    obs = observations(tmp_path)
    shot = obs[0].media[0]
    twin = shot.model_copy(update={"id": "twin"})
    settings = Settings(root=tmp_path, retrieval_keys="index")
    client = FakeClient()
    keys = RetrievalKeyExtractor(settings, client).extract([shot, twin])
    assert keys == ["Chat titled Welcome Daniel; Marcus and Priya"] * 2
    assert len(client.calls) == 1
    messages, model, operation = client.calls[0]
    assert model == settings.retrieval_key_model and operation == "key"
    assert messages[0]["content"][1]["type"] == "image_url"
    again = FakeClient({"key": "different"})
    assert RetrievalKeyExtractor(settings, again).extract([shot]) == keys[:1]
    assert again.calls == [] and key_store(settings).get(shot.sha256) == keys[0]


@pytest.mark.parametrize("reply", [{"key": ""}, {"key": 3}, {"other": "x"}, {"key": "a", "extra": 1}])
def test_invalid_key_shapes_fail_without_caching(tmp_path: Path, reply: dict) -> None:
    obs = observations(tmp_path)
    settings = Settings(root=tmp_path, retrieval_keys="index")
    with pytest.raises(ServiceError, match="Invalid retrieval key"):
        RetrievalKeyExtractor(settings, FakeClient(reply)).extract([obs[0].media[0]])
    assert key_store(settings).get(obs[0].media[0].sha256) is None


def test_long_key_is_capped_at_a_word_boundary(tmp_path: Path) -> None:
    obs = observations(tmp_path)
    settings = Settings(root=tmp_path, retrieval_keys="index")
    long = " ".join(["word"] * 400)
    (key,) = RetrievalKeyExtractor(settings, FakeClient({"key": long})).extract([obs[0].media[0]])
    assert len(key) <= KEY_CHARACTERS and key.endswith("word")


def test_ingest_requires_extractor_when_enabled_and_publishes_keys(tmp_path: Path) -> None:
    obs = observations(tmp_path)
    settings = Settings(root=tmp_path, retrieval_keys="index")

    class Generator:
        def answer(self, query: MemoryQuery, evidence: Evidence) -> AnswerResult:
            return AnswerResult(text="x")

    with QdrantRepository(tmp_path / "db", FakeEmbedder()) as repository:
        with pytest.raises(ValueError, match="key extractor"):
            MemoryService(repository, Generator(), settings).ingest(SCOPE, obs)
        client = FakeClient()
        service = MemoryService(
            repository, Generator(), settings, keys=RetrievalKeyExtractor(settings, client)
        )
        service.ingest(SCOPE, obs)
        assert sum(u.kind == "retrieval_key" for u in repository.units(SCOPE)) == 1


def test_evidence_arm_adds_cached_key_beside_the_same_image(tmp_path: Path) -> None:
    obs = observations(tmp_path)
    shot = obs[0].media[0]
    settings = Settings(root=tmp_path, retrieval_keys="evidence")
    RetrievalKeyExtractor(settings, FakeClient()).extract([shot])
    seen: list[Evidence] = []

    class Inner:
        def answer(self, query: MemoryQuery, evidence: Evidence) -> AnswerResult:
            seen.append(evidence)
            return AnswerResult(text="x")

    evidence = Evidence(text="[r1] ...", images=(shot,), citations=("r1",),
                        image_sources={"shot": "r1"})
    query = MemoryQuery(text="who?", scope=SCOPE)
    result = KeyEvidenceGenerator(Inner(), key_store(settings)).answer(query, evidence)
    assert seen[0].image_keys == {"shot": "Chat titled Welcome Daniel; Marcus and Priya"}
    assert seen[0].images == evidence.images and result.trace["delivered_keys"] == 1
    texts = [p.get("text", "") for p in build_reader_messages(query, seen[0], settings)[1]["content"]]
    assert any(t.startswith("Derived description of shot: Chat titled") for t in texts)
    plain = [p.get("text", "") for p in build_reader_messages(query, evidence, settings)[1]["content"]]
    assert not any("Derived description" in t for t in plain)
    assert json.dumps(build_reader_messages(query, evidence, settings)[1]["content"][1:3]) == json.dumps(
        build_reader_messages(query, seen[0], settings)[1]["content"][1:3]
    )


def test_malformed_key_gets_one_fresh_request_and_partial_progress_is_kept(tmp_path: Path) -> None:
    good, bad = image(tmp_path, "good", "red"), image(tmp_path, "bad", "blue")
    settings = Settings(root=tmp_path, retrieval_keys="index")

    class Flaky(FakeClient):
        def complete(self, messages: list, model: str, *, operation: str = "reader") -> tuple[dict, dict]:
            self.calls.append((messages, model, operation))
            url = messages[0]["content"][1]["image_url"]["url"]
            return ({"key": "red square"} if url == good_url else {"key": ""}), {}

    from multimodal_memory.adapters.media import encode_media
    good_url = encode_media(good, settings.retrieval_key_max_edge, settings.image_bytes)[0]
    client = Flaky()
    with pytest.raises(ServiceError, match="Invalid retrieval key"):
        RetrievalKeyExtractor(settings, client).extract([good, bad])
    assert len(client.calls) == 3  # good once, bad twice
    assert key_store(settings).get(good.sha256) == "red square"
    assert key_store(settings).get(bad.sha256) is None


@pytest.mark.parametrize("mode", ["off", "index", "evidence"])
def test_service_factory_can_ingest_and_query_with_the_same_key_cache(tmp_path: Path, mode: str) -> None:
    from multimodal_memory.runtime.application import create_service

    cfg = Settings(root=tmp_path, retrieval_keys=mode, mode="lexical", max_images=1)

    class Client(FakeClient):
        settings = cfg

        def complete(self, messages: list, model: str, *, operation: str = "reader") -> tuple[dict, dict]:
            if operation == "key":
                return super().complete(messages, model, operation=operation)
            assert operation == "reader"
            self.calls.append((messages, model, operation))
            return {"text": "ok", "citations": ["r1"]}, {}

    client = Client()
    batch = observations(tmp_path)
    with QdrantRepository(tmp_path / "db", FakeEmbedder()) as repository:
        service = create_service(repository, client, cfg)
        service.ingest(SCOPE, batch)
        service.ingest(SCOPE, batch)
        result = service.query(MemoryQuery(text="screenshot" if mode == "off" else "Daniel", scope=SCOPE))
    assert result.status == "ok" and result.trace["image_ids"] == ["shot"]
    assert [op for _, _, op in client.calls] == (["reader"] if mode == "off" else ["key", "reader"])
    reader = client.calls[-1][0]
    assert ("Marcus and Priya" in json.dumps(reader)) == (mode == "evidence")
    assert result.trace.get("delivered_keys", 0) == int(mode == "evidence")
