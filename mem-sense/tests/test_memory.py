"""Behavioral tests for persistent cache, scopes, fusion and source evidence."""

import hashlib
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.models import (
    AnswerResult,
    EmbeddingInput,
    MemoryQuery,
    MemoryScope,
    MemoryUnit,
    Observation,
)
from multimodal_memory.retrieval.lexical import BM25Index
from multimodal_memory.runtime.config import Settings
from multimodal_memory.service import MemoryService
from PIL import Image
from pydantic import ValidationError


class FakeEmbedder:
    """Distinct finite vectors without credentials or network."""

    dimension = 4
    identity = "fake-v1"

    def __init__(self) -> None:
        self.calls = 0
        self.items = 0

    def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
        self.calls += 1
        self.items += len(inputs)
        return [
            [
                1,
                float(int(hashlib.sha256(i.text.encode()).hexdigest()[:4], 16) % 10),
                1,
                1,
            ]
            for i in inputs
        ]


class FakeGenerator:
    def answer(self, query: MemoryQuery, evidence: object) -> AnswerResult:
        return AnswerResult(text="answer")


def observation(
    sequence: int = 0,
    *,
    sample: str = "a",
    text: str = "red square",
    session: str = "s1",
) -> Observation:
    return Observation(
        corpus_id="test",
        sample_id=sample,
        id=f"o{sequence}",
        session_id=session,
        sequence=sequence,
        text=text,
    )


def test_cache_reopen_duplicate_paths_and_changed_inputs(tmp_path: Path) -> None:
    image = tmp_path / "a.png"
    Image.new("RGB", (64, 64), "red").save(image)
    duplicate = tmp_path / "b.png"
    duplicate.write_bytes(image.read_bytes())
    inputs = [
        EmbeddingInput(text="red", image=media_ref(image, "a")),
        EmbeddingInput(text="red", image=media_ref(duplicate, "b")),
    ]
    fake = FakeEmbedder()
    with QdrantRepository(tmp_path / "db", fake) as repository:
        repository.cache.embed(inputs)
        assert fake.items == 1
        with ThreadPoolExecutor(max_workers=3) as executor:
            list(
                executor.map(
                    lambda _: repository.cache.embed(
                        [EmbeddingInput(text="new", image=inputs[0].image)]
                    ),
                    range(3),
                )
            )
        assert fake.items == 2
    fake = FakeEmbedder()
    with QdrantRepository(tmp_path / "db", fake) as repository:
        repository.cache.embed(inputs)
        assert fake.items == 0
        repository.cache.embed([inputs[0].model_copy(update={"text": "changed"})])
        assert fake.items == 1
    fake = FakeEmbedder()
    fake.identity = "fake-v2"
    with QdrantRepository(tmp_path / "db", fake) as repository:
        repository.cache.embed(inputs)
        assert fake.items == 1


def test_scopes_filter_vectors_text_and_future_statistics(tmp_path: Path) -> None:
    settings = Settings(dimension=4, root=tmp_path)
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path / "db", FakeEmbedder()) as repository:
        service = MemoryService(repository, FakeGenerator(), settings)
        service.ingest(
            scope,
            [
                observation(0, text="present alpha"),
                observation(1, text="future beta", session="s2"),
            ],
        )
        service.ingest(
            MemoryScope(corpus_id="test", sample_id="b"),
            [observation(0, sample="b", text="other beta")],
        )
        visible = scope.model_copy(
            update={"max_sequence": 0, "allowed_session_ids": ("s1",)}
        )
        units = repository.units(visible)
        assert len(units) == 1
        lexical = BM25Index(units)
        assert lexical.search("beta", 10) == []
        assert len(lexical.units) == 1
        hits = repository.search(visible, [[1, 1, 1, 1]], 10)
        assert all(
            h.unit.observation.sequence == 0 and h.unit.observation.sample_id == "a"
            for h in hits
        )
        result = service.query(MemoryQuery(text="alpha", scope=visible))
        assert result.status == "ok"
        assert result.trace["vector_candidates"] == 1
        assert result.trace["lexical_candidates"] == 1
        assert set(result.trace["hits"][0]["channels"]) == {"vector", "lexical"}
        with pytest.raises(ValueError):
            BudgetedEvidence(settings).assemble(
                MemoryQuery(text="x", scope=visible),
                repository.search(scope, [[1, 1, 1, 1]], 10),
            )


def test_failed_publication_preserves_previous_generation(tmp_path: Path) -> None:
    fake = FakeEmbedder()
    scope = MemoryScope(corpus_id="test", sample_id="a")
    old = MemoryUnit(id="old", observation=observation(), text="old")
    with QdrantRepository(tmp_path / "db", fake) as repository:
        version = repository.publish(scope, [old])

        def fail(inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
            return [[math.nan] * 4]

        fake.embed = fail
        with pytest.raises(ValueError):
            repository.publish(
                scope, [MemoryUnit(id="new", observation=observation(), text="new")]
            )
        assert repository.version(scope) == version
        assert repository.units(scope) == (old,)


def test_local_directory_ownership(tmp_path: Path) -> None:
    with QdrantRepository(tmp_path / "db", FakeEmbedder()), pytest.raises(RuntimeError):
        QdrantRepository(tmp_path / "db", FakeEmbedder())


def test_strict_public_boundaries_and_empty_scope() -> None:
    with pytest.raises(ValidationError):
        MemoryQuery(
            text="hello", scope=MemoryScope(corpus_id="a", sample_id="a"), answer="gold"
        )
    with pytest.raises(ValidationError):
        MemoryScope(corpus_id="a", sample_id="a", allowed_session_ids=())
    with pytest.raises(ValidationError):
        EmbeddingInput()


def test_content_change_and_equal_size_are_not_duplicates(tmp_path: Path) -> None:
    a = tmp_path / "a.bmp"
    b = tmp_path / "b.bmp"
    Image.new("RGB", (64, 64), "red").save(a)
    Image.new("RGB", (64, 64), "blue").save(b)
    first, second = media_ref(a, "a"), media_ref(b, "b")
    assert first.byte_size == second.byte_size and first.sha256 != second.sha256
    fake = FakeEmbedder()
    with QdrantRepository(tmp_path / "db", fake) as repository:
        repository.cache.embed(
            [EmbeddingInput(image=first), EmbeddingInput(image=second)]
        )
        assert fake.items == 2


def test_repeat_publish_is_idempotent(tmp_path: Path) -> None:
    fake = FakeEmbedder()
    scope = MemoryScope(corpus_id="test", sample_id="a")
    unit = MemoryUnit(id="a", observation=observation(), text="same")
    with QdrantRepository(tmp_path / "db", fake) as repository:
        assert repository.publish(scope, [unit]) == repository.publish(scope, [unit])
        assert fake.items == 1


def test_cache_independent_misses_overlap_and_same_key_shares_work(tmp_path: Path) -> None:
    from threading import Event

    entered = Event()
    release = Event()

    class BlockingEmbedder(FakeEmbedder):
        def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
            if inputs[0].text == "blocked":
                entered.set()
                assert release.wait(5)
            return super().embed(inputs)

    fake = BlockingEmbedder()
    with QdrantRepository(tmp_path / "db", fake) as repository:
        with ThreadPoolExecutor(max_workers=3) as executor:
            first = executor.submit(
                repository.cache.embed, [EmbeddingInput(text="blocked")]
            )
            assert entered.wait(5)
            shared = executor.submit(
                repository.cache.embed, [EmbeddingInput(text="blocked")]
            )
            independent = executor.submit(
                repository.cache.embed, [EmbeddingInput(text="independent")]
            )
            try:
                assert len(independent.result(timeout=2)) == 1
            finally:
                release.set()
            assert first.result(timeout=5) == shared.result(timeout=5)
        assert fake.items == 2


def test_cache_failed_owner_unblocks_waiters_and_can_retry(tmp_path: Path) -> None:
    from threading import Barrier

    started = Barrier(2)

    class FailingEmbedder(FakeEmbedder):
        def embed(self, inputs: Sequence[EmbeddingInput]) -> list[list[float]]:
            started.wait(timeout=5)
            raise RuntimeError("temporary failure")

    fake = FailingEmbedder()
    with QdrantRepository(tmp_path / "db", fake) as repository:
        with ThreadPoolExecutor(max_workers=2) as executor:
            pending = executor.submit(
                repository.cache.embed, [EmbeddingInput(text="a")]
            )
            started.wait(timeout=5)
            with pytest.raises(RuntimeError, match="temporary failure"):
                pending.result(timeout=5)
        assert not repository.cache.inflight
        repository.cache.embedder = FakeEmbedder()
        assert len(repository.cache.embed([EmbeddingInput(text="a")])) == 1


def test_sample_search_view_matches_durable_filtered_qdrant(tmp_path: Path) -> None:
    scope = MemoryScope(corpus_id="test", sample_id="a")
    with QdrantRepository(tmp_path / "db", FakeEmbedder()) as repository:
        service = MemoryService(repository, FakeGenerator(), Settings(root=tmp_path, dimension=4))
        service.ingest(scope, [observation(0), observation(1, session="future")])
        service.ingest(
            MemoryScope(corpus_id="test", sample_id="b"),
            [observation(0, sample="b")],
        )
        visible = scope.model_copy(update={"allowed_session_ids": ("s1",)})
        direct = repository.client.query_points(
            repository.collection,
            query=[1.0, 2.0, 1.0, 1.0],
            query_filter=repository._filter(visible, repository.version(scope)),
            limit=10,
        ).points
        cached = repository.search(visible, [[1.0, 2.0, 1.0, 1.0]], 10)
        assert [h.unit.id for h in cached] == [p.payload["unit"]["id"] for p in direct]
        assert [h.score for h in cached] == pytest.approx([p.score for p in direct])
        assert len(repository.search_clients) == 1
        repository.clear_views()
        assert not repository.search_clients
        assert repository.search(visible, [[1.0, 2.0, 1.0, 1.0]], 10) == cached
