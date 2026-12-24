"""The curator returns pointers only: no text reaches evidence, bad picks are dropped."""

from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.curation import VisualCurator
from multimodal_memory.models import MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError
from multimodal_memory.supplement import VisualSupplement

QUERY = MemoryQuery(text="Which dashboard shows the lower Time In Range?", scope=MemoryScope(corpus_id="c", sample_id="s"))


def source(path: Path, key: str, session: str, sequence: int, size: tuple[int, int] = (40, 30)) -> SearchHit:
    image_path = path / f"{key}.png"
    shade = sum(map(ord, key)) * 13 % 255
    Image.new("RGB", size, (shade, sequence * 7 % 255, 90)).save(image_path)
    image = media_ref(image_path, key)
    observation = Observation(id=f"turn-{key}", corpus_id="c", sample_id="s", session_id=session,
                              sequence=sequence, text=f"Screen {key}", media=(image,))
    return SearchHit(unit=MemoryUnit(id=key, observation=observation, text=observation.text, image=image), score=0)


class Client:
    """Answer each batch with a configured reply keyed by the first candidate ID."""

    def __init__(self, replies: dict[str, object]) -> None:
        self.replies, self.calls, self.messages = replies, [], []

    def complete(self, messages: list, model: str, *, operation: str = "curator") -> tuple:
        assert operation == "curator" and model == "deepseek-v4.1-flash-1017"
        self.messages.append(messages)
        content = messages[1]["content"]
        first = next(part["text"].split("Candidate image ID: ")[1].split(" ")[0]
                     for part in content if part["type"] == "text" and "Candidate image ID" in part["text"])
        self.calls.append(first)
        reply = self.replies.get(first, {"select": []})
        if isinstance(reply, Exception):
            raise reply
        return reply, {}


def settings(tmp_path: Path, **extra) -> Settings:
    return Settings(root=tmp_path, curator_enabled=True, curator_batch_images=2,
                    curator_max_requests=8, curator_concurrency=1, **extra)


def pool(path: Path) -> list[SearchHit]:
    return [
        source(path, "a1", "s1", 0),
        source(path, "a2", "s1", 1),
        source(path, "b1", "s2", 2),
        source(path, "b2", "s2", 3),
    ]


def test_pointer_only_reply_selects_and_ignores_text(tmp_path: Path) -> None:
    hits = pool(tmp_path)
    client = Client({"a1": {"select": [{"id": "a2"}], "text": "the screen shows 78%"},
                     "b1": {"select": [{"id": "b1"}]}})
    curator = VisualCurator(client, settings(tmp_path))
    chosen = curator.select(QUERY, hits)
    assert [hit.unit.image.id for hit in chosen] == ["a2", "b1"]
    assert curator.audit == {"candidates": 4, "batches": 2, "requests": 2,
                             "failed_batches": 0, "invalid_picks": 0,
                             "selected": ["a2", "b1"], "boxes": {}}
    # Each request carries the question, candidate labels and low-detail previews only.
    for messages in client.messages:
        parts = messages[1]["content"]
        assert [p["image_url"]["detail"] for p in parts if p["type"] == "image_url"] == ["low", "low"]
        assert parts[-1]["text"].startswith("Question: Which dashboard")


def test_unknown_ids_duplicate_sessions_and_slots_are_enforced(tmp_path: Path) -> None:
    hits = pool(tmp_path)
    client = Client({"a1": {"select": [{"id": "ghost"}, {"id": "a1"}, {"id": "a2"}]}})
    curator = VisualCurator(client, settings(tmp_path, curator_slots=2))
    chosen = curator.select(QUERY, hits)
    assert [hit.unit.image.id for hit in chosen] == ["a1"]  # same session as a2
    assert curator.audit["invalid_picks"] == 1


def test_box_is_clamped_to_the_named_candidate(tmp_path: Path) -> None:
    hits = pool(tmp_path)
    out = {"select": [{"id": "a1", "box": [-5, -5, 500, 500]}]}
    empty_area = {"select": [{"id": "b1", "box": [7, 7, 7, 7]}]}
    curator = VisualCurator(Client({"a1": out, "b1": empty_area}), settings(tmp_path))
    picks = curator.select(QUERY, hits)
    assert [pick.unit.image.id for pick in picks] == ["a1", "b1"]
    # The out-of-range box is clipped to the 40x30 source; a zero-area box is dropped.
    assert curator.audit["boxes"] == {"a1": [0, 0, 40, 30]}
    assert "b1" not in curator.audit["boxes"]


def test_failed_batch_falls_back_without_aborting(tmp_path: Path) -> None:
    hits = pool(tmp_path)
    client = Client({"a1": ServiceError("boom"), "b1": {"select": [{"id": "b2"}]}})
    curator = VisualCurator(client, settings(tmp_path))
    chosen = curator.select(QUERY, hits)
    assert [hit.unit.image.id for hit in chosen] == ["b2"]
    assert curator.audit["failed_batches"] == 1


def test_malformed_reply_is_a_failed_batch(tmp_path: Path) -> None:
    hits = pool(tmp_path)
    curator = VisualCurator(Client({"a1": {"picks": ["a1"]}}), settings(tmp_path))
    assert curator.select(QUERY, hits) == []
    assert curator.audit["failed_batches"] == 1


class Ranker:
    """Deterministic reranker: later IDs first, so rank order opposes curation."""

    def rerank(self, query: MemoryQuery, pool: list[SearchHit]) -> list[SearchHit]:
        return [hit.model_copy(update={"score": float(ord(hit.unit.image.id[-1]))})
                for hit in reversed(pool)]


def supplement(tmp_path: Path, curator: VisualCurator | None, **extra) -> tuple[list[SearchHit], VisualSupplement]:
    hits = [source(tmp_path, "h1", "s0", 0), source(tmp_path, "h2", "s1", 1)]
    candidates = pool(tmp_path)
    store = SimpleNamespace(units=lambda _: [hit.unit for hit in hits + candidates])
    settings_ = Settings(root=tmp_path, max_images=4, image_token_estimate=1024,
                         supplement_image_slots=2, curator_enabled=curator is not None, **extra)
    return hits, VisualSupplement(settings_, store, Ranker(), curator)


def test_curated_pointers_take_the_supplement_slots(tmp_path: Path) -> None:
    hits, ranker_only = supplement(tmp_path, None)
    plain = ranker_only.assemble(QUERY, hits)
    curator = VisualCurator(Client({"a1": {"select": [{"id": "a1"}]}}), settings(tmp_path))
    _, curated = supplement(tmp_path, curator)
    result = curated.assemble(QUERY, hits)
    # Only session s1 was retrieved, so the pool is a1, a2; one image per session.
    assert [image.id for image in plain.images] == ["h1", "h2", "a2"]
    assert [image.id for image in result.images] == ["h1", "h2", "a1"]
    assert curated.curator_audit["selected"] == ["a1"]
    # Curation changes only which images arrive, never their provenance.
    assert result.image_sources["a1"] == "turn-a1"


def test_disabled_curator_keeps_reranker_order(tmp_path: Path) -> None:
    hits, policy = supplement(tmp_path, None)
    curator = VisualCurator(Client({"a1": {"select": [{"id": "a1"}]}}), settings(tmp_path))
    policy.curator = curator  # present but switched off by settings
    assert [image.id for image in policy.assemble(QUERY, hits).images] == ["h1", "h2", "a2"]
    assert policy.curator_audit == {}


def test_curator_samples_limits_curation_to_listed_samples(tmp_path: Path) -> None:
    reply = {"a1": {"select": [{"id": "a1"}]}}
    hits, listed = supplement(
        tmp_path, VisualCurator(Client(reply), settings(tmp_path)), curator_samples=("s",)
    )
    assert [i.id for i in listed.assemble(QUERY, hits).images] == ["h1", "h2", "a1"]
    assert listed.curator_audit["selected"] == ["a1"]
    client = Client(reply)
    hits, other = supplement(
        tmp_path, VisualCurator(client, settings(tmp_path)), curator_samples=("other",)
    )
    # An unlisted sample keeps the reranker order and never calls the curator.
    assert [i.id for i in other.assemble(QUERY, hits).images] == ["h1", "h2", "a2"]
    assert other.curator_audit == {} and client.calls == []


def test_add_mode_keeps_every_reranker_pick_and_appends_curated(tmp_path: Path) -> None:
    hits, plain = supplement(tmp_path, None)
    baseline = [i.id for i in plain.assemble(QUERY, hits).images]
    curator = VisualCurator(Client({"a1": {"select": [{"id": "a1"}]}}), settings(tmp_path))
    hits, policy = supplement(tmp_path, curator, curator_mode="add")
    result = policy.assemble(QUERY, hits)
    # The reranker supplement is untouched; the curated pick comes after it,
    # even from the same session and beyond max_images.
    assert [i.id for i in result.images] == baseline + ["a1"] == ["h1", "h2", "a2", "a1"]
    assert policy.curator_audit["added"] == ["a1"]
    assert result.image_sources["a1"] == "turn-a1"
    assert policy.added_image_urls and len(policy.added_image_urls) == 2


def test_add_mode_adds_nothing_when_curator_agrees_with_reranker(tmp_path: Path) -> None:
    hits, plain = supplement(tmp_path, None)
    baseline = plain.assemble(QUERY, hits)
    curator = VisualCurator(Client({"a1": {"select": [{"id": "a2"}]}}), settings(tmp_path))
    hits, policy = supplement(tmp_path, curator, curator_mode="add")
    result = policy.assemble(QUERY, hits)
    assert [i.id for i in result.images] == [i.id for i in baseline.images]
    assert result.text == baseline.text and policy.curator_audit["added"] == []
