"""Timeline navigation only appends verified frames; everything else stays as A2."""

from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.detail_crops import DetailEvidence
from multimodal_memory.models import Evidence, MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError
from multimodal_memory.timeline import LOCATOR_PROMPT, TimelineNavigator, nearby, triggered

SCOPE = MemoryScope(corpus_id="c", sample_id="s")
ASK = MemoryQuery(text="How many red cards does Player 2 hold immediately after Player 3 plays?", scope=SCOPE)
PLAIN = MemoryQuery(text="What colour is the table?", scope=SCOPE)


def history(tmp_path: Path) -> list[Observation]:
    """Two sessions; turn texts overlap like a sliding window of game events."""
    texts = {
        ("A", 0): "Deal.\nEnd of turn.", ("A", 1): "Player 3 plays red-4.\nEnd of turn.",
        ("A", 2): "Player 2 draws.\nEnd of turn.", ("B", 0): "Deal.\nEnd of turn.",
        ("B", 1): "Player 3 plays red-4.\nPlayer 2 draws.\nEnd of turn.", ("B", 2): "Player 1 plays.\nEnd of turn.",
        # Unrelated chat so that only lines repeated across most turns count as boilerplate.
        **{("C", k): f"Chat about topic {k}.\nEnd of turn." for k in range(4)},
    }
    turns = []
    for n, ((session, k), text) in enumerate(texts.items()):
        key = f"{session}{k}"
        path = tmp_path / f"{key}.png"
        Image.new("RGB", (32, 24), (n * 40 % 255, 60, 90)).save(path)
        turns.append(Observation(id=f"{session}:R{k}", corpus_id="c", sample_id="s", session_id=session,
                                 sequence=n, text=text, media=(media_ref(path, key),)))
    return turns


def units(turns: list[Observation]) -> list[MemoryUnit]:
    return [MemoryUnit(id=o.id, observation=o, text=o.text, image=o.media[0]) for o in turns]


def base(turns: list[Observation], delivered: list[int]) -> Evidence:
    chosen = [turns[i] for i in delivered]
    return Evidence(text="".join(f"[{o.id}] {o.text}\n" for o in chosen),
                    images=tuple(o.media[0] for o in chosen), citations=tuple(o.id for o in chosen),
                    image_sources={o.media[0].id: o.id for o in chosen})


class Client:
    """Locator and verifier replies chosen by the system prompt."""

    def __init__(self, locate: object, verify: object) -> None:
        self.locate, self.verify, self.calls = locate, verify, []

    def complete(self, messages: list, model: str, *, operation: str = "timeline") -> tuple:
        assert operation == "timeline" and model == "deepseek-v4.1-flash-1017"
        role = "locator" if messages[0]["content"] == LOCATOR_PROMPT else "verifier"
        self.calls.append((role, messages))
        reply = self.locate if role == "locator" else self.verify
        if isinstance(reply, Exception):
            raise reply
        return reply, {}


def settings(tmp_path: Path, **extra) -> Settings:
    return Settings(root=tmp_path, timeline_enabled=True, **extra)


def test_trigger_needs_a_temporal_operator() -> None:
    assert triggered(ASK) and not triggered(PLAIN)
    assert triggered(MemoryQuery(text="By the time of their 4th play, how many?", scope=SCOPE))


def test_untriggered_question_is_untouched(tmp_path: Path) -> None:
    turns = history(tmp_path)
    client = Client({"target_turns": ["A:R1"]}, {"select": ["A2"]})
    evidence = base(turns, [0])
    hits = [SearchHit(unit=u, score=1) for u in units(turns)[:1]]
    out, audit = TimelineNavigator(client, settings(tmp_path)).extend(
        PLAIN, hits, SimpleNamespace(units=lambda _: units(turns)), evidence)
    assert out is evidence and audit == {"triggered": False} and client.calls == []


def test_verified_frame_is_appended_with_its_turn(tmp_path: Path) -> None:
    turns = history(tmp_path)
    client = Client({"event_turn": "A:R1", "target_turns": ["A:R1", "ghost"]}, {"select": ["A2", "zzz"]})
    evidence = base(turns, [0, 4])
    hits = [SearchHit(unit=u, score=1) for u in units(turns)]
    out, audit = TimelineNavigator(client, settings(tmp_path)).extend(
        ASK, hits, SimpleNamespace(units=lambda _: units(turns)), evidence)
    # Delivered evidence is a prefix of the result; only the verified frame is added.
    assert [i.id for i in out.images] == ["A0", "B1", "A2"]
    assert out.images[:2] == evidence.images and out.text.startswith(evidence.text)
    assert out.image_sources["A2"] == "A:R2" and out.citations[-1] == "A:R2"
    assert "[A:R2] role=" in out.text
    assert audit["located"] == ["A:R1"] and audit["verified"] == ["A2"] and audit["added"] == ["A2"]
    # The verifier saw low-detail previews only, and the located turn's neighbours.
    verifier = [m for role, m in client.calls if role == "verifier"][0]
    parts = verifier[1]["content"]
    assert {p["image_url"]["detail"] for p in parts if p["type"] == "image_url"} == {"low"}
    assert set(audit["candidates"]) >= {"A:R0", "A:R1", "A:R2", "B:R1"}


def test_already_delivered_pick_adds_nothing(tmp_path: Path) -> None:
    turns = history(tmp_path)
    client = Client({"target_turns": ["A:R1"]}, {"select": ["B1"]})
    evidence = base(turns, [0, 4])
    hits = [SearchHit(unit=u, score=1) for u in units(turns)]
    out, audit = TimelineNavigator(client, settings(tmp_path)).extend(
        ASK, hits, SimpleNamespace(units=lambda _: units(turns)), evidence)
    assert out is evidence and audit["added"] == []


def test_subagent_failure_keeps_evidence(tmp_path: Path) -> None:
    turns = history(tmp_path)
    evidence = base(turns, [0])
    hits = [SearchHit(unit=u, score=1) for u in units(turns)]
    for client in (Client(ServiceError("boom"), {"select": []}),
                   Client({"target_turns": ["A:R1"]}, {"select": "A2"})):
        out, audit = TimelineNavigator(client, settings(tmp_path)).extend(
            ASK, hits, SimpleNamespace(units=lambda _: units(turns)), evidence)
        assert out is evidence and "failed" in audit


def test_no_located_turn_skips_the_verifier(tmp_path: Path) -> None:
    turns = history(tmp_path)
    client = Client({"event_turn": None, "target_turns": []}, {"select": ["A2"]})
    evidence = base(turns, [0])
    hits = [SearchHit(unit=u, score=1) for u in units(turns)]
    out, audit = TimelineNavigator(client, settings(tmp_path)).extend(
        ASK, hits, SimpleNamespace(units=lambda _: units(turns)), evidence)
    assert out is evidence and [r for r, _ in client.calls] == ["locator"] and audit["added"] == []


def test_nearby_uses_shared_events_and_session_neighbours(tmp_path: Path) -> None:
    turns = history(tmp_path)
    # "End of turn." is in every turn and ignored; B:R1 shares the play event with A:R1.
    assert [o.id for o in nearby(turns, ["A:R1"], 10)] == ["A:R0", "A:R1", "A:R2", "B:R1"]
    assert [o.id for o in nearby(turns, ["A:R1"], 1)] == ["A:R1"]


class Ranker:
    def rerank(self, query: MemoryQuery, pool: list[SearchHit]) -> list[SearchHit]:
        return list(pool)


def test_detail_evidence_runs_navigation_only_when_enabled(tmp_path: Path) -> None:
    turns = history(tmp_path)
    store = SimpleNamespace(units=lambda _: units(turns))
    hits = [SearchHit(unit=u, score=1) for u in units(turns)[:2]]
    for enabled in (False, True):
        client = Client({"target_turns": ["A:R1"]}, {"select": ["B1"]})
        config = Settings(root=tmp_path, timeline_enabled=enabled, max_images=4, image_token_estimate=1024)
        policy = DetailEvidence(config, store, Ranker(), None, TimelineNavigator(client, config))
        out = policy.assemble(ASK, hits)
        if enabled:
            # B:R1 records the same play event as the located turn, in an unretrieved session.
            assert out.images[-1].id == "B1" and policy.timeline_audit["added"] == ["B1"]
        else:
            assert client.calls == [] and policy.timeline_audit == {}
            assert "B1" not in [i.id for i in out.images]
