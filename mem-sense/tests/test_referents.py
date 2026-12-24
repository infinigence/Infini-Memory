"""Referent resolution only appends images for named items that are still missing."""

from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.detail_crops import DetailEvidence
from multimodal_memory.models import Evidence, MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.referents import DECOMPOSER_PROMPT, ReferentResolver
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError

SCOPE = MemoryScope(corpus_id="c", sample_id="s")
ASK = MemoryQuery(text="Which screen, the baseline overview or the weekly trend, shows lower drift?", scope=SCOPE)


def history(tmp_path: Path) -> list[Observation]:
    """Sessions D1 and D2 with two screenshots each, and an unretrieved session D3."""
    turns = []
    for n, (session, k) in enumerate([("D1", 1), ("D1", 2), ("D2", 1), ("D2", 2), ("D3", 1)]):
        key = f"{session}_IMG_{k}"
        path = tmp_path / f"{key}.png"
        Image.new("RGB", (32, 24), (n * 50 % 255, 80, 120)).save(path)
        turns.append(Observation(id=f"{session}:R{k}", corpus_id="c", sample_id="s", session_id=session,
                                 sequence=n, text=f"Uploaded screen {key}", media=(media_ref(path, key),)))
    return turns


def units(turns: list[Observation]) -> list[MemoryUnit]:
    return [MemoryUnit(id=o.id, observation=o, text=o.text, image=o.media[0]) for o in turns]


def base(turns: list[Observation], delivered: list[int]) -> Evidence:
    chosen = [turns[i] for i in delivered]
    return Evidence(text="".join(f"[{o.id}] {o.text}\n" for o in chosen),
                    images=tuple(o.media[0] for o in chosen), citations=tuple(o.id for o in chosen),
                    image_sources={o.media[0].id: o.id for o in chosen})


class Client:
    """Decomposer and matcher replies chosen by the system prompt."""

    def __init__(self, decompose: object, match: object) -> None:
        self.decompose, self.match, self.calls, self.operations = decompose, match, [], []

    def complete(self, messages: list, model: str, *, operation: str = "referent") -> tuple:
        assert operation in ("referent", "referent_fallback") and model == "deepseek-v4.1-flash-1017"
        role = "decomposer" if messages[0]["content"] == DECOMPOSER_PROMPT else "matcher"
        self.calls.append((role, messages))
        self.operations.append(operation)
        reply = self.decompose if role == "decomposer" else self.match
        if isinstance(reply, list):  # one reply per matcher call, in order
            reply = reply.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply, {}


NAMED = {"referents": [{"text": "baseline overview", "kind": "appearance"},
                       {"text": "weekly trend", "kind": "appearance"}]}


def run(tmp_path: Path, client: Client, delivered: list[int], hit_sessions: int = 4, **extra):
    turns = history(tmp_path)
    evidence = base(turns, delivered)
    hits = [SearchHit(unit=u, score=1) for u in units(turns)[:hit_sessions]]
    resolver = ReferentResolver(client, Settings(root=tmp_path, referent_enabled=True, **extra))
    out, audit = resolver.extend(ASK, hits, SimpleNamespace(units=lambda _: units(turns)), evidence)
    return evidence, out, audit


def test_missing_named_image_is_appended_and_delivered_one_is_not(tmp_path: Path) -> None:
    client = Client(NAMED, {"matches": [{"n": 1, "id": "D1_IMG_1"}, {"n": 2, "id": "D2_IMG_2"}]})
    evidence, out, audit = run(tmp_path, client, [0])
    assert [i.id for i in out.images] == ["D1_IMG_1", "D2_IMG_2"]
    assert out.images[:1] == evidence.images and out.text.startswith(evidence.text)
    assert out.image_sources["D2_IMG_2"] == "D2:R2" and "[D2:R2] role=" in out.text
    assert audit["matches"] == ["D1_IMG_1", "D2_IMG_2"] and audit["added"] == ["D2_IMG_2"]
    # The matcher saw every image of the retrieved sessions, delivered ones included, at low detail.
    matcher = [m for role, m in client.calls if role == "matcher"][0][1]["content"]
    shown = [p["text"].split("Candidate image ID: ")[1].split(" ")[0] for p in matcher if p["type"] == "text" and "Candidate" in p["text"]]
    assert shown == ["D1_IMG_1", "D1_IMG_2", "D2_IMG_1", "D2_IMG_2"]
    assert {p["image_url"]["detail"] for p in matcher if p["type"] == "image_url"} == {"low"}


def test_all_named_images_delivered_changes_nothing(tmp_path: Path) -> None:
    client = Client(NAMED, {"matches": [{"n": 1, "id": "D1_IMG_1"}, {"n": 2, "id": "D2_IMG_2"}]})
    evidence, out, audit = run(tmp_path, client, [0, 3])
    assert out is evidence and audit["added"] == []


def test_unknown_ids_nulls_and_slot_cap(tmp_path: Path) -> None:
    client = Client(NAMED, {"matches": [{"n": 1, "id": "D3_IMG_1"}, {"n": 2, "id": None},
                                        {"n": 3, "id": "D1_IMG_2"}, {"n": 4, "id": "D2_IMG_1"}]})
    _, out, audit = run(tmp_path, client, [0], referent_slots=1)
    # D3 was not retrieved, so it is not a candidate; only one slot is used.
    assert audit["matches"] == ["D1_IMG_2", "D2_IMG_1"] and audit["added"] == ["D1_IMG_2"]
    assert [i.id for i in out.images] == ["D1_IMG_1", "D1_IMG_2"]


def test_no_named_item_or_only_sets_skip_the_matcher(tmp_path: Path) -> None:
    for decomposed in ({"referents": []}, {"referents": [{"text": "all chats", "kind": "set"}]}):
        client = Client(decomposed, {"matches": [{"n": 1, "id": "D2_IMG_2"}]})
        evidence, out, audit = run(tmp_path, client, [0])
        assert out is evidence and [r for r, _ in client.calls] == ["decomposer"] and audit["added"] == []


def test_a_candidate_set_over_the_api_image_cap_is_matched_in_windows(tmp_path: Path) -> None:
    # gpt-6-luna rejects a request with more than 50 images, so four candidates are shown as
    # two windows of two; the first window that resolves a description keeps it.
    client = Client(NAMED, [{"matches": [{"n": 1, "id": "D1_IMG_1"}, {"n": 2, "id": None}]},
                            {"matches": [{"n": 1, "id": "D1_IMG_2"}, {"n": 2, "id": "D2_IMG_2"}]}])
    _, out, audit = run(tmp_path, client, [0], referent_matcher_images=2)
    matchers = [m for role, m in client.calls if role == "matcher"]
    shown = [[p["text"].split("Candidate image ID: ")[1].split(" ")[0]
              for p in m[1]["content"] if p["type"] == "text" and "Candidate" in p["text"]]
             for m in matchers]
    assert shown == [["D1_IMG_1", "D1_IMG_2"], ["D2_IMG_1", "D2_IMG_2"]]
    # n=1 stays with the first window; n=2 was left null there and is resolved by the second.
    assert audit["matches"] == ["D1_IMG_1", "D2_IMG_2"]
    assert [i.id for i in out.images] == ["D1_IMG_1", "D2_IMG_2"]


def test_failed_matcher_is_retried_once_with_reasoning_off(tmp_path: Path) -> None:
    client = Client(NAMED, [ServiceError("Invalid LLM JSON completion"),
                            {"matches": [{"n": 1, "id": "D1_IMG_1"}, {"n": 2, "id": "D2_IMG_2"}]}])
    _, out, audit = run(tmp_path, client, [0])
    assert client.operations == ["referent", "referent", "referent_fallback"]
    assert audit["added"] == ["D2_IMG_2"] and audit["matcher_fallback"] is True
    client = Client(NAMED, {"matches": [{"n": 1, "id": "D2_IMG_2"}]})
    _, _, audit = run(tmp_path, client, [0])
    assert client.operations == ["referent", "referent"] and "matcher_fallback" not in audit


def test_failure_keeps_evidence(tmp_path: Path) -> None:
    for client in (Client(ServiceError("boom"), {"matches": []}),
                   Client(NAMED, ServiceError("boom")),
                   Client(NAMED, {"matches": "D2_IMG_2"})):
        evidence, out, audit = run(tmp_path, client, [0])
        assert out is evidence and "failed" in audit


class Ranker:
    def rerank(self, query: MemoryQuery, pool: list[SearchHit]) -> list[SearchHit]:
        return list(pool)


def test_detail_evidence_resolves_only_when_enabled(tmp_path: Path) -> None:
    turns = history(tmp_path)
    store = SimpleNamespace(units=lambda _: units(turns))
    hits = [SearchHit(unit=u, score=1) for u in units(turns)[:1]]
    for enabled in (False, True):
        client = Client(NAMED, {"matches": [{"n": 1, "id": "D1_IMG_2"}]})
        # One image slot: base assembly fills it and the session supplement adds nothing.
        config = Settings(root=tmp_path, referent_enabled=enabled, max_images=1, image_token_estimate=1024)
        policy = DetailEvidence(config, store, Ranker(), None, None, ReferentResolver(client, config))
        out = policy.assemble(ASK, hits)
        if enabled:
            assert [i.id for i in out.images] == ["D1_IMG_1", "D1_IMG_2"]
            assert policy.referent_audit["added"] == ["D1_IMG_2"]
        else:
            assert client.calls == [] and policy.referent_audit == {}
            assert [i.id for i in out.images] == ["D1_IMG_1"]


def test_referent_calls_get_their_own_limit_and_fallback_reasoning(monkeypatch) -> None:  # noqa: ANN001
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from multimodal_memory.adapters.openai import OpenAIClient

    call = Mock(return_value=NS(choices=[NS(finish_reason="stop", message=NS(content='{"matches": []}', refusal=None))],
                                usage=None))
    sdk = NS(chat=NS(completions=NS(create=call)), close=Mock())
    monkeypatch.setattr("multimodal_memory.adapters.openai.get_secret", lambda _: "synthetic")
    monkeypatch.setattr("multimodal_memory.adapters.openai.OpenAI", lambda **_: sdk)
    client = OpenAIClient(Settings(referent_max_completion_tokens=16384, max_completion_tokens=4096))
    client.complete([], "m", operation="referent")
    assert call.call_args.kwargs["max_completion_tokens"] == 16384
    assert call.call_args.kwargs["reasoning_effort"] == "low"
    client.complete([], "m", operation="referent_fallback")
    assert call.call_args.kwargs["max_completion_tokens"] == 16384
    assert call.call_args.kwargs["reasoning_effort"] == "none"
    client.complete([], "m", operation="zoom")
    assert call.call_args.kwargs["max_completion_tokens"] == 4096
    assert client.referent_controller.peak == 1
    client.close()


class ScoreById:
    """Reranker stub: the alphabetically last image ID is the most relevant."""

    def rerank(self, query: MemoryQuery, pool: list[SearchHit]) -> list[SearchHit]:
        assert all(h.unit.id.isdigit() for h in pool)  # the production reranker needs integer unit IDs
        order = sorted(h.unit.image.id for h in pool)
        return [h.model_copy(update={"score": float(order.index(h.unit.image.id))}) for h in pool]


def test_control_picks_keep_the_matcher_count_but_not_its_choice(tmp_path: Path) -> None:
    matched = {"matches": [{"n": 1, "id": "D1_IMG_1"}, {"n": 2, "id": "D2_IMG_1"}]}
    _, out, audit = run(tmp_path, Client(NAMED, matched), [0])
    assert audit["added"] == ["D2_IMG_1"] and "pick" not in audit
    for pick in ("random", "rerank"):
        turns = history(tmp_path)
        evidence = base(turns, [0])
        hits = [SearchHit(unit=u, score=1) for u in units(turns)[:4]]
        settings = Settings(root=tmp_path, referent_enabled=True, referent_pick=pick)
        resolver = ReferentResolver(Client(NAMED, matched), settings, ScoreById())
        out, audit = resolver.extend(ASK, hits, SimpleNamespace(units=lambda _: units(turns)), evidence)
        # One image, as the matcher wanted, from the undelivered candidates of the retrieved sessions.
        assert audit["pick"] == pick and len(audit["added"]) == 1
        assert audit["added"][0] in {"D1_IMG_2", "D2_IMG_1", "D2_IMG_2"}
        if pick == "rerank":
            assert audit["added"] == ["D2_IMG_2"]
        again, _ = ReferentResolver(Client(NAMED, matched), settings, ScoreById()).extend(
            ASK, hits, SimpleNamespace(units=lambda _: units(turns)), base(turns, [0]))
        assert [i.id for i in again.images] == [i.id for i in out.images]  # seeded, reproducible
