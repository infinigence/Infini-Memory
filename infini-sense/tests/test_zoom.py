"""Question-directed zoom only adds enlarged views of images already in the evidence."""

import base64
import io
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from multimodal_memory.adapters.media import encode_media, media_ref
from multimodal_memory.adapters.openai import build_reader_messages
from multimodal_memory.detail_crops import DetailEvidence
from multimodal_memory.models import Evidence, MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.referents import DECOMPOSER_PROMPT, ReferentResolver
from multimodal_memory.runtime.application import DetailAnswerGenerator
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError
from multimodal_memory.zoom import ZOOM_PROMPT, RegionZoomer, apply_zoom

SCOPE = MemoryScope(corpus_id="c", sample_id="s")
ASK = MemoryQuery(text="What number is on the dashboard's step counter?", scope=SCOPE)


def history(tmp_path: Path) -> list[Observation]:
    turns = []
    for n, key in enumerate(["D1_IMG_1", "D1_IMG_2", "D2_IMG_1"]):
        path = tmp_path / f"{key}.png"
        Image.new("RGB", (400, 200), (n * 60, 90, 120)).save(path)
        turns.append(Observation(id=f"R{n}", corpus_id="c", sample_id="s", session_id=key[:2],
                                 sequence=n, text=f"Shared {key}", media=(media_ref(path, key),)))
    return turns


def evidence_of(turns: list[Observation], delivered: list[int]) -> Evidence:
    chosen = [turns[i] for i in delivered]
    return Evidence(text="".join(f"[{o.id}] {o.text}\n" for o in chosen),
                    images=tuple(o.media[0] for o in chosen), citations=tuple(o.id for o in chosen),
                    image_sources={o.media[0].id: o.id for o in chosen})


class Client:
    def __init__(self, reply: object) -> None:
        self.reply, self.calls = reply, []

    def complete(self, messages: list, model: str, *, operation: str = "zoom") -> tuple:
        assert operation == "zoom" and messages[0]["content"] == ZOOM_PROMPT
        self.calls.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply, {}


def settings(tmp_path: Path, **extra) -> Settings:
    return Settings(root=tmp_path, zoom_enabled=True, **extra)


def test_box_becomes_enlarged_view_of_original(tmp_path: Path) -> None:
    turns = history(tmp_path)
    evidence = evidence_of(turns, [0, 1])
    client = Client({"regions": [{"id": "D1_IMG_2", "box": [0, 0, 250, 500]}, {"id": "D1_IMG_1", "box": None}]})
    views, raised, audit = RegionZoomer(client, settings(tmp_path)).select(ASK, evidence, ["D1_IMG_2", "D1_IMG_1"])
    assert [v.source_id for v in views] == ["D1_IMG_2"] and raised == frozenset()
    view = views[0]
    # 3% padding is clipped at the top-left corner; the 112x106 crop is enlarged twice.
    assert view.box == (0, 0, 112, 106) and view.scale == 2.0
    with Image.open(io.BytesIO(base64.b64decode(view.url.split(",", 1)[1]))) as image:
        assert image.size == (224, 212)
    assert audit["targets"] == ["D1_IMG_2", "D1_IMG_1"] and audit["boxes"] == {"D1_IMG_2": [0, 0, 112, 106]}
    # The subagent saw the question and both targets at high detail.
    content = client.calls[0][1]["content"]
    assert [p["text"] for p in content if p["type"] == "text"] == [
        "Image ID: D1_IMG_2", "Image ID: D1_IMG_1", f"Question: {ASK.text}"]
    assert {p["image_url"]["detail"] for p in content if p["type"] == "image_url"} == {"high"}


def test_targets_are_delivered_matches_up_to_the_cap(tmp_path: Path) -> None:
    turns = history(tmp_path)
    evidence = evidence_of(turns, [0, 1, 2])
    client = Client({"regions": []})
    _, _, audit = RegionZoomer(client, settings(tmp_path, zoom_images=2)).select(
        ASK, evidence, ["X", "D2_IMG_1", "D2_IMG_1", "D1_IMG_1", "D1_IMG_2"])
    assert audit["targets"] == ["D2_IMG_1", "D1_IMG_1"]
    empty = Client({"regions": []})
    views, raised, audit = RegionZoomer(empty, settings(tmp_path)).select(ASK, evidence_of(turns, [0]), ["D2_IMG_1"])
    assert views == () and raised == frozenset() and empty.calls == [] and audit == {"targets": []}


def test_invalid_large_and_unknown_boxes_are_dropped(tmp_path: Path) -> None:
    turns = history(tmp_path)
    evidence = evidence_of(turns, [0, 1, 2])
    client = Client({"regions": [{"id": "D1_IMG_1", "box": [500, 0, 400, 100]},
                                 {"id": "D1_IMG_2", "box": [0, 0, 1000, 900]},
                                 {"id": "NOPE", "box": [0, 0, 10, 10]}]})
    views, _, audit = RegionZoomer(client, settings(tmp_path, zoom_images=3)).select(
        ASK, evidence, ["D1_IMG_1", "D1_IMG_2", "D2_IMG_1"])
    assert views == () and audit["invalid"] == ["D1_IMG_1"] and audit["too_large"] == ["D1_IMG_2"]


def test_failure_keeps_evidence_but_still_raises_detail(tmp_path: Path) -> None:
    turns = history(tmp_path)
    evidence = evidence_of(turns, [0, 1])
    config = settings(tmp_path)
    low = frozenset({encode_media(turns[1].media[0], config.image_max_edge, config.image_bytes)[0]})
    for reply in (ServiceError("boom"), {"regions": "D1_IMG_1"}):
        views, raised, audit = RegionZoomer(Client(reply), config).select(ASK, evidence, ["D1_IMG_2"], low)
        assert views == () and raised == low and "failed" in audit and audit["raised"] == ["D1_IMG_2"]
    _, raised, _ = RegionZoomer(Client({"regions": []}), settings(tmp_path, zoom_raise_detail=False)).select(
        ASK, evidence, ["D1_IMG_2"], low)
    assert raised == frozenset()


def test_views_follow_their_source_in_reader_input(tmp_path: Path) -> None:
    turns = history(tmp_path)
    evidence = evidence_of(turns, [0, 1])
    config = settings(tmp_path, reader_image_binding=True)
    client = Client({"regions": [{"id": "D1_IMG_1", "box": [100, 100, 400, 400]}]})
    views, _, _ = RegionZoomer(client, config).select(ASK, evidence, ["D1_IMG_1"])
    messages = build_reader_messages(ASK, evidence, config)
    out = apply_zoom(messages, views)
    texts = [p.get("text", "IMG") if p["type"] == "text" else "IMG" for p in out[1]["content"]]
    position = texts.index("Detail of history image ID: D1_IMG_1 (enlarged region).")
    assert texts[position - 2].startswith("History image ID: D1_IMG_1") and texts[position - 1] == "IMG"
    assert len(out[1]["content"]) == len(messages[1]["content"]) + 2
    assert apply_zoom(messages, ()) is messages and messages[1]["content"] != out[1]["content"]


class Router:
    """Decomposer, matcher and zoom replies chosen by the system prompt."""

    def __init__(self, box: list | None) -> None:
        self.box, self.calls, self.settings = box, [], None

    def complete(self, messages: list, model: str, *, operation: str = "reader") -> tuple:
        self.calls.append(operation)
        if operation == "zoom":
            return {"regions": [{"id": "D1_IMG_1", "box": self.box}]}, {}
        if operation == "referent":
            if messages[0]["content"] == DECOMPOSER_PROMPT:
                return {"referents": [{"text": "the dashboard", "kind": "appearance"}]}, {}
            return {"matches": [{"n": 1, "id": "D1_IMG_1"}]}, {}
        self.reader = messages
        return {"text": "42", "citations": ["R0"]}, {}


class Ranker:
    def rerank(self, query: MemoryQuery, pool: list[SearchHit]) -> list[SearchHit]:
        return list(pool)


def test_detail_evidence_zooms_after_referents_and_reader_gets_the_view(tmp_path: Path) -> None:
    turns = history(tmp_path)
    units = [MemoryUnit(id=o.id, observation=o, text=o.text, image=o.media[0]) for o in turns]
    store = SimpleNamespace(units=lambda _: units)
    hits = [SearchHit(unit=units[0], score=1)]
    for zoom, append in ((False, True), (True, True), (True, False)):
        config = Settings(root=tmp_path, referent_enabled=True, referent_append=append, zoom_enabled=zoom,
                          max_images=1, image_token_estimate=1024)
        router = Router([0, 0, 500, 500])
        router.settings = config
        policy = DetailEvidence(config, store, Ranker(), None, None, ReferentResolver(router, config),
                                RegionZoomer(router, config) if zoom else None)
        evidence = policy.assemble(ASK, hits)
        assert [i.id for i in evidence.images] == ["D1_IMG_1"]
        DetailAnswerGenerator(router, policy).answer(ASK, evidence)
        labels = [p["text"] for p in router.reader[1]["content"] if p["type"] == "text"]
        if zoom:
            assert router.calls[:3] == ["referent", "referent", "zoom"]
            assert "Detail of history image ID: D1_IMG_1 (enlarged region)." in labels
            assert router.reader[0]["content"].endswith("do not count them as separate source images.")
            assert policy.zoom_audit["boxes"] == {"D1_IMG_1": [0, 0, 212, 106]}
        else:
            assert "zoom" not in router.calls and policy.zoom_views == ()
            assert not any("enlarged region" in label for label in labels)


def test_halves_control_needs_no_subagent_and_sends_two_views(tmp_path: Path) -> None:
    turns = history(tmp_path)
    evidence = evidence_of(turns, [0, 1])
    client = Client({"regions": []})
    config = settings(tmp_path, zoom_box="halves", reader_image_binding=True)
    views, _, audit = RegionZoomer(client, config).select(ASK, evidence, ["D1_IMG_1"])
    assert client.calls == [] and audit["box"] == "halves"
    assert [v.box for v in views] == [(0, 0, 200, 200), (200, 0, 400, 200)]
    out = apply_zoom(build_reader_messages(ASK, evidence, config), views)
    labels = [p["text"] for p in out[1]["content"] if p["type"] == "text"]
    assert labels.count("Detail of history image ID: D1_IMG_1 (enlarged region).") == 2
