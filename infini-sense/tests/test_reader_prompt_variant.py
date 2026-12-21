"""Reader prompt variants: temporal-v4 is the default, the original prompt stays selectable."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.adapters.openai import OpenAIAnswerGenerator, build_reader_messages
from multimodal_memory.detail_crops import prepare_crops
from multimodal_memory.generation import (
    DEFAULT_READER_PROMPT_VARIANT,
    READER_PROMPT,
    READER_PROMPT_VARIANTS,
    TEMPORAL_READER_ADDENDUM,
    TEMPORAL_READER_ADDENDUM_V2,
    TEMPORAL_READER_ADDENDUM_V3,
    TEMPORAL_READER_ADDENDUM_V4,
    reader_prompt,
)
from multimodal_memory.models import Evidence, MemoryQuery, MemoryScope
from multimodal_memory.runtime.application import DetailAnswerGenerator
from multimodal_memory.runtime.config import Settings

VARIANTS = ["original", "temporal-v1", "temporal-v2", "temporal-v3", "temporal-v4"]


class CaptureClient:
    """Capture Reader messages without provider calls."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.requests: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], model: str, **kwargs: Any) -> Any:
        self.requests.append(deepcopy(messages))
        return {"text": "synthetic", "citations": []}, {}


def _query() -> MemoryQuery:
    return MemoryQuery(text="question", scope=MemoryScope(corpus_id="c", sample_id="s"))


def test_default_variant_is_temporal_v4() -> None:
    assert DEFAULT_READER_PROMPT_VARIANT == "temporal-v4"
    assert Settings().reader_prompt_variant == "temporal-v4"
    assert reader_prompt() == READER_PROMPT + TEMPORAL_READER_ADDENDUM_V4


def test_original_variant_is_the_unchanged_prompt() -> None:
    assert reader_prompt("original") == READER_PROMPT


def test_settings_accept_exactly_the_registered_variants() -> None:
    assert sorted(READER_PROMPT_VARIANTS) == sorted(VARIANTS)
    for variant in VARIANTS:
        assert Settings(reader_prompt_variant=variant).reader_prompt_variant == variant
    with pytest.raises(ValidationError):
        Settings(reader_prompt_variant="default")


@pytest.mark.parametrize(
    ("variant", "addendum"),
    [
        ("temporal-v1", TEMPORAL_READER_ADDENDUM),
        ("temporal-v2", TEMPORAL_READER_ADDENDUM_V2),
        ("temporal-v3", TEMPORAL_READER_ADDENDUM_V3),
        ("temporal-v4", TEMPORAL_READER_ADDENDUM_V4),
    ],
)
def test_temporal_variants_only_append_their_addendum(variant: str, addendum: str) -> None:
    assert reader_prompt(variant) == READER_PROMPT + addendum


@pytest.mark.parametrize("variant", VARIANTS)
def test_reader_messages_use_the_configured_variant(variant: str) -> None:
    settings = Settings(reader_prompt_variant=variant)
    evidence = Evidence(text="memory", citations=("a",))
    messages = build_reader_messages(_query(), evidence, settings)
    assert messages[0] == {"role": "system", "content": reader_prompt(variant)}
    original = build_reader_messages(_query(), evidence, Settings(reader_prompt_variant="original"))
    assert messages[1] == original[1]


def test_crop_clause_is_appended_after_the_variant(tmp_path: Path) -> None:
    path = tmp_path / "source.png"
    Image.new("RGB", (1200, 600), "red").save(path)
    settings = Settings(image_max_edge=512)
    evidence = Evidence(text="memory", images=(media_ref(path, "source"),), citations=("source",))
    crops = prepare_crops(evidence.images, settings)
    assert crops
    client = CaptureClient(settings)
    policy = SimpleNamespace(crops=crops, added_image_urls=frozenset(), text_audit={})
    DetailAnswerGenerator(client, policy).answer(_query(), evidence)
    assert client.requests[0][0]["content"].startswith(reader_prompt())
    plain = CaptureClient(settings)
    OpenAIAnswerGenerator(plain).answer(_query(), evidence)
    assert plain.requests[0][0]["content"] == reader_prompt()


def test_v4_scopes_the_refusal_and_date_rules() -> None:
    prompt = reader_prompt("temporal-v4")
    assert "Only when no memory mentions the asked thing at all" in prompt
    assert "do not answer UNKNOWN just because the duration itself is not written" in prompt
    assert "at first, later, recently, now" not in prompt
