"""Per-image token allowance is configurable; the default reproduces earlier runs."""

import pytest

from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.models import MediaRef, MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.config import Settings


def image_hits(count: int) -> list[SearchHit]:
    hits = []
    for index in range(count):
        image = MediaRef(id=f"img-{index}", path="/synthetic", sha256=f"{index:064x}",
                         byte_size=1, mime="image/jpeg")
        observation = Observation(corpus_id="c", sample_id="s", id=f"o{index}", session_id="s1",
                                  sequence=index, text="Here is a photo.", media=(image,))
        hits.append(SearchHit(unit=MemoryUnit(id=f"u{index}", observation=observation,
                                              text=observation.text, image=image), score=1))
    return hits


QUERY = MemoryQuery(text="Which photo?", scope=MemoryScope(corpus_id="c", sample_id="s"))


@pytest.fixture(autouse=True)
def tiny_media(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("multimodal_memory.evidence.encode_media", lambda *_: ("synthetic", 1))


def test_default_estimate_still_caps_base_assembly_at_seven_images() -> None:
    evidence = BudgetedEvidence(Settings()).assemble(QUERY, image_hits(12))
    assert len(evidence.images) == 7
    assert evidence.estimated_tokens == len(evidence.text) + 2048 * 7
    assert len(evidence.omitted_images) == 5


@pytest.mark.parametrize("estimate,max_images,expected", [
    (1024, 8, 8),     # the count cap binds once the estimate is realistic
    (1024, 12, 12),
    (1024, 20, 14),   # the token budget binds: text plus 1024 per image
    (2048, 12, 7),    # raising the count alone changes nothing
])
def test_estimate_and_count_limits_interact(estimate: int, max_images: int, expected: int) -> None:
    settings = Settings(image_token_estimate=estimate, max_images=max_images)
    evidence = BudgetedEvidence(settings).assemble(QUERY, image_hits(20))
    assert len(evidence.images) == expected
    assert evidence.estimated_tokens == len(evidence.text) + estimate * expected
    assert evidence.estimated_tokens <= settings.max_tokens
