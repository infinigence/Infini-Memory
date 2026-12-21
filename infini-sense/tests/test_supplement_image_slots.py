"""Reserved image slots keep session image supplementation running at the image cap."""

from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.evidence import BudgetedEvidence
from multimodal_memory.models import MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.config import Settings
from multimodal_memory.supplement import VisualSupplement

QUERY = MemoryQuery(text="Which screen?", scope=MemoryScope(corpus_id="c", sample_id="s"))


def unit(path: Path, key: str, session: str, sequence: int) -> MemoryUnit:
    image_path = path / f"{key}.png"
    Image.new("RGB", (24, 24), (sequence * 9 % 255, len(key) * 30, 90)).save(image_path)
    image = media_ref(image_path, key)
    source = Observation(id=key, corpus_id="c", sample_id="s", session_id=session,
                         sequence=sequence, text=f"Screen {key}", media=(image,))
    return MemoryUnit(id=key, observation=source, image=image)


class PreferExtras:
    """Score the unretrieved session images above the retrieved ones."""

    def rerank(self, query: MemoryQuery, pool: list[SearchHit]) -> list[SearchHit]:
        return [h.model_copy(update={"score": float(h.unit.observation.id.startswith("extra"))})
                for h in pool]


def setup(tmp_path: Path) -> tuple[list[SearchHit], list[MemoryUnit]]:
    hits = [unit(tmp_path, f"hit{i}", f"s{i}", i) for i in range(5)]
    extras = [unit(tmp_path, "extra0", "s0", 10), unit(tmp_path, "extra1", "s1", 11)]
    return [SearchHit(unit=u, score=1) for u in hits], hits + extras


def run(tmp_path: Path, slots: int) -> list[str]:
    hits, units = setup(tmp_path)
    settings = Settings(root=tmp_path, max_images=4, image_token_estimate=1024,
                        supplement_image_slots=slots)
    policy = VisualSupplement(settings, SimpleNamespace(units=lambda _: units), PreferExtras())
    return [image.id for image in policy.assemble(QUERY, hits).images]


def test_without_reserved_slots_base_fills_the_cap_and_supplement_is_skipped(tmp_path: Path) -> None:
    assert run(tmp_path, 0) == ["hit0", "hit1", "hit2", "hit3"]


def test_reserved_slots_let_reranked_session_images_in(tmp_path: Path) -> None:
    assert run(tmp_path, 2) == ["hit0", "hit1", "extra0", "extra1"]


def test_plain_assembly_ignores_the_reservation(tmp_path: Path) -> None:
    hits, _ = setup(tmp_path)
    settings = Settings(root=tmp_path, max_images=4, image_token_estimate=1024,
                        supplement_image_slots=2)
    images = BudgetedEvidence(settings).assemble(QUERY, hits).images
    assert [image.id for image in images] == ["hit0", "hit1", "hit2", "hit3"]
