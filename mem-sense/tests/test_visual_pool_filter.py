"""Early session filtering preserves source checks and original image order."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.models import MemoryQuery, MemoryScope, MemoryUnit, Observation, SearchHit
from multimodal_memory.runtime.config import Settings
from multimodal_memory.supplement import VisualSupplement


def make_hit(path: Path, key: str, session: str, sequence: int) -> SearchHit:
    """Create distinct source images whose order is unrelated to their IDs."""
    image_path = path / f"{key}.png"
    Image.new("RGB", (24, 24), (sequence * 20, ord(key[0]), 60)).save(image_path)
    image = media_ref(image_path, key)
    source = Observation(
        id=key, corpus_id="c", sample_id="s", session_id=session,
        sequence=sequence, text=f"Original {key}", media=(image,),
    )
    return SearchHit(unit=MemoryUnit(id=key, observation=source, image=image), score=1)


QUERY = MemoryQuery(text="Which image?", scope=MemoryScope(corpus_id="c", sample_id="s"))


def test_filtered_pool_keeps_sequence_id_order_and_pixel_dedup(tmp_path: Path) -> None:
    first = make_hit(tmp_path, "anchor", "one", 0)
    second = make_hit(tmp_path, "second", "two", 1)
    later = make_hit(tmp_path, "later", "one", 3)
    earlier = make_hit(tmp_path, "earlier", "two", 3)
    unrelated = make_hit(tmp_path, "unrelated", "other", 2)
    repeated = earlier.unit.model_copy(update={"id": "repeated-unit"})
    units = (later.unit, unrelated.unit, first.unit, repeated, second.unit, earlier.unit)
    ranker = SimpleNamespace(rerank=Mock(side_effect=lambda query, pool: list(reversed(pool))))
    policy = VisualSupplement(Settings(), SimpleNamespace(units=lambda _: units), ranker)
    result = policy.assemble(QUERY, [first, second])
    pool = ranker.rerank.call_args.args[1]
    assert [hit.unit.observation.id for hit in pool] == ["earlier", "later"]
    assert [hit.unit.id for hit in pool] == ["0", "1"]
    assert result.images == (first.unit.image, second.unit.image, earlier.unit.image, later.unit.image)


@pytest.mark.parametrize("fault", ["scope", "conflict"])
def test_unretrieved_session_does_not_hide_invalid_source(tmp_path: Path, fault: str) -> None:
    hit = make_hit(tmp_path, "anchor", "one", 0)
    unrelated = make_hit(tmp_path, "unrelated", "other", 1).unit
    units = [hit.unit, unrelated]
    if fault == "scope":
        units[1] = unrelated.model_copy(update={
            "observation": unrelated.observation.model_copy(update={"sample_id": "different"}),
        })
    else:
        units.append(unrelated.model_copy(update={
            "observation": unrelated.observation.model_copy(update={"text": "Conflicting original"}),
        }))
    ranker = SimpleNamespace(rerank=Mock())
    policy = VisualSupplement(Settings(), SimpleNamespace(units=lambda _: units), ranker)
    with pytest.raises(ValueError, match="scope" if fault == "scope" else "Conflicting"):
        policy.assemble(QUERY, [hit])
    ranker.rerank.assert_not_called()
