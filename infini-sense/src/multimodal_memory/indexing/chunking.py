"""Deterministic text/image units that retain their original source."""

import hashlib
from collections.abc import Mapping, Sequence

from multimodal_memory.models import MemoryUnit, Observation
from multimodal_memory.runtime.config import Settings


def chunk_observations(
    observations: Sequence[Observation],
    settings: Settings,
    keys: Mapping[str, str] | None = None,
) -> tuple[MemoryUnit, ...]:
    """Split long text at natural boundaries; one image per visual unit.

    ``keys`` maps image content hashes to derived retrieval keys. Each keyed image
    gains one extra text unit that points back to it; all original units and their
    identities are unchanged.
    """
    units = []
    for observation in observations:
        prefix = f"{observation.speaker} date={observation.timestamp}\n"
        chunks = []
        text = observation.text.strip()
        while text:
            end = min(len(text), settings.chunk_characters)
            if end < len(text):
                boundary = max(text.rfind("\n", 0, end), text.rfind(" ", 0, end))
                if boundary > end // 2:
                    end = boundary
            chunks.append(prefix + text[:end])
            text = text[end:].lstrip()
        parts = (
            [(value, None) for value in chunks]
            if not observation.media or len(chunks) > 1
            else []
        )
        for image in observation.media:
            linked = (
                (prefix + observation.text)[: settings.image_text_characters]
                if settings.image_mode == "image_text"
                else ""
            )
            parts.append((linked, image))
        for index, (value, image) in enumerate(parts):
            identity = f"{observation.corpus_id}/{observation.sample_id}/{observation.id}/{index}"
            units.append(
                MemoryUnit(
                    id=hashlib.sha256(identity.encode()).hexdigest(),
                    observation=observation,
                    text=value,
                    image=image,
                )
            )
    # Keep original visual unit identities stable. A short image-linked message
    # also needs a text-only representation for queries without a source image.
    has_text = {unit.observation.id for unit in units if unit.image is None}
    for observation in observations:
        if (
            observation.media
            and observation.text.strip()
            and observation.id not in has_text
        ):
            identity = (
                f"{observation.corpus_id}/{observation.sample_id}/{observation.id}"
                "/independent-original-text-v1"
            )
            units.append(
                MemoryUnit(
                    id=hashlib.sha256(identity.encode()).hexdigest(),
                    observation=observation,
                    text=(
                        f"{observation.speaker} date={observation.timestamp}\n"
                        + observation.text.strip()
                    ),
                )
            )
            has_text.add(observation.id)
    for observation in observations if keys else ():
        prefix = f"{observation.speaker} date={observation.timestamp}\n"
        for index, image in enumerate(observation.media):
            key = keys.get(image.sha256, "")
            if not key:
                continue
            identity = (
                f"{observation.corpus_id}/{observation.sample_id}/{observation.id}"
                f"/retrieval-key-v1/{index}"
            )
            units.append(
                MemoryUnit(
                    id=hashlib.sha256(identity.encode()).hexdigest(),
                    observation=observation,
                    text=prefix + key,
                    image=image,
                    kind="retrieval_key",
                )
            )
    return tuple(units)
