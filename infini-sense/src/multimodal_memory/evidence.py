"""Original-source evidence, bounded images and explicit omission diagnostics."""

from collections.abc import Sequence

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.models import Evidence, MemoryQuery, SearchHit
from multimodal_memory.runtime.config import Settings


class BudgetedEvidence:
    """Render matching text before images; preserve role and time provenance."""

    # Image slots kept free for a later supplement step; plain assembly keeps none.
    reserved_image_slots: int = 0

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def assemble(self, query: MemoryQuery, hits: Sequence[SearchHit]) -> Evidence:
        """Deduplicate sources and pixels without expanding beyond query scope."""
        blocks = []
        citations = []
        images = []
        omitted = []
        image_sources: dict[str, str] = {}
        seen_images = {i.sha256 for i in query.images}
        seen_observations = set()
        characters = 0
        image_bytes = sum(
            encode_media(i, self.settings.image_max_edge, self.settings.image_bytes)[1]
            for i in query.images
        )
        image_count = len(query.images)
        per_image = self.settings.image_token_estimate
        truncated = False
        for hit in hits:
            source = hit.unit.observation
            if not query.scope.allows(source):
                raise ValueError("Evidence scope violation")
            if hit.unit.image is not None and hit.unit.image not in source.media:
                raise ValueError("Evidence image source violation")
            reference = source.id
            if reference not in seen_observations:
                block = f"[{reference}] role={source.speaker}; date={source.timestamp}; session={source.session_id}; sequence={source.sequence}\n{source.text}\n"
                # Conservative one token per character plus an image allowance.
                available = min(
                    self.settings.max_characters - characters,
                    self.settings.max_tokens - characters - per_image * image_count,
                )
                if len(block) > available:
                    marker = "\n[source text truncated]\n"
                    if available <= len(marker):
                        truncated = True
                        continue
                    block = block[: available - len(marker)] + marker
                    truncated = True
                blocks.append(block)
                characters += len(block)
                citations.append(reference)
                seen_observations.add(reference)
            image = hit.unit.image
            if image and image.sha256 not in seen_images:
                _, size = encode_media(
                    image, self.settings.image_max_edge, self.settings.image_bytes
                )
                if (
                    image_count >= self.settings.max_images - self.reserved_image_slots
                    or image_bytes + size > self.settings.max_image_bytes
                    or characters + per_image * (image_count + 1) > self.settings.max_tokens
                ):
                    omitted.append(image.id)
                    truncated = True
                    continue
                images.append(image)
                image_sources[image.id] = reference
                seen_images.add(image.sha256)
                image_count += 1
                image_bytes += size
        text = "\n".join(blocks)
        return Evidence(
            text=text,
            images=tuple(images),
            citations=tuple(citations),
            truncated=truncated,
            omitted_images=tuple(omitted),
            estimated_tokens=len(text) + per_image * image_count,
            image_sources=image_sources,
        )
