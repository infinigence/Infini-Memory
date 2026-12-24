"""Replaceable reciprocal-rank fusion with source diversity."""

from collections import Counter
from collections.abc import Sequence

from multimodal_memory.models import SearchHit
from multimodal_memory.runtime.config import Settings


class ReciprocalRankFusion:
    """Each unit contributes at most once per channel, on ranking scales."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def merge(
        self, vector: Sequence[SearchHit], lexical: Sequence[SearchHit]
    ) -> list[SearchHit]:
        """Merge by unit identity, then constrain duplicate observations."""
        found: dict[str, tuple[SearchHit, dict[str, dict[str, float]], float]] = {}
        for hits in (vector, lexical):
            for hit in hits:
                previous = found.get(hit.unit.id)
                if previous is not None and previous[0].unit != hit.unit:
                    raise ValueError("Conflicting fusion unit identity")
                channels = dict(previous[1]) if previous else {}
                for channel, data in hit.channels.items():
                    if (
                        channel not in channels
                        or data["rank"] < channels[channel]["rank"]
                    ):
                        channels[channel] = data
                score = sum(
                    (
                        self.settings.vector_weight
                        if channel == "vector"
                        else self.settings.lexical_weight
                    )
                    / (self.settings.rrf_constant + data["rank"])
                    for channel, data in channels.items()
                )
                found[hit.unit.id] = (hit, channels, score)
        counts: Counter[str] = Counter()
        result = []
        for hit, channels, score in sorted(found.values(), key=lambda entry: (-entry[2], entry[0].unit.id)):
            parent = hit.unit.observation.id
            if counts[parent] >= self.settings.per_observation:
                continue
            counts[parent] += 1
            result.append(hit.model_copy(update={"score": score, "channels": channels}))
            if len(result) >= self.settings.final_limit:
                break
        return result
