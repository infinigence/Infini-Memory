"""Deterministic BM25 over an already visibility-filtered view."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

from multimodal_memory.models import MemoryUnit, SearchHit


class BM25Index:
    """No future records contribute document counts, IDF or average length."""

    def __init__(self, units: Sequence[MemoryUnit]) -> None:
        self.units = tuple(units)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths = []
        for index, unit in enumerate(units):
            image_text = (
                (unit.image.id + " " + unit.image.caption) if unit.image else ""
            )
            # Image units index their source turn; retrieval keys index the key itself.
            body = (
                unit.observation.text
                if unit.image and unit.kind == "source"
                else unit.text
            )
            counts = Counter(self.tokenize(body + " " + image_text))
            self.lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings[term].append((index, count))
        self.average = sum(self.lengths) / max(1, len(units)) or 1
        self.normalizers = [
            1.2 * (0.25 + 0.75 * length / self.average) for length in self.lengths
        ]

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Preserve identifiers and individual CJK characters."""
        return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", text.casefold())

    def search(self, text: str, limit: int) -> list[SearchHit]:
        """Return stable rankings of genuine lexical matches."""
        scores: dict[int, float] = defaultdict(float)
        for term in sorted(set(self.tokenize(text))):
            postings = self.postings.get(term, ())
            idf = math.log(
                1 + (len(self.units) - len(postings) + 0.5) / (len(postings) + 0.5)
            )
            for index, frequency in postings:
                scores[index] += (
                    idf
                    * frequency
                    * 2.2
                    / (frequency + self.normalizers[index])
                )
        ordered = sorted(scores, key=lambda i: (-scores[i], self.units[i].id))[:limit]
        return [
            SearchHit(
                unit=self.units[i],
                score=scores[i],
                channels={"lexical": {"rank": float(rank), "score": scores[i]}},
            )
            for rank, i in enumerate(ordered, 1)
        ]
