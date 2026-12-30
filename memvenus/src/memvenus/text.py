"""Lightweight text utilities: tokenising, crude stemming, an IDF-weighted overlap index."""
from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = set("""
a an the and or but if of to in on at for with from by as is are was were be been being it its this that
these those he she they them his her their hers theirs you your yours i me my mine we us our ours who whom
which what when where why how all any both each few more most other some such no nor not only own same so
than too very can will just don should now also about into over after before again further then once here
there up down out off under has have had having do does did doing would could might must shall may get got
go went going really new some lot lots thing things time times one
""".split())


def stem(w: str) -> str:
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith(("sses", "xes", "zes", "ches", "shes")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiouls":
        w = w[:-1]
    return w


def tokens(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if w not in STOPWORDS and len(w) > 1]


def normalize_label(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    while words and words[0] in ("the", "a", "an"):
        words = words[1:]
    return " ".join(stem(w) for w in words)


class LexicalIndex:
    """IDF-weighted token overlap; good enough to rank alignment candidates."""

    def __init__(self) -> None:
        self.docs: dict[str, set[str]] = {}
        self.df: Counter[str] = Counter()

    def add(self, doc_id: str, text: str) -> None:
        toks = set(tokens(text))
        old = self.docs.get(doc_id)
        if old:
            self.df.subtract(old)
        self.docs[doc_id] = toks
        self.df.update(toks)

    def idf(self, tok: str) -> float:
        n = max(1, len(self.docs))
        return math.log(1.0 + n / (1.0 + self.df.get(tok, 0)))

    def score(self, query: str | list[str] | set[str], doc_id: str) -> float:
        q = set(tokens(query)) if isinstance(query, str) else set(query)
        return sum(self.idf(t) for t in q & self.docs.get(doc_id, set()))
