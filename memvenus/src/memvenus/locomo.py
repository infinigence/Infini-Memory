"""LoCoMo loading: sessions in time order, turns with image descriptions, QA with evidence ids."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

LOCOMO10_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
CATEGORY_NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop", 5: "adversarial"}

_SESSION_KEY = re.compile(r"session_(\d+)")
_DATE = re.compile(r"^(\d{1,2}):(\d{2})\s*([ap]m)\s+on\s+(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})$", re.I)
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}
_DIA = re.compile(r"D(\d+):(\d+)")


def parse_session_datetime(raw: str) -> datetime:
    m = _DATE.match(raw.strip())
    if not m:
        raise ValueError(f"unrecognised session date: {raw!r}")
    hour, minute, ampm, day, month, year = m.groups()
    h = int(hour) % 12 + (12 if ampm.lower() == "pm" else 0)
    return datetime(int(year), _MONTHS[month.lower()], int(day), h, int(minute))


def normalize_dia_id(raw: str) -> str | None:
    m = re.fullmatch(r"\s*D?(\d+):(\d+)\s*", str(raw))
    return f"D{int(m.group(1))}:{int(m.group(2))}" if m else None


def evidence_ids(raw) -> list[str]:
    """All dialogue ids in an evidence list (some entries hold several ids, e.g. 'D8:6; D9:17')."""
    out: list[str] = []
    for e in raw or []:
        for a, b in _DIA.findall(str(e)):
            d = f"D{int(a)}:{int(b)}"
            if d not in out:
                out.append(d)
    return out


@dataclass
class Turn:
    dia_id: str
    speaker: str
    text: str
    caption: str | None = None

    def render(self) -> str:
        # Same construction as the LightMem baseline: text plus optional image description.
        return self.text if not self.caption else f"{self.text} (image description: {self.caption})"


@dataclass
class Session:
    index: int
    date_raw: str
    dt: datetime
    turns: list[Turn]

    @property
    def date(self) -> date:
        return self.dt.date()


@dataclass
class QA:
    sample_id: str
    qa_index: int
    question: str
    answer: str
    category: int
    evidence: list[str]
    answer_raw: object = None  # original JSON value (some answers are numbers); passed to the judge as is

    @property
    def key(self) -> str:
        return f"{self.sample_id}#{self.qa_index}"


@dataclass
class Conversation:
    sample_id: str
    speaker_a: str
    speaker_b: str
    sessions: list[Session]
    qa: list[QA]
    turn_index: dict[str, tuple[Turn, Session]] = field(default_factory=dict)

    def __post_init__(self):
        self.turn_index = {t.dia_id: (t, s) for s in self.sessions for t in s.turns}

    @property
    def speakers(self) -> list[str]:
        return [self.speaker_a, self.speaker_b]

    @property
    def last_date(self) -> date:
        return self.sessions[-1].date

    def session(self, index: int) -> Session:
        for s in self.sessions:
            if s.index == index:
                return s
        raise KeyError(index)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_locomo(path: str | Path, verify_hash: bool = True) -> list[Conversation]:
    path = Path(path)
    if verify_hash:
        digest = sha256_file(path)
        if digest != LOCOMO10_SHA256:
            raise ValueError(f"{path}: sha256 {digest} does not match LoCoMo10 ({LOCOMO10_SHA256})")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    convs: list[Conversation] = []
    for sample in data:
        c = sample["conversation"]
        numbers = []
        for k in c:
            m = _SESSION_KEY.fullmatch(k)
            if m:
                numbers.append(int(m.group(1)))
        sessions = []
        for n in sorted(numbers):
            raw = c[f"session_{n}_date_time"]
            turns = [Turn(t["dia_id"], t["speaker"], t.get("text", ""), t.get("blip_caption") or None)
                     for t in c[f"session_{n}"]]
            sessions.append(Session(n, raw, parse_session_datetime(raw), turns))
        sessions.sort(key=lambda s: (s.dt, s.index))
        qa = [QA(sample["sample_id"], i, q["question"],
                 str(q.get("answer", q.get("adversarial_answer", ""))),
                 int(q["category"]), evidence_ids(q.get("evidence")),
                 q.get("answer", q.get("adversarial_answer")))
              for i, q in enumerate(sample["qa"])]
        convs.append(Conversation(sample["sample_id"], c["speaker_a"], c["speaker_b"], sessions, qa))
    return convs
