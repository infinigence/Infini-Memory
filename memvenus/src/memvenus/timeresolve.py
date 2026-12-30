"""Rule-based resolution of relative time expressions against a session date.

Date arithmetic is done in code rather than by the model. `resolve` returns None for
expressions it does not cover; the caller then falls back to the model's own estimate.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import asdict, dataclass
from datetime import date, timedelta

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
MONTH_RE = ("(january|february|march|april|may|june|july|august|september|october|november|december|"
            "jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)")
WEEKDAY_RE = "(monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
FUZZY = {"a few": (2, 5), "few": (2, 5), "a couple of": (2, 3), "a couple": (2, 3),
         "couple of": (2, 3), "several": (3, 7)}
QTY_RE = r"(\d+|an|a|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a few|few|a couple of|a couple|couple of|several)"
SEASONS = {"spring": (3, 5), "summer": (6, 8), "fall": (9, 11), "autumn": (9, 11), "winter": (12, 2)}


@dataclass
class Span:
    start: str | None          # ISO date or None (open)
    end: str | None            # ISO date or None (open)
    precision: str             # day | weekend | week | month | season | year | range | before | after | model
    expr: str = ""
    source: str = "rule"       # rule | model | session

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Span | None":
        return cls(**d) if d else None


def month_num(name: str) -> int:
    name = name.lower()
    if name in MONTHS:
        return MONTHS.index(name) + 1
    if name == "sept":
        return 9
    return [m[:3] for m in MONTHS].index(name[:3]) + 1


def _month_bounds(y: int, m: int) -> tuple[date, date]:
    return date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])


def _shift_month(y: int, m: int, k: int) -> tuple[int, int]:
    idx = y * 12 + (m - 1) + k
    return idx // 12, idx % 12 + 1


def _week_start(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _prev_weekend(ref: date) -> tuple[date, date]:
    wd = ref.weekday()
    sat = ref - timedelta(days=(wd - 5 + 7) if wd >= 5 else (wd + 2))
    return sat, sat + timedelta(days=1)


def _this_weekend(ref: date) -> tuple[date, date]:
    wd = ref.weekday()
    sat = ref - timedelta(days=wd - 5) if wd >= 5 else ref + timedelta(days=5 - wd)
    return sat, sat + timedelta(days=1)


def _last_weekday(ref: date, target: int) -> date:
    return ref - timedelta(days=(ref.weekday() - target) % 7 or 7)


def _next_weekday(ref: date, target: int) -> date:
    return ref + timedelta(days=(target - ref.weekday()) % 7 or 7)


def _season_bounds(name: str, year: int) -> tuple[date, date]:
    """Season of `year`; winter of `year` runs from December of year-1 to February of year."""
    a, b = SEASONS[name]
    if name == "winter":
        return date(year - 1, 12, 1), _month_bounds(year, 2)[1]
    return date(year, a, 1), _month_bounds(year, b)[1]


def _last_season(name: str, ref: date) -> tuple[date, date]:
    for y in range(ref.year + 1, ref.year - 3, -1):
        s, e = _season_bounds(name, y)
        if e < ref:
            return s, e
    raise ValueError(name)


def _qty(tok: str) -> tuple[int, int]:
    tok = tok.strip()
    if tok in FUZZY:
        return FUZZY[tok]
    n = int(tok) if tok.isdigit() else NUMBER_WORDS[tok]
    return n, n


def resolve(expr: str, ref: date, future: bool = False) -> Span | None:
    """Resolve a time expression said on `ref`; `future` marks plans (affects ambiguous forms)."""
    if not expr or not str(expr).strip():
        return None
    e = re.sub(r"[^a-z0-9\s'-]", " ", str(expr).lower())
    e = re.sub(r"\s+", " ", e).strip()

    def day(d: date, p: str = "day") -> Span:
        return Span(d.isoformat(), d.isoformat(), p, expr, "rule")

    def rng(a: date, b: date, p: str) -> Span:
        if b < a:
            a, b = b, a
        return Span(a.isoformat(), b.isoformat(), p, expr, "rule")

    try:
        # ---- absolute dates -----------------------------------------------------
        m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)? (?:of )?{MONTH_RE} (\d{{4}})\b", e)
        if m:
            return day(date(int(m.group(3)), month_num(m.group(2)), int(m.group(1))))
        m = re.search(rf"\b{MONTH_RE} (\d{{1,2}})(?:st|nd|rd|th)? (\d{{4}})\b", e)
        if m:
            return day(date(int(m.group(3)), month_num(m.group(1)), int(m.group(2))))
        m = re.search(rf"\b{MONTH_RE} (?:of )?(\d{{4}})\b", e)
        if m:
            a, b = _month_bounds(int(m.group(2)), month_num(m.group(1)))
            return rng(a, b, "month")
        m = re.search(r"\b(spring|summer|fall|autumn|winter) (?:of )?((?:19|20)\d{2})\b", e)
        if m:
            a, b = _season_bounds(m.group(1), int(m.group(2)))
            return rng(a, b, "season")
        m = re.search(r"\b((?:19|20)\d{2})\b", e)
        if m:
            y = int(m.group(1))
            return rng(date(y, 1, 1), date(y, 12, 31), "year")

        # ---- days ---------------------------------------------------------------
        if re.search(r"\bday before yesterday\b", e):
            return day(ref - timedelta(days=2))
        if re.search(r"\b(yesterday|last night)\b", e):
            return day(ref - timedelta(days=1))
        if re.search(r"\bday after tomorrow\b", e):
            return day(ref + timedelta(days=2))
        if re.search(r"\btomorrow\b", e):
            return day(ref + timedelta(days=1))
        if re.search(r"\b(today|tonight|this morning|this afternoon|this evening|earlier today|just now|right now)\b", e):
            return day(ref)

        # ---- "N units ago" / "in N units" / "the past few units" ----------------
        m = re.search(rf"\b{QTY_RE} (day|week|month|year)s? ago\b", e)
        if m:
            lo, hi = _qty(m.group(1))
            return _offset(m.group(2), -hi, -lo, ref, expr)
        m = re.search(rf"\bin {QTY_RE} (day|week|month|year)s?\b", e)
        if m and (future or "ago" not in e):
            lo, hi = _qty(m.group(1))
            return _offset(m.group(2), lo, hi, ref, expr)
        m = re.search(r"\b(?:the )?(?:last|past) (few|couple of|several) (day|week|month|year)s\b", e)
        if m:
            lo, hi = _qty(m.group(1))
            sp = _offset(m.group(2), -hi, -1, ref, expr)
            return Span(sp.start, ref.isoformat(), "range", expr, "rule")
        if re.search(r"\bthe other day\b", e):
            return rng(ref - timedelta(days=7), ref - timedelta(days=1), "range")

        # ---- weekends and weeks -------------------------------------------------
        if re.search(r"\b(last|this past|past) weekend\b", e):
            return rng(*_prev_weekend(ref), "weekend")
        if re.search(r"\bover the weekend\b", e):
            return rng(*(_this_weekend(ref) if future else _prev_weekend(ref)), "weekend")
        if re.search(r"\bnext weekend\b", e):
            a, b = _this_weekend(ref)
            return rng(a + timedelta(days=7), b + timedelta(days=7), "weekend")
        if re.search(r"\bthis weekend\b", e):
            if not future and ref.weekday() <= 1:
                return rng(*_prev_weekend(ref), "weekend")
            return rng(*_this_weekend(ref), "weekend")
        if re.search(r"\b(last|the previous) week\b", e):
            ws = _week_start(ref)
            return rng(ws - timedelta(days=7), ws - timedelta(days=1), "week")
        if re.search(r"\b(this past|past) week\b", e):
            return rng(ref - timedelta(days=7), ref, "range")
        if re.search(r"\b(earlier this week|this week)\b", e):
            ws = _week_start(ref)
            return rng(ws, ws + timedelta(days=6) if future else ref, "week")
        if re.search(r"\bnext week\b", e):
            ws = _week_start(ref) + timedelta(days=7)
            return rng(ws, ws + timedelta(days=6), "week")

        # ---- months and years ---------------------------------------------------
        if re.search(r"\b(last|the previous|this past|past) month\b", e):
            return rng(*_month_bounds(*_shift_month(ref.year, ref.month, -1)), "month")
        if re.search(r"\b(earlier this month|this month)\b", e):
            a, b = _month_bounds(ref.year, ref.month)
            return rng(a, b if future else ref, "month")
        if re.search(r"\bnext month\b", e):
            return rng(*_month_bounds(*_shift_month(ref.year, ref.month, 1)), "month")
        if re.search(r"\b(last|the previous|this past|past) year\b", e):
            return rng(date(ref.year - 1, 1, 1), date(ref.year - 1, 12, 31), "year")
        if re.search(r"\b(earlier this year|this year)\b", e):
            return rng(date(ref.year, 1, 1), date(ref.year, 12, 31) if future else ref, "year")
        if re.search(r"\bnext year\b", e):
            return rng(date(ref.year + 1, 1, 1), date(ref.year + 1, 12, 31), "year")

        # ---- weekdays -----------------------------------------------------------
        m = re.search(rf"\blast {WEEKDAY_RE}\b", e)
        if m:
            return day(_last_weekday(ref, WEEKDAYS.index(m.group(1))))
        m = re.search(rf"\bnext {WEEKDAY_RE}\b", e)
        if m:
            return day(_next_weekday(ref, WEEKDAYS.index(m.group(1))))
        m = re.search(rf"\b(?:this|on|that)? ?{WEEKDAY_RE}\b(?!s)", e)
        if m and "every" not in e:
            wd = WEEKDAYS.index(m.group(1))
            if wd == ref.weekday() and re.search(rf"\bthis {WEEKDAY_RE}\b", e):
                return day(ref)
            return day(_next_weekday(ref, wd) if future else _last_weekday(ref, wd))

        # ---- seasons ------------------------------------------------------------
        m = re.search(r"\b(last|this past|past) (spring|summer|fall|autumn|winter)\b", e)
        if m:
            return rng(*_last_season(m.group(2), ref), "season")
        m = re.search(r"\bthis (spring|summer|fall|autumn|winter)\b", e)
        if m:
            name = m.group(1)
            year = ref.year + 1 if (name == "winter" and ref.month == 12) else ref.year
            return rng(*_season_bounds(name, year), "season")
        m = re.search(r"\bnext (spring|summer|fall|autumn|winter)\b", e)
        if m:
            name = m.group(1)
            for y in range(ref.year, ref.year + 3):
                a, b = _season_bounds(name, y)
                if a > ref:
                    return rng(a, b, "season")

        # ---- bare month names ("in May", "last March", "back in June") --------------
        m = re.search(rf"\b(in|during|last|this|back in|early|late|mid|since|until) {MONTH_RE}\b", e) \
            or re.fullmatch(MONTH_RE, e)
        if m:
            mon = month_num(m.group(m.lastindex))
            if future:
                y = ref.year if mon >= ref.month else ref.year + 1
            elif m.lastindex >= 2 and m.group(1) == "last":
                y = ref.year if mon < ref.month else ref.year - 1
            else:
                y = ref.year if mon <= ref.month else ref.year - 1
            return rng(*_month_bounds(y, mon), "month")

        # ---- vague recency ------------------------------------------------------
        if re.search(r"\b(recently|lately|not long ago|not too long ago|the past few days|these days)\b", e):
            return rng(ref - timedelta(days=30), ref, "range")
    except (ValueError, KeyError, IndexError):
        return None
    return None


def _offset(unit: str, lo: int, hi: int, ref: date, expr: str) -> Span:
    """Span for an offset of lo..hi units from ref (negative = past)."""
    if unit == "day":
        a, b = ref + timedelta(days=lo), ref + timedelta(days=hi)
        p = "day" if lo == hi else "range"
    elif unit == "week":
        a, b = ref + timedelta(days=7 * lo - 3), ref + timedelta(days=7 * hi + 3)
        p = "week" if lo == hi else "range"
    elif unit == "month":
        a = _month_bounds(*_shift_month(ref.year, ref.month, lo))[0]
        b = _month_bounds(*_shift_month(ref.year, ref.month, hi))[1]
        p = "month" if lo == hi else "range"
    else:
        a, b = date(ref.year + lo, 1, 1), date(ref.year + hi, 12, 31)
        p = "year" if lo == hi else "range"
    if b < a:
        a, b = b, a
    return Span(a.isoformat(), b.isoformat(), p, expr, "rule")


def parse_iso(s) -> date | None:
    if not s or not isinstance(s, str):
        return None
    m = re.fullmatch(r"\s*(\d{4})-(\d{1,2})-(\d{1,2})\s*", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = re.fullmatch(r"\s*(\d{4})-(\d{1,2})\s*", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), 1)
        except ValueError:
            return None
    return None


def model_span(start, end, expr: str = "") -> Span | None:
    """The model's own estimate, if it gave valid ISO dates."""
    a, b = parse_iso(start), parse_iso(end)
    if a is None and b is None:
        return None
    a = a or b
    b = b or a
    if b < a:
        a, b = b, a
    return Span(a.isoformat(), b.isoformat(), "model", expr, "model")


def overlap(a: dict | Span | None, b: dict | Span | None, slack_days: int = 1) -> bool | None:
    """True if the spans overlap, False if provably disjoint, None if it cannot be told."""
    if a is None or b is None:
        return None
    if isinstance(a, dict):
        a = Span.from_dict(a)
    if isinstance(b, dict):
        b = Span.from_dict(b)
    a0, a1, b0, b1 = parse_iso(a.start), parse_iso(a.end), parse_iso(b.start), parse_iso(b.end)
    if (a0 is None and a1 is None) or (b0 is None and b1 is None):
        return None
    slack = timedelta(days=slack_days)
    if a1 is not None and b0 is not None and a1 + slack < b0:
        return False
    if b1 is not None and a0 is not None and b1 + slack < a0:
        return False
    if None in (a0, a1, b0, b1):
        return None
    return True


def describe(span: dict | None) -> str:
    if not span:
        return "time unknown"
    s, e, p = span.get("start"), span.get("end"), span.get("precision")
    if p == "before" and e:
        return f"before {e}"
    if p == "after" and s:
        return f"from {s}"
    if s and e and s == e:
        return s
    if s and e:
        return f"{s}..{e}"
    return s or e or "time unknown"


def date_helper(ref: date) -> str:
    """Anchors shown to the extractor so its own estimates are easier to get right."""
    ws = _week_start(ref)
    pw = _prev_weekend(ref)
    tw = _this_weekend(ref)
    ly, lm = _shift_month(ref.year, ref.month, -1)
    nws = ws + timedelta(days=7)
    return (f"yesterday = {(ref - timedelta(days=1)).isoformat()}; "
            f"last weekend = {pw[0].isoformat()}..{pw[1].isoformat()}; "
            f"last week = {(ws - timedelta(days=7)).isoformat()}..{(ws - timedelta(days=1)).isoformat()}; "
            f"last month = {ly:04d}-{lm:02d}; last year = {ref.year - 1}; "
            f"this weekend = {tw[0].isoformat()}..{tw[1].isoformat()}; "
            f"next week = {nws.isoformat()}..{(nws + timedelta(days=6)).isoformat()}")
