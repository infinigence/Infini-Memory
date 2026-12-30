"""Same-budget control: a plain-fact side channel.

The facts are exactly what the store's extractor wrote, read back from a store build run's
per-window audit files (no API calls, so extraction is identical), and flattened to dated
sentences: no alignment across windows or sessions, no subject/kind/time-span/entity fields, no
grouping and no counting. At read time the same question parse, the same person scope (here: the
person's name in the fact text), the same per-entry yes/maybe/no selection, the same view size and
the same quoting of original turns are used, so the read budget matches the store's. The only
difference left is the store itself: alignment, structured fields, code-resolved dates, grouping
and counting.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .locomo import Conversation
from .reader import ReadPath, _clip, compact_text


def entity_text(e: dict) -> str:
    """An extracted entity flattened to one sentence (the same content, no structure)."""
    text = e["name"]
    if e.get("aliases"):
        text += f" (also called {', '.join(e['aliases'])})"
    text += f": {e.get('description') or e.get('type') or 'mentioned'}".rstrip()
    if not text.endswith("."):
        text += "."
    owner = e.get("owner")
    if owner and not re.search(r"\b" + re.escape(owner) + r"\b", text, re.I):
        text += f" Belongs to {owner}."
    if int(e.get("count") or 1) > 1:
        text += f" Count: {int(e['count'])}."
    if e.get("status") == "acquired":
        text += " Newly acquired."
    elif e.get("status") == "lost":
        text += " Lost, sold or ended."
    return text


def load_plain_facts(build_dir: str | Path, conv: Conversation, allow_partial: bool = False) -> list[dict[str, Any]]:
    """Every record and entity the extractor wrote for this conversation, in session order."""
    facts: list[dict[str, Any]] = []
    for s in conv.sessions:
        p = Path(build_dir) / "store" / conv.sample_id / "sessions" / f"session_{s.index:02d}.json"
        if not p.exists():
            if allow_partial:
                continue
            raise FileNotFoundError(f"no extraction audit for {conv.sample_id} session {s.index}: {p}")
        audit = json.loads(p.read_text(encoding="utf-8"))
        windows = audit.get("windows") or [{"extraction": audit.get("extraction") or {"records": [], "entities": []}}]
        for w in windows:
            ext = w["extraction"]
            ent_turns: dict[str, list[str]] = {}
            for r in ext.get("records", []):
                for ref in r.get("entities", []):
                    lst = ent_turns.setdefault(ref, [])
                    lst.extend(t for t in r.get("turns", []) if t not in lst)
            for r in ext.get("records", []):
                # the subject is kept for the compact selection lines only
                facts.append({"session": s.index, "date": s.date.isoformat(), "text": r["what"],
                              "turns": list(r.get("turns", [])), "source": "record", "subject": r.get("subject", "")})
            for e in ext.get("entities", []):
                facts.append({"session": s.index, "date": s.date.isoformat(), "text": entity_text(e),
                              "turns": ent_turns.get(e["ref"], []), "source": "entity"})
    for i, f in enumerate(facts, 1):
        f["id"] = f"F{i}"
    return facts


class PlainFactReader(ReadPath):
    """Reads the plain fact list with the store reader's own parse and selection steps."""

    def __init__(self, client, conv: Conversation, facts: list[dict[str, Any]], **kw):
        super().__init__(client, conv, None, **kw)
        self.facts = facts
        self.by_id = {f["id"]: f for f in facts}

    def all_turns(self) -> set[str]:
        return {t for f in self.facts for t in f["turns"]}

    @staticmethod
    def fact_line(f: dict) -> str:
        return f"{f['id']} [told {f['date']}] {f['text']}"

    @staticmethod
    def compact_fact_line(f: dict) -> str:
        """The line of the compact profile, as for store records (numbered per batch, no id)."""
        if f["source"] == "record":
            return f"[told {f['date']}] {compact_text(f['text'], f.get('subject', ''))}"
        return f"[told {f['date']}] {f['text']}"

    def plain_scope(self, parsed: dict) -> list[dict]:
        facts = self.facts
        if parsed["people"]:
            pats = [re.compile(r"\b" + re.escape(p) + r"\b", re.I) for p in parsed["people"]]
            hit = [f for f in facts if any(p.search(f["text"]) for p in pats)]
            if hit:  # names not found at all: fall back to every fact
                facts = hit
        return facts

    def render_plain(self, question: str, parsed: dict, selected: dict[str, dict]) -> tuple[str, list[str]]:
        conv = self.conv
        compact = self.view_format in ("compact", "flat")  # the notes view is flat either way
        used: list[str] = []
        budget = [self.max_view_entries]

        def order(i: str) -> tuple:
            return (self.by_id[i]["date"], int(i[1:]))

        def quote(t: str) -> str:
            turn, sess = conv.turn_index[t]
            return f"    {t} ({sess.date.isoformat()}) {turn.speaker}: \"{_clip(turn.render(), 300)}\""

        def entry(i: str, quotes: int) -> list[str]:
            if budget[0] <= 0:
                return []
            budget[0] -= 1
            f = self.by_id[i]
            if compact:  # each turn is quoted at most once in the view
                lines = [f"- [told {f['date']}] {f['text']}"]
                for t in [t for t in f["turns"] if t in conv.turn_index and t not in used][:quotes]:
                    lines.append(quote(t))
                    used.append(t)
                return lines
            lines = [f"- [told in session {f['session']} on {f['date']}] {f['text']}"]
            for t in f["turns"][:quotes]:
                if t in conv.turn_index:
                    lines.append(quote(t))
                    if t not in used:
                        used.append(t)
            return lines

        interp = parsed["qtype"] + (f", counting {parsed['count_unit']}" if parsed["count_unit"] else "") + \
            (", current only" if parsed["current_only"] else "") + (", plans included" if parsed["include_plans"] else "")
        out = [f"Memory notes for: {question}", f"Interpretation: {interp} - {parsed['focus'] or question}"]
        if parsed["time_start"] or parsed["time_end"]:
            out.append(f"Time restriction: {parsed['time_start'] or '...'} to {parsed['time_end'] or '...'}")
        if not selected:
            out.append("No matching notes were found.")
            return "\n".join(out), used
        yes = sorted((i for i in selected if selected[i].get("verdict", "yes") == "yes"), key=order)
        maybe = sorted((i for i in selected if selected[i].get("verdict") == "maybe"), key=order)
        out.append(f"Relevant notes, oldest first ({len(yes)}):")
        for i in yes:
            out += entry(i, self.quotes_per_entry)
        if maybe:
            out.append("Possibly relevant (judged uncertain; include only if the "
                       + ("context supports it):" if compact else "quoted lines support it):"))
            for i in maybe:
                out += entry(i, self.quotes_maybe)
        if budget[0] <= 0:
            out.append("(notes truncated: more matching notes exist)")
        return "\n".join(out), used

    def augment(self, question: str) -> dict[str, Any]:
        parsed = self.parse(question)
        scope = self.plain_scope(parsed)
        line = self.compact_fact_line if self.line_format == "compact" else self.fact_line
        lines = [(f["id"], line(f)) for f in scope]
        info: dict[str, Any] = {}
        selected = self.select_lines(question, parsed, lines, info) if lines else {}
        view, turns = self.render_plain(question, parsed, selected)
        selected_turns: list[str] = []
        for i in selected:
            selected_turns.extend(t for t in self.by_id[i]["turns"] if t not in selected_turns)
        return {"parsed": parsed, "scope_entities": 0, "scope_records": len(scope), "select_info": info,
                "selected": list(selected.values()), "groups": [], "result": {"type": "plain_facts"},
                "view": view, "view_turns": turns, "selected_turns": selected_turns}
