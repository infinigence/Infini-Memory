"""Read path: augment(question) -> a cross-session view (text) plus a structured trace.

parse (model) -> scope by person and time (code) -> select in batches (model)
-> group into distinct items (model, list / count-of-things only) -> aggregate (code) -> render (code)

The "compact" read profile does the same steps with fewer tokens: shorter entry lines packed into
batches by size, verdicts that list only the "yes" and "maybe" entries by their number in the
batch, grouping by label in code instead of a model call, and fewer quotes, each turn quoted once.
"""
from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .llm import TruncatedOutput, salvage_partial_json
from .locomo import Conversation
from .prompts import (GROUP_SYSTEM, KEV_QUESTION, KEV_STATE, PARSE_SYSTEM, SELECT_SYSTEM, SELECT_SYSTEM_COMPACT,
                      fill)
from .store import EntryStore
from .text import LexicalIndex, normalize_label, tokens
from .timeresolve import describe, overlap, parse_iso
from .writer import _id_num, _int, canon_person

QTYPES = ("list", "count", "other")

# Per-entry selection by the model (selector "llm") or by a local Kev server (selector "kev", see select_kev).
SELECTOR_DEFAULTS = {"selector": "llm", "kev_run": "", "kev_url": "", "kev_frac": 0.12, "kev_yes_share": 0.35,
                      "kev_min": 10}
# Where the entries the selector judges come from: "scope" (the people and time of the question, the method) or
# "similarity" (the cand_k entries of the whole store closest to the question, ranked in cand_file by
# tools/embed_candidates.py; the retrieve-then-filter control, E4). Runs from before this setting used "scope".
CANDIDATE_DEFAULTS = {"candidates": "scope", "cand_k": 0, "cand_file": ""}
# Reader settings by profile. "v0" is the reader behind the v0 results and the default everywhere.
READ_PROFILES: dict[str, dict[str, Any]] = {
    "v0": {"batch_size": 80, "batch_tokens": 0, "verdict_format": "full", "line_format": "full",
           "group_mode": "model", "view_format": "v0", "max_view_entries": 60, "quotes_per_entry": 3,
           "quotes_maybe": 1, "prefilter_k": 0, **SELECTOR_DEFAULTS, **CANDIDATE_DEFAULTS},
    "compact": {"batch_size": 150, "batch_tokens": 3200, "verdict_format": "compact", "line_format": "compact",
                "group_mode": "code", "view_format": "compact", "max_view_entries": 60, "quotes_per_entry": 2,
                "quotes_maybe": 1, "prefilter_k": 0, **SELECTOR_DEFAULTS, **CANDIDATE_DEFAULTS},
}
# compact with the flat view (adopted 2026-11-17): the same entries, neither grouped by item nor counted
READ_PROFILES["compact_flat"] = {**READ_PROFILES["compact"], "view_format": "flat"}
# compact with Kev-0.8B (v1.0) instead of the model's per-entry verdicts; everything else unchanged
READ_PROFILES["compact_kev"] = {**READ_PROFILES["compact"], "selector": "kev",
                                "kev_run": "jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f",
                                "kev_url": "http://127.0.0.1:8029"}
# the same, with the flat view: the same entries, neither grouped by item nor counted (and the notes header)
READ_PROFILES["compact_kev_flat"] = {**READ_PROFILES["compact_kev"], "view_format": "flat"}
READ_CHOICES = {"verdict_format": ("full", "compact"), "line_format": ("full", "compact"),
                "group_mode": ("model", "code"), "view_format": ("v0", "compact", "flat"), "selector": ("llm", "kev"),
                "candidates": ("scope", "similarity")}


def approx_tokens(text: str) -> int:
    return len(text) // 4 + 1


def prefilter(lines: list[tuple[str, str]], query: str, k: int) -> list[tuple[str, str]]:
    """The k lines with the most IDF-weighted word overlap with the query, in their original order.

    Off by default: on LoCoMo multi-hop it cost evidence recall at every k tried.
    """
    idx = LexicalIndex()
    for i, (_, text) in enumerate(lines):
        idx.add(str(i), text)
    q = tokens(query)
    ranked = sorted(range(len(lines)), key=lambda i: (-idx.score(q, str(i)), i))[:k]
    return [lines[i] for i in sorted(ranked)]


# ----------------------------------------------------------------------------- validation
def normalize_parse(obj: Any, conv: Conversation) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError("the top level must be a JSON object")
    qtype = str(obj.get("qtype") or "other").lower()
    qtype = qtype if qtype in QTYPES else "other"
    people: list[str] = []
    for p in obj.get("people") if isinstance(obj.get("people"), list) else []:
        n = canon_person(p, conv.speakers).strip()
        if n and n not in people:
            people.append(n)
    unit = obj.get("count_unit") if obj.get("count_unit") in ("occurrences", "things") else None
    if qtype == "count" and unit is None:
        unit = "occurrences"
    if qtype != "count":
        unit = None
    ts, te = parse_iso(obj.get("time_start")), parse_iso(obj.get("time_end"))
    return {"qtype": qtype, "people": people, "focus": str(obj.get("focus") or "").strip(),
            "count_unit": unit, "current_only": bool(obj.get("current_only")),
            "include_plans": bool(obj.get("include_plans")),
            "time_start": ts.isoformat() if ts else None, "time_end": te.isoformat() if te else None}


def normalize_selection(obj: Any, ids: set[str]) -> list[dict[str, Any]]:
    """Keep 'yes' and 'maybe' entries; require a verdict for (nearly) every id in the batch."""
    if not isinstance(obj, dict):
        raise ValueError('expected {"yes": [...], "maybe": [...], "no": [...]}')
    if "selected" in obj and not any(k in obj for k in ("yes", "maybe", "no")):
        obj = {"yes": obj.get("selected") or [], "no": [i for i in ids]}  # older format
    seen: set[str] = set()
    out = []
    for verdict in ("yes", "maybe"):
        items = obj.get(verdict) or []
        if not isinstance(items, list):
            raise ValueError(f"'{verdict}' must be a list")
        for s in items:
            if isinstance(s, str):
                s = {"id": s}
            if not isinstance(s, dict):
                continue
            sid = str(s.get("id") or "").strip()
            if sid in ids and sid not in seen:
                seen.add(sid)
                out.append({"id": sid, "label": str(s.get("label") or "").strip(),
                            "units": max(1, _int(s.get("units"), 1)), "verdict": verdict})
    no = obj.get("no") or []
    if isinstance(no, list):
        seen.update(str(x.get("id") if isinstance(x, dict) else x).strip() for x in no)
    missing = ids - seen
    if len(missing) > max(2, len(ids) // 10):
        raise ValueError(f"no verdict for {len(missing)} of {len(ids)} entries (e.g. {sorted(missing)[:5]}); "
                         "every id must appear in yes, maybe or no")
    return out


def normalize_compact_selection(obj: Any, ids: list[str], check_count: bool = True) -> list[dict[str, Any]]:
    """Compact verdicts: entries numbered 1..N in the batch (ids[k - 1] is entry k).

    {"yes": [[k, "label"] or [k, "label", units], ...], "maybe": [k, ...], "no": count}. The count of
    "no" must make the three add up to N (within 10%), as a check that the whole batch was read.
    """
    if not isinstance(obj, dict):
        raise ValueError('expected {"yes": [[number, "label"], ...], "maybe": [number, ...], "no": count}')
    n = len(ids)
    seen: set[int] = set()
    out, bad = [], 0
    for verdict in ("yes", "maybe"):
        items = obj.get(verdict) or []
        if not isinstance(items, list):
            raise ValueError(f"'{verdict}' must be a list")
        for it in items:
            label, units = "", 1
            if isinstance(it, dict):
                num, label, units = it.get("n", it.get("id")), it.get("label"), it.get("units", 1)
            elif isinstance(it, list) and it:
                num = it[0]
                label = it[1] if len(it) > 1 else ""
                units = it[2] if len(it) > 2 else 1
            else:
                num = it
            k = _int(num, 0)
            if not 1 <= k <= n:
                bad += 1
                continue
            if k not in seen:
                seen.add(k)
                out.append({"id": ids[k - 1], "label": str(label or "").strip(),
                            "units": max(1, _int(units, 1)), "verdict": verdict})
    tolerance = max(2, n // 10)
    if bad > tolerance:
        raise ValueError(f"{bad} entry numbers are outside 1-{n}")
    no = obj.get("no")
    n_no = len(no) if isinstance(no, list) else _int(no, -1)
    if check_count and (n_no < 0 or abs(len(seen) + n_no - n) > tolerance):
        raise ValueError(f'the batch has {n} entries, but yes and maybe list {len(seen)} and "no" is {no!r}; '
                         'judge every entry and give "no" as the number of the others')
    return out


def _default_units(sid: str, selected: dict, store: EntryStore) -> int:
    u = selected[sid].get("units", 1)
    if sid in store.entities:
        u = max(u, _int(store.entities[sid].get("count"), 1))
    return max(1, u)


def normalize_groups(obj: Any, selected: dict[str, dict], store: EntryStore) -> list[dict[str, Any]]:
    if not isinstance(obj, dict) or not isinstance(obj.get("groups"), list):
        raise ValueError('expected {"groups": [...]}')
    used: set[str] = set()
    groups: list[dict[str, Any]] = []
    for g in obj["groups"]:
        if not isinstance(g, dict):
            continue
        members = []
        for m in g.get("members") if isinstance(g.get("members"), list) else []:
            m = str(m).strip()
            if m in selected and m not in used and m not in members:
                members.append(m)
        if not members:
            continue
        used.update(members)
        units = _int(g.get("units"), 0)
        if units < 1:
            units = max(_default_units(m, selected, store) for m in members)
        label = str(g.get("label") or "").strip() or selected[members[0]]["label"] or members[0]
        groups.append({"label": label, "members": members, "units": units})
    for sid in selected:  # entries the model forgot: merge by label, else their own group
        if sid in used:
            continue
        key = normalize_label(selected[sid]["label"])
        target = next((g for g in groups if key and normalize_label(g["label"]) == key), None)
        if target:
            target["members"].append(sid)
        else:
            groups.append({"label": selected[sid]["label"] or sid, "members": [sid],
                           "units": _default_units(sid, selected, store)})
        used.add(sid)
    return groups


# ----------------------------------------------------------------------------- lines shown to the model
def entity_line(e: dict) -> str:
    al = f" (also called: {', '.join(e['aliases'])})" if e.get("aliases") else ""
    owner = f"; owner {e['owner']}" if e.get("owner") else ""
    life = []
    if e.get("acquired"):
        life.append(f"acquired {describe(e['acquired'].get('time'))}")
    if e.get("lost"):
        life.append(f"lost/ended in session {e['lost']['session']}")
    recs = f"; records {', '.join(e['records'][:8])}" if e.get("records") else ""
    sess = ",".join(str(s) for s in sorted({m["session"] for m in e["mentions"]}))
    return (f"{e['id']} [entity: {e['type']}{owner}] {e['name']}{al} - {e.get('description', '')}; "
            f"count {e.get('count', 1)}{('; ' + '; '.join(life)) if life else ''}{recs}; sessions {sess}")


def record_line(r: dict) -> str:
    others = ", ".join(f"{o['name']} ({o['role']})" for o in r.get("others", []))
    det = f" Later details: {' | '.join(r['details'][:3])}." if r.get("details") else ""
    ents = f" Entities: {', '.join(r['entities'])}." if r.get("entities") else ""
    maybe = f" Possibly the same occurrence as {r['maybe_same_as']}." if r.get("maybe_same_as") else ""
    sess = ",".join(str(s) for s in sorted({m["session"] for m in r["mentions"]}))
    return (f"{r['id']} [{r['kind']}; {describe(r.get('time'))}; sessions {sess}] {r['subject']}: {r['what']} "
            f"Item: {r.get('item', '')}.{(' Others: ' + others + '.') if others else ''}{ents}{det}{maybe}")


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def compact_text(what: str, subject: str = "") -> str:
    """An entry's sentence, prefixed by its subject only if the sentence does not name it. (The item
    is left out: in 65% of the v0 records it was a paraphrase of the sentence, ~20% of the line.)"""
    what = " ".join(str(what or "").split())
    subject = " ".join(str(subject or "").split())
    return what if not subject or subject.lower() in what.lower() else f"{subject}: {what}"


# Compact lines start with this prefix; in a batch it is printed once per run of equal dates.
TOLD = re.compile(r"^\[told (\d{4}-\d{2}-\d{2})\] ")


def numbered_batch(batch: list[tuple[str, str]]) -> str:
    """Entries numbered 1..N, with the told date as a header whenever it changes."""
    out, date = [f"Entries 1-{len(batch)}:"], None
    for k, (_, text) in enumerate(batch, 1):
        m = TOLD.match(text)
        if m:
            if m.group(1) != date:
                date = m.group(1)
                out.append(f"Told {date}:")
            text = text[m.end():]
        out.append(f"{k}. {text}")
    return "\n".join(out)


def compact_record_line(r: dict) -> str:
    line = f"[told {r['first_date']}] {compact_text(r['what'], r['subject'])}"
    if r.get("details"):
        line += " Later: " + _clip(" | ".join(r["details"][:2]), 160)
    return line


def compact_entity_line(e: dict) -> str:
    text = e["name"] + (f" (also called {', '.join(e['aliases'])})" if e.get("aliases") else "")
    text += f": {e.get('description') or e['type']}".rstrip()
    if not text.endswith("."):
        text += "."
    owner = e.get("owner")
    if owner and not re.search(r"\b" + re.escape(owner) + r"\b", text, re.I):
        text += f" Belongs to {owner}."
    if _int(e.get("count"), 1) > 1:
        text += f" Count: {_int(e['count'], 1)}."
    if e.get("lost"):
        text += " Lost, sold or ended."
    return f"[told {e['first_date']}] {text}"


# ----------------------------------------------------------------------------- reader
class ReadPath:
    def __init__(self, client, conv: Conversation, store: EntryStore, *, batch_size: int = 80,
                 max_view_entries: int = 60, quotes_per_entry: int = 3, batch_workers: int = 3,
                 batch_tokens: int = 0, verdict_format: str = "full", line_format: str = "full",
                 group_mode: str = "model", view_format: str = "v0", quotes_maybe: int = 1, prefilter_k: int = 0,
                 selector: str = "llm", kev_run: str = "", kev_url: str = "", kev_frac: float = 0.12,
                 kev_yes_share: float = 0.35, kev_min: int = 10, kev_client=None, candidates: str = "scope",
                 cand_k: int = 0, cand_file: str = "", cand_lists: dict[str, list[str]] | None = None):
        """Defaults are the "v0" profile; see READ_PROFILES for "compact" and "compact_kev"."""
        for name, value in (("verdict_format", verdict_format), ("line_format", line_format),
                            ("group_mode", group_mode), ("view_format", view_format), ("selector", selector),
                            ("candidates", candidates)):
            if value not in READ_CHOICES[name]:
                raise ValueError(f"{name} must be one of {READ_CHOICES[name]}, not {value!r}")
        self.client = client
        self.conv = conv
        self.store = store
        self.batch_size = batch_size
        self.batch_workers = batch_workers
        self.max_group_entries = 120
        self.max_view_entries = max_view_entries
        self.quotes_per_entry = quotes_per_entry
        self.batch_tokens = batch_tokens          # > 0: pack batches by size (~tokens), at most batch_size lines
        self.verdict_format = verdict_format      # "compact": numbered entries, yes/maybe listed, "no" counted
        self.line_format = line_format            # "compact": date, sentence, item; no ids or structure fields
        self.group_mode = group_mode              # "code": group by label without a model call
        self.view_format = view_format            # "compact": quotes by verdict, each turn quoted once
        self.quotes_maybe = quotes_maybe          # quotes for uncertain entries
        self.prefilter_k = prefilter_k            # > 0: judge only the k lines closest to the question
        self.selector = selector                  # "kev": select with a local Kev server instead of the model
        self.kev_run, self.kev_url = kev_run, kev_url  # recorded in the run settings; the client is kev_client
        self.kev_frac = kev_frac                  # share of the scope Kev selects (at least kev_min entries)
        self.kev_yes_share = kev_yes_share        # share of those, highest P(yes) first, marked "yes"
        self.kev_min = kev_min
        self.kev_client = kev_client
        self.candidates = candidates              # "similarity": judge the cand_k entries closest to the question
        self.cand_k, self.cand_file = cand_k, cand_file  # cand_file recorded in the run settings; lists: cand_lists
        self.cand_lists = cand_lists              # question -> store ids, closest first
        if candidates == "similarity" and (selector != "kev" or cand_k <= 0 or cand_lists is None):
            raise ValueError("similarity candidates need the Kev selector, cand_k > 0 and the candidate lists")
        # a store built without alignment lists repeated mentions of one occurrence separately
        self.aligned = store is not None and any(st.get("align_calls") for st in store.sessions_done.values())

    def _meta(self, question: str, **kw) -> dict:
        return {"sample_id": self.conv.sample_id, "question": question[:120], **kw}

    def line(self, item_id: str) -> str:
        if item_id in self.store.entities:
            return entity_line(self.store.entities[item_id])
        return record_line(self.store.records[item_id])

    def _time_key(self, item_id: str) -> tuple:
        if item_id in self.store.records:
            r = self.store.records[item_id]
            t = r.get("time") or {}
            return (t.get("start") or t.get("end") or r["first_date"], _id_num(item_id))
        return ("", _id_num(item_id))

    # ----- steps ------------------------------------------------------------------
    def parse(self, question: str) -> dict[str, Any]:
        system = fill(PARSE_SYSTEM, A=self.conv.speaker_a, B=self.conv.speaker_b,
                      LAST_DATE=self.conv.last_date.isoformat())
        return self.client.complete_json(
            [{"role": "system", "content": system}, {"role": "user", "content": f"Question: {question}"}],
            stage="parse", validate=lambda o: normalize_parse(o, self.conv), meta=self._meta(question))

    def scope(self, parsed: dict) -> tuple[list[dict], list[dict]]:
        ents = list(self.store.entities.values())
        recs = list(self.store.records.values())
        if parsed["people"]:
            pats = [re.compile(r"\b" + re.escape(p) + r"\b", re.I) for p in parsed["people"]]

            def hit(texts: list[str]) -> bool:
                return any(p.search(t) for p in pats for t in texts if t)

            e_in = [e for e in ents if hit([e.get("owner") or "", e["name"], *e.get("aliases", [])])]
            r_in = [r for r in recs if hit([r["subject"], *(o["name"] for o in r.get("others", []))])]
            if e_in or r_in:  # names not found at all: fall back to the whole store
                ents, recs = e_in, r_in
        if parsed["time_start"] or parsed["time_end"]:
            q = {"start": parsed["time_start"], "end": parsed["time_end"], "precision": "range"}
            recs = [r for r in recs
                    if not (r["kind"] in ("event", "plan") and overlap(r.get("time"), q, slack_days=0) is False)]
        recs.sort(key=lambda r: (r["first_session"], _id_num(r["id"])))
        return ents, recs

    def select(self, question: str, parsed: dict, ents: list[dict], recs: list[dict],
               info: dict | None = None) -> dict[str, dict]:
        if self.line_format == "compact":
            lines = [(e["id"], compact_entity_line(e)) for e in ents] + [(r["id"], compact_record_line(r)) for r in recs]
        else:
            lines = [(e["id"], entity_line(e)) for e in ents] + [(r["id"], record_line(r)) for r in recs]
        return self.select_lines(question, parsed, lines, info)

    def batches(self, lines: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
        if not self.batch_tokens:
            return [lines[i:i + self.batch_size] for i in range(0, len(lines), self.batch_size)]
        # as few batches as the size limits allow, cut into nearly equal parts (no small last batch)
        sizes = [approx_tokens(TOLD.sub("", text)) for _, text in lines]
        total = sum(sizes)
        k = max(1, math.ceil(total / self.batch_tokens), math.ceil(len(lines) / self.batch_size))
        out: list[list[tuple[str, str]]] = []
        cur: list[tuple[str, str]] = []
        acc = 0
        for item, s in zip(lines, sizes):
            if cur and len(out) < k - 1 and acc + s / 2 > total * (len(out) + 1) / k:
                out.append(cur)
                cur = []
            cur.append(item)
            acc += s
        if cur:
            out.append(cur)
        return out

    def _compact_runner(self, question: str, parsed: dict, extra: list[str]):
        system = fill(SELECT_SYSTEM_COMPACT, A=self.conv.speaker_a, B=self.conv.speaker_b, QUESTION=question,
                      FOCUS=parsed["focus"] or question, EXTRA="\n".join(extra) + "\n")

        def run(n_batch: tuple[int, list], depth: int = 0) -> list[dict]:
            n, batch = n_batch
            ids = [bid for bid, _ in batch]
            user = numbered_batch(batch)
            attempts = [0]

            def validate(o: Any) -> list[dict]:
                # complete_json makes 3 attempts; the last is accepted even if only the "no" count is off
                attempts[0] += 1
                return normalize_compact_selection(o, ids, check_count=attempts[0] < 3)

            try:
                return self.client.complete_json(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    stage="select", validate=validate, meta=self._meta(question, batch=n, depth=depth))
            except TruncatedOutput as t:  # only a looping output can be this long
                if len(batch) > 10 and depth < 3:
                    half = len(batch) // 2
                    return run((n, batch[:half]), depth + 1) + run((n, batch[half:]), depth + 1)
                return normalize_compact_selection(salvage_partial_json(t.content, ("yes", "maybe")), ids,
                                                   check_count=False)

        return run

    def select_lines(self, question: str, parsed: dict, lines: list[tuple[str, str]],
                     info: dict | None = None) -> dict[str, dict]:
        """Per-entry yes/maybe/no verdicts over (id, text) lines, in batches (shared with the controls)."""
        extra = [f"Question type: {parsed['qtype']}" + (f", counting {parsed['count_unit']}" if parsed["count_unit"] else "")]
        if parsed["time_start"] or parsed["time_end"]:
            extra.append(f"Time restriction: {parsed['time_start'] or '...'} to {parsed['time_end'] or '...'}")
        if self.prefilter_k and len(lines) > self.prefilter_k:
            if info is not None:
                info["prefiltered_from"] = len(lines)
            lines = prefilter(lines, f"{question} {parsed['focus']}", self.prefilter_k)
        if self.selector == "kev":
            return self.select_kev(question, parsed, lines, info)
        system = fill(SELECT_SYSTEM, A=self.conv.speaker_a, B=self.conv.speaker_b, QUESTION=question,
                      FOCUS=parsed["focus"] or question, EXTRA="\n".join(extra) + "\n")
        batches = self.batches(lines)
        if info is not None:
            info.update(select_lines=len(lines), select_batches=len(batches))

        def run(n_batch: tuple[int, list], depth: int = 0) -> list[dict]:
            n, batch = n_batch
            ids = {bid for bid, _ in batch}
            try:
                return self.client.complete_json(
                    [{"role": "system", "content": system},
                     {"role": "user", "content": "Entries:\n" + "\n".join(text for _, text in batch)}],
                    stage="select", validate=lambda o, ids=ids: normalize_selection(o, ids),
                    meta=self._meta(question, batch=n, depth=depth))
            except TruncatedOutput as t:
                # Seen once: complete yes/maybe lists, then a "no" list counting ids past the batch.
                # If the "no" list was reached, the verdicts that matter are complete.
                if re.search(r'"no"\s*:\s*\[', t.content):
                    obj = salvage_partial_json(t.content, ("yes", "maybe", "no"))
                    obj["no"] = sorted(ids - {str(x.get("id") if isinstance(x, dict) else x)
                                              for k in ("yes", "maybe") for x in obj.get(k, [])})
                    return normalize_selection(obj, ids)
                if len(batch) > 10 and depth < 3:
                    half = len(batch) // 2
                    return run((n, batch[:half]), depth + 1) + run((n, batch[half:]), depth + 1)
                return normalize_selection({**salvage_partial_json(t.content, ("yes", "maybe")),
                                            "no": sorted(ids)}, ids)

        if self.verdict_format == "compact":
            run = self._compact_runner(question, parsed, extra)
        with ThreadPoolExecutor(max_workers=max(1, min(self.batch_workers, len(batches)))) as ex:
            results = list(ex.map(run, enumerate(batches)))
        selected: dict[str, dict] = {}
        for res in results:  # batch order, so the result does not depend on thread timing
            for item in res:
                selected.setdefault(item["id"], item)
        return selected

    def select_kev(self, question: str, parsed: dict, lines: list[tuple[str, str]],
                   info: dict | None = None, n_select: int | None = None) -> dict[str, dict]:
        """Per-entry selection by Kev instead of the model: P(yes) of one yes/no question for every entry, the
        top kev_frac of the scope selected (at least kev_min entries) and the top kev_yes_share of those marked
        "yes", the rest "maybe". The defaults mirror what qwen-plus selected on average on LoCoMo multi-hop
        (12.4% of the scope, 35% of it "yes"). Kev gives no labels, so grouping falls back to each entry's item.
        n_select overrides the number selected (the similarity candidates keep the scope's budget)."""
        if self.kev_client is None:
            raise ValueError("selector 'kev' needs a Kev client")
        a, b = self.conv.speaker_a, self.conv.speaker_b
        ts, te = parsed["time_start"], parsed["time_end"]
        when = f" Time restriction: {ts or '...'} to {te or '...'}." if (ts or te) else ""
        kev_q = fill(KEV_QUESTION, QUESTION=question, FOCUS=parsed["focus"], TIME=when)
        states = []
        for _, text in lines:
            m = TOLD.match(text)
            states.append(fill(KEV_STATE, A=a, B=b, DATE=m.group(1) if m else "", TEXT=text[m.end():] if m else text))
        probs = self.kev_client.noul_many(states, kev_q, meta=self._meta(question))
        order = sorted(range(len(lines)), key=lambda i: (-probs[i], i))
        n_sel = min(len(lines), max(self.kev_min, round(self.kev_frac * len(lines))) if n_select is None else n_select)
        n_yes = round(self.kev_yes_share * n_sel)
        verdict = {order[r]: "yes" if r < n_yes else "maybe" for r in range(n_sel)}
        selected = {lid: {"id": lid, "label": "", "units": 1, "verdict": verdict[i], "kev": round(probs[i], 6)}
                    for i, (lid, _) in enumerate(lines) if i in verdict}  # scope order, as with the model's batches
        if info is not None:
            info.update(select_lines=len(lines), kev_selected=n_sel, kev_yes=n_yes)
        return selected

    def _item_name(self, item_id: str) -> str:
        if item_id in self.store.records:
            r = self.store.records[item_id]
            return r.get("item") or r["what"]
        return self.store.entities[item_id]["name"]

    def label_groups(self, ids: list[str], selected: dict[str, dict]) -> list[dict]:
        """Group by label in code: the label given at selection, else the entry's own item or name."""
        groups: list[dict] = []
        by_key: dict[str, dict] = {}
        for sid in ids:
            label = selected[sid]["label"] or self._item_name(sid)
            key = normalize_label(label) or sid
            units = _default_units(sid, selected, self.store)
            g = by_key.get(key)
            if g:
                g["members"].append(sid)
                g["units"] = max(g["units"], units)
            else:
                by_key[key] = g = {"label": label or sid, "members": [sid], "units": units}
                groups.append(g)
        return groups

    def group(self, question: str, parsed: dict, selected: dict[str, dict]) -> list[dict]:
        ids = sorted(selected, key=self._time_key)
        if not ids:
            return []
        if self.group_mode == "code":
            return self.label_groups(ids, selected)
        if len(ids) == 1 or len(ids) > self.max_group_entries:
            # one entry, or too many to merge in one call: group by identical label in code
            groups: list[dict] = []
            for sid in ids:
                key = normalize_label(selected[sid]["label"]) or sid
                g = next((g for g in groups if g["_key"] == key), None)
                if g:
                    g["members"].append(sid)
                    g["units"] = max(g["units"], _default_units(sid, selected, self.store))
                else:
                    groups.append({"_key": key, "label": selected[sid]["label"] or sid, "members": [sid],
                                   "units": _default_units(sid, selected, self.store)})
            for g in groups:
                g.pop("_key")
            return groups
        system = fill(GROUP_SYSTEM, A=self.conv.speaker_a, B=self.conv.speaker_b, QUESTION=question,
                      FOCUS=parsed["focus"] or question)
        user = "Selected entries:\n" + "\n".join(f"{self.line(i)} [label: {selected[i]['label']}]" for i in ids)
        return self.client.complete_json(
            [{"role": "system", "content": system}, {"role": "user", "content": user}], stage="group",
            validate=lambda o: normalize_groups(o, selected, self.store), meta=self._meta(question))

    def aggregate(self, parsed: dict, selected: dict[str, dict], groups: list[dict]) -> dict[str, Any]:
        led = self.store
        if parsed["qtype"] == "count" and parsed["count_unit"] == "occurrences":
            target_kind = "plan" if parsed["include_plans"] else "event"
            counted, uncertain, others = [], [], []
            for i in sorted((i for i in selected if i in led.records), key=self._time_key):
                r = led.records[i]
                if r["kind"] != target_kind or selected[i].get("verdict", "yes") != "yes":
                    others.append(i)
                elif r.get("maybe_same_as") and r["maybe_same_as"] in selected:
                    uncertain.append(i)
                else:
                    counted.append(i)
            n = sum(selected[i]["units"] for i in counted)
            return {"type": "count_occurrences", "count": n,
                    "count_max": n + sum(selected[i]["units"] for i in uncertain),
                    "counted": counted, "uncertain": uncertain, "not_counted": others,
                    "entities": [i for i in selected if i in led.entities]}

        def plan_only(g: dict) -> bool:
            recs = [m for m in g["members"] if m in led.records]
            ents = [m for m in g["members"] if m in led.entities]
            return bool(recs) and not ents and all(led.records[m]["kind"] == "plan" for m in recs)

        if parsed["qtype"] == "count":
            kept, excluded = [], []
            for g in groups:
                if not any(selected[m].get("verdict", "yes") == "yes" for m in g["members"]):
                    excluded.append(g)  # only "maybe" entries: shown, not counted
                    continue
                ents = [m for m in g["members"] if m in led.entities]
                ended = parsed["current_only"] and ents and all(led.entities[m].get("lost") for m in ents)
                if ended or (not parsed["include_plans"] and plan_only(g)):
                    excluded.append(g)
                else:
                    kept.append(g)
            return {"type": "count_things", "count": sum(g["units"] for g in kept), "groups": kept, "excluded": excluded}
        if parsed["qtype"] == "list":
            def sure(g: dict) -> bool:
                return any(selected[m].get("verdict", "yes") == "yes" for m in g["members"])

            def maybe_first(gs: list[dict]) -> list[dict]:  # stable: "yes" groups first
                return sorted(gs, key=lambda g: 0 if sure(g) else 1)

            kept = [g for g in groups if parsed["include_plans"] or not plan_only(g)]
            planned = [g for g in groups if not (parsed["include_plans"] or not plan_only(g))]
            return {"type": "list", "groups": [g for g in maybe_first(kept) if sure(g)],
                    "possible": [g for g in kept if not sure(g)], "planned": maybe_first(planned)}
        sure_first = sorted(selected, key=lambda i: (selected[i].get("verdict", "yes") != "yes", self._time_key(i)))
        return {"type": "other", "entries": sure_first}

    def render(self, question: str, parsed: dict, selected: dict, result: dict) -> tuple[str, list[str]]:
        led, conv = self.store, self.conv
        compact = self.view_format in ("compact", "flat")  # flat: the compact entries, neither grouped nor counted
        used_turns: list[str] = []
        quoted: set[str] = set()  # compact view: every turn is quoted at most once
        budget = [self.max_view_entries]

        def entry(item_id: str, prefix: str, quotes: int | None = None) -> list[str]:
            if budget[0] <= 0:
                return []
            budget[0] -= 1
            if compact:
                yes = selected.get(item_id, {}).get("verdict", "yes") == "yes"
                quotes = self.quotes_per_entry if yes else self.quotes_maybe
            else:
                quotes = self.quotes_per_entry if quotes is None else quotes
            pad = " " * len(prefix)
            if item_id in led.records:
                r = led.records[item_id]
                if compact:  # the time only when it was worked out from what was said
                    span = r.get("time") or {}
                    when = f"{describe(span)}; " if span and span.get("source") != "session" else ""
                    head = f"{prefix}[{when}told {r['first_date']}] {r['what']}"
                else:
                    head = f"{prefix}[{describe(r.get('time'))}; told in session {r['first_session']} on {r['first_date']}] {r['what']}"
                if r.get("details"):
                    head += " Later: " + " | ".join(r["details"][:2])
                mentions = r["mentions"]
            else:
                e = led.entities[item_id]
                al = f" (also called {', '.join(e['aliases'])})" if e.get("aliases") else ""
                life = (f"; acquired {describe(e['acquired'].get('time'))}" if e.get("acquired") else "") + \
                       (f"; ended/lost in session {e['lost']['session']}" if e.get("lost") else "")
                head = f"{prefix}[{e['type']}] {e['name']}{al} - {e.get('description', '')}; count {e.get('count', 1)}{life}"
                mentions = e["mentions"]
            lines = [head]
            order = [m["turns"][0] for m in mentions if m["turns"]] + [t for m in mentions for t in m["turns"][1:]]
            shown: list[str] = []
            for t in order:
                if len(shown) >= quotes:
                    break
                if t in shown or t not in conv.turn_index or t in quoted:
                    continue
                turn, sess = conv.turn_index[t]
                lines.append(f"{pad}  {t} ({sess.date.isoformat()}) {turn.speaker}: \"{_clip(turn.render(), 300)}\"")
                shown.append(t)
            if compact:
                quoted.update(shown)
            used_turns.extend(t for t in shown if t not in used_turns)
            return lines

        def group_lines(g: dict, head: str, quotes: int | None = None) -> list[str]:
            if compact and len(g["members"]) == 1:  # a one-entry group goes on one line
                return entry(g["members"][0], head + ": ")
            lines = [head]
            for m in g["members"]:
                lines += entry(m, "   - ", quotes)
            return lines

        interp = parsed["qtype"] + (f", counting {parsed['count_unit']}" if parsed["count_unit"] else "") + \
            (", current only" if parsed["current_only"] else "") + (", plans included" if parsed["include_plans"] else "")
        if self.view_format == "flat":  # as the plain-fact notes: "yes" then "maybe" entries, each oldest first
            out = [f"Memory notes for: {question}", f"Interpretation: {interp} - {parsed['focus'] or question}"]
            if parsed["time_start"] or parsed["time_end"]:
                out.append(f"Time restriction: {parsed['time_start'] or '...'} to {parsed['time_end'] or '...'}")
            if not selected:
                out.append("No matching notes were found.")
                return "\n".join(out), used_turns

            def told(i: str) -> tuple:
                x = led.records.get(i) or led.entities[i]
                return (x["first_date"], i in led.entities, _id_num(i))

            yes = sorted((i for i in selected if selected[i].get("verdict", "yes") == "yes"), key=told)
            maybe = sorted((i for i in selected if selected[i].get("verdict") == "maybe"), key=told)
            out.append(f"Relevant notes, oldest first ({len(yes)}):")
            for i in yes:
                out += entry(i, "- ")
            if maybe:
                out.append("Possibly relevant (judged uncertain; include only if the context supports it):")
                for i in maybe:
                    out += entry(i, "- ")
            if budget[0] <= 0:
                out.append("(notes truncated: more matching notes exist)")
            return "\n".join(out), used_turns
        out = [f"Memory view (built from {len(led.sessions_done)} sessions) for: {question}",
               f"Interpretation: {interp} - {parsed['focus'] or question}"]
        if parsed["time_start"] or parsed["time_end"]:
            out.append(f"Time restriction: {parsed['time_start'] or '...'} to {parsed['time_end'] or '...'}")
        if not selected:
            out.append("No matching entries were found in the store.")
            return "\n".join(out), used_turns

        t = result["type"]
        if t == "count_occurrences":
            what = "planned" if parsed["include_plans"] else "happened"
            if compact and not self.aligned:
                out.append(f"Matching entries: {result['count']}, listed below (not de-duplicated: an occurrence "
                           "told in several sessions can be listed more than once).")
            else:
                head = f"Entry count: {result['count']}"
                if result["count_max"] > result["count"]:
                    head += f" (or {result['count_max']} if the possibly duplicate entries are separate occurrences)"
                out.append(head + f" - separate occurrences that {what}, listed below.")
            for n, i in enumerate(result["counted"], 1):
                out += entry(i, f"{n}. ")
            if result["uncertain"]:
                out.append("Possibly the same occurrence as a counted entry (not counted):")
                for i in result["uncertain"]:
                    out += entry(i, "- ", quotes=self.quotes_maybe)
            if result["not_counted"]:
                out.append("Related but not counted (uncertain matches, plans, habits or general statements):")
                for i in result["not_counted"]:
                    out += entry(i, "- ", quotes=self.quotes_maybe)
        elif t == "count_things":
            out.append(f"Entry count: {result['count']} (sum of the distinct items below; units in brackets)")
            for n, g in enumerate(result["groups"], 1):
                out += group_lines(g, f"{n}. {g['label']} [{g['units']}]")
            if result["excluded"]:
                out.append("Not counted (uncertain match, ended or lost, or only planned):")
                for g in result["excluded"]:
                    out += group_lines(g, f"- {g['label']}", self.quotes_maybe)
        elif t == "list":
            out.append(f"Matching items: {len(result['groups'])}")
            for n, g in enumerate(result["groups"], 1):
                out += group_lines(g, f"{n}. {g['label']}")
            if result.get("possible"):
                if compact:  # uncertain entries one by one; their labels are only the entries' own items
                    out.append("Possibly relevant (judged uncertain; include only if the context supports it):")
                    for g in result["possible"]:
                        for m in g["members"]:
                            out += entry(m, "- ")
                else:
                    out.append("Possibly relevant (judged uncertain; include only if the quoted lines support it):")
                    for g in result["possible"]:
                        out += group_lines(g, f"- {g['label']}", self.quotes_maybe)
            if result["planned"]:
                out.append("Only planned, not reported as done:")
                for g in result["planned"]:
                    out += group_lines(g, f"- {g['label']}", self.quotes_maybe)
        else:
            out.append("Relevant entries:")
            for i in result["entries"]:
                out += entry(i, "- ")
        if budget[0] <= 0:
            out.append("(view truncated: more matching entries exist)")
        return "\n".join(out), used_turns

    def augment(self, question: str) -> dict[str, Any]:
        parsed = self.parse(question)
        ents, recs = self.scope(parsed)
        info: dict[str, Any] = {}
        if self.candidates == "similarity":
            # retrieve-then-filter control: the cand_k entries of the whole store closest to the question, judged
            # by the same selector with the scope's selection budget, so that only the candidates differ
            if question not in self.cand_lists:
                raise ValueError(f"no candidate list for {question!r}")
            cands = self.cand_lists[question][: self.cand_k]
            unknown = [i for i in cands if i not in self.store.entities and i not in self.store.records]
            if unknown:
                raise ValueError(f"candidate ids not in the store (another build?): {unknown[:3]}")
            ent_line, rec_line = ((compact_entity_line, compact_record_line) if self.line_format == "compact"
                                  else (entity_line, record_line))
            lines = [(i, ent_line(self.store.entities[i]) if i in self.store.entities else rec_line(self.store.records[i]))
                     for i in cands]
            budget = max(self.kev_min, round(self.kev_frac * (len(ents) + len(recs))))
            info.update(scope_lines=len(ents) + len(recs), candidates=len(cands))
            selected = self.select_kev(question, parsed, lines, info, n_select=min(len(lines), budget))
        else:
            cands = [e["id"] for e in ents] + [r["id"] for r in recs]
            selected = self.select(question, parsed, ents, recs, info) if (ents or recs) else {}
        groups: list[dict] = []
        if parsed["qtype"] == "list" or (parsed["qtype"] == "count" and parsed["count_unit"] == "things"):
            groups = self.group(question, parsed, selected)
        result = self.aggregate(parsed, selected, groups)
        view, turns = self.render(question, parsed, selected, result)
        selected_turns: list[str] = []  # every turn behind a selected entry, shown or not
        for sid in selected:
            item = self.store.records.get(sid) or self.store.entities.get(sid)
            for m in item["mentions"]:
                selected_turns.extend(t for t in m["turns"] if t not in selected_turns)
        candidate_turns = {t for i in cands for m in (self.store.records.get(i) or self.store.entities[i])["mentions"]
                           for t in m["turns"]}  # behind every entry the selector judged
        return {"parsed": parsed, "scope_entities": len(ents), "scope_records": len(recs), "select_info": info,
                "selected": list(selected.values()), "groups": groups, "result": result,
                "view": view, "view_turns": turns, "selected_turns": selected_turns,
                "candidate_turns": sorted(candidate_turns)}
