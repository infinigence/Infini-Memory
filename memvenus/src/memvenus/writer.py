"""Write path: observe(session), window by window:
extract (model) -> candidates (code) -> align (model) -> ops (code)."""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .llm import TruncatedOutput, salvage_partial_json
from .locomo import Conversation, Session, normalize_dia_id
from .prompts import (ALIGN_SYSTEM, ALIGN_USER, DOMAINS, ENTITY_TYPES, EXTRACT_SYSTEM, EXTRACT_SYSTEM_COMPACT,
                      EXTRACT_USER, EXTRACT_USER_COMPACT, KINDS, ROLES, fill)
from .store import EntryStore
from .text import LexicalIndex, normalize_label, tokens
from .timeresolve import Span, date_helper, describe, model_span, overlap, resolve

WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ----------------------------------------------------------------------------- helpers
def canon_person(name: Any, speakers: list[str]) -> str:
    n = " ".join(str(name or "").split())
    for sp in speakers:
        if n.lower() == sp.lower():
            return sp
    return n


def person_keys(names: list[str], speakers: list[str]) -> set[str]:
    """Speaker names contained in `names` (word match); other names are kept lowercased."""
    keys: set[str] = set()
    for n in names:
        if not n:
            continue
        low = n.lower()
        hit = False
        for sp in speakers:
            if re.search(r"\b" + re.escape(sp.lower()) + r"\b", low):
                keys.add(sp.lower())
                hit = True
        if not hit:
            keys.add(low)
    return keys


def _int(v: Any, default: int) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _int_or_none(v: Any) -> int | None:
    try:
        return int(v) if v is not None and str(v).strip() != "" else None
    except (TypeError, ValueError):
        return None


def _dedup(items: list[str]) -> list[str]:
    seen, out = set(), []
    for x in items:
        k = x.lower().strip()
        if k and k not in seen:
            seen.add(k)
            out.append(x.strip())
    return out


def _first(d: dict, *keys: str) -> Any:
    """The value under the first key present (full key names first, then the compact ones)."""
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return None


def _id_num(i: str) -> int:
    m = re.search(r"\d+", i)
    return int(m.group()) if m else 0


def span_for(expr: str, start: Any, end: Any, ref, kind: str) -> dict | None:
    """Rule-based resolution first, then the model's estimate, then a session-date default."""
    sp = resolve(expr, ref, future=(kind == "plan")) if expr else None
    if sp is None:
        sp = model_span(start, end, expr)
    if sp is None and kind == "event":
        sp = Span(None, ref.isoformat(), "before", expr, "session")
    if sp is None and kind == "plan":
        sp = Span(ref.isoformat(), None, "after", expr, "session")
    return sp.to_dict() if sp else None


def render_dialogue(session: Session, turns: list | None = None) -> str:
    return "\n".join(f"[{t.dia_id}] {t.speaker}: {t.render()}" for t in (session.turns if turns is None else turns))


def cut_paraphrase_tail(records: list[dict]) -> tuple[list[dict], int]:
    """Keep the records up to the last one that cites a turn no earlier record cites.

    A truncated extraction covers the excerpt first and then loops on paraphrases of turns it has
    already covered; everything after the last record that adds a new turn is that loop. Exact
    repeats among the kept records are dropped as well.
    """
    seen: set[str] = set()
    last_new = -1
    for i, r in enumerate(records):
        if set(r.get("turns", [])) - seen:
            last_new = i
        seen |= set(r.get("turns", []))
    kept, whats = [], set()
    for r in records[:last_new + 1]:
        key = " ".join(r.get("what", "").lower().split())
        if key not in whats:
            whats.add(key)
            kept.append(r)
    return kept, len(records) - len(kept)


def concat_extractions(a: dict, b: dict) -> dict:
    """Append extraction b to a, renumbering b's refs so they do not collide."""
    out = {**a, "entities": list(a["entities"]), "records": list(a["records"])}
    emap: dict[str, str] = {}
    for e in b["entities"]:
        e = dict(e)
        new_ref = f"n{len(out['entities']) + 1}"
        emap[e["ref"]] = new_ref
        e["ref"] = new_ref
        out["entities"].append(e)
    for r in b["records"]:
        r = dict(r)
        r["ref"] = f"r{len(out['records']) + 1}"
        r["entities"] = [emap[x] for x in r["entities"] if x in emap]
        out["records"].append(r)
    for k in ("dropped", "truncated", "loop_records_cut", "reextracted_turns"):
        out[k] = a.get(k, 0) + b.get(k, 0)
    return out


def chunk_turns(turns: list, max_chars: int = 2000, max_turns: int = 10) -> list[list]:
    """Split a long session into contiguous parts of at most ~max_chars characters.

    A 40-turn session otherwise makes the extractor write >12k tokens of JSON and get cut off
    (finish_reason=length); each part is extracted separately and the results are merged.
    """
    chunks: list[list] = []
    cur: list = []
    size = 0
    for t in turns:
        n = len(t.render()) + 40
        if cur and (size + n > max_chars or len(cur) >= max_turns):
            chunks.append(cur)
            cur, size = [], 0
        cur.append(t)
        size += n
    if cur:
        chunks.append(cur)
    return chunks


# ----------------------------------------------------------------------------- validation
def normalize_extraction(obj: Any, session: Session, speakers: list[str]) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError("the top level must be a JSON object with 'entities' and 'records'")
    ents_raw, recs_raw = obj.get("entities") or [], obj.get("records") or []
    if not isinstance(ents_raw, list) or not isinstance(recs_raw, list):
        raise ValueError("'entities' and 'records' must be lists")
    valid_turns = {t.dia_id for t in session.turns}
    ref_date = session.date

    entities: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, e in enumerate(ents_raw):
        if not isinstance(e, dict) or not str(e.get("name") or "").strip():
            continue
        ref = str(e.get("ref") or f"n{i + 1}").strip()
        if ref in seen:
            ref = f"{ref}_{i + 1}"
        seen.add(ref)
        status = str(e.get("status") or "").strip().lower()
        status = status if status in ("acquired", "lost") else ""
        aliases = _first(e, "aliases", "aka")
        aliases = aliases if isinstance(aliases, list) else []
        entities.append({
            "ref": ref,
            "type": e.get("type") if e.get("type") in ENTITY_TYPES else "other",
            "name": str(e["name"]).strip(),
            "aliases": _dedup([str(a) for a in aliases if str(a).strip()]),
            "owner": canon_person(e.get("owner"), speakers) if e.get("owner") else None,
            "description": str(_first(e, "description", "desc") or "").strip(),
            "count": max(1, _int(e.get("count"), 1)),
            "status": status,
            "time": span_for(str(_first(e, "time_expr", "when") or "").strip(), e.get("time_start"), e.get("time_end"),
                             ref_date, "event") if status else None,
        })
    ent_refs = {e["ref"] for e in entities}

    records: list[dict[str, Any]] = []
    seen_r: set[str] = set()
    dropped = 0
    for i, r in enumerate(recs_raw):
        if not isinstance(r, dict):
            dropped += 1
            continue
        what, subject = str(r.get("what") or "").strip(), str(_first(r, "subject", "who") or "").strip()
        if not what or not subject:
            dropped += 1
            continue
        ref = str(r.get("ref") or f"r{i + 1}").strip()
        if ref in seen_r:
            ref = f"{ref}_{i + 1}"
        seen_r.add(ref)
        kind = r.get("kind") if r.get("kind") in KINDS else "fact"
        others = []
        for o in (r.get("others") if isinstance(r.get("others"), list) else []):
            if isinstance(o, dict) and str(o.get("name") or "").strip():
                others.append({"name": canon_person(o["name"], speakers),
                               "role": o.get("role") if o.get("role") in ROLES else "about"})
            elif isinstance(o, list) and o and str(o[0] or "").strip():  # compact: [name, role]
                role = o[1] if len(o) > 1 else None
                others.append({"name": canon_person(o[0], speakers), "role": role if role in ROLES else "about"})
            elif isinstance(o, str) and o.strip():
                others.append({"name": canon_person(o, speakers), "role": "about"})
        turns: list[str] = []
        for t in (r.get("turns") if isinstance(r.get("turns"), list) else []):
            d = normalize_dia_id(t)
            if d and d in valid_turns and d not in turns:
                turns.append(d)
        time_expr = str(_first(r, "time_expr", "when") or "").strip()
        ents = _first(r, "entities", "ents")
        records.append({
            "ref": ref, "subject": canon_person(subject, speakers), "others": others, "kind": kind,
            "domain": r.get("domain") if r.get("domain") in DOMAINS else "other",
            "what": what, "item": str(r.get("item") or "").strip(),
            "quantity": _int_or_none(_first(r, "quantity", "qty")),
            "time_expr": time_expr,
            "time": span_for(time_expr, r.get("time_start"), r.get("time_end"), ref_date, kind),
            "model_time": {"start": r.get("time_start"), "end": r.get("time_end")},
            "entities": [x for x in (ents if isinstance(ents, list) else []) if isinstance(x, str) and x in ent_refs],
            "turns": turns,
        })
    return {"entities": entities, "records": records, "dropped": dropped}


def normalize_alignment(obj: Any, ext: dict, ent_cands: dict[str, list[str]],
                        rec_cands: dict[str, list[str]], rec_kinds: dict[str, str] | None = None) -> dict[str, Any]:
    """Lenient: anything missing or pointing outside the candidates becomes 'new' (and is noted).

    Hard rules enforced in code: a record can only repeat a record of the same kind, and
    'uncertain' is only allowed between events.
    """
    rec_kinds = rec_kinds or {}
    if not isinstance(obj, dict):
        raise ValueError("the top level must be a JSON object with 'entities' and 'records'")

    def index(items: Any) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for d in items if isinstance(items, list) else []:
            if isinstance(d, dict) and d.get("ref") is not None:
                out.setdefault(str(d["ref"]).strip(), d)
        return out

    E, R = index(obj.get("entities")), index(obj.get("records"))
    issues: list[str] = []
    missing: list[str] = []
    ents: dict[str, dict] = {}
    recs: dict[str, dict] = {}
    for e in ext["entities"]:
        ref, cands = e["ref"], ent_cands.get(e["ref"], [])
        d = E.get(ref)
        if not cands:
            ents[ref] = {"decision": "new"}
            continue
        if d is None:
            missing.append(ref)
            ents[ref] = {"decision": "new"}
            continue
        dec, tgt = str(d.get("decision") or "").lower(), str(d.get("target") or "").strip()
        if dec == "same" and tgt in cands:
            al = d.get("add_aliases") if isinstance(d.get("add_aliases"), list) else []
            ents[ref] = {"decision": "same", "target": tgt, "add_aliases": [str(a).strip() for a in al if str(a).strip()]}
        else:
            if dec == "same":
                issues.append(f"entity {ref}: target {tgt!r} is not a candidate; treated as new")
            ents[ref] = {"decision": "new"}
    for r in ext["records"]:
        ref, cands = r["ref"], rec_cands.get(r["ref"], [])
        d = R.get(ref)
        if not cands:
            recs[ref] = {"decision": "new"}
            continue
        if d is None:
            missing.append(ref)
            recs[ref] = {"decision": "new"}
            continue
        dec, tgt = str(d.get("decision") or "").lower(), str(d.get("target") or "").strip()
        tkind = rec_kinds.get(tgt, r["kind"])
        if dec in ("same", "uncertain") and tgt in cands and tkind != r["kind"]:
            issues.append(f"record {ref}: {dec} across kinds ({r['kind']} vs {tkind}); treated as new")
            recs[ref] = {"decision": "new"}
        elif dec == "uncertain" and tgt in cands and r["kind"] != "event":
            issues.append(f"record {ref}: uncertain is only for events; treated as new")
            recs[ref] = {"decision": "new"}
        elif dec in ("same", "uncertain") and tgt in cands:
            recs[ref] = {"decision": dec, "target": tgt, "add_detail": str(d.get("add_detail") or "").strip()}
        else:
            if dec in ("same", "uncertain"):
                issues.append(f"record {ref}: target {tgt!r} is not a candidate; treated as new")
            recs[ref] = {"decision": "new"}
    return {"entities": ents, "records": recs, "issues": issues, "missing": missing}


# ----------------------------------------------------------------------------- candidates
def build_indices(store: EntryStore) -> tuple[LexicalIndex, LexicalIndex]:
    rec_idx, ent_idx = LexicalIndex(), LexicalIndex()
    for rid, r in store.records.items():
        later = " ".join(m.get("what", "") for m in r["mentions"][1:])
        rec_idx.add(rid, " ".join([r["what"], r.get("item", ""), " ".join(r.get("details", [])), later]))
    for eid, e in store.entities.items():
        ent_idx.add(eid, " ".join([e["name"], " ".join(e.get("aliases", [])), e.get("description", "")]))
    return rec_idx, ent_idx


def entity_candidates(e: dict, store: EntryStore, ent_idx: LexicalIndex, speakers: list[str], k: int) -> list[str]:
    q = tokens(" ".join([e["name"], " ".join(e["aliases"]), e["description"]]))
    scored = []
    for eid, y in store.entities.items():
        s = ent_idx.score(q, eid)
        owner_ok = (not e.get("owner")) or (not y.get("owner")) or bool(
            person_keys([e["owner"]], speakers) & person_keys([y["owner"]], speakers))
        if not owner_ok:
            s -= 2.0
        if y["type"] == e["type"] and owner_ok:
            s += 1.5  # same owner and type is always a candidate ("luxury car" vs. "Ferrari")
        if s >= 1.5:
            scored.append((s, eid))
    scored.sort(key=lambda x: (-x[0], _id_num(x[1])))
    return [eid for _, eid in scored[:k]]


ALIGNED_KINDS = ("event", "plan")  # countable kinds; facts and habits are always new and merged at read time


def record_candidates(r: dict, store: EntryStore, rec_idx: LexicalIndex, speakers: list[str],
                      ent_union: set[str], k: int) -> tuple[list[str], list[str]]:
    """Earlier records of the same kind (event or plan) and the same subject that the new one may repeat."""
    if r["kind"] not in ALIGNED_KINDS:
        return [], []
    q = tokens(" ".join([r["what"], r["item"]]))
    rp = person_keys([r["subject"]], speakers)
    scored = []
    for rid, x in store.records.items():
        if x["kind"] != r["kind"] or not (rp & person_keys([x["subject"]], speakers)):
            continue
        s = rec_idx.score(q, rid)
        shared_entity = bool(set(x.get("entities", [])) & ent_union)
        if s <= 0 and not shared_entity:
            continue
        if x["domain"] == r["domain"]:
            s += 0.5
        if shared_entity:
            s += 2.0
        if s >= 2.0:
            scored.append((s, rid))
    scored.sort(key=lambda x: (-x[0], _id_num(x[1])))
    top = [rid for _, rid in scored[:k]]
    differs = [rid for rid in top
               if r["kind"] in ("event", "plan") and store.records[rid]["kind"] in ("event", "plan")
               and overlap(r["time"], store.records[rid].get("time")) is False]
    return top, differs


def strict_candidates(ext: dict, store: EntryStore, ent_cands: dict[str, list[str]], rec_cands: dict[str, list[str]],
                      differs: dict[str, list[str]]) -> tuple[dict, dict, dict]:
    """Keep only the candidates that look like the same thing, so that the model is called less:
    an entity sharing a name or alias, a record with the same item or a shared (kept) entity."""
    def names(x: dict) -> set[str]:
        return {k for k in (normalize_label(n) for n in [x["name"], *x.get("aliases", [])]) if k}

    ents = {e["ref"]: [c for c in ent_cands.get(e["ref"], []) if names(e) & names(store.entities[c])]
            for e in ext["entities"]}
    recs: dict[str, list[str]] = {}
    diffs: dict[str, list[str]] = {}
    for r in ext["records"]:
        item = normalize_label(r["item"])
        kept_ents = {c for ref in r["entities"] for c in ents.get(ref, [])}
        recs[r["ref"]] = [c for c in rec_cands.get(r["ref"], [])
                          if (item and normalize_label(store.records[c].get("item", "")) == item)
                          or set(store.records[c].get("entities", [])) & kept_ents]
        diffs[r["ref"]] = [c for c in differs.get(r["ref"], []) if c in recs[r["ref"]]]
    return ents, recs, diffs


# ----------------------------------------------------------------------------- rendering for the align prompt
def _old_entity_line(y: dict) -> str:
    al = f" (also: {', '.join(y['aliases'])})" if y.get("aliases") else ""
    owner = f"; owner {y['owner']}" if y.get("owner") else ""
    life = ""
    if y.get("acquired"):
        life += f"; acquired {describe(y['acquired'].get('time'))}"
    if y.get("lost"):
        life += f"; lost/ended in session {y['lost']['session']}"
    return (f"{y['id']} [{y['type']}{owner}] {y['name']}{al} - {y.get('description', '')}; "
            f"count {y.get('count', 1)}{life}; first seen session {y['first_session']} ({y['first_date']})")


def _old_record_line(x: dict, store: EntryStore) -> str:
    others = "; ".join(f"{o['name']} ({o['role']})" for o in x.get("others", []))
    sess = ",".join(str(s) for s in store.record_sessions(x))
    det = f" Later: {' | '.join(x['details'][-3:])}." if x.get("details") else ""
    ents = f" Entities: {', '.join(x['entities'])}." if x.get("entities") else ""
    return (f"{x['id']} [{x['kind']}; {describe(x.get('time'))}; sessions {sess}] {x['subject']}: {x['what']} "
            f"Item: {x.get('item', '')}.{(' Others: ' + others + '.') if others else ''}{ents}{det}")


def _new_entity_line(e: dict, cands: list[str]) -> str:
    al = f" (also: {', '.join(e['aliases'])})" if e["aliases"] else ""
    owner = f"; owner {e['owner']}" if e.get("owner") else ""
    return (f"{e['ref']} [{e['type']}{owner}] {e['name']}{al} - {e['description']}; count {e['count']}; "
            f"status: {e['status'] or 'mentioned'}; candidates: {', '.join(cands)}")


def _new_record_line(r: dict, cands: list[str], differs: list[str], ent_desc: list[str]) -> str:
    cl = ", ".join(f"{c} (TIME DIFFERS)" if c in differs else c for c in cands)
    others = "; ".join(f"{o['name']} ({o['role']})" for o in r["others"])
    ents = f" Entities: {', '.join(ent_desc)}." if ent_desc else ""
    return (f"{r['ref']} [{r['kind']}; {describe(r['time'])}] {r['subject']}: {r['what']} Item: {r['item']}."
            f"{(' Others: ' + others + '.') if others else ''}{ents} Candidates: {cl}")


# ----------------------------------------------------------------------------- writer
class WritePath:
    def __init__(self, client, conv: Conversation, out_dir: str | Path, *, align: bool = True,
                 k_records: int = 6, k_entities: int = 6, chunk_chars: int = 2000, chunk_turns: int = 10,
                 extract_max_tokens: int | None = 4000, extract_format: str = "full", align_trigger: str = "lexical"):
        if extract_format not in ("full", "compact") or align_trigger not in ("lexical", "strict"):
            raise ValueError(f"unknown extract_format {extract_format!r} or align_trigger {align_trigger!r}")
        self.client = client
        self.conv = conv
        self.out_dir = Path(out_dir)
        self.align_enabled = align
        self.k_records = k_records
        self.k_entities = k_entities
        self.chunk_chars = chunk_chars
        self.chunk_turns = chunk_turns
        self.extract_max_tokens = extract_max_tokens
        self.extract_format = extract_format  # "compact": short keys, no domain and no model dates
        self.align_trigger = align_trigger    # "strict": call the model only for same-name / same-item candidates
        self.ops_path = self.out_dir / "ops.jsonl"
        self.store = EntryStore.load(self.ops_path, conv.sample_id)

    def build(self, limit_sessions: int | None = None) -> EntryStore:
        """Process sessions in time order (resuming after the last completed one)."""
        for i, s in enumerate(self.conv.sessions):
            if limit_sessions is not None and i >= limit_sessions:
                break
            if s.index in self.store.sessions_done:
                continue
            self.observe(s)
        self.store.save_snapshot(self.out_dir / "state.json")
        return self.store

    def _meta(self, session: Session) -> dict:
        return {"sample_id": self.conv.sample_id, "session": session.index}

    def extract_window(self, session: Session, turns: list, part: int, depth: int = 0) -> dict[str, Any]:
        """Extract one window of a session.

        A truncated output (the model looping on paraphrases until max_tokens) is not thrown away:
        the complete records are recovered, the paraphrase loop after the last record that cites a
        new turn is cut, and the turns after the last cited one are extracted again on their own.
        """
        a, b = self.conv.speaker_a, self.conv.speaker_b
        fields = dict(A=a, B=b, N=str(session.index), DATE=session.date.isoformat(),
                      WEEKDAY=WEEKDAY_NAMES[session.date.weekday()], FIRST=turns[0].dia_id, LAST=turns[-1].dia_id,
                      NTURNS=str(len(turns)), CAP=str(max(6, 2 * len(turns))), DIALOGUE=render_dialogue(session, turns))
        if self.extract_format == "compact":  # no date estimates asked, so no date helper either
            system = fill(EXTRACT_SYSTEM_COMPACT, A=a, B=b)
            user = fill(EXTRACT_USER_COMPACT, **fields)
        else:
            system = fill(EXTRACT_SYSTEM, A=a, B=b, DOMAINS=", ".join(DOMAINS))
            user = fill(EXTRACT_USER, HELPER=date_helper(session.date), **fields)
        meta = {**self._meta(session), "part": part, "depth": depth}
        try:
            ext = self.client.complete_json(
                [{"role": "system", "content": system}, {"role": "user", "content": user}], stage="extract",
                validate=lambda o: normalize_extraction(o, session, self.conv.speakers), meta=meta,
                max_tokens=self.extract_max_tokens)
            ext.update(truncated=0, loop_records_cut=0, reextracted_turns=0)
            return ext
        except TruncatedOutput as t:
            raw = salvage_partial_json(t.content, ("entities", "records"))
            ext = normalize_extraction(raw, session, self.conv.speakers)
            kept, cut = cut_paraphrase_tail(ext["records"])
            ext["records"] = kept
            ext.update(truncated=1, loop_records_cut=cut, reextracted_turns=0)
            cited = {d for r in kept for d in r["turns"]}
            positions = [i for i, turn in enumerate(turns) if turn.dia_id in cited]
            rest = turns[max(positions) + 1:] if positions else []
            if rest and depth < 2:
                sub = self.extract_window(session, rest, part, depth + 1)
                ext = concat_extractions(ext, sub)
                ext["reextracted_turns"] += len(rest)
            return ext

    def align(self, session: Session, ext: dict, ent_cands: dict, rec_cands: dict, differs: dict,
              part: int = 0) -> dict:
        led = self.store
        old_e = sorted({c for cs in ent_cands.values() for c in cs}, key=_id_num)
        old_r = sorted({c for cs in rec_cands.values() for c in cs}, key=_id_num)
        ent_name = {e["ref"]: e["name"] for e in ext["entities"]}
        new_e = [_new_entity_line(e, ent_cands[e["ref"]]) for e in ext["entities"] if ent_cands[e["ref"]]]
        new_r = [_new_record_line(r, rec_cands[r["ref"]], differs[r["ref"]],
                                  [f"{x} {ent_name[x]}" + (f" (candidates {', '.join(ent_cands[x])})" if ent_cands.get(x) else "")
                                   for x in r["entities"]])
                 for r in ext["records"] if rec_cands[r["ref"]]]
        system = fill(ALIGN_SYSTEM, A=self.conv.speaker_a, B=self.conv.speaker_b, N=str(session.index),
                      DATE=session.date.isoformat())
        user = fill(ALIGN_USER, N=str(session.index), DATE=session.date.isoformat(),
                    OLD_ENTITIES="\n".join(_old_entity_line(led.entities[i]) for i in old_e) or "(none)",
                    OLD_RECORDS="\n".join(_old_record_line(led.records[i], led) for i in old_r) or "(none)",
                    NEW_ENTITIES="\n".join(new_e) or "(none)", NEW_RECORDS="\n".join(new_r) or "(none)")
        return self.client.complete_json(
            [{"role": "system", "content": system}, {"role": "user", "content": user}], stage="align",
            validate=lambda o: normalize_alignment(o, ext, ent_cands, rec_cands,
                                                   {i: led.records[i]["kind"] for i in old_r}),
            meta={**self._meta(session), "part": part})

    def _candidates(self, ext: dict) -> tuple[dict, dict, dict]:
        speakers = self.conv.speakers
        rec_idx, ent_idx = build_indices(self.store)
        ent_cands = {e["ref"]: entity_candidates(e, self.store, ent_idx, speakers, self.k_entities)
                     for e in ext["entities"]}
        rec_cands: dict[str, list[str]] = {}
        differs: dict[str, list[str]] = {}
        for r in ext["records"]:
            union: set[str] = set()
            for ref in r["entities"]:
                union |= set(ent_cands.get(ref, []))
            rec_cands[r["ref"]], differs[r["ref"]] = record_candidates(
                r, self.store, rec_idx, speakers, union, self.k_records)
        if self.align_trigger == "strict":
            return strict_candidates(ext, self.store, ent_cands, rec_cands, differs)
        return ent_cands, rec_cands, differs

    def observe(self, session: Session) -> list[dict[str, Any]]:
        """Write one session, window by window.

        Each window is extracted and aligned against the store as it stands, including the
        windows of this session already written, so a thing repeated later in the same session
        becomes a mention rather than a second entry. The session's ops reach the file only
        together with its session_done op.
        """
        t0 = time.time()
        windows = chunk_turns(session.turns, max_chars=self.chunk_chars, max_turns=self.chunk_turns)
        all_ops: list[dict[str, Any]] = []
        audit: list[dict[str, Any]] = []
        totals: Counter = Counter()
        ent_dec: Counter = Counter()
        rec_dec: Counter = Counter()
        covered: set[str] = set()
        try:
            for n, turns in enumerate(windows):
                ext = self.extract_window(session, turns, n)
                ent_cands, rec_cands, differs = self._candidates(ext)
                need_align = any(ent_cands.values()) or any(rec_cands.values())
                if self.align_enabled and need_align:
                    decisions = self.align(session, ext, ent_cands, rec_cands, differs, part=n)
                else:
                    decisions = {"entities": {e["ref"]: {"decision": "new"} for e in ext["entities"]},
                                 "records": {r["ref"]: {"decision": "new"} for r in ext["records"]},
                                 "issues": [], "missing": []}
                ops = self._make_ops(session, ext, decisions)
                for op in ops:
                    self.store.apply(op)
                all_ops.extend(ops)
                totals.update(entities_extracted=len(ext["entities"]), records_extracted=len(ext["records"]),
                              records_dropped=ext["dropped"], align_calls=int(self.align_enabled and need_align),
                              align_issues=len(decisions["issues"]), align_missing=len(decisions["missing"]),
                              truncated_calls=ext["truncated"], loop_records_cut=ext["loop_records_cut"],
                              reextracted_turns=ext["reextracted_turns"])
                ent_dec.update(d["decision"] for d in decisions["entities"].values())
                rec_dec.update(d["decision"] for d in decisions["records"].values())
                covered |= {t for r in ext["records"] for t in r["turns"]}
                audit.append({"part": n, "turns": [t.dia_id for t in turns], "extraction": ext,
                              "entity_candidates": ent_cands, "record_candidates": rec_cands,
                              "time_differs": differs, "decisions": decisions})
        except BaseException:
            self.store = EntryStore.load(self.ops_path, self.conv.sample_id)  # drop this session's in-memory ops
            raise
        stats = {**dict(totals), "windows": len(windows), "entity_decisions": dict(ent_dec),
                 "record_decisions": dict(rec_dec), "turns": len(session.turns), "turns_covered": len(covered),
                 "seconds": round(time.time() - t0, 2)}
        done = {"op": "session_done", "session": session.index, "date": session.date.isoformat(), "stats": stats}
        self.store.apply(done)
        all_ops.append(done)
        EntryStore.append_ops(self.ops_path, all_ops)  # ops.jsonl is the record of what is done
        audit_dir = self.out_dir / "sessions"
        audit_dir.mkdir(parents=True, exist_ok=True)
        with open(audit_dir / f"session_{session.index:02d}.json", "w", encoding="utf-8") as f:
            json.dump({"session": session.index, "date": session.date.isoformat(), "windows": audit,
                       "ops": all_ops}, f, ensure_ascii=False, indent=1)
        return all_ops

    def _make_ops(self, session: Session, ext: dict, decisions: dict) -> list[dict[str, Any]]:
        date_iso = session.date.isoformat()
        ops: list[dict[str, Any]] = []
        ent_turns: dict[str, list[str]] = {}
        for r in ext["records"]:
            for ref in r["entities"]:
                lst = ent_turns.setdefault(ref, [])
                lst.extend(t for t in r["turns"] if t not in lst)
        eid_map: dict[str, str] = {}
        for e in ext["entities"]:
            d = decisions["entities"].get(e["ref"], {"decision": "new"})
            if d["decision"] == "same":
                eid_map[e["ref"]] = d["target"]
                ops.append({"op": "entity_mention", "id": d["target"], "session": session.index, "date": date_iso,
                            "turns": ent_turns.get(e["ref"], []),
                            "add_aliases": _dedup([e["name"], *e["aliases"], *d.get("add_aliases", [])]),
                            "status": e["status"], "time": e["time"]})
            else:
                nid = self.store.new_entity_id()
                eid_map[e["ref"]] = nid
                life = {"session": session.index, "date": date_iso, "time": e["time"]}
                ops.append({"op": "new_entity", "id": nid, "session": session.index, "date": date_iso,
                            "turns": ent_turns.get(e["ref"], []),
                            "entity": {"type": e["type"], "name": e["name"], "aliases": e["aliases"],
                                       "owner": e["owner"], "description": e["description"], "count": e["count"],
                                       "acquired": life if e["status"] == "acquired" else None,
                                       "lost": life if e["status"] == "lost" else None}})
        for r in ext["records"]:
            d = decisions["records"].get(r["ref"], {"decision": "new"})
            ents = _dedup([eid_map[x] for x in r["entities"] if x in eid_map])
            if d["decision"] == "same":
                ops.append({"op": "record_mention", "id": d["target"], "session": session.index, "date": date_iso,
                            "turns": r["turns"], "mention_what": r["what"], "add_detail": d.get("add_detail", ""),
                            "entities": ents, "time": r["time"]})
            else:
                rid = self.store.new_record_id()
                rec = {k: r[k] for k in ("subject", "others", "kind", "domain", "what", "item", "quantity",
                                         "time_expr", "time", "model_time", "turns")}
                rec["entities"] = ents
                ops.append({"op": "new_record", "id": rid, "session": session.index, "date": date_iso,
                            "record": rec, "maybe_same_as": d["target"] if d["decision"] == "uncertain" else None})
        return ops
