"""The store state and its append-only operation log.

The op log (ops.jsonl) is the source of truth; entities and records are obtained by
replaying it. A session's ops are only kept on reload if its closing `session_done` op
was written, so a crash in the middle of a session never leaves half a session behind.

Op types
  new_entity      {"id", "session", "date", "entity": {...}, "turns"}
  entity_mention  {"id", "session", "date", "turns", "add_aliases", "status", "time"}
  new_record      {"id", "session", "date", "record": {...}, "maybe_same_as"}
  record_mention  {"id", "session", "date", "turns", "mention_what", "add_detail", "entities", "time"}
  session_done    {"session", "date", "stats"}
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

OP_TYPES = {"new_entity", "entity_mention", "new_record", "record_mention", "session_done"}


class EntryStore:
    def __init__(self, sample_id: str):
        self.sample_id = sample_id
        self.entities: dict[str, dict[str, Any]] = {}
        self.records: dict[str, dict[str, Any]] = {}
        self.sessions_done: dict[int, dict[str, Any]] = {}
        self.n_ops = 0
        self._next = {"N": 1, "R": 1}

    # ----- ids ----------------------------------------------------------------
    def _bump(self, item_id: str) -> None:
        m = re.fullmatch(r"([NR])(\d+)", item_id)
        if m:
            self._next[m.group(1)] = max(self._next[m.group(1)], int(m.group(2)) + 1)

    def new_entity_id(self) -> str:
        i = f"N{self._next['N']}"
        self._next["N"] += 1
        return i

    def new_record_id(self) -> str:
        i = f"R{self._next['R']}"
        self._next["R"] += 1
        return i

    # ----- replay ---------------------------------------------------------------
    def apply(self, op: dict[str, Any]) -> None:
        kind = op.get("op")
        if kind not in OP_TYPES:
            raise ValueError(f"unknown op: {kind!r}")
        if kind == "new_entity":
            ent = dict(op["entity"])
            ent.update(id=op["id"], first_session=op["session"], first_date=op["date"], records=[],
                       mentions=[{"session": op["session"], "date": op["date"], "turns": list(op.get("turns", []))}])
            ent.setdefault("aliases", [])
            self.entities[op["id"]] = ent
            self._bump(op["id"])
        elif kind == "entity_mention":
            ent = self.entities[op["id"]]
            names = {ent["name"].lower(), *(a.lower() for a in ent["aliases"])}
            for a in op.get("add_aliases", []):
                if a and a.lower() not in names:
                    ent["aliases"].append(a)
                    names.add(a.lower())
            ent["mentions"].append({"session": op["session"], "date": op["date"], "turns": list(op.get("turns", []))})
            status = op.get("status")
            if status == "lost" and not ent.get("lost"):
                ent["lost"] = {"session": op["session"], "date": op["date"], "time": op.get("time")}
            if status == "acquired" and not ent.get("acquired"):
                ent["acquired"] = {"session": op["session"], "date": op["date"], "time": op.get("time")}
        elif kind == "new_record":
            rec = dict(op["record"])
            rec.update(id=op["id"], first_session=op["session"], first_date=op["date"], details=[],
                       maybe_same_as=op.get("maybe_same_as"),
                       mentions=[{"session": op["session"], "date": op["date"],
                                  "turns": list(rec.get("turns", [])), "what": rec.get("what", "")}])
            self.records[op["id"]] = rec
            for eid in rec.get("entities", []):
                if eid in self.entities and op["id"] not in self.entities[eid]["records"]:
                    self.entities[eid]["records"].append(op["id"])
            self._bump(op["id"])
        elif kind == "record_mention":
            rec = self.records[op["id"]]
            rec["mentions"].append({"session": op["session"], "date": op["date"],
                                    "turns": list(op.get("turns", [])), "what": op.get("mention_what", "")})
            if op.get("add_detail"):
                rec["details"].append(op["add_detail"])
            for eid in op.get("entities", []):
                if eid not in rec["entities"]:
                    rec["entities"].append(eid)
                if eid in self.entities and op["id"] not in self.entities[eid]["records"]:
                    self.entities[eid]["records"].append(op["id"])
            new_time = op.get("time")
            old_time = rec.get("time")
            if new_time and (not old_time or old_time.get("source") == "session") and new_time.get("source") != "session":
                rec["time"] = new_time
        elif kind == "session_done":
            self.sessions_done[int(op["session"])] = op.get("stats", {})
        self.n_ops += 1

    @classmethod
    def replay(cls, sample_id: str, ops: Iterable[dict[str, Any]]) -> "EntryStore":
        led = cls(sample_id)
        for op in ops:
            led.apply(op)
        return led

    # ----- persistence ------------------------------------------------------------
    @staticmethod
    def read_ops(path: str | Path) -> tuple[list[dict[str, Any]], int]:
        """Ops of completed sessions only, plus the number of discarded trailing ops."""
        path = Path(path)
        if not path.exists():
            return [], 0
        ops: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ops.append(json.loads(line))
                except json.JSONDecodeError:
                    break  # torn final line from an interrupted write
        last_done = max((i for i, op in enumerate(ops) if op.get("op") == "session_done"), default=-1)
        return ops[:last_done + 1], len(ops) - (last_done + 1)

    @classmethod
    def load(cls, path: str | Path, sample_id: str) -> "EntryStore":
        ops, dropped = cls.read_ops(path)
        if dropped:
            # Rewrite without the incomplete session so appends continue from a clean state.
            tmp = Path(path).with_suffix(".jsonl.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for op in ops:
                    f.write(json.dumps(op, ensure_ascii=False) + "\n")
            os.replace(tmp, path)
        return cls.replay(sample_id, ops)

    @staticmethod
    def append_ops(path: str | Path, ops: list[dict[str, Any]]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(op, ensure_ascii=False) + "\n" for op in ops)
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())

    def snapshot(self) -> dict[str, Any]:
        return {"sample_id": self.sample_id, "n_ops": self.n_ops,
                "sessions_done": sorted(self.sessions_done),
                "entities": list(self.entities.values()), "records": list(self.records.values())}

    def save_snapshot(self, path: str | Path) -> None:
        path = Path(path)
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.snapshot(), f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)

    # ----- queries --------------------------------------------------------------
    def record_sessions(self, rec: dict[str, Any]) -> list[int]:
        return sorted({m["session"] for m in rec["mentions"]})

    def all_turns(self) -> set[str]:
        out: set[str] = set()
        for rec in self.records.values():
            for m in rec["mentions"]:
                out.update(m["turns"])
        for ent in self.entities.values():
            for m in ent["mentions"]:
                out.update(m["turns"])
        return out
