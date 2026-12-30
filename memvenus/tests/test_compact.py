"""The compact profiles: numbered yes/maybe verdicts, size-based batches, grouping by label in code,
the slimmer view, compact plain-fact lines, short-key extraction and the strict alignment trigger."""
import json
import re
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from memvenus.cli import _check_settings, resolve_read_settings
from memvenus.llm import FakeClient, LLMError, parse_json_text
from memvenus.locomo import Conversation, Session, Turn
from memvenus.plainfacts import PlainFactReader, load_plain_facts
from memvenus.prompts import READ_PROMPTS, prompt_hash
from memvenus.reader import (READ_PROFILES, ReadPath, compact_text, normalize_compact_selection,
                              prefilter)
from memvenus.store import EntryStore
from memvenus.writer import WritePath, normalize_extraction, strict_candidates
from tests.test_plainfacts import conv as pf_conv
from tests.test_plainfacts import write_build

COMPACT = {k: v for k, v in READ_PROFILES["compact"].items()}


def books_conv():
    s1 = Session(1, "1:00 pm on 10 January, 2023", datetime(2023, 1, 10, 13, 0), [
        Turn("D1:1", "Tim", "I just finished Moby-Dick and started Dune."), Turn("D1:2", "John", "Nice!"),
        Turn("D1:3", "Tim", "I also went hiking.")])
    s2 = Session(2, "2:00 pm on 1 February, 2023", datetime(2023, 2, 1, 14, 0), [
        Turn("D2:1", "Tim", "Dune was great, and I read The Hobbit too."), Turn("D2:2", "Tim", "The Hobbit is short."),
        Turn("D2:3", "Tim", "One more thing about Dune: the ending.")])
    return Conversation("t-books", "Tim", "John", [s1, s2], [])


def books_store():
    def op(rid, session, date, what, item, turns):
        return {"op": "new_record", "id": rid, "session": session, "date": date,
                "record": {"subject": "Tim", "others": [], "kind": "event", "domain": "media", "what": what,
                           "item": item, "time": None, "turns": turns, "entities": []}}
    return EntryStore.replay("t-books", [
        op("R1", 1, "2023-01-10", "Tim read Moby-Dick.", "Moby-Dick", ["D1:1"]),
        op("R2", 1, "2023-01-10", "Tim went hiking.", "hiking", ["D1:3"]),
        op("R3", 1, "2023-01-10", "Tim read Dune.", "Dune", ["D1:1", "D2:1", "D2:3"]),
        {"op": "session_done", "session": 1, "date": "2023-01-10", "stats": {}},
        op("R4", 2, "2023-02-01", "Tim read The Hobbit.", "The Hobbit", ["D2:1", "D2:2"]),
        {"op": "session_done", "session": 2, "date": "2023-02-01", "stats": {}}])


class RetryingFake(FakeClient):
    """FakeClient with ChatClient's format retries (an invalid output is shown and asked again)."""

    def complete_json(self, messages, *, stage, validate=None, format_retries=2, meta=None, max_tokens=None):
        last = None
        for _ in range(format_retries + 1):
            obj = parse_json_text(self.complete(messages, stage=stage, want_json=True, meta=meta))
            try:
                return validate(obj) if validate is not None else obj
            except ValueError as e:
                last = e
        raise LLMError(f"invalid after retries: {last}")


class CompactSelectionTest(unittest.TestCase):
    def test_numbers_map_to_ids_and_the_count_is_checked(self):
        out = normalize_compact_selection({"yes": [[1, "pottery"], [3, "Biscuit", 2], [1, "again"]], "maybe": [2],
                                           "no": 0}, ["R5", "R9", "N2"])
        self.assertEqual([(x["id"], x["label"], x["units"], x["verdict"]) for x in out],
                         [("R5", "pottery", 1, "yes"), ("N2", "Biscuit", 2, "yes"), ("R9", "", 1, "maybe")])
        ids = [f"R{i}" for i in range(1, 31)]
        ok = normalize_compact_selection({"yes": [{"n": 2, "label": "x"}], "maybe": ["4"], "no": 27}, ids)
        self.assertEqual([x["id"] for x in ok], ["R2", "R4"])  # 2 + 27 = 29 of 30: within the tolerance
        for bad in ({"yes": [[1, "x"]], "maybe": [], "no": 5},     # 6 of 30 judged
                    {"yes": [[1, "x"]], "maybe": []},              # no count at all
                    {"yes": [[k, "x"] for k in range(31, 40)], "maybe": [], "no": 30}):  # numbers out of range
            with self.assertRaises(ValueError):
                normalize_compact_selection(bad, ids)
        self.assertEqual(len(normalize_compact_selection({"yes": [[1, "x"]], "maybe": [], "no": 5}, ids,
                                                         check_count=False)), 1)

    def test_the_last_retry_is_accepted_without_the_count(self):
        conv = books_conv()
        replies = []

        def responder(stage, messages):
            replies.append(messages[1]["content"])
            return {"yes": [[1, "Moby-Dick"]], "maybe": [], "no": 0}  # always miscounted

        reader = ReadPath(RetryingFake(responder), conv, books_store(), **{**COMPACT, "batch_size": 30})
        lines = [(f"R{i}", f"line {i}") for i in range(1, 31)]
        parsed = {"qtype": "list", "focus": "books", "count_unit": None, "time_start": None, "time_end": None}
        selected = reader.select_lines("Which books?", parsed, lines)
        self.assertEqual(list(selected), ["R1"])
        self.assertEqual(len(replies), 3)

    def test_batches_by_size_without_a_small_last_batch(self):
        reader = ReadPath(None, books_conv(), books_store(), batch_tokens=100, batch_size=150)
        lines = [(f"R{i}", "x" * 40) for i in range(25)]  # 11 tokens each, 275 in all
        self.assertEqual([len(b) for b in reader.batches(lines)], [8, 9, 8])
        reader.batch_size = 5
        self.assertEqual([len(b) for b in reader.batches(lines)], [5] * 5)
        self.assertEqual(reader.batches([]), [])
        v0 = ReadPath(None, books_conv(), books_store())
        self.assertEqual([len(b) for b in v0.batches(lines * 4)], [80, 20])

    def test_prefilter_keeps_the_closest_lines_in_order(self):
        lines = [("R1", "Tim read Dune"), ("R2", "Tim went hiking"), ("R3", "Tim read a book about birds"),
                 ("R4", "John cooked pasta")]
        self.assertEqual([i for i, _ in prefilter(lines, "Which books did Tim read?", 2)], ["R1", "R3"])


class CompactReaderTest(unittest.TestCase):
    def test_numbered_lines_code_groups_and_slim_view(self):
        seen = {}

        def responder(stage, messages):
            if stage == "parse":
                return {"qtype": "list", "people": ["Tim"], "focus": "books Tim has read"}
            if stage == "select":
                seen["user"] = messages[1]["content"]
                return {"yes": [[1, "Moby-Dick"], [3, "Dune"], [4, "The Hobbit"]], "maybe": [2], "no": 0}
            raise AssertionError(f"no {stage} call in the compact profile")

        trace = ReadPath(FakeClient(responder), books_conv(), books_store(), **COMPACT).augment(
            "What books has Tim read?")
        self.assertEqual(seen["user"], "Entries 1-4:\nTold 2023-01-10:\n1. Tim read Moby-Dick.\n2. Tim went hiking.\n"
                                       "3. Tim read Dune.\nTold 2023-02-01:\n4. Tim read The Hobbit.")
        self.assertNotRegex(seen["user"], r"\bR\d")
        view = trace["view"]
        self.assertIn("Matching items: 3\n1. Moby-Dick: [told 2023-01-10] Tim read Moby-Dick.\n", view)
        # D1:1 is quoted once (under Moby-Dick); Dune gets its next two turns; a maybe entry gets one
        self.assertEqual(view.count("D1:1 ("), 1)
        self.assertEqual(trace["view_turns"], ["D1:1", "D2:1", "D2:3", "D2:2", "D1:3"])
        self.assertIn("Possibly relevant (judged uncertain; include only if the context supports it):\n"
                      "- [told 2023-01-10] Tim went hiking.\n    D1:3 (2023-01-10) Tim:", view)
        self.assertEqual(trace["select_info"], {"select_lines": 4, "select_batches": 1})
        no_maybe_quotes = ReadPath(FakeClient(responder), books_conv(), books_store(),
                                       **{**COMPACT, "quotes_maybe": 0}).augment("What books has Tim read?")
        self.assertNotIn("D1:3 (", no_maybe_quotes["view"])

    def test_compact_text(self):
        self.assertEqual(compact_text("Tim went hiking.", "Tim"), "Tim went hiking.")
        self.assertEqual(compact_text("She adopted a  puppy.", "Kim"), "Kim: She adopted a puppy.")

    def test_occurrence_count_without_alignment_is_not_called_a_count(self):
        def responder(stage, messages):
            if stage == "parse":
                return {"qtype": "count", "people": ["Tim"], "focus": "times Tim read a book",
                        "count_unit": "occurrences"}
            return {"yes": [[1, "Moby-Dick"], [3, "Dune"]], "maybe": [], "no": 2}

        reader = ReadPath(FakeClient(responder), books_conv(), books_store(), **COMPACT)
        self.assertFalse(reader.aligned)
        view = reader.augment("How many times did Tim read a book?")["view"]
        self.assertIn("Matching entries: 2, listed below (not de-duplicated", view)
        self.assertNotIn("EntryStore count", view)

    def test_flat_view_with_the_model_selector(self):
        def responder(stage, messages):
            if stage == "parse":
                return {"qtype": "count", "people": ["Tim"], "focus": "books Tim has read", "count_unit": "things"}
            return {"yes": [[3, "Dune"], [1, "Moby-Dick"]], "maybe": [2], "no": 1}

        trace = ReadPath(FakeClient(responder), books_conv(), books_store(),
                             **READ_PROFILES["compact_flat"]).augment("How many books has Tim read?")
        lines = trace["view"].splitlines()
        self.assertEqual(lines[:3], ["Memory notes for: How many books has Tim read?",
                                     "Interpretation: count, counting things - books Tim has read",
                                     "Relevant notes, oldest first (2):"])
        self.assertEqual(lines[3], "- [told 2023-01-10] Tim read Moby-Dick.")  # oldest first, labels not shown
        self.assertNotRegex(trace["view"], r"EntryStore count|Matching items|Matching entries")
        self.assertIn("Possibly relevant (judged uncertain; include only if the context supports it):\n"
                      "- [told 2023-01-10] Tim went hiking.", trace["view"])


class CompactPlainFactsTest(unittest.TestCase):
    def test_lines_and_view(self):
        seen = {}

        def responder(stage, messages):
            if stage == "parse":
                return {"qtype": "list", "people": ["Kim"], "focus": "Kim's scooter"}
            seen["user"] = messages[1]["content"]
            return {"yes": [[1, "Vespa"], [2, "Vespa"]], "maybe": [3], "no": 0}

        c = pf_conv()
        with tempfile.TemporaryDirectory() as d:
            write_build(Path(d))
            trace = PlainFactReader(FakeClient(responder), c, load_plain_facts(d, c), **COMPACT).augment(
                "What about Kim's scooter?")
        self.assertEqual(seen["user"].splitlines(), [
            "Entries 1-3:", "Told 2023-03-03:", "1. Kim bought a Vespa scooter yesterday.",
            "2. Vespa scooter (also called my scooter): Kim's new scooter. Newly acquired.",
            "Told 2023-04-09:", "3. Kim rode the Vespa to Lisbon."])
        view = trace["view"]
        self.assertIn('- [told 2023-03-03] Kim bought a Vespa scooter yesterday.\n    D1:1 (2023-03-03) Kim:', view)
        self.assertEqual(trace["view_turns"], ["D1:1", "D2:1"])  # the entity's turn D1:1 is not quoted again
        self.assertIn("- [told 2023-04-09] Kim rode the Vespa to Lisbon.\n    D2:1 (2023-04-09) Kim:", view)


class CompactWriteTest(unittest.TestCase):
    def test_short_keys(self):
        s = Session(1, "1:00 pm on 3 March, 2023", datetime(2023, 3, 3, 13, 0), [
            Turn("D1:1", "Kim", "We adopted a puppy yesterday!"), Turn("D1:2", "Lee", "Aww.")])
        ext = normalize_extraction({
            "entities": [{"ref": "n1", "type": "pet", "name": "Biscuit", "aka": ["the pup"], "owner": "kim",
                          "desc": "Kim's puppy", "status": "acquired", "when": "yesterday"}],
            "records": [{"who": "Kim", "kind": "event", "what": "Kim adopted a puppy named Biscuit with Lee.",
                         "item": "puppy", "when": "yesterday", "others": [["Lee", "with"]], "qty": 1,
                         "ents": ["n1"], "turns": ["D1:1", "D1:9"]}]}, s, ["Kim", "Lee"])
        r, e = ext["records"][0], ext["entities"][0]
        self.assertEqual((r["ref"], r["subject"], r["domain"], r["quantity"], r["entities"], r["turns"]),
                         ("r1", "Kim", "other", 1, ["n1"], ["D1:1"]))
        self.assertEqual(r["others"], [{"name": "Lee", "role": "with"}])
        self.assertEqual((r["time"]["start"], r["time"]["source"]), ("2023-03-02", "rule"))
        self.assertEqual((e["aliases"], e["owner"], e["description"]), (["the pup"], "Kim", "Kim's puppy"))
        self.assertEqual(e["time"]["start"], "2023-03-02")

    def test_compact_build_asks_for_short_keys_and_skips_alignment(self):
        calls = []

        def responder(stage, messages):
            calls.append((stage, messages))
            user = messages[1]["content"]
            return {"records": [{"who": spk, "kind": "event", "what": f"{spk} said {text}", "item": "talk",
                                 "turns": [dia]}
                                for dia, spk, text in re.findall(r"^\[(D\d+:\d+)\] (\w+): (.*)$", user, re.M)]}

        conv = books_conv()
        with tempfile.TemporaryDirectory() as d:
            led = WritePath(FakeClient(responder), conv, d, align=False, extract_format="compact").build()
        self.assertEqual({st for st, _ in calls}, {"extract"})
        self.assertIn('"who"', calls[0][1][0]["content"])
        self.assertNotIn("Date helper", calls[0][1][1]["content"])
        self.assertEqual(len(led.records), 6)  # the same "talk" item in every session stays separate
        self.assertFalse(ReadPath(None, conv, led).aligned)

    def test_strict_trigger_keeps_same_name_and_same_item_candidates(self):
        def ent(eid, name, aliases=()):
            return {"op": "new_entity", "id": eid, "session": 1, "date": "2023-01-10", "turns": [],
                    "entity": {"type": "possession", "name": name, "aliases": list(aliases), "owner": "Tim",
                               "description": "", "count": 1}}

        def rec(rid, item, ents=()):
            return {"op": "new_record", "id": rid, "session": 1, "date": "2023-01-10",
                    "record": {"subject": "Tim", "others": [], "kind": "event", "domain": "other", "what": item,
                               "item": item, "time": None, "turns": [], "entities": list(ents)}}

        led = EntryStore.replay("t", [ent("N1", "Ferrari", ["new car"]), ent("N2", "bike"), rec("R1", "Ferrari"),
                                  rec("R2", "car service", ["N1"]), rec("R3", "bike ride", ["N2"])])
        ext = {"entities": [{"ref": "n1", "name": "new car", "aliases": []}],
               "records": [{"ref": "r1", "item": "Ferrari", "entities": []},
                           {"ref": "r2", "item": "oil change", "entities": ["n1"]},
                           {"ref": "r3", "item": "oil change", "entities": []}]}
        ents, recs, diffs = strict_candidates(ext, led, {"n1": ["N1", "N2"]},
                                              {"r1": ["R1", "R2"], "r2": ["R2", "R3"], "r3": ["R2", "R3"]},
                                              {"r1": ["R2"], "r2": [], "r3": []})
        self.assertEqual(ents, {"n1": ["N1"]})
        self.assertEqual(recs, {"r1": ["R1"], "r2": ["R2"], "r3": []})
        self.assertEqual(diffs, {"r1": [], "r2": [], "r3": []})


class SettingsTest(unittest.TestCase):
    def test_read_profiles_and_overrides(self):
        server_cfg = {"batch_size": 80, "max_view_entries": 60, "quotes_per_entry": 3}
        v0 = resolve_read_settings(server_cfg)
        self.assertEqual({k: v0[k] for k in READ_PROFILES["v0"]}, READ_PROFILES["v0"])
        self.assertEqual((v0["profile"], v0["read_prompts_sha256"]), ("v0", prompt_hash(READ_PROMPTS)))
        compact = resolve_read_settings(server_cfg, "compact", ["prefilter_k=200", "group_mode=model"])
        self.assertEqual({k: compact[k] for k in READ_PROFILES["compact"]},
                         {**READ_PROFILES["compact"], "prefilter_k": 200, "group_mode": "model"})
        self.assertNotEqual(compact["read_prompts_sha256"], v0["read_prompts_sha256"])
        for bad in (({"batch_sise": 80}, None, None), ({}, "fast", None), ({}, "compact", ["bogus=1"])):
            with self.assertRaises(SystemExit):
                resolve_read_settings(*bad)

    def test_settings_files_and_old_builds(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "build_settings.json"
            p.write_text(json.dumps({"align": True, "k_records": 6}), encoding="utf-8")  # an old build
            _check_settings(p, {"align": True, "k_records": 6, "extract_format": "full"}, {"extract_format": "full"})
            with self.assertRaises(SystemExit):
                _check_settings(p, {"align": True, "k_records": 6, "extract_format": "compact"},
                                {"extract_format": "full"})
            q = Path(d) / "new" / "read_settings.json"
            _check_settings(q, {"profile": "compact"})
            self.assertEqual(json.loads(q.read_text(encoding="utf-8")), {"profile": "compact"})


if __name__ == "__main__":
    unittest.main()
