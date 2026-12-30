"""Write and read paths with a scripted model: the Ferrari case and occurrence counting."""
import re
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from memvenus.llm import FakeClient
from memvenus.locomo import QA, Conversation, Session, Turn
from memvenus.reader import ReadPath
from memvenus.store import EntryStore
from memvenus.writer import WritePath


def ferrari_conv():
    s1 = Session(1, "4:45 pm on 26 March, 2023", datetime(2023, 3, 26, 16, 45), [
        Turn("D1:1", "Calvin", "I just got a new car and it's amazing! Finally owning a luxury car was a dream come true."),
        Turn("D1:2", "Dave", "Congrats, Calvin!")])
    s2 = Session(2, "1:12 pm on 3 August, 2023", datetime(2023, 8, 3, 13, 12), [
        Turn("D2:1", "Calvin", "I just took my Ferrari for a service and it was so stressful."),
        Turn("D2:2", "Dave", "I can relate.")])
    s3 = Session(3, "9:39 am on 15 October, 2023", datetime(2023, 10, 15, 9, 39), [
        Turn("D3:1", "Calvin", "Last week, I got a new Ferrari! It's a masterpiece on wheels."),
        Turn("D3:2", "Dave", "Congratulations on the new Ferrari!")])
    qa = [QA("t-ferrari", 0, "How many Ferraris does Calvin own?", "two", 1, ["D1:1", "D3:1"], "two")]
    return Conversation("t-ferrari", "Calvin", "Dave", [s1, s2, s3], qa)


def rec(ref, what, item, kind="event", domain="purchase", ents=(), turns=(), time_expr=""):
    return {"ref": ref, "subject": "Calvin", "others": [], "kind": kind, "domain": domain, "what": what,
            "item": item, "quantity": None, "time_expr": time_expr, "time_start": None, "time_end": None,
            "entities": list(ents), "turns": list(turns)}


EXTRACT = {
    1: {"entities": [{"ref": "n1", "type": "possession", "name": "luxury car", "aliases": ["new car"], "owner": "Calvin",
                      "description": "Calvin's new luxury car", "count": 1, "status": "acquired",
                      "time_expr": "", "time_start": None, "time_end": None}],
        "records": [rec("r1", "Calvin bought a new luxury car.", "luxury car", ents=["n1"], turns=["D1:1"])]},
    2: {"entities": [{"ref": "n1", "type": "possession", "name": "Ferrari", "aliases": [], "owner": "Calvin",
                      "description": "Calvin's Ferrari", "count": 1, "status": ""}],
        "records": [rec("r1", "Calvin took his Ferrari for a service.", "Ferrari service", domain="other",
                        ents=["n1"], turns=["D2:1"], time_expr="just")]},
    3: {"entities": [{"ref": "n1", "type": "possession", "name": "Ferrari", "aliases": ["new Ferrari"], "owner": "Calvin",
                      "description": "Calvin's new Ferrari", "count": 1, "status": "acquired", "time_expr": "last week"}],
        "records": [rec("r1", "Calvin got a new Ferrari.", "Ferrari", ents=["n1"], turns=["D3:1", "D3:2"],
                        time_expr="last week")]},
}


class FerrariTest(unittest.TestCase):
    def setUp(self):
        self.align_prompts = {}

        def responder(stage, messages):
            user = messages[1]["content"] if len(messages) > 1 else messages[0]["content"]
            if stage == "extract":
                return EXTRACT[int(re.search(r"Session (\d+) date", user).group(1))]
            if stage == "align":
                n = int(re.search(r"NEW ITEMS FROM SESSION (\d+)", user).group(1))
                self.align_prompts[n] = user
                if n == 2:
                    return {"entities": [{"ref": "n1", "decision": "same", "target": "N1", "add_aliases": ["Ferrari"]}],
                            "records": [{"ref": "r1", "decision": "new"}]}
                return {"entities": [{"ref": "n1", "decision": "new"}], "records": [{"ref": "r1", "decision": "new"}]}
            if stage == "parse":
                return {"qtype": "count", "people": ["Calvin"], "focus": "Ferraris that Calvin owns",
                        "count_unit": "things", "current_only": True, "include_plans": False,
                        "time_start": None, "time_end": None}
            if stage == "select":
                return {"yes": [{"id": "N1", "label": "Ferrari"}, {"id": "N2", "label": "Ferrari"},
                                {"id": "R1", "label": "Ferrari"}, {"id": "R3", "label": "Ferrari"}],
                        "no": ["R2"]}
            if stage == "group":
                return {"groups": [{"label": "Ferrari bought in March 2023", "members": ["N1", "R1"], "units": 1},
                                   {"label": "new Ferrari bought in October 2023", "members": ["N2", "R3"], "units": 1}]}
            raise AssertionError(stage)

        self.client = FakeClient(responder)
        self.conv = ferrari_conv()

    def test_write_then_read(self):
        with tempfile.TemporaryDirectory() as d:
            w = WritePath(self.client, self.conv, d)
            led = w.build()
            # session 1 has nothing to align against; sessions 2 and 3 do
            self.assertEqual([s for s, _ in self.client.calls].count("align"), 2)
            self.assertIn("candidates: N1", self.align_prompts[2])
            self.assertEqual(sorted(led.entities), ["N1", "N2"])
            self.assertIn("Ferrari", led.entities["N1"]["aliases"])
            self.assertEqual([m["session"] for m in led.entities["N1"]["mentions"]], [1, 2])
            self.assertEqual(led.records["R2"]["entities"], ["N1"])
            self.assertEqual(led.records["R3"]["entities"], ["N2"])
            self.assertEqual(led.records["R3"]["time"]["start"], "2023-10-02")  # "last week" resolved in code
            self.assertTrue(led.entities["N2"]["acquired"])
            replayed = EntryStore.load(w.ops_path, self.conv.sample_id)
            self.assertEqual(replayed.snapshot(), led.snapshot())

            trace = ReadPath(self.client, self.conv, led).augment("How many Ferraris does Calvin own?")
            self.assertEqual(trace["result"]["type"], "count_things")
            self.assertEqual(trace["result"]["count"], 2)
            self.assertIn("Entry count: 2", trace["view"])
            self.assertIn("D3:1", trace["view_turns"])

            # resuming does no new model calls
            n_calls = len(self.client.calls)
            WritePath(self.client, self.conv, d).build()
            self.assertEqual(len(self.client.calls), n_calls)


class WindowedSessionTest(unittest.TestCase):
    """A 12-turn session is written as two windows; the first window's extraction is truncated."""

    def test_truncation_salvage_and_same_session_alignment(self):
        import json as _json
        from memvenus.llm import TruncatedOutput

        turns = [Turn(f"D1:{i}", "Kim" if i % 2 else "Lee", f"line {i}") for i in range(1, 13)]
        conv = Conversation("t-win", "Kim", "Lee",
                            [Session(1, "1:00 pm on 3 March, 2023", datetime(2023, 3, 3, 13, 0), turns)], [])

        def rec_json(ref, what, turn, kind="event", item=None):
            return {"ref": ref, "subject": "Kim", "kind": kind, "domain": "health", "what": what,
                    "item": item or what.split()[-1].strip("."), "turns": [turn]}

        looping = '{"entities": [], "records": [' + ", ".join(_json.dumps(r) for r in [
            rec_json("r1", "Kim had a dentist appointment.", "D1:1", item="dentist appointment"),
            rec_json("r2", "Kim has a sore tooth.", "D1:3", "fact"),
            *[rec_json(f"r{i}", f"Kim feels nervous about dentists {i}.", "D1:1", "fact") for i in range(3, 9)],
        ]) + ', {"ref": "r9", "subj'
        seen_align = []

        def responder(stage, messages):
            user = messages[1]["content"]
            if stage == "extract":
                if "turns D1:1 to D1:10" in user:
                    return TruncatedOutput("truncated", looping)
                if "turns D1:4 to D1:10" in user:
                    return {"entities": [], "records": [rec_json("r1", "Kim adopted a cat.", "D1:8")]}
                if "turns D1:11 to D1:12" in user:
                    return {"entities": [], "records": [rec_json("r1", "Kim had the dentist appointment finished with a filling.",
                                                                 "D1:11", item="dentist appointment")]}
                raise AssertionError(user)
            if stage == "align":
                seen_align.append(user)
                return {"entities": [], "records": [{"ref": "r1", "decision": "same", "target": "R1",
                                                     "add_detail": "The filling was finished."}]}
            raise AssertionError(stage)

        with tempfile.TemporaryDirectory() as d:
            led = WritePath(FakeClient(responder), conv, d).build()
            whats = sorted(r["what"] for r in led.records.values())
            self.assertEqual(whats, ["Kim adopted a cat.", "Kim had a dentist appointment.", "Kim has a sore tooth."])
            dentist = next(r for r in led.records.values() if "dentist" in r["what"])
            self.assertEqual([m["turns"] for m in dentist["mentions"]], [["D1:1"], ["D1:11"]])
            self.assertIn("R1 [event;", seen_align[0])  # window 2 saw window 1's record as a candidate
            st = led.sessions_done[1]
            self.assertEqual((st["windows"], st["truncated_calls"], st["loop_records_cut"], st["reextracted_turns"]),
                             (2, 1, 6, 7))
            self.assertEqual(EntryStore.load(Path(d) / "ops.jsonl", "t-win").snapshot(), led.snapshot())


class SelectTruncationTest(unittest.TestCase):
    def _store(self):
        def op(rid, what):
            return {"op": "new_record", "id": rid, "session": 1, "date": "2023-01-10",
                    "record": {"subject": "Tim", "others": [], "kind": "fact", "domain": "media", "what": what,
                               "item": what, "time": None, "turns": [], "entities": []}}
        filler = [op(f"R{i}", f"Tim did chore number {i}.") for i in range(5, 25)]
        return EntryStore.replay("t", [op("R1", "Tim read Moby-Dick."), op("R2", "Tim went hiking."),
                                   op("R3", "Tim read Dune."), op("R4", "Tim cooked pasta."), *filler,
                                   {"op": "session_done", "session": 1, "date": "2023-01-10", "stats": {}}])

    def _run(self, select_reply):
        from memvenus.llm import TruncatedOutput

        def responder(stage, messages):
            if stage == "parse":
                return {"qtype": "list", "people": ["Tim"], "focus": "books Tim has read"}
            if stage == "select":
                return select_reply(messages)
            if stage == "group":
                ids = re.findall(r"^(R\d+) \[", messages[1]["content"], re.M)
                return {"groups": [{"label": i, "members": [i]} for i in ids]}
            raise AssertionError(stage)

        conv = Conversation("t", "Tim", "John", [Session(1, "1:00 pm on 10 January, 2023", datetime(2023, 1, 10, 13, 0), [])], [])
        return ReadPath(FakeClient(responder), conv, self._store()).augment("What books has Tim read?"), TruncatedOutput

    def test_runaway_no_list_keeps_yes_and_maybe(self):
        from memvenus.llm import TruncatedOutput
        looping = '{"yes": [{"id": "R1", "label": "Moby-Dick"}], "maybe": [{"id": "R3", "label": "Dune"}], "no": ["R2", "R4", ' + \
                  ", ".join(f'"R{i}"' for i in range(5, 400))
        trace, _ = self._run(lambda m: TruncatedOutput("truncated", looping))
        self.assertEqual(sorted(s["id"] for s in trace["selected"]), ["R1", "R3"])

    def test_loop_inside_yes_splits_the_batch(self):
        from memvenus.llm import TruncatedOutput
        calls = []

        def reply(messages):
            ids = re.findall(r"^(R\d+) \[", messages[1]["content"], re.M)
            calls.append(ids)
            if len(ids) > 6:  # large batches loop inside the "yes" list
                return TruncatedOutput("truncated", '{"yes": [{"id": "R1", "label": "Moby-Dick"}, {"id": "R1", "lab')
            return {"yes": [{"id": i, "label": i} for i in ids if i in ("R1", "R3")], "no": [i for i in ids if i not in ("R1", "R3")]}

        reader_trace, _ = self._run(reply)
        self.assertEqual(sorted(s["id"] for s in reader_trace["selected"]), ["R1", "R3"])
        self.assertEqual([len(c) for c in calls], [24, 12, 6, 6, 12, 6, 6])


class OccurrenceCountTest(unittest.TestCase):
    def test_plans_and_uncertain_duplicates(self):
        def op(rid, session, kind, what, maybe=None, start=None):
            return {"op": "new_record", "id": rid, "session": session, "date": f"2022-0{session}-10",
                    "record": {"subject": "Joanna", "others": [], "kind": kind, "domain": "activity", "what": what,
                               "item": "new hiking trail", "time": {"start": start, "end": start, "precision": "day",
                                                                     "expr": "", "source": "rule"} if start else None,
                               "turns": [], "entities": []},
                    "maybe_same_as": maybe}
        led = EntryStore.replay("t", [
            op("R1", 1, "event", "Joanna found an awesome hiking trail.", start="2022-01-09"),
            op("R2", 2, "event", "Joanna found more amazing trails.", start="2022-02-08"),
            op("R3", 3, "plan", "Joanna plans to check out a new trail this weekend."),
            op("R4", 4, "event", "Joanna mentioned finding trails again.", maybe="R2", start="2022-02-09"),
            {"op": "session_done", "session": 4, "date": "2022-04-10", "stats": {}},
        ])

        def responder(stage, messages):
            if stage == "parse":
                return {"qtype": "count", "people": ["Joanna"], "focus": "times Joanna found new hiking trails",
                        "count_unit": "occurrences"}
            if stage == "select":
                return {"yes": [{"id": i, "label": "new hiking trail"} for i in ("R1", "R2", "R3", "R4")], "no": []}
            raise AssertionError(stage)

        conv = Conversation("t", "Joanna", "Nate",
                            [Session(4, "1:00 pm on 10 April, 2022", datetime(2022, 4, 10, 13, 0), [])], [])
        trace = ReadPath(FakeClient(responder), conv, led).augment("How many times has Joanna found new hiking trails?")
        res = trace["result"]
        self.assertEqual((res["count"], res["count_max"]), (2, 3))
        self.assertEqual(res["counted"], ["R1", "R2"])
        self.assertEqual(res["uncertain"], ["R4"])
        self.assertEqual(res["not_counted"], ["R3"])
        self.assertIn("Entry count: 2 (or 3", trace["view"])


if __name__ == "__main__":
    unittest.main()
