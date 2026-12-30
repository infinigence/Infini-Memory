"""The same-budget plain-fact control: fact export from build audits, scope, selection lines, view."""
import json
import re
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from memvenus.llm import FakeClient
from memvenus.locomo import Conversation, Session, Turn
from memvenus.plainfacts import PlainFactReader, entity_text, load_plain_facts


def conv():
    s1 = Session(1, "1:00 pm on 3 March, 2023", datetime(2023, 3, 3, 13, 0), [
        Turn("D1:1", "Kim", "I finally got a Vespa yesterday!"), Turn("D1:2", "Lee", "Nice! I read Moby-Dick.")])
    s2 = Session(2, "2:00 pm on 9 April, 2023", datetime(2023, 4, 9, 14, 0), [
        Turn("D2:1", "Kim", "I rode my Vespa to Lisbon."), Turn("D2:2", "Lee", "Cool.")])
    return Conversation("t-pf", "Kim", "Lee", [s1, s2], [])


def write_build(root: Path):
    def rec(ref, subject, what, turns, ents=()):
        return {"ref": ref, "subject": subject, "kind": "event", "what": what, "item": what, "turns": list(turns),
                "entities": list(ents)}

    audits = {
        1: {"windows": [{"extraction": {
            "entities": [{"ref": "n1", "type": "possession", "name": "Vespa scooter", "aliases": ["my scooter"],
                          "owner": "Kim", "description": "Kim's new scooter", "count": 1, "status": "acquired"}],
            "records": [rec("r1", "Kim", "Kim bought a Vespa scooter yesterday.", ["D1:1"], ["n1"]),
                        rec("r2", "Lee", "Lee read Moby-Dick.", ["D1:2"])]}}]},
        2: {"windows": [{"extraction": {
            "entities": [],
            "records": [rec("r1", "Kim", "Kim rode the Vespa to Lisbon.", ["D2:1"])]}}]},
    }
    for n, a in audits.items():
        d = root / "store" / "t-pf" / "sessions"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"session_{n:02d}.json").write_text(json.dumps(a), encoding="utf-8")


class PlainFactsTest(unittest.TestCase):
    def test_export_is_the_extraction_flattened(self):
        with tempfile.TemporaryDirectory() as d:
            write_build(Path(d))
            facts = load_plain_facts(d, conv())
        self.assertEqual([f["id"] for f in facts], ["F1", "F2", "F3", "F4"])
        self.assertEqual([f["date"] for f in facts], ["2023-03-03"] * 3 + ["2023-04-09"])
        self.assertEqual(facts[0]["text"], "Kim bought a Vespa scooter yesterday.")
        self.assertEqual(facts[2]["text"], "Vespa scooter (also called my scooter): Kim's new scooter. Newly acquired.")
        self.assertEqual(facts[2]["turns"], ["D1:1"])  # an entity is quoted with the turns of its records
        self.assertEqual(entity_text({"name": "goldfish", "owner": "Lee", "count": 2, "description": "pets"}),
                         "goldfish: pets. Belongs to Lee. Count: 2.")

    def test_missing_session_audit_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            write_build(Path(d))
            (Path(d) / "store/t-pf/sessions/session_02.json").unlink()
            with self.assertRaises(FileNotFoundError):
                load_plain_facts(d, conv())
            self.assertEqual(len(load_plain_facts(d, conv(), allow_partial=True)), 3)

    def test_reader_scope_selection_and_view(self):
        seen = {}

        def responder(stage, messages):
            if stage == "parse":
                return {"qtype": "list", "people": ["Kim"], "focus": "places Kim rode the Vespa to"}
            if stage == "select":
                seen["lines"] = messages[1]["content"]
                return {"yes": [{"id": "F4", "label": "Lisbon"}], "maybe": [{"id": "F1", "label": "Vespa"}],
                        "no": ["F3"]}
            raise AssertionError(stage)

        c = conv()
        with tempfile.TemporaryDirectory() as d:
            write_build(Path(d))
            reader = PlainFactReader(FakeClient(responder), c, load_plain_facts(d, c))
            trace = reader.augment("Where has Kim ridden the Vespa?")
        self.assertNotIn("Moby-Dick", seen["lines"])  # Lee's fact is outside Kim's scope
        self.assertIn("F4 [told 2023-04-09] Kim rode the Vespa to Lisbon.", seen["lines"])
        self.assertEqual(trace["scope_records"], 3)
        view = trace["view"]
        self.assertLess(view.index("Relevant notes, oldest first (1):"), view.index("Possibly relevant"))
        self.assertIn('D2:1 (2023-04-09) Kim: "I rode my Vespa to Lisbon."', view)
        self.assertEqual(trace["view_turns"], ["D2:1", "D1:1"])
        self.assertNotRegex(view, r"EntryStore count|Matching items")


if __name__ == "__main__":
    unittest.main()
