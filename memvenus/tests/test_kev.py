"""The Kev selector: request wording, selection sizes and verdicts; the client's pinning, cache and offline mode."""
import hashlib
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from memvenus.kev import (CACHE_FILE, SAMPLE_FILE, KevClient, KevError, compact_legacy_cache, load_cache,
                           request_key)
from memvenus.llm import FakeClient
from memvenus.reader import READ_PROFILES, ReadPath
from tests.test_compact import books_conv, books_store

PROBS = {"Moby-Dick": 0.9, "hiking": 0.1, "Dune": 0.8, "Hobbit": 0.7}


class FakeKev:
    def __init__(self):
        self.calls = []

    def noul_many(self, states, question, meta=None):
        self.calls.append((states, question))
        return [next(p for word, p in PROBS.items() if word in s) for s in states]


def responder(parsed):
    def reply(stage, messages):
        if stage == "parse":
            return parsed
        raise AssertionError(f"no {stage} call with the Kev selector")
    return reply


class KevSelectorTest(unittest.TestCase):
    def reader(self, kev, parsed, **kw):
        opts = {**READ_PROFILES["compact_kev"], "kev_client": kev, **kw}
        return ReadPath(FakeClient(responder(parsed)), books_conv(), books_store(), **opts)

    def test_wording_sizes_and_verdicts(self):
        kev = FakeKev()
        parsed = {"qtype": "list", "people": ["Tim"], "focus": "books Tim has read"}
        trace = self.reader(kev, parsed, kev_frac=0.5, kev_min=1, kev_yes_share=0.5).augment("What books has Tim read?")
        states, question = kev.calls[0]
        self.assertEqual(states[0], "Note from a conversation between Tim and John, told on 2023-01-10: Tim read Moby-Dick.")
        self.assertEqual(states[3], "Note from a conversation between Tim and John, told on 2023-02-01: Tim read The Hobbit.")
        self.assertEqual(question, 'Could a complete answer to the question "What books has Tim read?" include or '
                                   'rely on this note? What has to be found: books Tim has read.')
        # 4 entries in scope: the top half (2) selected, the top half of those (1) "yes"
        self.assertEqual([(s["id"], s["verdict"], s["kev"]) for s in trace["selected"]],
                         [("R1", "yes", 0.9), ("R3", "maybe", 0.8)])
        self.assertEqual(trace["select_info"], {"select_lines": 4, "kev_selected": 2, "kev_yes": 1})
        view = trace["view"]
        self.assertIn("Matching items: 1\n1. Moby-Dick: [told 2023-01-10] Tim read Moby-Dick.", view)  # label = item
        self.assertIn("Possibly relevant (judged uncertain; include only if the context supports it):\n"
                      "- [told 2023-01-10] Tim read Dune.", view)

    def test_flat_view_keeps_the_entries_and_drops_the_grouping(self):
        parsed = {"qtype": "list", "people": ["Tim"], "focus": "books Tim has read"}
        opts = dict(kev_frac=0.5, kev_min=1, kev_yes_share=0.5)
        grouped = self.reader(FakeKev(), parsed, **opts).augment("What books has Tim read?")
        flat = self.reader(FakeKev(), parsed, view_format="flat", **opts).augment("What books has Tim read?")
        self.assertEqual(flat["selected"], grouped["selected"])
        self.assertEqual(flat["view_turns"], grouped["view_turns"])
        self.assertEqual(flat["view"], "\n".join([
            "Memory notes for: What books has Tim read?",
            "Interpretation: list - books Tim has read",
            "Relevant notes, oldest first (1):",
            "- [told 2023-01-10] Tim read Moby-Dick.",
            '    D1:1 (2023-01-10) Tim: "I just finished Moby-Dick and started Dune."',
            "Possibly relevant (judged uncertain; include only if the context supports it):",
            "- [told 2023-01-10] Tim read Dune.",
            '    D2:1 (2023-02-01) Tim: "Dune was great, and I read The Hobbit too."']))

    def test_minimum_and_time_restriction(self):
        kev = FakeKev()
        parsed = {"qtype": "other", "people": ["Tim"], "focus": "books", "time_start": "2023-01-01",
                  "time_end": "2023-12-31"}
        trace = self.reader(kev, parsed).augment("Which book did Tim read in 2023?")
        self.assertTrue(kev.calls[0][1].endswith("What has to be found: books. Time restriction: 2023-01-01 to 2023-12-31."))
        # 12% of 4 entries is below the minimum of 10, so all 4 are selected; round(0.35 * 4) = 1 "yes"
        self.assertEqual([s["verdict"] for s in trace["selected"]].count("yes"), 1)
        self.assertEqual(len(trace["selected"]), 4)

    def test_needs_a_client(self):
        with self.assertRaises(ValueError):
            self.reader(None, {"qtype": "list", "people": ["Tim"], "focus": "books"}).augment("What books has Tim read?")

    def test_similarity_candidates_keep_the_scope_budget(self):
        parsed = {"qtype": "list", "people": ["Tim"], "focus": "books Tim has read"}
        q = "What books has Tim read?"
        scope = self.reader(FakeKev(), parsed).augment(q)
        self.assertEqual(scope["candidate_turns"], ["D1:1", "D1:3", "D2:1", "D2:2", "D2:3"])  # the whole scope
        kev = FakeKev()
        lists = {q: ["R4", "R2", "R1", "R3"]}
        trace = self.reader(kev, parsed, candidates="similarity", cand_k=2, cand_lists=lists, kev_frac=0.5, kev_min=1,
                            kev_yes_share=0.5).augment(q)
        self.assertEqual([s.split(": ", 1)[1] for s in kev.calls[0][0]], ["Tim read The Hobbit.", "Tim went hiking."])
        self.assertEqual(trace["select_info"], {"scope_lines": 4, "candidates": 2, "select_lines": 2, "kev_selected": 2,
                                                "kev_yes": 1})
        self.assertEqual([(s["id"], s["verdict"]) for s in trace["selected"]], [("R4", "yes"), ("R2", "maybe")])
        self.assertEqual(trace["candidate_turns"], ["D1:3", "D2:1", "D2:2"])
        # the budget is the scope's (here 1 of 4), not the candidates'
        trace = self.reader(FakeKev(), parsed, candidates="similarity", cand_k=4, cand_lists=lists, kev_frac=0.25,
                            kev_min=1, kev_yes_share=1.0).augment(q)
        self.assertEqual([(s["id"], s["verdict"]) for s in trace["selected"]], [("R1", "yes")])
        with self.assertRaises(ValueError):  # no list for the question
            self.reader(FakeKev(), parsed, candidates="similarity", cand_k=2, cand_lists={}).augment(q)
        with self.assertRaises(ValueError):  # a list from another build
            self.reader(FakeKev(), parsed, candidates="similarity", cand_k=2, cand_lists={q: ["R9"]}).augment(q)
        with self.assertRaises(ValueError):  # the lists are required
            self.reader(FakeKev(), parsed, candidates="similarity", cand_k=2)


class KevServer(BaseHTTPRequestHandler):
    posts = 0

    def _send(self, obj):
        out = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):
        self._send({"models": [{"name": "kev-latest", "run": "fake/kev@1"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        KevServer.posts += 1
        p = int(hashlib.sha256(body["state"].encode()).hexdigest()[:4], 16) / 65535
        self._send({"answers": {"q": {"type": "noul", "noul": p}}, "usage": {"input_tokens": 7}, "latency_ms": 1.0})

    def log_message(self, *args):
        pass


class KevClientTest(unittest.TestCase):
    def test_pinning_cache_and_offline(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), KevServer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaises(KevError):
                    KevClient(url, "fake/kev@2", Path(d) / "cache")
                kev = KevClient(url, "fake/kev@1", Path(d) / "cache", Path(d) / "usage_kev.jsonl")
                start = KevServer.posts
                probs = kev.noul_many(["note a", "note b", "note c"], "relevant?")
                self.assertEqual(KevServer.posts - start, 3)
                self.assertEqual(kev.noul_many(["note a", "note b", "note c"], "relevant?"), probs)
                self.assertEqual(KevServer.posts - start, 3)  # served from the cache
                self.assertEqual(KevClient(url, "fake/kev@1", Path(d) / "cache").noul_many(
                    ["note a", "note b", "note c"], "relevant?"), probs)  # and from the file by a new client
                self.assertEqual(KevServer.posts - start, 3)
                offline = KevClient("http://127.0.0.1:9", "fake/kev@1", Path(d) / "cache", offline=True)
                self.assertEqual(offline.noul("note b", "relevant?"), probs[1])
                with self.assertRaises(KevError):
                    offline.noul("note d", "relevant?")
                rows = [json.loads(x) for x in (Path(d) / "usage_kev.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual([r["cached"] for r in rows].count(False), 3)
                self.assertEqual(sum(r.get("input_tokens") or 0 for r in rows), 21)
                # one compact file per cache directory, no file per request
                cache = Path(d) / "cache"
                self.assertEqual(sorted(p.name for p in cache.iterdir()), [CACHE_FILE, SAMPLE_FILE])
                lines = [json.loads(x) for x in (cache / CACHE_FILE).read_text(encoding="utf-8").splitlines()]
                self.assertEqual(sorted(r["p"] for r in lines), sorted(probs))
                self.assertTrue(all(set(r) == {"k", "p"} for r in lines))
        finally:
            server.shutdown()

    def test_sample_limit_and_torn_last_line(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), KevServer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with tempfile.TemporaryDirectory() as d:
                cache = Path(d) / "cache"
                kev = KevClient(url, "fake/kev@1", cache, sample_limit=2)
                probs = kev.noul_many([f"note {i}" for i in range(5)], "relevant?")
                samples = [json.loads(x) for x in (cache / SAMPLE_FILE).read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(samples), 2)
                self.assertTrue(all({"key", "run", "p", "request", "response"} <= set(s) for s in samples))
                # a run killed while writing leaves half a line: that request is asked again, the rest is kept
                with open(cache / CACHE_FILE, "a", encoding="utf-8") as f:
                    f.write('{"k":"ab')
                posts = KevServer.posts
                kev2 = KevClient(url, "fake/kev@1", cache, sample_limit=2)
                self.assertEqual(kev2.noul_many([f"note {i}" for i in range(5)], "relevant?"), probs)
                self.assertEqual(KevServer.posts, posts)
                self.assertEqual(kev2.noul("note 5", "relevant?"), kev.noul("note 5", "relevant?"))
                text = (cache / CACHE_FILE).read_text(encoding="utf-8")
                self.assertTrue(text.endswith("\n"))
                self.assertEqual(len(load_cache(cache / CACHE_FILE)[0]), 6)
                self.assertEqual(len((cache / SAMPLE_FILE).read_text(encoding="utf-8").splitlines()), 2)
        finally:
            server.shutdown()


class LegacyCacheTest(unittest.TestCase):
    RUN = "fake/kev@1"

    def legacy(self, root: Path, states: dict[str, float]) -> dict[str, float]:
        """A cache written the way runs before 2026-11-17 did: one <key>.json per request."""
        out = {}
        for i, (state, p) in enumerate(states.items()):
            body = {"model": "kev-latest", "state": state, "questions": {"q": {"type": "noul", "instructions": "q?"}}}
            key = request_key(self.RUN, body)
            path = root / key[:2] / f"{key}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"key": key, "run": self.RUN, "p": p, "request": body,
                                        "response": {"answers": {"q": {"type": "noul", "noul": p}}}}), encoding="utf-8")
            os.utime(path, (1_000_000 + i, 1_000_000 + i))
            out[state] = p
        return out

    def test_old_cache_is_read_as_it_is(self):
        with tempfile.TemporaryDirectory() as d:
            want = self.legacy(Path(d), {"note a": 0.123456789012, "note b": 1e-7})
            kev = KevClient("http://127.0.0.1:9", self.RUN, d, offline=True)
            self.assertEqual(kev.noul_many(list(want), "q?"), list(want.values()))

    def test_conversion_keeps_keys_and_probabilities(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = Path(d) / "old", Path(d) / "new"
            want = self.legacy(old, {f"note {i}": (i + 0.5) / 7 for i in range(6)})
            info = compact_legacy_cache(old, new, sample_limit=4)
            self.assertEqual((info["requests"], info["samples"], info["runs"]), (6, 4, {self.RUN: 6}))
            self.assertEqual([json.loads(x)["request"]["state"] for x in
                              (new / SAMPLE_FILE).read_text(encoding="utf-8").splitlines()],
                             ["note 0", "note 1", "note 2", "note 3"])  # the oldest requests
            kev = KevClient("http://127.0.0.1:9", self.RUN, new, offline=True)
            self.assertEqual(kev.noul_many(list(want), "q?"), list(want.values()))  # exact, no rounding
            with self.assertRaises(KevError):
                compact_legacy_cache(old, new)  # never over an existing cache
            # a file whose name does not match its request is refused
            bad = next(old.glob("*/*.json"))
            rec = json.loads(bad.read_text(encoding="utf-8"))
            rec["request"]["state"] = "changed"
            bad.write_text(json.dumps(rec), encoding="utf-8")
            with self.assertRaises(KevError):
                compact_legacy_cache(old, Path(d) / "new2")


if __name__ == "__main__":
    unittest.main()
