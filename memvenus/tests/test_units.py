import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from memvenus.evaluate import JUDGE_PROMPT_SHA256, heuristic_type, item_recall, judge_messages
from memvenus.llm import ChatClient, EndpointConfig, parse_json_text
from memvenus.prompts import ANSWER_TEMPLATE, fill
from memvenus.store import EntryStore
from memvenus.text import LexicalIndex, normalize_label, stem, tokens


class TextTest(unittest.TestCase):
    def test_stem_consistency(self):
        for a, b in [("hiking", "hike"), ("hikes", "hike"), ("books", "book"), ("cooked", "cooking"),
                     ("trails", "trail"), ("turtles", "turtle"), ("running", "run"), ("classes", "class")]:
            self.assertEqual(stem(a), stem(b), (a, b))

    def test_index_prefers_rare_tokens(self):
        idx = LexicalIndex()
        idx.add("R1", "Joanna found an awesome hiking trail")
        idx.add("R2", "Joanna baked a cake")
        idx.add("R3", "Joanna wrote a screenplay")
        q = tokens("Joanna found more amazing trails")
        self.assertGreater(idx.score(q, "R1"), idx.score(q, "R2"))
        self.assertEqual(normalize_label("The Hiking Trails"), normalize_label("hiking trail"))


class LLMUtilTest(unittest.TestCase):
    def test_parse_json_text(self):
        self.assertEqual(parse_json_text('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json_text('Sure: {"a": [1, 2]} done'), {"a": [1, 2]})
        with self.assertRaises(ValueError):
            parse_json_text("")

    def test_cache_key_and_offline(self):
        cfg = EndpointConfig.from_dict("t", {"base_url": "http://127.0.0.1:9/v1", "model": "m", "api_key_env": "NOPE",
                                             "extra_body": {"enable_thinking": False}})
        with tempfile.TemporaryDirectory() as d:
            c = ChatClient(cfg, cache_dir=d, offline=True)
            body = c.build_body([{"role": "user", "content": "hi"}], want_json=True)
            self.assertEqual(body["response_format"], {"type": "json_object"})
            self.assertFalse(body["enable_thinking"])
            self.assertEqual(c.request_key(body), c.request_key(json.loads(json.dumps(body))))
            with self.assertRaises(Exception):
                c.complete([{"role": "user", "content": "hi"}], stage="x")
        with self.assertRaises(ValueError):
            EndpointConfig.from_dict("t", {"base_url": "x", "model": "m", "api_key_env": "K", "bogus": 1})


class SalvageTest(unittest.TestCase):
    def test_complete_object_followed_by_filler(self):
        from memvenus.llm import salvage_partial_json
        text = '{"entities": [], "records": [{"ref": "r1", "what": "x"}]}' + "\n" * 500
        self.assertEqual(salvage_partial_json(text, ("entities", "records"))["records"], [{"ref": "r1", "what": "x"}])

    def test_cut_inside_the_records_array(self):
        from memvenus.llm import salvage_partial_json
        text = ('{"entities": [{"ref": "n1", "name": "Vespa"}], "records": [{"ref": "r1", "what": "a", "entities": ["n1"]},'
                ' {"ref": "r2", "what": "b"}, {"ref": "r3", "wha')
        out = salvage_partial_json(text, ("entities", "records"))
        self.assertEqual([e["ref"] for e in out["entities"]], ["n1"])
        self.assertEqual([r["ref"] for r in out["records"]], ["r1", "r2"])

    def test_records_before_entities_and_garbage(self):
        from memvenus.llm import salvage_partial_json
        out = salvage_partial_json('{"records": [{"ref": "r1", "entities": ["n1"]}], "entities": [{"ref": "n1"', ("entities", "records"))
        self.assertEqual([r["ref"] for r in out["records"]], ["r1"])
        self.assertEqual(out["entities"], [])
        self.assertEqual(salvage_partial_json("no json at all", ("records",)), {"records": []})

    def test_truncated_response_is_logged_cached_and_raised(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from memvenus.llm import TruncatedOutput

        hits = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                hits.append(1)
                body = json.dumps({"choices": [{"message": {"content": '{"records": [{"ref": "r1"}, {"re'},
                                                "finish_reason": "length"}],
                                   "usage": {"prompt_tokens": 10, "completion_tokens": 99, "total_tokens": 109}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            import os
            os.environ["TR_TEST_KEY"] = "k"
            cfg = EndpointConfig.from_dict("t", {"base_url": f"http://127.0.0.1:{srv.server_address[1]}/v1",
                                                 "model": "m", "api_key_env": "TR_TEST_KEY", "max_retries": 0})
            with tempfile.TemporaryDirectory() as d:
                c = ChatClient(cfg, cache_dir=Path(d) / "cache", usage_path=Path(d) / "usage.jsonl")
                for _ in range(2):  # second time from the cache, no new request
                    with self.assertRaises(TruncatedOutput) as ctx:
                        c.complete([{"role": "user", "content": "hi"}], stage="extract")
                    self.assertTrue(ctx.exception.content.startswith('{"records"'))
                self.assertEqual(len(hits), 1)
                rows = [json.loads(x) for x in (Path(d) / "usage.jsonl").read_text().splitlines()]
                self.assertEqual([(r["cached"], r["finish_reason"], r["completion_tokens"]) for r in rows],
                                 [(False, "length", 99), (True, "length", 99)])
        finally:
            srv.shutdown()
            srv.server_close()


class RateLimitTest(unittest.TestCase):
    def test_429_is_retried_with_a_shared_cooldown(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        hits = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                hits.append(1)
                if len(hits) <= 2:
                    body = b'{"error": {"code": "limit_requests"}}'
                    self.send_response(429)
                else:
                    body = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                       "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            import os
            os.environ["RL_TEST_KEY"] = "k"
            cfg = EndpointConfig.from_dict("t", {"base_url": f"http://127.0.0.1:{srv.server_address[1]}/v1",
                                                 "model": "m", "api_key_env": "RL_TEST_KEY", "max_retries": 0,
                                                 "rate_limit_base_seconds": 0.01})
            with tempfile.TemporaryDirectory() as d:
                c = ChatClient(cfg, usage_path=Path(d) / "usage.jsonl")
                self.assertEqual(c.complete([{"role": "user", "content": "hi"}], stage="x"), "ok")
                self.assertEqual(c.rate_limit_events, 2)
                self.assertEqual(len((Path(d) / "rate_limits.jsonl").read_text().splitlines()), 2)
        finally:
            srv.shutdown()


class StoreTest(unittest.TestCase):
    def test_incomplete_session_is_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ops.jsonl"
            done = [{"op": "new_record", "id": "R1", "session": 1, "date": "2023-01-01",
                     "record": {"subject": "A", "others": [], "kind": "fact", "domain": "other", "what": "x",
                                "item": "", "time": None, "turns": ["D1:1"], "entities": []}},
                    {"op": "session_done", "session": 1, "date": "2023-01-01", "stats": {}}]
            partial = [{"op": "new_record", "id": "R2", "session": 2, "date": "2023-01-02",
                        "record": {"subject": "A", "others": [], "kind": "fact", "domain": "other", "what": "y",
                                   "item": "", "time": None, "turns": [], "entities": []}}]
            EntryStore.append_ops(p, done + partial)
            with open(p, "a", encoding="utf-8") as f:
                f.write('{"op": "new_rec')  # torn line
            led = EntryStore.load(p, "s")
            self.assertEqual(sorted(led.records), ["R1"])
            self.assertEqual(led.new_record_id(), "R2")
            self.assertEqual(len(EntryStore.read_ops(p)[0]), 2)


class EvaluateTest(unittest.TestCase):
    def test_judge_prompt_is_baseline_prompt(self):
        self.assertEqual(JUDGE_PROMPT_SHA256, "0ad06404dca415983f7c733af49e058f32d6d97ec3fa36dfed8e3ed1c72dd8d2")
        m = judge_messages("q?", 2022, "in 2022")
        self.assertTrue(m[0]["content"].startswith("\nYour task is to label an answer"))
        self.assertIn('"gold_answer": 2022', m[1]["content"])

    def test_heuristics(self):
        self.assertEqual(heuristic_type("How many Ferraris does Calvin own?", "two"), "count")
        self.assertEqual(heuristic_type("What books has Melanie read?", '"Nothing is Impossible", "Charlotte\'s Web"'), "list")
        self.assertEqual(heuristic_type("When did she go?", "7 May 2023"), "temporal")
        self.assertEqual(item_recall("pottery, camping, painting, swimming", "Pottery, painting, hiking"), (2, 4))

    def test_answer_template_keeps_dollar_signs(self):
        out = fill(ANSWER_TEMPLATE, A="A", B="B", CONTEXT="it cost $500", QUESTION="How much?")
        self.assertIn("it cost $500", out)

    def test_selection_needs_a_verdict_per_entry(self):
        from memvenus.reader import normalize_selection
        ids = {f"R{i}" for i in range(1, 31)}
        out = normalize_selection({"yes": [{"id": "R1", "label": "pottery"}], "maybe": ["R2"],
                                   "no": [f"R{i}" for i in range(3, 31)]}, ids)
        self.assertEqual([(x["id"], x["verdict"]) for x in out], [("R1", "yes"), ("R2", "maybe")])
        with self.assertRaises(ValueError):
            normalize_selection({"yes": [{"id": "R1"}], "no": ["R2"]}, ids)

    def test_full_context_replaces_only_the_memories(self):
        from memvenus.evaluate import FULL_BLOCK_HEADER, lightmem_prompt_with_full
        base = ("Intro\n8. The answer should be less than 5-6 words.\n\nMemories for user A:\n\nm1\n\n"
                "Memories for user B:\n\nm2\n\nQuestion: Who?\n\nAnswer:")
        out = lightmem_prompt_with_full(base, "## Session 1 - date\n[D1:1] A: hi")
        self.assertEqual(out, "Intro\n8. The answer should be less than 5-6 words.\n\n" + FULL_BLOCK_HEADER +
                         "\n\n## Session 1 - date\n[D1:1] A: hi\n\nQuestion: Who?\n\nAnswer:")
        with self.assertRaises(ValueError):
            lightmem_prompt_with_full("Intro\n\nQuestion: Who?\n\nAnswer:", "x")

    def test_view_goes_before_the_question(self):
        from memvenus.evaluate import lightmem_prompt_with_view
        base = "Intro\n\nMemories for user A:\n\nm1\n\nQuestion: Who?\n\nAnswer:"
        out = lightmem_prompt_with_view(base, "VIEW")
        self.assertTrue(out.startswith("Intro\n\nMemories for user A:\n\nm1\n\nCross-session memory view"))
        self.assertTrue(out.endswith("VIEW\n\nQuestion: Who?\n\nAnswer:"))
        self.assertEqual(lightmem_prompt_with_view(base, None), base)
        with self.assertRaises(ValueError):
            lightmem_prompt_with_view("no question line", "VIEW")


@unittest.skipUnless(importlib.util.find_spec("nltk"), "nltk not installed (needed for the official LoCoMo F1)")
class OfficialF1Test(unittest.TestCase):
    def test_known_values(self):
        from memvenus.locomo_f1 import f1_score, normalize_answer, official_score
        # value stored for conv-26#3 in lightmem_locomo_official_f1_20261112_162301/multihop_results.json
        self.assertAlmostEqual(official_score("Adoption agencies and mental health counseling", "Adoption agencies", 1),
                               0.5714285714285715, places=12)
        self.assertEqual(normalize_answer("The cat, and a Dog!"), "cat dog")
        self.assertEqual(official_score("Pottery, camping", "pottery, camping, painting, swimming", 1), 0.5)
        self.assertEqual(official_score("Last year (2022)", 2022, 2), f1_score("Last year (2022)", "2022"))
        self.assertEqual(official_score("anything", "a; b", 3), f1_score("anything", "a"))
        self.assertEqual(official_score("Not mentioned in the conversation", "x", 5), 1.0)


if __name__ == "__main__":
    unittest.main()
