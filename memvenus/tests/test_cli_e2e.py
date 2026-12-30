"""End-to-end CLI run on real LoCoMo data against a local fake OpenAI-compatible server.

Exercises the real HTTP client, cache, usage log, resume logic and every subcommand;
the 'model' is a script, so this checks plumbing, not answer quality.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from memvenus.cli import main
from memvenus.locomo import load_locomo

LOCOMO = Path(os.environ.get("LOCOMO10_PATH") or
              Path(__file__).resolve().parents[1] / "data" / "locomo10.json")
HAS_NLTK = importlib.util.find_spec("nltk") is not None
LINE = re.compile(r"^\[(D\d+:\d+)\] ([^:]+): (.*)$", re.M)


def fake_reply(body: dict) -> str:
    msgs = body["messages"]
    system = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
    user = msgs[-1]["content"] if len(msgs) == 1 else msgs[1]["content"]
    if system.startswith("You are building a memory store") and '"who"' in system:  # compact extraction
        recs = [{"who": spk, "kind": "fact", "what": f"{spk} said: {text[:80]}",
                 "item": (re.findall(r"[A-Za-z]{5,}", text) or ["chat"])[0], "turns": [dia]}
                for dia, spk, text in LINE.findall(user)]
        return json.dumps({"entities": [], "records": recs})
    if system.startswith("You check numbered memory entries"):  # compact selection
        n = int(re.search(r"^Entries 1-(\d+):", user, re.M).group(1))
        return json.dumps({"yes": [[k, f"item {k}"] for k in range(1, min(n, 3) + 1)], "maybe": [],
                           "no": max(0, n - 3)})
    if system.startswith("You are building a memory store"):
        recs = [{"ref": f"r{i}", "subject": spk, "others": [], "kind": "fact", "domain": "other",
                 "what": f"{spk} said: {text[:80]}", "item": (re.findall(r"[A-Za-z]{5,}", text) or ["chat"])[0],
                 "quantity": None, "time_expr": "", "time_start": None, "time_end": None, "entities": [],
                 "turns": [dia]} for i, (dia, spk, text) in enumerate(LINE.findall(user), 1)]
        return json.dumps({"entities": [], "records": recs})
    if system.startswith("You maintain a memory store"):
        new = user.split("NEW ITEMS FROM SESSION", 1)[1]
        return json.dumps({"entities": [{"ref": r, "decision": "new"} for r in re.findall(r"^(n\d+) \[", new, re.M)],
                           "records": [{"ref": r, "decision": "new"} for r in re.findall(r"^(r\d+) \[", new, re.M)]})
    if system.startswith("You analyse a question"):
        return json.dumps({"qtype": "list", "people": [], "focus": "anything"})
    if system.startswith("You check memory-store entries"):
        ids = re.findall(r"^([NRF]\d+) \[", user, re.M)
        return json.dumps({"yes": [{"id": i, "label": f"item {i}"} for i in ids[:3]], "maybe": [], "no": ids[3:]})
    if system.startswith("You merge selected memory-store entries"):
        ids = re.findall(r"^([NRF]\d+) \[", user, re.M)
        return json.dumps({"groups": [{"label": f"item {i}", "members": [i]} for i in ids]})
    if "label an answer" in system:
        return json.dumps({"label": "CORRECT"})
    if system.startswith("LIGHTMEM PROMPT"):
        Handler.lightmem_prompts.append(system)
        return "lightmem answer"
    if user.startswith("You are an intelligent memory assistant"):  # Mem0's own answer template
        Handler.mem0_prompts.append(system)
        return "test answer"
    if system.startswith("You are role-playing as"):  # MemoryOS: its own system + user messages
        Handler.memoryos_messages.append(msgs)
        return "memoryos answer"
    raise AssertionError("unexpected prompt")


class Handler(BaseHTTPRequestHandler):
    calls = 0
    lightmem_prompts: list = []
    mem0_prompts: list = []
    memoryos_messages: list = []

    def _send(self, out: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):  # a Kev server's model card
        self._send(json.dumps({"models": [{"name": "kev-latest", "run": "fake/kev@1"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.calls += 1
        if self.path == "/v1/systemone":  # Kev: P(yes) from a hash of the state
            p = int(hashlib.sha256(body["state"].encode()).hexdigest()[:4], 16) / 65535
            return self._send(json.dumps({"answers": {"q": {"type": "noul", "noul": p}}, "usage": {"input_tokens": 9},
                                          "latency_ms": 1.0}).encode())
        assert self.headers["Authorization"] == "Bearer dummy-test-key"
        out = json.dumps({"id": f"fake-{Handler.calls}", "model": body["model"],
                          "choices": [{"message": {"role": "assistant", "content": fake_reply(body)},
                                       "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


@unittest.skipUnless(LOCOMO.exists(), "LoCoMo10 file not found")
class CliEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        os.environ["MEMVENUS_TEST_KEY"] = "dummy-test-key"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def run_cli(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(list(argv))
        return code, buf.getvalue()

    def test_full_cycle(self):
        url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            ep = (f'base_url = "{url}"\nmodel = "fake"\napi_key_env = "MEMVENUS_TEST_KEY"\n'
                  "max_retries = 0\nmax_concurrency = 4\n")
            cfg = d / "config.toml"
            secrets = d / "secrets.toml"
            secrets.write_text('[secrets]\nMEMVENUS_FILE_KEY = "dummy-test-key"\n', encoding="utf-8")
            ep_file = ep.replace('"MEMVENUS_TEST_KEY"', '"MEMVENUS_FILE_KEY"')
            cfg.write_text(f'[data]\nlocomo_path = "{LOCOMO.as_posix()}"\n[paths]\nruns_dir = "runs"\ncache_dir = "cache"\n'
                           f'secrets_file = "{secrets.as_posix()}"\n'
                           f"[builder]\n{ep}[answer]\n{ep}json_mode = false\n[answer_lightmem]\n{ep_file}json_mode = false\n"
                           f"[judge]\n{ep}", encoding="utf-8")
            c = str(cfg)
            code, out = self.run_cli("build", "--config", c, "--run-id", "L", "--samples", "conv-50", "--limit-sessions", "3")
            self.assertEqual(code, 0, out)
            conv = next(x for x in load_locomo(LOCOMO) if x.sample_id == "conv-50")
            n_turns = sum(len(s.turns) for s in conv.sessions[:3])
            self.assertIn(f"3/{len(conv.sessions)} sessions", out)
            self.assertIn(f"{n_turns} records", out)
            self.assertTrue((d / "runs/L/store/conv-50/sessions/session_03.json").exists())

            code, out = self.run_cli("answer", "--config", c, "--run-id", "A", "--mode", "memvenus", "--memvenus-run", "L",
                                     "--samples", "conv-50", "--limit", "4", "--allow-partial")
            self.assertEqual(code, 0, out)
            rows = [json.loads(x) for x in (d / "runs/A/answers.store.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(r["prediction"] == "test answer" for r in rows))
            self.assertIn("Matching items", rows[0]["memvenus"]["view"])
            self.assertIsNotNone(rows[0]["memvenus"]["write_coverage"])

            for mode in ("oracle", "full"):
                code, out = self.run_cli("answer", "--config", c, "--run-id", "A", "--mode", mode,
                                         "--samples", "conv-50", "--limit", "4")
                self.assertEqual(code, 0, out)
            # LightMem as host: its prompt as one system message, the store view inserted before "Question:"
            host = d / "lightmem_prompts.jsonl"
            with open(host, "w", encoding="utf-8") as f:
                for r in rows:
                    p = f"LIGHTMEM PROMPT\n\nMemories for user Calvin:\n\n- something\n\nQuestion: {r['question']}\n\nAnswer:"
                    f.write(json.dumps({"key": r["key"], "question": r["question"], "prompt": p,
                                        "prompt_sha256": hashlib.sha256(p.encode()).hexdigest()}) + "\n")
            code, out = self.run_cli("answer", "--config", c, "--run-id", "A", "--mode", "lightmem+memvenus",
                                     "--memvenus-run", "L", "--host-context", str(host), "--samples", "conv-50",
                                     "--limit", "4", "--allow-partial")
            self.assertEqual(code, 0, out)
            self.assertEqual(len(Handler.lightmem_prompts), 4)
            sent = Handler.lightmem_prompts[0]
            self.assertLess(sent.index("Cross-session store view"), sent.index("\n\nQuestion: "))
            self.assertIn("Memory view (built from 3 sessions)", sent)

            # Mem0 as host: its own template (Mem0's own sentences, "Question: ... Answer:"), the same insertion
            mem0host = d / "mem0_prompts.jsonl"
            with open(mem0host, "w", encoding="utf-8") as f:
                for r in rows:
                    p = ("You are an intelligent memory assistant.\n\nMemories for user Calvin:\n\n- m\n\n"
                         "Question: {q}\n\nAnswer:\n".format(q=r["question"]))
                    f.write(json.dumps({"key": r["key"], "question": r["question"], "prompt": p,
                                        "prompt_sha256": hashlib.sha256(p.encode()).hexdigest()}) + "\n")
            code, out = self.run_cli("answer", "--config", c, "--run-id", "M", "--mode", "mem0+memvenus",
                                     "--memvenus-run", "L", "--host-context", str(mem0host), "--samples", "conv-50",
                                     "--limit", "4", "--allow-partial", "--read-profile", "compact_flat")
            self.assertEqual(code, 0, out)
            sent = Handler.mem0_prompts[-1]
            self.assertIn("You are an intelligent memory assistant.", sent)  # the host's own text is kept
            self.assertLess(sent.index("Memory notes (facts extracted"), sent.index("\n\nQuestion: "))
            self.assertTrue(sent.endswith("\n\nAnswer:\n"))  # and everything after the question line kept
            m0 = [json.loads(x) for x in (d / "runs/M/answers.mem0_memvenus.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(m0), 4)
            self.assertEqual(json.loads((d / "runs/M/read_settings.json").read_text(encoding="utf-8"))["profile"],
                             "compact_flat")

            # same-budget control: the same extraction (from L's audits) as plain dated notes
            code, out = self.run_cli("answer", "--config", c, "--run-id", "A", "--mode", "lightmem+plainfacts",
                                     "--memvenus-run", "L", "--host-context", str(host), "--samples", "conv-50",
                                     "--limit", "4", "--allow-partial")
            self.assertEqual(code, 0, out)
            self.assertEqual(len(Handler.lightmem_prompts), 8)
            sent = Handler.lightmem_prompts[-1]
            self.assertLess(sent.index("Memory notes (facts extracted"), sent.index("\n\nQuestion: "))
            self.assertNotIn("Cross-session store view", sent)
            pf = [json.loads(x) for x in (d / "runs/A/answers.lightmem_plainfacts.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(pf), 4)
            self.assertTrue(all(r["memvenus"]["result"]["type"] == "plain_facts" for r in pf))

            # RAG as host: LightMem's layout with raw turns as the memories; alone, and with the view inserted
            raghost = d / "rag_prompts.jsonl"
            with open(raghost, "w", encoding="utf-8") as f:
                for r in rows:
                    p = ("LIGHTMEM PROMPT rag\n\nMemories for user Calvin:\n\n[Memory recorded on: 01 May 2023, Mon]\n"
                         "Calvin: hello\n\nMemories for user Dave:\n\nNo memories available.\n\n"
                         f"Question: {r['question']}\n\nAnswer:")
                    f.write(json.dumps({"key": r["key"], "question": r["question"], "prompt": p,
                                        "prompt_sha256": hashlib.sha256(p.encode()).hexdigest()}) + "\n")
            code, out = self.run_cli("answer", "--config", c, "--run-id", "R", "--mode", "rag",
                                     "--host-context", str(raghost), "--samples", "conv-50", "--limit", "4")
            self.assertEqual(code, 0, out)
            sent = Handler.lightmem_prompts[-1]
            self.assertTrue(sent.startswith("LIGHTMEM PROMPT rag") and "Memory notes" not in sent)
            code, out = self.run_cli("answer", "--config", c, "--run-id", "R", "--mode", "rag+memvenus",
                                     "--memvenus-run", "L", "--host-context", str(raghost), "--samples", "conv-50",
                                     "--limit", "4", "--allow-partial", "--read-profile", "compact_flat")
            self.assertEqual(code, 0, out)
            sent = Handler.lightmem_prompts[-1]
            self.assertLess(sent.index("Calvin: hello"), sent.index("Memory notes (facts extracted"))
            self.assertLess(sent.index("Memory notes (facts extracted"), sent.index("\n\nQuestion: "))
            hp = {json.loads(x)["key"]: json.loads(x)["prompt_sha256"] for x in raghost.read_text(encoding="utf-8").splitlines()}
            for tag, inserted in (("rag", False), ("rag_memvenus", True)):
                got = [json.loads(x) for x in (d / f"runs/R/answers.{tag}.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(got), 4)
                self.assertTrue(all(g["host_prompt_sha256"] == hp[g["key"]] for g in got))
                self.assertTrue(all((g["prompt_sha256"] != g["host_prompt_sha256"]) == inserted for g in got))
            # MemoryOS as host: its system message unchanged, the notes in its user message before "the question is:"
            mos = d / "memoryos_prompts.jsonl"
            mos_rows = {}
            with open(mos, "w", encoding="utf-8") as f:
                for r in rows:
                    sysm = "You are role-playing as Dave in a conversation with the user is playing is  Calvin. Traits."
                    user = ("<CONTEXT>\nRecent conversation between Calvin and Dave:\n\n\n<MEMORY>\nRelevant past "
                            "conversations:\n【Historical Memory】 Calvin: hi\nDave: hello\nTime:(2023-05-01 10:00:00)\n\n\n"
                            "<CHARACTER TRAITS>\nCharacteristics of Calvin:\n【User Profile】\nNone\n\n\n\n"
                            f"the question is: {r['question']}\nYour task is to answer questions about Calvin or Dave.\n")
                    mos_rows[r["key"]] = (sysm, user)
                    f.write(json.dumps({"key": r["key"], "question": r["question"], "system": sysm, "prompt": user,
                                        "prompt_sha256": hashlib.sha256(user.encode()).hexdigest(),
                                        "system_sha256": hashlib.sha256(sysm.encode()).hexdigest()},
                                       ensure_ascii=False) + "\n")
            code, out = self.run_cli("answer", "--config", c, "--run-id", "O", "--mode", "memoryos",
                                     "--host-context", str(mos), "--samples", "conv-50", "--limit", "4")
            self.assertEqual(code, 0, out)
            msgs = Handler.memoryos_messages[-1]
            self.assertEqual([m["role"] for m in msgs], ["system", "user"])
            self.assertIn((msgs[0]["content"], msgs[1]["content"]), set(mos_rows.values()))  # sent as exported
            code, out = self.run_cli("answer", "--config", c, "--run-id", "O", "--mode", "memoryos+memvenus",
                                     "--memvenus-run", "L", "--host-context", str(mos), "--samples", "conv-50",
                                     "--limit", "4", "--allow-partial", "--read-profile", "compact_flat")
            self.assertEqual(code, 0, out)
            msgs = Handler.memoryos_messages[-1]
            sysm, user = msgs[0]["content"], msgs[1]["content"]
            self.assertTrue(sysm.startswith("You are role-playing as") and "Memory notes" not in sysm)
            self.assertLess(user.index("<CHARACTER TRAITS>"), user.index("Memory notes (facts extracted"))
            self.assertLess(user.index("Memory notes (facts extracted"), user.index("\n\nthe question is: "))
            got = [json.loads(x) for x in (d / "runs/O/answers.memoryos_memvenus.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(got), 4)
            self.assertTrue(all(g["host_system_sha256"] == hashlib.sha256(mos_rows[g["key"]][0].encode()).hexdigest()
                                and g["host_prompt_sha256"] == hashlib.sha256(mos_rows[g["key"]][1].encode()).hexdigest()
                                and g["prompt_sha256"] != g["host_prompt_sha256"] for g in got))
            # rows without a system message are refused in memoryos modes, and the other way round
            with self.assertRaises(SystemExit):
                self.run_cli("answer", "--config", c, "--run-id", "O2", "--mode", "memoryos", "--host-context",
                             str(raghost), "--samples", "conv-50", "--limit", "4")
            with self.assertRaises(SystemExit):
                self.run_cli("answer", "--config", c, "--run-id", "O3", "--mode", "rag", "--host-context", str(mos),
                             "--samples", "conv-50", "--limit", "4")

            # a corrupted host prompt is refused before any call
            bad = d / "rag_bad.jsonl"
            bad.write_text(raghost.read_text(encoding="utf-8").replace("Calvin: hello", "Calvin: hullo"), encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.run_cli("answer", "--config", c, "--run-id", "R2", "--mode", "rag", "--host-context", str(bad),
                             "--samples", "conv-50", "--limit", "4")

            code, out = self.run_cli("judge", "--config", c, "--run-id", "A", "--tags", "memvenus")
            self.assertEqual(code, 0, out)
            if HAS_NLTK:
                code, out = self.run_cli("score", "--config", c, "--run-id", "A")
                self.assertEqual(code, 0, out)
                self.assertIn("[score] lightmem_memvenus: n=4", out)
                code, out = self.run_cli("report", "--config", c, "A", "--out", str(d / "rep"))
                self.assertEqual(code, 0, out)
                self.assertIn("| A / store | 4 |", out)
                self.assertIn("100.0% |", out)  # judge column

            # resume: nothing left to do, no new HTTP calls
            before = Handler.calls
            self.assertEqual(self.run_cli("build", "--config", c, "--run-id", "L", "--samples", "conv-50",
                                          "--limit-sessions", "3")[0], 0)
            self.assertEqual(self.run_cli("answer", "--config", c, "--run-id", "A", "--mode", "memvenus", "--memvenus-run",
                                          "L", "--samples", "conv-50", "--limit", "4", "--allow-partial")[0], 0)
            self.assertEqual(Handler.calls, before)
            # a fresh run with identical requests is served from the cache, even offline
            code, out = self.run_cli("answer", "--config", c, "--run-id", "A2", "--mode", "oracle", "--samples",
                                     "conv-50", "--limit", "4", "--offline")
            self.assertEqual(code, 0, out)
            self.assertEqual(Handler.calls, before)
            # changed build settings on an existing run are refused
            with self.assertRaises(SystemExit):
                self.run_cli("build", "--config", c, "--run-id", "L", "--samples", "conv-50", "--no-align")
            with self.assertRaises(SystemExit):
                self.run_cli("build", "--config", c, "--run-id", "L", "--samples", "conv-50", "--write-profile", "compact")
            code, out = self.run_cli("stats", "--config", c, "--memvenus-run", "L")
            self.assertEqual(code, 0, out)
            self.assertIn("conv-50: sessions 3", out)

            # compact profiles: short-key extraction without alignment, then the compact reader
            code, out = self.run_cli("build", "--config", c, "--run-id", "L2", "--samples", "conv-50",
                                     "--limit-sessions", "3", "--write-profile", "compact")
            self.assertEqual(code, 0, out)
            self.assertIn(f"{n_turns} records", out)
            settings = json.loads((d / "runs/L2/build_settings.json").read_text(encoding="utf-8"))
            self.assertEqual((settings["extract_format"], settings["align"], settings["extract_max_tokens"]),
                             ("compact", False, 2000))
            self.assertEqual(json.loads((d / "runs/L/build_settings.json").read_text(encoding="utf-8"))
                             ["extract_max_tokens"], 4000)
            stages = {json.loads(x)["stage"] for x in (d / "runs/L2/usage.jsonl").read_text(encoding="utf-8").splitlines()}
            self.assertEqual(stages, {"extract"})
            code, out = self.run_cli("answer", "--config", c, "--run-id", "C", "--mode", "lightmem+memvenus",
                                     "--memvenus-run", "L2", "--host-context", str(host), "--samples", "conv-50",
                                     "--limit", "4", "--allow-partial", "--read-profile", "compact")
            self.assertEqual(code, 0, out)
            sent = Handler.lightmem_prompts[-1]
            self.assertIn("Matching items: 3", sent)
            self.assertIn("1. item 1", sent)
            self.assertEqual(json.loads((d / "runs/C/read_settings.json").read_text(encoding="utf-8"))["profile"],
                             "compact")
            # a run keeps its reader settings
            with self.assertRaises(SystemExit):
                self.run_cli("answer", "--config", c, "--run-id", "C", "--mode", "lightmem+plainfacts",
                             "--memvenus-run", "L2", "--host-context", str(host), "--samples", "conv-50",
                             "--limit", "4", "--allow-partial")

            # Kev as the per-entry selector: no selection calls to the model; Kev answers cached for offline reruns
            kev_args = ("--mode", "lightmem+memvenus", "--memvenus-run", "L2", "--host-context", str(host), "--samples",
                        "conv-50", "--limit", "4", "--allow-partial", "--read-profile", "compact_kev", "--read-set",
                        f"kev_url=http://127.0.0.1:{self.server.server_address[1]}", "--read-set", "kev_run=fake/kev@1")
            with self.assertRaises(SystemExit):  # the server serves another checkpoint than the one pinned
                self.run_cli("answer", "--config", c, "--run-id", "K0", *kev_args[:-1], "kev_run=fake/kev@2")
            code, out = self.run_cli("answer", "--config", c, "--run-id", "K", *kev_args)
            self.assertEqual(code, 0, out)
            stages = {json.loads(x)["stage"] for x in (d / "runs/K/usage.jsonl").read_text(encoding="utf-8").splitlines()}
            self.assertNotIn("select", stages)
            kev_rows = [json.loads(x) for x in (d / "runs/K/usage_kev.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(kev_rows)
            rows = [json.loads(x) for x in (d / "runs/K/answers.lightmem_memvenus.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(r["memvenus"]["select_info"]["kev_selected"] >= 1 for r in rows))
            self.assertTrue(all("kev" in s for r in rows for s in r["memvenus"]["selected"]))
            settings = json.loads((d / "runs/K/read_settings.json").read_text(encoding="utf-8"))
            self.assertEqual((settings["selector"], settings["kev_run"]), ("kev", "fake/kev@1"))
            before = Handler.calls
            code, out = self.run_cli("answer", "--config", c, "--run-id", "K2", *kev_args, "--offline")
            self.assertEqual(code, 0, out)
            self.assertEqual(Handler.calls, before)
            self.assertEqual([r["prediction"] for r in rows],
                             [json.loads(x)["prediction"] for x in
                              (d / "runs/K2/answers.lightmem_memvenus.jsonl").read_text(encoding="utf-8").splitlines()])
            # the flat view on the same Kev selection, Kev answers from the cache only (no Kev server needed)
            flat_args = [x if x != "compact_kev" else "compact_kev_flat" for x in kev_args]
            code, out = self.run_cli("answer", "--config", c, "--run-id", "K3", *flat_args, "--kev-offline")
            self.assertEqual(code, 0, out)
            sent = Handler.lightmem_prompts[-1]
            self.assertIn("Memory notes (facts extracted", sent)
            self.assertIn("Relevant notes, oldest first", sent)
            self.assertNotIn("Matching items", sent)
            k3 = [json.loads(x) for x in (d / "runs/K3/answers.lightmem_memvenus.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["memvenus"]["selected"] for r in rows], [r["memvenus"]["selected"] for r in k3])
            self.assertTrue(all(json.loads(x)["cached"] for x in
                                (d / "runs/K3/usage_kev.jsonl").read_text(encoding="utf-8").splitlines()))

            # retrieve-then-filter control, read side only: candidates from a ranked list, views without answers
            from memvenus.store import EntryStore
            led = EntryStore.load(d / "runs/L2/store/conv-50/ops.jsonl", "conv-50")
            ranked = list(led.records)[::-1]
            cand = d / "candidates.jsonl"
            cand.write_text("".join(json.dumps({"sample_id": "conv-50", "question": r["question"], "ranked": ranked}) + "\n"
                                    for r in rows), encoding="utf-8")
            sim_args = [*flat_args, "--read-set", "candidates=similarity", "--read-set", "cand_k=3",
                        "--read-set", f"cand_file={cand}"]
            before, sent_before = Handler.calls, len(Handler.lightmem_prompts)
            code, out = self.run_cli("answer", "--config", c, "--run-id", "K4", *sim_args, "--views-only")
            self.assertEqual(code, 0, out)
            self.assertEqual((Handler.calls, len(Handler.lightmem_prompts)), (before, sent_before))  # no model call
            views = [json.loads(x) for x in (d / "runs/K4/views.lightmem_memvenus.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(views), 4)
            self.assertFalse(any("prediction" in v for v in views))
            self.assertFalse((d / "runs/K4/answers.lightmem_memvenus.jsonl").exists())
            self.assertTrue(all(v["memvenus"]["select_info"]["candidates"] == 3 for v in views))
            self.assertTrue(all("candidate_coverage" in v["memvenus"] and "candidate_turns" not in v["memvenus"] for v in views))
            settings = json.loads((d / "runs/K4/read_settings.json").read_text(encoding="utf-8"))
            self.assertEqual((settings["candidates"], settings["cand_k"]), ("similarity", 3))
            self.assertEqual(settings["cand_file_sha256"], hashlib.sha256(cand.read_bytes()).hexdigest())
            cand.write_text("", encoding="utf-8")  # a question without a list is refused
            with self.assertRaises(SystemExit):
                self.run_cli("answer", "--config", c, "--run-id", "K5", *sim_args, "--views-only")


if __name__ == "__main__":
    unittest.main()
