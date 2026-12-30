"""MemR3 (Du et al., NeurIPS 2026; github.com/mbzuai-ai4bio/memr3) on LoCoMo with LightMem as its memory backend.

MemR3 is a closed-loop controller on top of a memory backend: it retrieves, keeps an evidence/gaps state, and decides
to retrieve again (with a refined query, masking what it has already seen), reflect, or answer; the final answer is
written from the evidence state by its own answer prompt. Its code is used unchanged (src/memr3_base.py at the pinned
commit: graph, prompts, routing, budgets); this script supplies the two things the released code leaves to a backend:

- Retrieval (the plug-in point; MemR3's own RAG and Zep backends do the same): LightMem's frozen memory store and its
  own retrieval (post-update store, all-MiniLM-L6-v2 query embedding, cosine ranking, combined across speakers), as in
  LightMem's run. Each retrieval returns the top --top-k memories not retrieved before for this question (MemR3's
  masking), rendered in LightMem's own memory block ("Memories for user <A>: [Memory recorded on: ...] ..." for each
  speaker), one snippet per retrieval as MemR3's Zep backend does. The first query is the question; later ones are
  "<question>. <retrieval_query>" (MemR3's rule).
- The LLM: every MemR3 call goes through our client to the same endpoint as all other runs ([answer_lightmem]:
  qwen-plus-2025-12-01, temperature 0, thinking off; MemR3 itself asks for temperature 0), with its response cache
  and usage log. MemR3's own OpenAI client is pointed at an unreachable address, so no call can bypass this.

Settings (the paper's): --max-iterations 5, --max-reflect-streak 1 (the released default); --top-k 15 memories per
retrieval, the paper's setting for its fact-based backend (Zep, n_fact = 15).

Run with the MemR3 venv (lightmem env + langgraph, json-repair):
  python tools/run_memr3_lightmem.py <run-dir> --config <memvenus config> \
      --categories 1,2,3,4 [--keys k1,k2] [--workers 3] [--gpu 5] [--offline]

Writes <run-dir>/answers.memr3_lightmem.jsonl (resumable; same row format as run.py answer, plus the MemR3 trace),
usage.jsonl, cache/, settings.json.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
MEMR3_COMMIT = "76aeb0d6a853e27c10525b14db04ec34fe8ef6a3"
MEM, QUE = "Memories for user ", "\n\nQuestion: "


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--config", required=True, help="memvenus_v0 config; its [answer_lightmem] endpoint is used")
    ap.add_argument("--lightmem-run", default=os.environ.get("LIGHTMEM_RUN"),
                    help="LightMem baseline run directory (or set LIGHTMEM_RUN)")
    ap.add_argument("--memr3-dir", default="MemR3")
    ap.add_argument("--categories", default="1,2,3,4")
    ap.add_argument("--keys")
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--max-iterations", type=int, default=5)
    ap.add_argument("--max-reflect-streak", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--answer-length-rule", action="store_true",
                    help="length-controlled variant: add rule 8 of the baselines' answer prompt ('The answer should be "
                         "less than 5-6 words.', MemR3's prompts.py ANSWER_PROMPT, also LightMem's) to MemR3's final "
                         "answer prompt, which omits it; everything else unchanged. Writes answers.memr3_lightmem_short")
    ap.add_argument("--max-concurrency", type=int, help="pacing only: concurrent API requests (default: the endpoint's)")
    ap.add_argument("--min-interval", type=float, help="pacing only: seconds between request starts (default: the endpoint's)")
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    run = Path(args.run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)

    # --- MemR3's code, pinned; its own client can reach nothing
    memr3 = Path(args.memr3_dir).resolve()
    head = subprocess.run(["git", "-C", str(memr3), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(memr3), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if head != MEMR3_COMMIT or dirty:
        sys.exit(f"MemR3 checkout is not the pinned commit {MEMR3_COMMIT} or has local changes ({head}, {dirty!r})")
    sys.path.insert(0, str(ROOT))
    from memvenus.cli import JsonlAppender, load_config, read_jsonl, run_pool
    from memvenus.evaluate import heuristic_type
    from memvenus.llm import ChatClient
    from memvenus.locomo import load_locomo

    cfg = load_config(args.config)
    ep = cfg["endpoints"]["answer_lightmem"]
    if (ep.model, ep.temperature, ep.extra_body, ep.json_mode) != ("qwen-plus-2025-12-01", 0.0, {"enable_thinking": False}, False):
        sys.exit(f"[answer_lightmem] is not the shared answer endpoint: {ep.public_dict()}")
    from dataclasses import replace
    pacing = {"max_concurrency": args.max_concurrency or ep.max_concurrency,
              "min_interval_seconds": ep.min_interval_seconds if args.min_interval is None else args.min_interval}
    ep = replace(ep, **pacing)  # how fast requests are sent; the requests themselves are unchanged
    os.environ.update(MODEL=ep.model, OPENAI_API_KEY="unused-memr3-goes-through-the-shim",
                      OPENAI_BASE_URL="http://127.0.0.1:9/memr3-shim-unreachable")
    os.environ.pop("EMBEDDING_MODEL", None)
    os.environ.pop("MEMR3_LLM_EXTRA_BODY", None)
    sys.path.insert(0, str(memr3))
    memr3_base = importlib.import_module("src.memr3_base")

    # --- LightMem's frozen store and retrieval (as tools/dump_lightmem_budget_prompts.py)
    lrun = Path(args.lightmem_run).resolve()
    manifest = json.loads((lrun / "manifest.json").read_text(encoding="utf-8"))
    project = Path(manifest["config"]["paths"]["project_dir"]).resolve()
    for filename, expected in manifest["source_sha256"].items():
        if sha256_file(Path(filename)) != expected:
            sys.exit(f"frozen LightMem source changed since the run: {filename}")
    script_dir = project / "experiments" / "locomo"
    scratch = run / "scratch_lightmem"
    if scratch.exists():
        shutil.rmtree(scratch)
    shutil.copytree(lrun / "qdrant_post_update", scratch / "qdrant_post_update")
    os.environ.update({"LIGHTMEM_RUN_DIR": str(scratch), "LIGHTMEM_CONFIG": str(project / "config.toml"),
                       "CUDA_VISIBLE_DEVICES": args.gpu, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "TOKENIZERS_PARALLELISM": "false"})
    sys.path.insert(0, manifest["config"]["runtime"]["source_dir"])
    sys.path.insert(0, str(script_dir))
    repro = importlib.import_module("repro_config")
    if repro.public_config() != manifest["config"]:
        sys.exit("LightMem config differs from the frozen run")
    search = importlib.import_module("search_locomo")
    lcfg = repro.CONFIG
    if (lcfg["retrieval"]["mode"] != "combined" or lcfg["retrieval"]["memory_state"] != "post_update"
            or lcfg["memory"]["enable_summary"] or lcfg["retrieval"]["embedder"] != "huggingface"):
        sys.exit("only the frozen combined / post-update / no-summary protocol is supported")
    embedder = search.TextEmbedderHuggingface(search.BaseTextEmbedderConfig(
        model=lcfg["paths"]["embedding_model"], embedding_dims=lcfg.get("models", {}).get("embedding_dims", 384),
        model_kwargs={"device": lcfg["runtime"].get("device", "cuda")}))
    retriever = search.VectorRetriever(search.LockedQueryEmbedder(embedder))

    convs = {c.sample_id: c for c in load_locomo(cfg["locomo"])}
    cats = {int(c) for c in args.categories.split(",")}
    questions = [q for c in convs.values() for q in c.qa if q.category in cats]
    if args.keys:
        want = {k.strip() for k in args.keys.split(",") if k.strip()}
        questions = [q for q in questions if q.key in want]
    entries = {}
    for sid in sorted({q.sample_id for q in questions}):
        entries[sid] = search.QdrantEntryLoader(str(scratch / "qdrant_post_update")).load_entries(sid, with_vectors=True)
        if not entries[sid]:
            sys.exit(f"no LightMem memories for {sid}")
    shutil.rmtree(scratch)

    def memory_block(question: str, retrieved: list) -> str:
        """LightMem's own memory block (build_prompt_with_speaker_memories), without its instructions and question."""
        for e in retrieved:
            e["_retrieved_speaker"] = e.get("payload", {}).get("speaker_name", "Unknown")
        prompt = search.build_prompt_with_speaker_memories(question, retrieved, enable_summary=False, summaries=None)
        i, j = prompt.find(MEM), prompt.rfind(QUE)
        if not 0 <= i < j:
            raise ValueError("unexpected LightMem prompt layout")
        return prompt[i:j]

    # --- the LLM: MemR3's calls through our client
    client = ChatClient(ep, cache_dir=run / "cache", usage_path=run / "usage.jsonl", offline=args.offline,
                        secrets=cfg["secrets"])
    local = threading.local()

    class Completions:
        def create(self, *, model, messages, temperature=None, extra_body=None, **kw):
            if model != ep.model or temperature != 0 or kw:
                raise ValueError(f"unexpected MemR3 request settings: {model}, {temperature}, {sorted(kw)}")
            system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
            stage = "memr3_answer" if system.lstrip().startswith("You are a helpful expert assistant") else "memr3_generate"
            local.calls = getattr(local, "calls", 0) + 1
            text = client.complete(messages, stage=stage, meta={"key": local.key, "call": local.calls})
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=None)

    shim = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))

    class LightMemMemR3(memr3_base.BaseMemR3Manager):
        """MemR3 with LightMem's memory store and retrieval as the backend."""

        def __init__(self):
            super().__init__(data_path="", top_k=args.top_k, max_iterations=args.max_iterations,
                             max_reflect_streak=args.max_reflect_streak)
            self.client = shim

        def _has_retrieval_opportunity(self, state):
            return len(state.get("masked_memory_keys") or []) < len(entries[state["conversation_id"]])

        def _retrieve(self, state):
            query = state["question"]
            if state.get("retrieval_query"):
                query = f"{query}. {state['retrieval_query']}"
            sid = state["conversation_id"]
            masked = set(state.get("masked_memory_keys") or [])
            start = time.time()
            ranked = retriever.retrieve(entries[sid], query, limit=self.top_k + len(masked))
            new = [e for e in ranked if e["id"] not in masked][: self.top_k]
            state["retrieval_attempts"] = state.get("retrieval_attempts", 0) + 1
            state.setdefault("search_times", []).append(round(time.time() - start, 3))
            state.setdefault("retrieval_history", []).append(
                json.dumps({"query": query, "ids": [e["id"] for e in new]}, ensure_ascii=False))
            if not new:
                state.setdefault("routing_trace", []).append("Retrieve node found no new memories; reflecting.")
                state["forced_decision"] = "reflect"
                return
            state.setdefault("masked_memory_keys", []).extend(e["id"] for e in new)
            state.setdefault("raw_snippets", []).append(memory_block(state["question"], new))

        def _prepare_conversation_context(self, conversation_id, chat_history):
            return {"conversation_id": conversation_id}

        def _build_initial_state(self, question, conversation_context):
            return {"conversation_id": conversation_context["conversation_id"], "retrieval_attempts": 0,
                    "last_seen_retrieval_attempts": 0}

    manager = LightMemMemR3()
    tag = "memr3_lightmem"
    extra = {}
    if args.answer_length_rule:
        # The baselines' answer prompt in MemR3's own repository has this rule (as LightMem's has); MemR3's final
        # answer prompt is the same instruction list without it. Only the final answer call changes, so every
        # controller call before it is the same request as in the plain run and comes from its cache.
        # by path: LightMem's experiments also have a prompts.py, which is the one "import prompts" finds here
        spec = importlib.util.spec_from_file_location("memr3_prompts", memr3 / "prompts.py")
        memr3_prompts = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(memr3_prompts)
        rule = "8. The answer should be less than 5-6 words."
        anchor = "7. Treat memory timestamps as the time the event occurred, not the time it was discussed.\n"
        src = memr3_base.FINAL_ANSWER_PROMPT
        if rule not in memr3_prompts.ANSWER_PROMPT or src.count(anchor) != 1 or "5-6 words" in src:
            sys.exit("MemR3's prompts are not the expected ones; cannot add the length rule")
        from jinja2 import Template
        manager.answer_template = Template(src.replace(anchor, anchor + rule + "\n"))
        tag = "memr3_lightmem_short"
        extra = {"answer_length_rule": rule, "answer_prompt_sha256": hashlib.sha256(
            src.replace(anchor, anchor + rule + "\n").encode()).hexdigest()}
    settings = {"method": "MemR3 controller, LightMem backend", "memr3_commit": head,
                "memr3_files_sha256": {p: sha256_file(memr3 / p) for p in ("src/memr3_base.py", "src/memr3_rag.py",
                                                                           "src/memr3_zep.py", "prompts.py")},
                "runner_sha256": sha256_file(Path(__file__)), "top_k": args.top_k, "max_iterations": args.max_iterations,
                "max_reflect_streak": args.max_reflect_streak, "lightmem_run": str(lrun),
                "lightmem_retrieval": {"mode": "combined", "memory_state": "post_update",
                                       "embedding_model": lcfg["paths"]["embedding_model"]},
                "endpoint": ep.public_dict(), "langgraph_env": sys.prefix, **extra}
    sp = run / "settings.json"
    no_pacing = lambda e: {k: v for k, v in e.items() if k not in ("max_concurrency", "min_interval_seconds")}  # noqa: E731
    if sp.exists():
        old = json.loads(sp.read_text(encoding="utf-8"))
        changed = {k for k in settings if k not in ("runner_sha256", "memr3_files_sha256", "endpoint")
                   and old.get(k) != settings[k]}
        if no_pacing(old["endpoint"]) != no_pacing(settings["endpoint"]):
            changed.add("endpoint")
        if changed:
            sys.exit(f"settings differ from the existing run in {sorted(changed)}")
        with open(run / "pacing.jsonl", "a", encoding="utf-8") as f:  # resumed runs: pacing and workers as used
            f.write(json.dumps({"time": time.time(), "workers": args.workers, **pacing}) + "\n")
    else:
        sp.write_text(json.dumps(settings, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")

    out = JsonlAppender(run / f"answers.{tag}.jsonl")
    done = {r["key"] for r in read_jsonl(out.path)}
    todo = [q for q in questions if q.key not in done]
    print(f"[memr3] {len(questions)} questions, {len(questions) - len(todo)} already done, {len(todo)} to do; "
          f"memories per sample {dict((s, len(v)) for s, v in entries.items())}", flush=True)

    def one(qa) -> None:
        local.key, local.calls = qa.key, 0
        t0 = time.time()
        state = manager._run_graph_for_question(qa.question, {"conversation_id": qa.sample_id},
                                                conversation_id=qa.sample_id)
        retrieved = [json.loads(h) for h in state.get("retrieval_history", [])]
        out.write({"key": qa.key, "sample_id": qa.sample_id, "qa_index": qa.qa_index, "category": qa.category,
                   "question": qa.question, "gold": qa.answer, "evidence": qa.evidence,
                   "type_heuristic": heuristic_type(qa.question, qa.answer), "mode": tag,
                   "prediction": (state.get("answer") or "").strip(),
                   "memr3": {"llm_calls": local.calls, "iterations": state.get("iteration_count"),
                             "retrievals": retrieved, "memories_seen": len(state.get("masked_memory_keys") or []),
                             "evidence": state.get("evidence"), "gaps": state.get("gaps"),
                             "draft_answer": state.get("pending_answer"),
                             "evidence_gap_tracker": state.get("evidence_gap_tracker"),
                             "generation_trace": state.get("generation_trace"),
                             "routing_trace": state.get("routing_trace"),
                             "reasoning_trace": state.get("reasoning_trace")},
                   "seconds": round(time.time() - t0, 2)})

    failed = run_pool(todo, one, args.workers, "memr3", key=lambda q: q.key)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
