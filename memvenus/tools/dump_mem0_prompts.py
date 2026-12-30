"""Rebuild Mem0's frozen answer prompts without any API call, for the component plug-in experiment.

Mirrors tools/dump_lightmem_prompts.py. For every question of the chosen categories, this opens a *copy* of the
run's Mem0 store (Qdrant takes a lock file in its directory), repeats Mem0's own native search with the run's
settings (hybrid vector + BM25, threshold 0.1, at most 60 memories, no rerank), fills Mem0's own frozen answer
template exactly as the run did, and checks the result against what the run stored:

  * results/<sample>.json rows and <sample>.partial.json carry answer_prompt_sha256 -> the rebuilt prompt must hash
    to the same value;
  * the number of retrieved memories must equal the stored retrieved_count.

With --dataset, questions outside the run's own categories are rebuilt but have nothing to check against; they are
reported as "missing" (not a failure), and the check rests on the questions the run did store. Use
--require-all-checked to fail on those too.

The Mem0 client is configured with a placeholder API key and the SDK's LLM client is closed: any attempt to call a
model fails. The judge prompt is not touched. Nothing inside the run is written.

Run with the Mem0 environment, e.g.
  /root/wyx-paper-storage/envs/mem0/bin/python tools/dump_mem0_prompts.py RUN_DIR OUT_DIR --categories 1,2,3,4 --gpu 7
"""
import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="frozen Mem0 run directory (read only)")
    ap.add_argument("out_dir", help="new, empty output directory")
    ap.add_argument("--categories", default="1,2,3,4")
    ap.add_argument("--samples", help="comma-separated sample ids, default all in the run")
    ap.add_argument("--runner", default="mem0_locomo_v5",
                    help="directory of the frozen runner (mem0_eval_core.py, mem0_data_adapter.py)")
    ap.add_argument("--gpu", default="7")
    ap.add_argument("--require-all-checked", action="store_true",
                    help="fail when a rebuilt question has no stored prompt to check against")
    ap.add_argument("--dataset", help="LoCoMo file to take the questions from (default: the run's dataset.json, which "
                                      "may hold only the categories it answered, e.g. category 1)")
    args = ap.parse_args()

    run = Path(args.run_dir).resolve()
    out = Path(args.out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    prompts = json.loads((run / "common_prompts.json").read_text(encoding="utf-8"))
    answer_prompt = prompts["answer"]

    scratch = out / "scratch"
    scratch.mkdir()
    os.environ.update({"CUDA_VISIBLE_DEVICES": args.gpu, "TOKENIZERS_PARALLELISM": "false",
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       # Mem0 keeps a telemetry Qdrant store under MEM0_DIR (~/.mem0 by default) and locks it;
                       # another user's Mem0 process holds ~/.mem0, so point it at our scratch directory.
                       "MEM0_DIR": str(scratch / "mem0_home"), "MEM0_TELEMETRY": "False",
                       # the run's launcher passed the fastembed cache explicitly; BM25 needs it offline
                       "FASTEMBED_CACHE_PATH": manifest["config"]["paths"]["fastembed_cache"]})
    os.makedirs(os.environ["MEM0_DIR"], exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path.insert(0, args.runner)
    core = importlib.import_module("mem0_eval_core")
    adapter = importlib.import_module("mem0_data_adapter")
    if Path(core.__file__).resolve().parent != Path(args.runner).resolve():
        sys.exit("the imported runner is not the frozen one")
    # the run's own constants must be the ones we replay with
    if adapter.RETRIEVAL_TOP_K != manifest["config"]["retrieval"]["total_limit"]:
        sys.exit("runner retrieval limit differs from the run")

    # a config with a placeholder key: the memory store opens, no model can be called
    cfg = json.loads(json.dumps(manifest["config"]))
    cfg["llm"]["api_key"] = "DUMP-ONLY-NO-KEY"
    data = json.loads(Path(args.dataset or run / "dataset.json").read_text(encoding="utf-8"))
    samples = {s["sample_id"]: s for s in (data if isinstance(data, list) else data["samples"])}
    wanted = args.samples.split(",") if args.samples else list(samples)
    cats = {int(c) for c in args.categories.split(",")}

    rows, report = [], Counter()
    for sid in wanted:
        store = scratch / sid
        shutil.copytree(run / "memories" / sid, store)
        built = json.loads((run / "build_samples" / f"{sid}.json").read_text(encoding="utf-8"))
        # the run's own dataset may hold fewer categories (Mem0's multi-hop run: category 1 only), so its qa_index
        # numbering differs from the full LoCoMo file: match the stored prompts by question text
        stored = {}
        for p in (run / "results" / f"sample_{sid}.json", run / "results" / f"{sid}.partial.json"):
            if p.exists():
                doc = json.loads(p.read_text(encoding="utf-8"))
                for r in doc.get("results", []):
                    stored[r["question"].strip()] = r
                if doc.get("pending_answer"):
                    stored[doc["pending_answer"]["question"].strip()] = doc["pending_answer"]
        memory = _open_memory(core, adapter, cfg, store, sid)
        try:
            for index, qa in enumerate(samples[sid]["qa"]):
                if int(qa["category"]) not in cats:
                    continue
                retrieved = memory.search(qa["question"], **adapter.build_search_kwargs(built["user_id"]), explain=True)
                memories = retrieved["results"] if isinstance(retrieved, dict) else retrieved
                prompt = answer_prompt.format(question=qa["question"], **adapter.format_context(retrieved, samples[sid]))
                sha = digest(prompt)
                s = stored.get(qa["question"].strip())
                check = ({"source": "stored", "prompt_sha256": s["answer_prompt_sha256"] == sha,
                          "retrieved_count": int(s["retrieved_count"]) == len(memories)}
                         if s else {"source": "missing"})
                ok = bool(s) and all(check[k] for k in ("prompt_sha256", "retrieved_count"))
                report["ok" if ok else ("missing" if not s else "mismatch")] += 1
                rows.append({"key": f"{sid}#{index}", "sample_id": sid, "qa_index": index,
                             "category": int(qa["category"]), "question": qa["question"], "prompt": prompt,
                             "prompt_sha256": sha, "request": {"model": cfg["llm"]["model"],
                                                               "messages": [{"role": "system", "content": prompt}],
                                                               "temperature": cfg["answer"]["temperature"]},
                             "retrieved_count": len(memories), "retrieved_ids": [m.get("id") for m in memories],
                             "check": check, "check_ok": ok})
        finally:
            adapter.close_memory(memory)
        print(json.dumps({"sample_id": sid, "questions_so_far": len(rows), **report}), flush=True)

    with open(out / "mem0_prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"run_dir": str(run), "categories": sorted(cats), "samples": wanted, "questions": len(rows),
               "report": dict(report), "answer_prompt_sha256": digest(answer_prompt),
               "retrieval": {"top_k": adapter.RETRIEVAL_TOP_K, "threshold": adapter.RETRIEVAL_THRESHOLD,
                             "rerank": False, "embedding": "all-MiniLM-L6-v2 (384d, local)", "mode": "vector+BM25"},
               "answer_request": {"model": cfg["llm"]["model"], "temperature": cfg["answer"]["temperature"],
                                  "role": "system"},
               "output_sha256": digest((out / "mem0_prompts.jsonl").read_text(encoding="utf-8"))}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                      newline="\n")
    shutil.rmtree(scratch)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    # exit 3 on a mismatch; questions the run never stored (categories it did not answer) are reported, not failed
    if args.require_all_checked and report.get("missing", 0):
        return 3
    return 0 if report.get("mismatch", 0) == 0 else 3


class _NoModel:
    """The SDK's LLM client, replaced: any completion call fails instead of being sent."""

    def __getattr__(self, name):
        if name == "close":  # close_memory closes the client; nothing to close here
            return lambda *a, **k: None
        def fail(*a, **k):
            raise RuntimeError(f"model call attempted while rebuilding prompts: {name}")
        return fail


class _NullLedger:
    """Stands in for the run's API ledger (used only by create_memory, which we do not use)."""

    def request(self, *a, **k):
        raise RuntimeError("model call attempted while rebuilding prompts")

    def memory_proxy(self, sample_id):
        return _NoModel(), _NoModel()


def _open_memory(core, adapter, cfg, store, sid):
    """Memory.from_config with the run's native config, the SDK's telemetry client closed and the LLM client
    replaced by one that raises on use. Same store, models and search path as the run; no model can be called."""
    from mem0 import Memory
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):  # the SDK prints migration notices
        memory = Memory.from_config(adapter.native_config(cfg, store))
    memory.llm.client.close()
    memory.llm.client = _NoModel()
    if not memory.vector_store._has_bm25_slot or memory.vector_store._get_bm25_encoder() is None:
        adapter.close_memory(memory)
        raise RuntimeError("native hybrid BM25 unavailable")
    return memory


class _NullGuard:
    def check(self):
        return None


if __name__ == "__main__":
    sys.exit(main())
