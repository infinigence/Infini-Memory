"""A-MEM as a host: rebuild its answer prompts for LoCoMo categories 1-4 from the frozen A-MEM run.

Run with A-MEM's own environment, e.g.
  /root/wyx-paper-storage/tools/envs/amem/bin/python tools/dump_amem_prompts.py <amem-run-dir> <new-out-dir> \
      --categories 1 --offline --gpu 7          # first: the 282 multi-hop prompts, no API call possible
  ... --categories 1,2,3,4 --gpu 7               # then: all, with A-MEM's query rewrite for the new questions

The frozen run (amem_locomo_qwenplus_top60_full_20261112_111021) built one A-MEM memory per conversation and answered
the 282 multi-hop questions. Its code is reused unchanged (the adapter, runtime and evaluation modules under
A-Mem-adapter, the pinned A-MEM repository; every file is checked against the run's manifest). Per conversation the
saved memory (checkpoint, with its embeddings) is copied to scratch and loaded, and for each question A-MEM retrieves as
in the run: an LLM rewrites the question into keywords (A-MEM's QUERY_PROMPT; qwen-plus, temperature 0.1, top_p 0.1,
JSON), the retriever takes 60 seed notes, their links are added, duplicates removed, 60 kept. The answer prompt is the
run's own: LightMem's answer template with the notes grouped by speaker (one system message).

Query rewrites: the run's response cache is copied into the scratch runtime, so the multi-hop questions reuse the
run's rewrites (same operation ids, request hashes checked by A-MEM's runtime). The other questions get new rewrites
under operation ids 10000 + their original LoCoMo index, with the same request parameters and the run's global rate
limiter; with --offline the API client is replaced by one that raises, so nothing can be sent.

Checks (multi-hop): the rebuilt answer request hash equals the hash of the run's answer request for the same question,
and the retrieved note ids equal the run's stored retrieval. Writes amem_prompts.jsonl (key, sample_id, qa_index,
category, question, prompt, prompt_sha256, request_sha256, ...) for run.py answer --mode amem / amem+memvenus, and
summary.json.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ADAPTER = Path("/root/wyx-paper-storage/code/A-Mem-adapter")
NEW_OP_OFFSET = 10000


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _NoClient:
    """Stands in for the API client in --offline mode: any attempt to send a request fails."""

    class _Refuse:
        def create(self, **kwargs):
            raise RuntimeError("offline: an A-MEM request was not in the copied cache")

    def __init__(self):
        self.chat = type("Chat", (), {"completions": self._Refuse()})()

    def with_options(self, **kwargs):
        return self

    def close(self):
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--categories", default="1,2,3,4")
    ap.add_argument("--samples")
    ap.add_argument("--gpu", default="7")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    run, out = Path(args.run_dir).resolve(), Path(args.out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty")
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    cfg = manifest["config"]
    changed = [p for p, h in manifest["source_sha256"].items() if sha(Path(p)) != h]
    if changed:
        sys.exit(f"A-MEM sources changed since the run: {changed}")
    dataset = Path(cfg["paths"]["dataset"])
    if sha(dataset) != manifest["dataset_sha256"]:
        sys.exit("the LoCoMo file differs from the run's")
    cats = {int(c) for c in args.categories.split(",")}
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / "scratch"
    for d in ("memory", "response_cache", "in_flight", "locks"):
        (scratch / d).mkdir(parents=True, exist_ok=True)
    os.environ.update({"CUDA_VISIBLE_DEVICES": args.gpu, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "TOKENIZERS_PARALLELISM": "false"})
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ADAPTER))
    from amem_adapter import AMemAdapter
    from amem_evaluation import build_answer_messages, load_prompts
    from amem_runtime import Runtime, digest

    prompts = load_prompts(cfg["paths"]["lightmem_project"])
    if prompts["answer_sha256"] != manifest["answer_prompt_sha256"]:
        sys.exit("the answer template differs from the run's")
    data = json.loads(dataset.read_text(encoding="utf-8"))
    wanted = set(args.samples.split(",")) if args.samples else None
    rows, problems, per_sample = [], [], {}
    t0 = time.time()
    for sample in data:
        sid = sample["sample_id"]
        if wanted and sid not in wanted:
            continue
        qs = [(i, q) for i, q in enumerate(sample["qa"]) if int(q["category"]) in cats]
        if not qs:
            continue
        shutil.copytree(run / "memory" / sid, scratch / "memory" / sid)
        shutil.copytree(run / "response_cache" / sid, scratch / "response_cache" / sid)
        runtime = Runtime(cfg, scratch, sid)
        if args.offline:
            runtime.client.close()
            runtime.client = _NoClient()
        memory = AMemAdapter(cfg["paths"]["repo_dir"], cfg["paths"]["embedding_model"], cfg["runtime"]["device"],
                             runtime.complete_json, scratch / "memory" / sid, sid)
        build = json.loads((run / "build_samples" / f"{sid}.json").read_text(encoding="utf-8"))
        if (memory.processed_turns, memory.notes_count) != (build["processed_turns"], build["notes"]):
            sys.exit(f"{sid}: loaded memory differs from the run's build ({memory.processed_turns}, {memory.notes_count})")
        multihop = [i for i, q in enumerate(sample["qa"]) if int(q["category"]) == 1]
        counts = Counter()
        for i, q in qs:
            cat = int(q["category"])
            op_index = multihop.index(i) if cat == 1 else NEW_OP_OFFSET + i
            op = f"{sid}/qa/{op_index}/query_rewrite"
            cached = (scratch / "response_cache" / sid / (hashlib.sha256(op.encode()).hexdigest() + ".json")).exists()
            retrieved = memory.retrieve(q["question"], op_index, cfg["retrieval"]["total_limit"])
            messages = build_answer_messages(q["question"], retrieved["entries"], prompts)
            if len(messages) != 1 or messages[0]["role"] != "system":
                sys.exit(f"{sid}#{i}: the answer request is not one system message")
            prompt = messages[0]["content"]
            request_sha = digest(runtime.request_parameters("answer", messages))
            row = {"key": f"{sid}#{i}", "sample_id": sid, "qa_index": i, "amem_op_index": op_index, "category": cat,
                   "question": q["question"], "prompt": prompt,
                   "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "request_sha256": request_sha,
                   "query": retrieved["query"], "rewrite_from_run_cache": cached,
                   "retrieved_count": retrieved["retrieved_count"],
                   "link_entries_selected": retrieved["link_entries_selected"],
                   "retrieved_note_ids": [e["id"] for e in retrieved["entries"]], "approx_tokens": len(prompt) // 4}
            if cat == 1:
                ans_op = f"{sid}/qa/{op_index}/answer"
                rec = json.loads((run / "response_cache" / sid / (hashlib.sha256(ans_op.encode()).hexdigest() + ".json"))
                                 .read_text(encoding="utf-8"))
                stored = json.loads((run / "retrieval" / sid / f"{op_index:04d}.json").read_text(encoding="utf-8"))
                saved = json.loads((run / "answers" / sid / f"{op_index:04d}.json").read_text(encoding="utf-8"))
                ok = (rec["request_sha256"] == request_sha and saved["question"] == q["question"]
                      and [e["id"] for e in stored["entries"]] == row["retrieved_note_ids"])
                row.update(check="run answer request hash and retrieved notes", check_ok=ok,
                           saved_prediction=saved["prediction"])
                counts["checked"] += 1
                counts["check_ok"] += ok
                if not ok:
                    problems.append(row["key"])
            else:
                row.update(check=None, check_ok=None)
            counts["questions"] += 1
            counts["rewrites_from_run_cache"] += cached
            rows.append(row)
        runtime.close()
        per_sample[sid] = {"notes": memory.notes_count, **counts}
        print(json.dumps({"sample_id": sid, **per_sample[sid], "seconds": round(time.time() - t0, 1)}), flush=True)
        shutil.rmtree(scratch / "memory" / sid)

    with open(out / "amem_prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    usage = [json.loads(x) for x in open(scratch / "api_usage.jsonl", encoding="utf-8")] \
        if (scratch / "api_usage.jsonl").exists() else []
    by_cat = {}
    for c in sorted(cats):
        v = [r["approx_tokens"] for r in rows if r["category"] == c]
        if v:
            by_cat[str(c)] = round(sum(v) / len(v), 1)
    summary = {"run_dir": str(run), "categories": sorted(cats), "questions": len(rows), "offline": args.offline,
               "per_sample": per_sample, "checked": sum(r["check"] is not None for r in rows),
               "check_ok": sum(bool(r["check_ok"]) for r in rows), "problems": problems,
               "new_rewrite_calls": len(usage), "new_rewrite_prompt_tokens": sum(u["prompt_tokens"] for u in usage),
               "new_rewrite_completion_tokens": sum(u["completion_tokens"] for u in usage),
               "approx_tokens_mean": round(sum(r["approx_tokens"] for r in rows) / max(1, len(rows)), 1),
               "approx_tokens_by_category": by_cat, "new_op_offset": NEW_OP_OFFSET,
               "answer_prompt_sha256": prompts["answer_sha256"], "seconds": round(time.time() - t0, 1),
               "output_sha256": sha(out / "amem_prompts.jsonl")}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                      newline="\n")
    print(json.dumps({k: summary[k] for k in ("questions", "checked", "check_ok", "new_rewrite_calls",
                                              "approx_tokens_mean", "approx_tokens_by_category", "output_sha256")}),
          flush=True)
    if problems:
        print(f"CHECK FAILED for {len(problems)} questions, e.g. {problems[:5]}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
