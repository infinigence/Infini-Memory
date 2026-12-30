"""Rebuild LightMem's frozen answer prompts without any API call (for the memvenus plug-in experiment).

For every question of the chosen categories this re-runs LightMem's own combined retrieval over the
run's post-update Qdrant memories and builds the prompt with LightMem's own
build_prompt_with_speaker_memories, importing the run's hash-checked frozen sources (the same
setup as the run's generate_answer_cache.py, minus the answer call).

Nothing inside the baseline run is touched: the Qdrant store is copied into OUT_DIR/scratch first
(local Qdrant takes a lock file in its directory), and LightMem's import-time log directory is
created under OUT_DIR/scratch as well.

Checks for each question:
  * answer_cache record present -> prompt_sha256, request_sha256, memory_sha256 and the retrieved
    ids must all equal the cached ones;
  * otherwise -> retrieved_count and speaker_distribution must equal the stored result.

Run with LightMem's environment, e.g.
  python dump_lightmem_prompts.py RUN_DIR OUT_DIR --categories 1 --gpu 4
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


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_digest(value) -> str:
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                             allow_nan=False).encode())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="frozen LightMem run directory (read only)")
    ap.add_argument("out_dir", help="new, empty output directory")
    ap.add_argument("--categories", default="1")
    ap.add_argument("--samples", help="comma-separated sample ids, default all in the run")
    ap.add_argument("--lightmem-config", help="LightMem TOML whose public part equals the frozen config "
                                              "(default: <project>/config.toml; read only, no API calls)")
    ap.add_argument("--gpu", default="4")
    args = ap.parse_args()

    run = Path(args.run_dir).resolve()
    out = Path(args.out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    project = Path(manifest["config"]["paths"]["project_dir"]).resolve()
    for filename, expected in manifest["source_sha256"].items():
        if digest(Path(filename).read_bytes()) != expected:
            sys.exit(f"frozen source changed since the run: {filename}")
    script_dir = project / "experiments" / "locomo"

    scratch = out / "scratch"
    qdrant_copy = scratch / "qdrant_post_update"
    shutil.copytree(run / "qdrant_post_update", qdrant_copy)
    os.environ.update({
        "LIGHTMEM_RUN_DIR": str(scratch),
        "LIGHTMEM_CONFIG": str(Path(args.lightmem_config).resolve() if args.lightmem_config else project / "config.toml"),
        "CUDA_VISIBLE_DEVICES": args.gpu, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false"})
    sys.dont_write_bytecode = True
    sys.path.insert(0, manifest["config"]["runtime"]["source_dir"])
    sys.path.insert(0, str(script_dir))
    repro = importlib.import_module("repro_config")
    public = repro.public_config()
    if public != manifest["config"]:
        diff = sorted(k for k in set(public) | set(manifest["config"]) if public.get(k) != manifest["config"].get(k))
        sys.exit(f"LightMem config differs from the frozen run in {diff}; pass --lightmem-config")
    search = importlib.import_module("search_locomo")
    if Path(search.__file__).resolve() != (script_dir / "search_locomo.py").resolve():
        sys.exit("the imported search module is not the frozen one")
    cfg = repro.CONFIG
    if (cfg["retrieval"]["mode"] != "combined" or cfg["retrieval"]["memory_state"] != "post_update"
            or cfg["memory"]["enable_summary"] or cfg["retrieval"]["embedder"] != "huggingface"):
        sys.exit("only the frozen combined / post-update / no-summary protocol is supported")

    samples = {s["sample_id"]: s for s in search.parse_locomo_dataset(str(run / "dataset.json"))}
    wanted = [s for s in args.samples.split(",")] if args.samples else list(samples)
    cats = {int(c) for c in args.categories.split(",")}
    allowed = manifest["config"]["evaluation"]["allow_categories"]
    embedder = search.TextEmbedderHuggingface(search.BaseTextEmbedderConfig(
        model=cfg["paths"]["embedding_model"],
        embedding_dims=cfg.get("models", {}).get("embedding_dims", 384),
        model_kwargs={"device": cfg["runtime"].get("device", "cuda")}))
    retriever = search.VectorRetriever(search.LockedQueryEmbedder(embedder))

    # LightMem numbers questions inside its own dataset copy (category 5 removed); keys use the original
    # LoCoMo index, found by question text within the conversation.
    raw = {s["sample_id"]: s for s in json.loads(Path(cfg["paths"]["dataset"]).read_text(encoding="utf-8"))}

    def raw_index(sid, question, run_index):
        hits = [i for i, q in enumerate(raw[sid]["qa"]) if q["question"].strip() == question.strip()]
        if run_index in hits:
            return run_index
        if len(hits) != 1:
            sys.exit(f"cannot map {sid}#{run_index} to the original LoCoMo index: {hits}")
        return hits[0]

    rows, report = [], Counter()
    for sid in wanted:
        stored = {r["qa_index"]: r for r in
                  json.loads((run / "results" / f"sample_{sid}.json").read_text(encoding="utf-8"))["results"]}
        entries = search.QdrantEntryLoader(str(qdrant_copy)).load_entries(sid, with_vectors=True)
        if not entries:
            sys.exit(f"no memories loaded for {sid}")
        memory_hash = json_digest(sorted(({**e, "id": str(e.get("id"))} for e in entries), key=lambda e: e["id"]))
        for qa_index, qa in search.effective_qa(samples[sid], allowed):
            if int(qa["category"]) not in cats:
                continue
            retrieved = search.retrieve_combined(entries, retriever, qa["question"], cfg["retrieval"]["total_limit"])
            prompt = search.build_prompt_with_speaker_memories(qa["question"], retrieved, enable_summary=False,
                                                              summaries=None)
            request = {"model": cfg["llm"]["model"], "messages": [{"role": "system", "content": prompt}],
                       "temperature": cfg.get("answer", {}).get("temperature", 0.0),
                       "extra_body": {"enable_thinking": cfg["llm"]["enable_thinking"]}}
            ids = [str(e["id"]) for e in retrieved]
            speakers = dict(Counter(e.get("_retrieved_speaker", "Unknown") for e in retrieved))
            cache_path = run / "answer_cache" / sid / f"{qa_index}.json"
            if cache_path.is_file():
                c = json.loads(cache_path.read_text(encoding="utf-8"))
                check = {"source": "answer_cache",
                         "prompt_sha256": c["prompt_sha256"] == digest(prompt.encode()),
                         "request_sha256": c["request_sha256"] == json_digest(request),
                         "memory_sha256": c["memory_sha256"] == memory_hash,
                         "retrieved_ids": c["retrieval_metadata"]["retrieved_ids"] == ids}
            else:
                s = stored.get(qa_index, {})
                check = {"source": "results", "question": s.get("question") == qa["question"],
                         "retrieved_count": s.get("retrieved_count") == len(retrieved),
                         "speaker_distribution": s.get("speaker_distribution") == speakers}
            ok = all(v for k, v in check.items() if k != "source")
            report["ok" if ok else "mismatch"] += 1
            report[f"checked_by_{check['source']}"] += 1
            ri = raw_index(sid, qa["question"], qa_index)
            report["reindexed"] += int(ri != qa_index)
            rows.append({"key": f"{sid}#{ri}", "sample_id": sid, "qa_index": ri, "lightmem_qa_index": qa_index,
                         "category": int(qa["category"]), "question": qa["question"], "prompt": prompt,
                         "prompt_sha256": digest(prompt.encode()), "request_sha256": json_digest(request),
                         "memory_sha256": memory_hash, "retrieved_ids": ids, "speaker_distribution": speakers,
                         "check": check, "check_ok": ok})
        print(json.dumps({"sample_id": sid, "questions_so_far": len(rows), **report}), flush=True)

    with open(out / "lightmem_prompts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"run_dir": str(run), "categories": sorted(cats), "samples": wanted, "questions": len(rows),
               "report": dict(report), "frozen_sources_checked": len(manifest["source_sha256"]),
               "retrieval": cfg["retrieval"], "answer_request": {"model": cfg["llm"]["model"], "role": "system",
                                                                 "temperature": cfg.get("answer", {}).get("temperature", 0.0),
                                                                 "enable_thinking": cfg["llm"]["enable_thinking"]},
               "output_sha256": digest((out / "lightmem_prompts.jsonl").read_bytes())}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.rmtree(qdrant_copy)  # the scratch copy is reproducible from the run
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if report.get("mismatch", 0) == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
