"""Same-budget host control: LightMem answer prompts with more retrieved memories, rebuilt without API calls.

LightMem retrieves 60 memories by default (~2.8k prompt tokens on LoCoMo multi-hop). The component adds notes and
reaches ~7.3k. This rebuilds LightMem's own prompt with --total-limit memories instead, everything else unchanged
(same store, same embedder, same combined retrieval, same template), so the host alone gets the same prompt budget
as the host + component arm. It differs from tools/dump_lightmem_prompts.py only in the retrieval limit and in what
it checks: that limit changes the prompt, so the stored prompts cannot be compared; instead the check is that the
same code with --total-limit 60 reproduces the frozen export byte for byte (run that first, see the header).

  # 1) sanity: the frozen 60-memory prompts must come out identical
  python tools/dump_lightmem_budget_prompts.py RUN_DIR OUT60 --categories 1,2,3,4 --total-limit 60 --check-against <frozen export>
  # 2) the budget arms
  python tools/dump_lightmem_budget_prompts.py RUN_DIR OUT150 --categories 1,2,3,4 --total-limit 150
"""
import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="frozen LightMem run directory (read only)")
    ap.add_argument("out_dir", help="new, empty output directory")
    ap.add_argument("--total-limit", type=int, required=True, help="memories per question (the frozen run: 60)")
    ap.add_argument("--categories", default="1")
    ap.add_argument("--samples")
    ap.add_argument("--lightmem-config")
    ap.add_argument("--check-against", help="a prompts.jsonl whose rows must come out byte for byte (with the run's "
                                            "own limit; use it to prove the rebuild path before changing the limit)")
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
    if args.total_limit < 1:
        sys.exit("--total-limit must be positive")

    samples = {s["sample_id"]: s for s in search.parse_locomo_dataset(str(run / "dataset.json"))}
    wanted = args.samples.split(",") if args.samples else list(samples)
    cats = {int(c) for c in args.categories.split(",")}
    allowed = manifest["config"]["evaluation"]["allow_categories"]
    embedder = search.TextEmbedderHuggingface(search.BaseTextEmbedderConfig(
        model=cfg["paths"]["embedding_model"],
        embedding_dims=cfg.get("models", {}).get("embedding_dims", 384),
        model_kwargs={"device": cfg["runtime"].get("device", "cuda")}))
    retriever = search.VectorRetriever(search.LockedQueryEmbedder(embedder))
    raw = {s["sample_id"]: s for s in json.loads(Path(cfg["paths"]["dataset"]).read_text(encoding="utf-8"))}

    def raw_index(sid, question, run_index):
        hits = [i for i, q in enumerate(raw[sid]["qa"]) if q["question"].strip() == question.strip()]
        if run_index in hits:
            return run_index
        if len(hits) != 1:
            sys.exit(f"cannot map {sid}#{run_index} to the original LoCoMo index: {hits}")
        return hits[0]

    rows = []
    for sid in wanted:
        entries = search.QdrantEntryLoader(str(qdrant_copy)).load_entries(sid, with_vectors=True)
        if not entries:
            sys.exit(f"no memories loaded for {sid}")
        for qa_index, qa in search.effective_qa(samples[sid], allowed):
            if int(qa["category"]) not in cats:
                continue
            retrieved = search.retrieve_combined(entries, retriever, qa["question"], args.total_limit)
            prompt = search.build_prompt_with_speaker_memories(qa["question"], retrieved, enable_summary=False,
                                                              summaries=None)
            request = {"model": cfg["llm"]["model"], "messages": [{"role": "system", "content": prompt}],
                       "temperature": cfg.get("answer", {}).get("temperature", 0.0),
                       "extra_body": {"enable_thinking": cfg["llm"]["enable_thinking"]}}
            ri = raw_index(sid, qa["question"], qa_index)
            rows.append({"key": f"{sid}#{ri}", "sample_id": sid, "qa_index": ri, "lightmem_qa_index": qa_index,
                         "category": int(qa["category"]), "question": qa["question"], "prompt": prompt,
                         "prompt_sha256": digest(prompt.encode()), "request_sha256": hashlib.sha256(
                             json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
                         "retrieved_count": len(retrieved),
                         "approx_tokens": len(prompt) // 4})
        print(json.dumps({"sample_id": sid, "questions_so_far": len(rows)}), flush=True)

    report = {}
    if args.check_against:
        frozen = {r["key"]: r for r in map(json.loads, open(args.check_against, encoding="utf-8"))}
        same = sum(r["prompt_sha256"] == (frozen.get(r["key"]) or {}).get("prompt_sha256") for r in rows)
        report = {"checked_against": str(args.check_against), "identical": same, "rows": len(rows),
                  "frozen_rows": len(frozen), "absent": sum(r["key"] not in frozen for r in rows)}
        if same != len(rows) or len(frozen) != len(rows):
            print(json.dumps(report), flush=True)
            sys.exit(f"the rebuild path does not reproduce the frozen prompts ({same} of {len(rows)})")
        print(json.dumps(report), flush=True)
        shutil.rmtree(scratch)
        out.rmdir() if not any(out.iterdir()) else None
        return 0

    with open(out / "lightmem_prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"run_dir": str(run), "categories": sorted(cats), "samples": wanted, "questions": len(rows),
               "total_limit": args.total_limit, "frozen_total_limit": cfg["retrieval"]["total_limit"],
               "approx_tokens_mean": round(sum(r["approx_tokens"] for r in rows) / len(rows), 1),
               "approx_tokens_by_category": {}, "retrieved_mean": round(sum(r["retrieved_count"] for r in rows) / len(rows), 1),
               "output_sha256": digest((out / "lightmem_prompts.jsonl").read_bytes())}
    for c in sorted(cats):
        v = [r["approx_tokens"] for r in rows if r["category"] == c]
        if v:
            summary["approx_tokens_by_category"][str(c)] = round(sum(v) / len(v), 1)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                      newline="\n")
    shutil.rmtree(qdrant_copy)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
