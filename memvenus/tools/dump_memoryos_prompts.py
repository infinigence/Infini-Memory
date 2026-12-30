"""MemoryOS's own answer prompts for LoCoMo questions, rebuilt from its frozen run without any answer call.

MemoryOS (official eval implementation, as run in <memoryos-run>) answers with two messages built by
main_loco_parse.generate_system_response_with_meta: a system message (role, assistant knowledge) and a user message
(recent history, the retrieved mid-term pages, the user profile and long-term knowledge, then "the question is: ...").
Its retrieval first asks the LLM for the question's keywords, then scores the mid-term segments by embedding similarity
plus keyword overlap (time decay is fixed to 1), so the retrieved context depends only on the memory and the keywords,
not on which questions were asked before. Answering does not write to memory.

This script restores each conversation's memory from the run's pre-QA checkpoint (into a scratch copy; the run is only
read), replays the run's own frozen code for every question of the chosen categories, and captures the answer messages
instead of sending them. Keyword requests the run already made (its multi-hop questions) are served byte for byte from
its API cache by request hash; the others are asked live once (same request: qwen-plus-2025-12-01, temperature 0.1,
top_p 0.1, max_tokens 2000, thinking off) and cached in <out>/cache. For every question the run answered, the rebuilt
messages must hash to the run's stored answer_prompt_sha256; any mismatch fails the export.

Run with the run's environment (lightmem + faiss-cpu 1.12):
  python tools/dump_memoryos_prompts.py <memoryos-run> <new-out-dir> \
      --config <memvenus config, for the live keyword calls> --categories 1,2,3,4 --gpu 5 [--offline]

Writes memoryos_prompts.jsonl ({key, sample_id, qa_index, category, question, system, prompt (the user message),
prompt_sha256, system_sha256, messages_sha256, keywords_source, retrieved_pages, knowledge_items}) and summary.json.
"""
import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_hash(value) -> str:  # the run's memoryos_runtime.json_hash
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="the frozen MemoryOS run (read only)")
    ap.add_argument("out", help="new, empty output directory")
    ap.add_argument("--config", required=True, help="memvenus_v0 config whose [answer_lightmem] endpoint reaches qwen-plus")
    ap.add_argument("--categories", default="1,2,3,4")
    ap.add_argument("--samples")
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--offline", action="store_true", help="never call the API (a missing keyword response fails)")
    args = ap.parse_args()

    run, out = Path(args.run).resolve(), Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty")
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    mcfg = manifest["config"]
    adapted = Path(mcfg["paths"]["adapted_eval"])
    snapshot = run / "source_snapshot" / "adapter"
    for f in sorted(snapshot.glob("*.py")):
        if sha256_file(adapted / f.name) != sha256_file(f):
            sys.exit(f"{adapted / f.name} differs from the run's frozen copy")
    llm, mem = mcfg["llm"], mcfg["memoryos"]
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / "scratch"

    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      MEMORYOS_EMBEDDING_MODEL=mcfg["paths"]["embedding_model"], MEMORYOS_EMBEDDING_DEVICE="cuda")
    sys.path.insert(0, str(ROOT))
    from memvenus.cli import load_config
    from memvenus.llm import ChatClient
    sys.path.insert(0, str(adapted))
    import dynamic_update
    import long_term_memory
    import main_loco_parse
    import mid_term_memory
    import retrieval_and_answer
    import short_term_memory
    import utils

    # the run's keyword responses, by request hash
    cached: dict[str, str] = {}
    for p in run.glob("api_cache/*/retrieval/*.json"):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if json_hash(rec["request"]) != rec["request_sha256"]:
            sys.exit(f"{p}: cached request does not hash to its recorded hash")
        cached[rec["request_sha256"]] = rec["content"]
    lcfg = load_config(args.config)
    ep = replace(lcfg["endpoints"]["answer_lightmem"], name="memoryos_keywords", temperature=llm["temperature"],
                 top_p=llm["top_p"], max_tokens=None, json_mode=False, extra_body={"enable_thinking": False})
    if ep.model != llm["model"]:
        sys.exit(f"the config's model {ep.model} is not the run's {llm['model']}")
    live = ChatClient(ep, cache_dir=out / "cache", usage_path=out / "usage.jsonl", offline=args.offline,
                      secrets=lcfg["secrets"])

    state = {"stage": None, "source": None, "captured": None, "key": None}

    def completion_fn(model, messages, temperature=0.7, max_tokens=2000):
        if state["stage"] == "retrieval":
            params = {"model": llm["model"], "messages": messages, "extra_body": {"enable_thinking": False},
                      "temperature": llm["temperature"], "top_p": llm["top_p"], "max_tokens": min(2000, int(max_tokens))}
            h = json_hash(params)
            if h in cached:
                state["source"] = "run_cache"
                return cached[h]
            state["source"] = "live"
            return live.complete(messages, stage="memoryos_keywords", meta={"key": state["key"]},
                                 max_tokens=min(2000, int(max_tokens)))
        if state["stage"] == "answer":
            state["captured"] = copy.deepcopy(messages)
            return "(not sent)"
        raise RuntimeError(f"unexpected model call in stage {state['stage']}")

    client = utils.OpenAIClient(completion_fn=completion_fn)
    main_loco_parse.client = mid_term_memory.client = client
    main_loco_parse.H_THRESHOLD = mem["heat_threshold"]

    dataset = json.loads(Path(mcfg["paths"]["dataset"]).read_text(encoding="utf-8"))
    cats = {int(c) for c in args.categories.split(",")}
    wanted = set(args.samples.split(",")) if args.samples else None
    stored = {}
    for p in sorted((run / "results").glob("sample_*.json")):
        for r in json.loads(p.read_text(encoding="utf-8"))["results"]:
            stored[f"{r['sample_id']}#{r['original_qa_index']}"] = r["answer_prompt_sha256"]

    rows, report = [], {"checked": 0, "identical": 0, "mismatch": [], "keywords": {"run_cache": 0, "live": 0}}
    for sample in dataset:
        sid = sample["sample_id"]
        if wanted and sid not in wanted:
            continue
        pre = json.loads((run / "pre_qa" / f"{sid}.json").read_text(encoding="utf-8"))
        home = scratch / sid
        home.mkdir(parents=True, exist_ok=True)
        for name in ("short", "mid", "long"):
            (home / f"{name}.json").write_text(json.dumps(pre[name], ensure_ascii=False), encoding="utf-8")
        short = short_term_memory.ShortTermMemory(max_capacity=mem["short_term_capacity"], file_path=str(home / "short.json"))
        mid = mid_term_memory.MidTermMemory(max_capacity=mem["mid_term_capacity"], file_path=str(home / "mid.json"))
        long = long_term_memory.LongTermMemory(file_path=str(home / "long.json"))
        canonical = {}  # pages shared by two segments are one object, as in the run's restore_memory
        for segment in mid.sessions.values():
            for i, page in enumerate(segment["details"]):
                if page["page_id"] in canonical:
                    assert page == canonical[page["page_id"]]
                    segment["details"][i] = canonical[page["page_id"]]
                else:
                    canonical[page["page_id"]] = page
        updater = dynamic_update.DynamicUpdate(short, mid, long, mem["topic_similarity_threshold"], client)
        retrieval = retrieval_and_answer.RetrievalAndAnswer(short, mid, long, updater, mem["retrieval_queue_capacity"])
        a, b = sample["conversation"]["speaker_a"], sample["conversation"]["speaker_b"]
        for qa_index, qa in enumerate(sample["qa"]):
            if int(qa["category"]) not in cats:
                continue
            key = f"{sid}#{qa_index}"
            state.update(stage="retrieval", key=key, source=None)
            got = retrieval.retrieve(qa["question"], mem["segment_threshold"], mem["page_threshold"],
                                     mem["knowledge_threshold"], client=client)
            source = state["source"] or "none"  # no mid-term segment at all: MemoryOS asks for no keywords
            report["keywords"][source] = report["keywords"].get(source, 0) + 1
            context = copy.deepcopy({"retrieval_queue": got["retrieval_queue"], "long_term_knowledge": got["long_term_knowledge"]})
            state.update(stage="answer", captured=None)
            _, system, user = main_loco_parse.generate_system_response_with_meta(
                qa["question"], short, long, context["retrieval_queue"], context["long_term_knowledge"], client, sid, a, b, {})
            messages = state["captured"]
            if messages != [{"role": "system", "content": system}, {"role": "user", "content": user}]:
                sys.exit(f"{key}: captured messages differ from the returned prompts")
            mh = json_hash(messages)
            if key in stored:
                report["checked"] += 1
                if mh == stored[key]:
                    report["identical"] += 1
                else:
                    report["mismatch"].append(key)
            rows.append({"key": key, "sample_id": sid, "qa_index": qa_index, "category": int(qa["category"]),
                         "question": qa["question"], "system": system, "prompt": user,
                         "prompt_sha256": hashlib.sha256(user.encode()).hexdigest(),
                         "system_sha256": hashlib.sha256(system.encode()).hexdigest(), "messages_sha256": mh,
                         "keywords_source": source, "retrieved_pages": len(context["retrieval_queue"]),
                         "knowledge_items": len(context["long_term_knowledge"]),
                         "approx_tokens": (len(system) + len(user)) // 4})
        print(json.dumps({"sample_id": sid, "questions_so_far": len(rows), **{k: report[k] for k in ("checked", "identical")},
                          "mismatch": len(report["mismatch"])}), flush=True)

    shutil.rmtree(scratch)
    if report["mismatch"] or report["checked"] != len([k for k in stored if not wanted or k.split("#")[0] in wanted]):
        (out / "mismatch.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        sys.exit(f"rebuilt prompts differ from the run's for {len(report['mismatch'])} of {report['checked']} questions")
    with open(out / "memoryos_prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_cat = {}
    for c in sorted(cats):
        v = [r["approx_tokens"] for r in rows if r["category"] == c]
        if v:
            by_cat[str(c)] = round(sum(v) / len(v), 1)
    summary = {"run": str(run), "adapted_eval": str(adapted), "categories": sorted(cats), "questions": len(rows),
               "check": report, "approx_tokens_mean": round(sum(r["approx_tokens"] for r in rows) / len(rows), 1),
               "approx_tokens_by_category": by_cat,
               "retrieved_pages_mean": round(sum(r["retrieved_pages"] for r in rows) / len(rows), 2),
               "keyword_request": {"model": llm["model"], "temperature": llm["temperature"], "top_p": llm["top_p"],
                                   "max_tokens": 2000, "enable_thinking": False},
               "output_sha256": sha256_file(out / "memoryos_prompts.jsonl")}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
