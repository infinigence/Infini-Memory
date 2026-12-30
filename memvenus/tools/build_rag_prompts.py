"""RAG host for LoCoMo: plain dense retrieval over the raw dialogue turns, answered in LightMem's frozen template.

No API calls; one GPU. The host's memory is the conversation itself, one entry per dialogue turn, with no model at
write time (no extraction, summary or merging). Each turn is embedded as "<speaker>: <text>" (with LoCoMo's image
description, as in the full-context baseline), each question as asked, both with bge-m3 (dense, normalized); the turns
are ranked by cosine similarity, without query rewriting, reranking or filtering.

The answer prompt is LightMem's own, for the same question (from the LightMem prompt export): its instructions and
its "Question: ... Answer:" tail are kept byte for byte, and only the memory block is replaced, in LightMem's layout
("Memories for user <speaker>:" for each of the two speakers, each entry "[Memory recorded on: <session date>]" and
the turn), with the top k turns of each speaker in conversation order. A speaker with no retrieved turn gets
LightMem's "No memories available.".

k is fixed by a rule decided before any answer: the k (searched over --k-min..--k-max) whose mean prompt length over
all questions (characters / 4) is closest to the mean of LightMem's 60-memory prompts for the same questions, so that
the RAG host and LightMem give the answerer a context of about the same size. Ties go to the smaller k.

  python tools/build_rag_prompts.py <new-out-dir> \
      --lightmem-prompts <lightmem_prompts.jsonl (60 memories, categories 1-4)> --gpu 5

Writes rankings.jsonl (top --top turns per question with scores), k_grid.json, rag_prompts.jsonl (at the chosen k;
the format run.py answer --mode rag / rag+memvenus reads: key, question, prompt, prompt_sha256, ...) and summary.json
(model files, settings, the chosen k, and the share of gold evidence turns among the top k, by category).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memvenus.locomo import load_locomo, normalize_dia_id  # noqa: E402

MEMORIES = "Memories for user "
QUESTION = "\n\nQuestion: "
NONE = "No memories available."


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def norm_id(dia_id: str) -> str:
    """A turn id written the way evidence ids are normalised (D01:03 -> D1:3)."""
    return normalize_dia_id(dia_id) or dia_id


def entry(turn, session) -> str:
    """One retrieved turn in LightMem's memory format (its retrievers.format_related_memories)."""
    return f"[Memory recorded on: {session.dt.strftime('%d %B %Y')}, {session.dt.strftime('%a')}]\n" \
           f"{turn.speaker}: {turn.render()}"


_ORDER: dict[str, dict[str, int]] = {}


def memory_block(conv, chosen: list[str]) -> str:
    """LightMem's layout: the two speakers' memories, each in conversation order."""
    order = _ORDER.get(conv.sample_id)
    if order is None:
        order = _ORDER[conv.sample_id] = {t.dia_id: i for i, t in enumerate(t for s in conv.sessions for t in s.turns)}
    parts = []
    for spk in conv.speakers:
        ids = sorted((d for d in chosen if conv.turn_index[d][0].speaker == spk), key=order.__getitem__)
        body = "\n\n".join(entry(*conv.turn_index[d]) for d in ids) or NONE
        parts.append(f"{MEMORIES}{spk}:\n\n{body}")
    return "\n\n".join(parts)


def rag_prompt(lightmem_prompt: str, block: str) -> str:
    i, j = lightmem_prompt.find(MEMORIES), lightmem_prompt.rfind(QUESTION)
    if i < 0 or j < i:
        raise ValueError("LightMem prompt does not have the 'Memories for user ...' / 'Question:' layout")
    return lightmem_prompt[:i] + block + lightmem_prompt[j:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="new, empty output directory")
    ap.add_argument("--lightmem-prompts", required=True, help="LightMem's 60-memory prompts (template and length target)")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--locomo", default="data/locomo10.json")
    ap.add_argument("--categories", default="1,2,3,4")
    ap.add_argument("--k-min", type=int, default=10)
    ap.add_argument("--k-max", type=int, default=200)
    ap.add_argument("--top", type=int, default=300, help="turns kept per question in rankings.jsonl")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--coverage-k", default="10,30,60,90,150")
    args = ap.parse_args()
    os.environ.update({"CUDA_VISIBLE_DEVICES": args.gpu, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "TOKENIZERS_PARALLELISM": "false"})
    import numpy as np
    import sentence_transformers
    import torch
    from sentence_transformers import SentenceTransformer

    out, model_dir, lm_path = Path(args.out), Path(args.model), Path(args.lightmem_prompts)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty")
    if args.top < args.k_max:
        sys.exit("--top must be at least --k-max")
    listed = (model_dir / "files.sha256").read_text(encoding="utf-8").splitlines()
    for line in listed:
        digest, name = line.split(maxsplit=1)
        if sha256(model_dir / name) != digest:
            sys.exit(f"model file changed: {name}")
    lm = {r["key"]: r for r in map(json.loads, open(lm_path, encoding="utf-8"))}
    cats = {int(c) for c in args.categories.split(",")}
    convs = {c.sample_id: c for c in load_locomo(args.locomo)}
    for c in convs.values():
        if len({norm_id(d) for d in c.turn_index}) != len(c.turn_index):
            sys.exit(f"{c.sample_id}: turn ids collide after normalisation")
    out.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(str(model_dir), device="cuda")

    def encode(texts: list[str]):
        return model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True, convert_to_numpy=True,
                            show_progress_bar=False)

    t0 = time.time()
    ranked: dict[str, list[str]] = {}
    rows, per_sample = [], {}
    for sid, conv in convs.items():
        ids = [t.dia_id for s in conv.sessions for t in s.turns]
        emb = encode([f"{conv.turn_index[d][0].speaker}: {conv.turn_index[d][0].render()}" for d in ids])
        qs = [q for q in conv.qa if q.category in cats]
        missing = [q.key for q in qs if q.key not in lm]
        if missing:
            sys.exit(f"no LightMem prompt for {missing[:3]}")
        sims = encode([q.question for q in qs]) @ emb.T
        for q, s in zip(qs, sims):
            order = np.argsort(-s, kind="stable")[: args.top]
            ranked[q.key] = [ids[j] for j in order]
            rows.append({"key": q.key, "sample_id": sid, "category": q.category, "question": q.question,
                         "ranked": ranked[q.key], "scores": [round(float(s[j]), 6) for j in order]})
        per_sample[sid] = {"turns": len(ids), "questions": len(qs)}
        print(json.dumps({"sample_id": sid, **per_sample[sid]}), flush=True)
    with open(out / "rankings.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    qa = {q.key: q for c in convs.values() for q in c.qa if q.category in cats}
    keys = [r["key"] for r in rows]

    # the length rule: LightMem's mean prompt length over the same questions
    target = sum(len(lm[k]["prompt"]) // 4 for k in keys) / len(keys)
    grid = {}
    for k in range(args.k_min, args.k_max + 1):
        grid[k] = sum(len(rag_prompt(lm[key]["prompt"], memory_block(convs[qa[key].sample_id], ranked[key][:k]))) // 4
                      for key in keys) / len(keys)
    k_star = min(grid, key=lambda k: (abs(grid[k] - target), k))
    (out / "k_grid.json").write_text(json.dumps({"target_lightmem_mean_approx_tokens": round(target, 1),
                                                 "mean_approx_tokens_by_k": {k: round(v, 1) for k, v in grid.items()},
                                                 "chosen_k": k_star}, indent=1) + "\n", encoding="utf-8", newline="\n")

    def coverage(k: int) -> dict:
        res = {}
        for c in [0, *sorted(cats)]:
            vals = []
            for key in keys:
                q = qa[key]
                if (c and q.category != c) or not q.evidence:
                    continue
                got = {norm_id(d) for d in ranked[key][:k]}
                vals.append(sum(e in got for e in q.evidence) / len(q.evidence))
            res["all" if c == 0 else f"category_{c}"] = round(sum(vals) / len(vals), 4) if vals else None
        return res

    with open(out / "rag_prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for key in keys:
            q = qa[key]
            chosen = ranked[key][:k_star]
            prompt = rag_prompt(lm[key]["prompt"], memory_block(convs[q.sample_id], chosen))
            got = {norm_id(d) for d in chosen}
            f.write(json.dumps({"key": key, "sample_id": q.sample_id, "qa_index": q.qa_index, "category": q.category,
                                "question": q.question, "prompt": prompt,
                                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                "lightmem_prompt_sha256": lm[key]["prompt_sha256"], "retrieved_turns": chosen,
                                "retrieved_count": len(chosen), "approx_tokens": len(prompt) // 4,
                                "evidence_recall": (round(sum(e in got for e in q.evidence) / len(q.evidence), 4)
                                                    if q.evidence else None)}, ensure_ascii=False) + "\n")
    cov_ks = sorted({*(int(k) for k in args.coverage_k.split(",")), k_star})
    summary = {"model_dir": str(model_dir), "model_files_sha256": listed,
               "model": "BAAI/bge-m3 (ModelScope revision e44369c5623cc146f016da906583db4ee0e3488d), dense, normalized",
               "max_seq_length": model.max_seq_length, "batch_size": args.batch_size,
               "dtype": str(next(model.parameters()).dtype),
               "versions": {"sentence_transformers": sentence_transformers.__version__, "torch": torch.__version__},
               "unit": "one dialogue turn", "embedded_text": "'<speaker>: <text>' (+ ' (image description: ...)'); "
                                                             "query: the question as asked",
               "template": "LightMem's answer prompt for the same question, memory block replaced (layout above)",
               "lightmem_prompts": str(lm_path), "lightmem_prompts_sha256": sha256(lm_path),
               "locomo_sha256": sha256(Path(args.locomo)), "categories": sorted(cats), "questions": len(keys),
               "per_sample": per_sample,
               "k_rule": "k in [k_min, k_max] whose mean prompt chars/4 over all questions is closest to LightMem's "
                         "(60 memories); ties to the smaller k",
               "k_min": args.k_min, "k_max": args.k_max, "target_lightmem_mean_approx_tokens": round(target, 1),
               "chosen_k": k_star, "rag_mean_approx_tokens": round(grid[k_star], 1),
               "rag_mean_approx_tokens_by_category": {
                   str(c): round(sum(len(rag_prompt(lm[k]["prompt"], memory_block(convs[qa[k].sample_id], ranked[k][:k_star]))) // 4
                                     for k in keys if qa[k].category == c) / max(1, sum(qa[k].category == c for k in keys)), 1)
                   for c in sorted(cats)},
               "evidence_turn_recall_of_top_k": {f"top_{k}": coverage(k) for k in cov_ks},
               "seconds": round(time.time() - t0, 1),
               "rankings_sha256": sha256(out / "rankings.jsonl"), "output_sha256": sha256(out / "rag_prompts.jsonl")}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                      newline="\n")
    print(json.dumps({k: summary[k] for k in ("questions", "target_lightmem_mean_approx_tokens", "chosen_k",
                                              "rag_mean_approx_tokens", "rag_mean_approx_tokens_by_category",
                                              "evidence_turn_recall_of_top_k", "seconds", "output_sha256")},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
