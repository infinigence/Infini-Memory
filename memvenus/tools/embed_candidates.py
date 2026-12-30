"""Rank every memvenus entry by embedding similarity to each question, for the retrieve-then-filter control (E4).

No API calls; one GPU. For each conversation the compact lines of all its memvenus entries (without the "[told
date]" prefix, i.e. the text Kev reads) and each question are embedded with bge-m3 (dense, normalized) and the
entries ranked by cosine similarity. The reader takes the top cand_k of each list:
--read-set candidates=similarity --read-set cand_k=K --read-set cand_file=<out>/candidates.jsonl.

Run with an environment that has sentence-transformers, e.g.
  python tools/embed_candidates.py <build-dir> <new-out-dir> \
      --model BAAI/bge-m3 --categories 1,2,3,4 --gpu 7

Writes candidates.jsonl ({key, sample_id, question, ranked, scores}, the top --top entries) and summary.json
(model files, memvenus hashes, settings, and how many gold evidence turns the top k entries cover).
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

from memvenus.locomo import load_locomo  # noqa: E402
from memvenus.reader import TOLD, compact_entity_line, compact_record_line  # noqa: E402
from memvenus.store import EntryStore  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("build", help="memvenus build run (stores/<sample>/ops.jsonl)")
    ap.add_argument("out", help="new, empty output directory")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--locomo", default="data/locomo10.json")
    ap.add_argument("--categories", default="1,2,3,4")
    ap.add_argument("--top", type=int, default=200, help="entries kept per question")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--gpu", default="7")
    ap.add_argument("--coverage-k", default="30,60,90,150,200")
    args = ap.parse_args()
    os.environ.update({"CUDA_VISIBLE_DEVICES": args.gpu, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "TOKENIZERS_PARALLELISM": "false"})
    import numpy as np
    import sentence_transformers
    import torch
    from sentence_transformers import SentenceTransformer

    build, out, model_dir = Path(args.build).resolve(), Path(args.out), Path(args.model)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    listed = (model_dir / "files.sha256").read_text(encoding="utf-8").splitlines()
    for line in listed:
        digest, name = line.split(maxsplit=1)
        if sha256(model_dir / name) != digest:
            sys.exit(f"model file changed: {name}")
    model = SentenceTransformer(str(model_dir), device="cuda")
    cats = {int(c) for c in args.categories.split(",")}
    ks = [int(k) for k in args.coverage_k.split(",")]

    def encode(texts: list[str]):
        return model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True, convert_to_numpy=True,
                            show_progress_bar=False)

    rows, per_sample, cov = [], {}, {k: [] for k in ks}
    t0 = time.time()
    for conv in load_locomo(args.locomo):
        ops = build / "store" / conv.sample_id / "ops.jsonl"
        led = EntryStore.load(ops, conv.sample_id)
        lines = ([(e["id"], compact_entity_line(e)) for e in led.entities.values()]
                 + [(r["id"], compact_record_line(r)) for r in led.records.values()])
        texts = [t[TOLD.match(t).end():] if TOLD.match(t) else t for _, t in lines]
        ids = [i for i, _ in lines]
        turns = {i: {t for m in (led.records.get(i) or led.entities[i])["mentions"] for t in m["turns"]} for i in ids}
        emb = encode(texts)
        qs = [q for q in conv.qa if q.category in cats]
        qemb = encode([q.question for q in qs])
        sims = qemb @ emb.T
        for q, s in zip(qs, sims):
            order = np.argsort(-s, kind="stable")[: args.top]
            rows.append({"key": q.key, "sample_id": q.sample_id, "category": q.category, "question": q.question,
                         "ranked": [ids[j] for j in order], "scores": [round(float(s[j]), 6) for j in order]})
            if q.evidence:
                for k in ks:
                    got = set().union(*(turns[ids[j]] for j in order[:k]))
                    cov[k].append((q.category, sum(d in got for d in q.evidence) / len(q.evidence)))
        per_sample[conv.sample_id] = {"entries": len(ids), "questions": len(qs), "ops_sha256": sha256(ops)}
        print(json.dumps({"sample_id": conv.sample_id, **per_sample[conv.sample_id]}), flush=True)
    with open(out / "candidates.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    coverage = {f"top_{k}": {("all" if c == 0 else f"category_{c}"):
                             round(sum(v for cc, v in cov[k] if c in (0, cc)) / max(1, sum(c in (0, cc) for cc, _ in cov[k])), 4)
                             for c in [0, *sorted(cats)]} for k in ks}
    summary = {"build": str(build), "model_dir": str(model_dir), "model_files_sha256": listed,
               "model": "BAAI/bge-m3 (ModelScope revision e44369c5623cc146f016da906583db4ee0e3488d), dense, normalized",
               "max_seq_length": model.max_seq_length, "batch_size": args.batch_size, "dtype": str(next(model.parameters()).dtype),
               "versions": {"sentence_transformers": sentence_transformers.__version__, "torch": torch.__version__},
               "embedded_text": "compact entry line without the [told date] prefix; query: the question as asked",
               "categories": sorted(cats), "questions": len(rows), "top": args.top, "per_sample": per_sample,
               "evidence_turn_coverage_of_top_k": coverage, "seconds": round(time.time() - t0, 1),
               "output_sha256": sha256(out / "candidates.jsonl")}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                      newline="\n")
    print(json.dumps({k: summary[k] for k in ("questions", "evidence_turn_coverage_of_top_k", "seconds", "output_sha256")},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
