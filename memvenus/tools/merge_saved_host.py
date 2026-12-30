"""Merge a host's saved multi-hop answers with this run's answers for the other categories (no API calls).

  python tools/merge_saved_host.py <host prompts.jsonl> <run answers.jsonl> <out answers.jsonl>

For A-MEM (tools/dump_amem_prompts.py): the export rebuilt every multi-hop answer request of the frozen run and checked
it by request hash (check_ok), and kept the run's answer (saved_prediction). Those are used as the host-alone answers
for multi-hop, as LightMem's saved answers are; the run answered categories 2-4 itself. Refuses if a multi-hop
question was not reproduced, if the run has multi-hop rows, or if a question is missing or duplicated.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memvenus.evaluate import heuristic_type  # noqa: E402
from memvenus.locomo import load_locomo  # noqa: E402

LOCOMO = "data/locomo10.json"


def main() -> int:
    prompts, run_rows, out = sys.argv[1:4]
    qa = {q.key: q for c in load_locomo(LOCOMO) for q in c.qa}
    p = {r["key"]: r for r in map(json.loads, open(prompts, encoding="utf-8"))}
    rows = [json.loads(x) for x in open(run_rows, encoding="utf-8")]
    if any(r["category"] == 1 for r in rows):
        sys.exit("the host-alone run has multi-hop rows; expected categories 2-4 only")
    bad = [r["key"] for r in rows if r["host_prompt_sha256"] != p[r["key"]]["prompt_sha256"]
           or r["prompt_sha256"] != r["host_prompt_sha256"]]
    if bad:
        sys.exit(f"host-alone rows whose prompt differs from the export or has something inserted: {bad[:3]}")
    saved = []
    for k, r in p.items():
        if r["category"] != 1:
            continue
        if not r.get("check_ok"):
            sys.exit(f"{k}: the export did not reproduce the frozen run's request")
        q = qa[k]
        if q.question.strip() != r["question"].strip() or q.category != 1:
            sys.exit(f"{k}: the export's question differs from LoCoMo")
        # the same fields as rows written by run.py answer (judge and report read type_heuristic)
        saved.append({"key": k, "sample_id": r["sample_id"], "qa_index": r["qa_index"], "category": 1,
                      "question": r["question"], "gold": q.answer, "evidence": q.evidence,
                      "type_heuristic": heuristic_type(q.question, q.answer),
                      "mode": "amem_saved", "prediction": r["saved_prediction"],
                      "host_prompt_sha256": r["prompt_sha256"], "prompt_sha256": r["prompt_sha256"],
                      "source": "the frozen host run's saved answer (same request, checked by hash in the export)"})
    allrows = sorted(saved + rows, key=lambda r: (r["sample_id"], r["qa_index"]))
    if len({r["key"] for r in allrows}) != len(allrows) or {r["key"] for r in allrows} != set(p):
        sys.exit(f"expected the {len(p)} exported questions once each, got {len(allrows)} rows")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in allrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{out}: {len(saved)} saved multi-hop + {len(rows)} answered in this run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
