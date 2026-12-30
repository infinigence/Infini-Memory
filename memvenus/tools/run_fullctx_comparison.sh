#!/usr/bin/env bash
# Compare LightMem, LightMem + full conversation, and LightMem + memvenus view on LoCoMo multi-hop.
# No API calls: answers are copied from their own runs (hashes checked), then scored and compared.
#
#   ./tools/run_fullctx_comparison.sh <fullctx-run-dir> <memvenus-answer-run-dir> <host-run-dir> <out-dir>
set -euo pipefail

cd "$(dirname "$0")/.."
FULL=${1:?fullctx run dir}
MEMVENUS=${2:?memvenus answer run dir}
HOST=${3:?LightMem host run dir (answers.lightmem_saved / answers.lightmem)}
OUT=${4:?new comparison run dir}
PY=${PY:-python}
CFG=${MEMVENUS_CFG:-config.toml}
export PYTHONDONTWRITEBYTECODE=1

if [ -e "$OUT" ]; then echo "$OUT exists"; exit 1; fi
mkdir -p "$OUT"
copy() {  # copy <src> <tag>; refuse partial answer sets
  local src=$1 tag=$2
  local n
  n=$(wc -l < "$src")
  if [ "$n" -ne 282 ]; then echo "$src has $n answers, expected 282"; exit 1; fi
  cp "$src" "$OUT/answers.$tag.jsonl"
  echo "$tag $(sha256sum "$src" | cut -d' ' -f1) $src" >> "$OUT/sources.txt"
}
copy "$HOST/answers.lightmem_saved.jsonl" lightmem_saved
copy "$HOST/answers.lightmem.jsonl" lightmem
copy "$FULL/answers.lightmem_full.jsonl" lightmem_full
copy "$MEMVENUS/answers.lightmem_memvenus.jsonl" lightmem_memvenus
cp CODE_SHA256SUMS.txt "$OUT/"

RUN=(--config "$CFG" --runs-dir "$(dirname "$OUT")" --run-id "$(basename "$OUT")")
"$PY" run.py score "${RUN[@]}"
"$PY" run.py compare "${RUN[@]}" --tags lightmem_saved,lightmem,lightmem_full,lightmem_memvenus \
  --dev-samples conv-50 --out "$OUT/compare_vs_lightmem.md" > /dev/null
"$PY" run.py compare "${RUN[@]}" --tags lightmem_full,lightmem_memvenus \
  --dev-samples conv-50 --out "$OUT/compare_memvenus_vs_fullctx.md" > /dev/null

# tokens per question, from each run's own usage log (cached calls excluded)
"$PY" - "$OUT" "$HOST" "$FULL" "$MEMVENUS" <<'EOF'
import json, sys
from collections import Counter
from pathlib import Path
out, host, full, memvenus = map(Path, sys.argv[1:])


def tokens(run: Path, stages=None, modes=None) -> Counter:
    t = Counter()
    for r in map(json.loads, (run / "usage.jsonl").read_text(encoding="utf-8").splitlines()):
        if r.get("cached") or (stages and r["stage"] not in stages):
            continue
        if modes and r.get("meta", {}).get("mode") not in modes and r["stage"] == "answer":
            continue
        t["prompt"] += r.get("prompt_tokens") or 0
        t["completion"] += r.get("completion_tokens") or 0
        t["calls"] += 1
    return t

rows = {
    "lightmem (rerun)": tokens(host, {"answer"}, {"lightmem"}),
    "lightmem_full": tokens(full, {"answer"}),
    "lightmem_memvenus (read + answer)": tokens(memvenus),
}
lines = ["| answers | API calls | prompt tokens / question | completion tokens / question |", "|---|---|---|---|"]
for name, t in rows.items():
    lines.append(f"| {name} | {t['calls']} | {t['prompt'] / 282:,.0f} | {t['completion'] / 282:,.0f} |")
lines.append("")
lines.append("The entry store is also built once per conversation (all 10: see the build run's usage.jsonl); "
             "that one-off cost is not included above.")
(out / "cost_per_question.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
EOF
echo "== written to $OUT"
