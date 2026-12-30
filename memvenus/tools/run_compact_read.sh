#!/usr/bin/env bash
# Token reduction, step 1: the compact reader (--read-profile compact) on an existing v0 build, for both
# arms (memvenus, plain-fact notes), on LoCoMo multi-hop in LightMem's frozen answer prompt. The question
# parse request is unchanged, so the v0 responses are copied in (free and identical). Then official F1,
# paired comparisons of each arm against its own v0 answers, and tokens per question by stage.
#
#   ./tools/run_compact_read.sh <build-dir> <v0-memvenus-answer-dir> <v0-plain-answer-dir> <out-prefix> [--keys k1,k2]
#
# Writes <out-prefix>_memvenus and <out-prefix>_plainfacts (answer runs; resumed, never redone) and, without
# --keys, <out-prefix>_compare (hash-checked copies of every answer set, scores, comparisons, tokens).
set -euo pipefail

cd "$(dirname "$0")/.."
BUILD=${1:?usage: run_compact_read.sh <build-dir> <v0-memvenus-answer-dir> <v0-plain-answer-dir> <out-prefix> [--keys ...]}
V0_MEMVENUS=${2:?missing <v0-memvenus-answer-dir>}
V0_PLAIN=${3:?missing <v0-plain-answer-dir>}
OUT=${4:?missing <out-prefix>}
KEYS=""
if [ "${5:-}" = "--keys" ]; then KEYS=${6:?--keys needs a value}; fi

PY=${PY:-python}
CFG=${MEMVENUS_CFG:-config.toml}
COMPONENTS=experiments/components/memvenus/locomo/qwen-plus-2025-12-01
PROMPTS=${LIGHTMEM_PROMPTS:-$(ls -d "$COMPONENTS"/lightmem_locomo_qwenplus_multihop_prompts_* | tail -1)/lightmem_prompts.jsonl}
WORKERS_ANS=${WORKERS_ANS:-3}
export PYTHONDONTWRITEBYTECODE=1

for arm in memvenus plainfacts; do
  RUN="${OUT}_$arm"
  mkdir -p "$RUN"
  "$PY" - "$V0_MEMVENUS" "$RUN" <<'EOF'
import json, shutil, sys
from pathlib import Path
src, dst = map(Path, sys.argv[1:3])
n = 0
for r in map(json.loads, open(src / "usage.jsonl", encoding="utf-8")):
    if r["stage"] != "parse":
        continue
    a = src / "cache" / r["key"][:2] / f"{r['key']}.json"
    b = dst / "cache" / r["key"][:2] / f"{r['key']}.json"
    if a.exists() and not b.exists():
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(a, b)
        n += 1
print(f"{n} question-parse responses copied from {src.name}")
EOF
  ARGS=(--config "$CFG" --runs-dir "$(dirname "$RUN")" --run-id "$(basename "$RUN")" --mode "lightmem+$arm"
        --memvenus-root "$(dirname "$BUILD")" --memvenus-run "$(basename "$BUILD")" --host-context "$PROMPTS"
        --categories 1 --workers "$WORKERS_ANS" --read-profile compact)
  if [ -n "$KEYS" ]; then ARGS+=(--keys "$KEYS"); fi
  echo "== $arm: compact reader"
  "$PY" run.py answer "${ARGS[@]}"
  "$PY" run.py score --config "$CFG" --runs-dir "$(dirname "$RUN")" --run-id "$(basename "$RUN")"
done
if [ -n "$KEYS" ]; then exit 0; fi

CMP="${OUT}_compare"
mkdir "$CMP"
copy() {  # copy <src> <tag>; refuse partial answer sets
  local src=$1 tag=$2 n
  n=$(wc -l < "$src")
  if [ "$n" -ne 282 ]; then echo "$src has $n answers, expected 282"; exit 1; fi
  cp "$src" "$CMP/answers.$tag.jsonl"
  echo "$tag $(sha256sum "$src" | cut -d' ' -f1) $src" >> "$CMP/sources.txt"
}
copy "$V0_MEMVENUS/answers.lightmem_saved.jsonl" lightmem_saved
copy "$V0_MEMVENUS/answers.lightmem.jsonl" lightmem
copy "$V0_MEMVENUS/answers.lightmem_memvenus.jsonl" memvenus_v0
copy "${OUT}_memvenus/answers.lightmem_memvenus.jsonl" memvenus_compact
copy "$V0_PLAIN/answers.lightmem_plainfacts.jsonl" plainfacts_v0
copy "${OUT}_plainfacts/answers.lightmem_plainfacts.jsonl" plainfacts_compact
cp CODE_SHA256SUMS.txt "$CMP/"

R=(--config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")")
"$PY" run.py score "${R[@]}"
"$PY" run.py compare "${R[@]}" --tags memvenus_v0,memvenus_compact --dev-samples conv-50 \
  --out "$CMP/compare_memvenus.md" > /dev/null
"$PY" run.py compare "${R[@]}" --tags plainfacts_v0,plainfacts_compact --dev-samples conv-50 \
  --out "$CMP/compare_plainfacts.md" > /dev/null
"$PY" run.py compare "${R[@]}" --tags lightmem_saved,lightmem,memvenus_v0,memvenus_compact,plainfacts_v0,plainfacts_compact \
  --dev-samples conv-50 --out "$CMP/compare_all.md" > /dev/null

# tokens per question by stage, from each run's own usage log (cached calls excluded); the question
# parse is the same request in every arm and is paid once, in the v0 memvenus run, so it is added to all
"$PY" - "$CMP" "$V0_MEMVENUS" "$V0_PLAIN" "${OUT}_memvenus" "${OUT}_plainfacts" <<'EOF'
import json, sys
from collections import Counter
from pathlib import Path
out, *runs = map(Path, sys.argv[1:])
names = ["memvenus v0", "plain facts v0", "memvenus compact", "plain facts compact"]
modes = ["lightmem+memvenus", "lightmem+plainfacts", "lightmem+memvenus", "lightmem+plainfacts"]


def tokens(run, mode):
    t = Counter()
    for r in map(json.loads, (run / "usage.jsonl").read_text(encoding="utf-8").splitlines()):
        if r.get("cached") or (r["stage"] == "answer" and (r.get("meta") or {}).get("mode") != mode):
            continue
        t[r["stage"], "in"] += r.get("prompt_tokens") or 0
        t[r["stage"], "out"] += r.get("completion_tokens") or 0
        t[r["stage"], "calls"] += 1
        if r.get("finish_reason") == "length":
            t["truncated"] += 1
        if r["stage"] == "select":  # a format retry repeats the request with the bad output and the error
            rec = json.loads((run / "cache" / r["key"][:2] / f"{r['key']}.json").read_text(encoding="utf-8"))
            t["select_retries"] += len(rec["request"]["messages"]) > 2
    return t


parse = tokens(runs[0], modes[0])
rows = ["| arm | parse | select (calls) | group | answer | total in / out | yuan / question* | select retries | truncated |",
        "|---|---|---|---|---|---|---|---|---|"]
for name, run, mode in zip(names, runs, modes):
    t = tokens(run, mode)
    t["parse", "in"], t["parse", "out"] = parse["parse", "in"], parse["parse", "out"]
    tin = sum(t[s, "in"] for s in ("parse", "select", "group", "answer"))
    tout = sum(t[s, "out"] for s in ("parse", "select", "group", "answer"))
    cell = lambda s: f"{t[s, 'in'] / 282:,.0f} / {t[s, 'out'] / 282:,.0f}"
    rows.append(f"| {name} | {cell('parse')} | {cell('select')} ({t['select', 'calls'] / 282:.1f}) | {cell('group')} | "
                f"{cell('answer')} | {tin / 282:,.0f} / {tout / 282:,.0f} | {(tin * 0.8 + tout * 2) / 1e6 / 282:.4f} | "
                f"{t['select_retries']} | {t['truncated']} |")
rows += ["", "Cells are prompt / completion tokens per question (282 questions). *At about 0.8 yuan per million "
         "input and 2 yuan per million output tokens; the one-off build is not included."]
(out / "tokens_per_question.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
print("\n".join(rows))
EOF
echo "== written to $CMP"
