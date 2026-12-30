#!/usr/bin/env bash
# Token reduction, step 2: answers on the compact build (short-key extraction, no alignment) with the compact
# reader, then a paired comparison with the v0 arms and the step-1 arms (compact reader on the v0 build), and
# tokens per question including the build, spread over the 282 questions.
#
#   ./tools/run_compact_build_answer.sh <compact-build-dir> <v0-build-dir> <v0-memvenus-answer-dir> \
#       <step1-prefix> <out-prefix> [arms] [--keys k1,k2]
#
# <step1-prefix>  the <out-prefix> given to run_compact_read.sh (its _memvenus, _plainfacts and _compare runs)
# arms            comma-separated, from memvenus,plainfacts (default: memvenus)
# Writes <out-prefix>_<arm> answer runs (resumed, never redone) and, without --keys, <out-prefix>_compare.
set -euo pipefail

cd "$(dirname "$0")/.."
BUILD=${1:?usage: see the header}
V0_BUILD=${2:?missing <v0-build-dir>}
V0_MEMVENUS=${3:?missing <v0-memvenus-answer-dir>}
STEP1=${4:?missing <step1-prefix>}
OUT=${5:?missing <out-prefix>}
ARMS=${6:-memvenus}
KEYS=""
if [ "${7:-}" = "--keys" ]; then KEYS=${8:?--keys needs a value}; fi

PY=${PY:-python}
CFG=${MEMVENUS_CFG:-config.toml}
COMPONENTS=experiments/components/memvenus/locomo/qwen-plus-2025-12-01
PROMPTS=${LIGHTMEM_PROMPTS:-$(ls -d "$COMPONENTS"/lightmem_locomo_qwenplus_multihop_prompts_* | tail -1)/lightmem_prompts.jsonl}
WORKERS_ANS=${WORKERS_ANS:-3}
export PYTHONDONTWRITEBYTECODE=1

"$PY" - "$BUILD" <<'EOF'
import json, sys
from pathlib import Path
from memvenus.locomo import load_locomo
from memvenus.store import EntryStore
build = Path(sys.argv[1])
s = json.loads((build / "build_settings.json").read_text(encoding="utf-8"))
if (s.get("extract_format"), s.get("align")) != ("compact", False):
    sys.exit(f"{build.name} is not a compact build without alignment: {s}")
convs = load_locomo('data/locomo10.json')
bad = [c.sample_id for c in convs
       if sum(1 for op in EntryStore.read_ops(build / 'store' / c.sample_id / 'ops.jsonl')[0] if op.get('op') == 'session_done')
       != len(c.sessions)]
missing = [f"{c.sample_id}#{x.index}" for c in convs for x in c.sessions
           if not (build / 'store' / c.sample_id / 'sessions' / f'session_{x.index:02d}.json').exists()]
if bad or missing:
    sys.exit(f"incomplete build: stores {bad}, audits {missing[:5]}")
print(f"{build.name}: complete, {s}")
EOF

IFS=',' read -r -a ARM_LIST <<< "$ARMS"
for arm in "${ARM_LIST[@]}"; do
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
  echo "== $arm on the compact build: compact reader"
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
for tag in lightmem_saved lightmem memvenus_v0 plainfacts_v0 memvenus_compact plainfacts_compact; do
  copy "${STEP1}_compare/answers.$tag.jsonl" "$tag"
done
TAGS=""
for arm in "${ARM_LIST[@]}"; do
  copy "${OUT}_$arm/answers.lightmem_$arm.jsonl" "${arm}_compactbuild"
  TAGS="$TAGS,${arm}_compactbuild"
done
cp CODE_SHA256SUMS.txt "$CMP/"

R=(--config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")")
"$PY" run.py score "${R[@]}"
for arm in "${ARM_LIST[@]}"; do
  for ref in memvenus_v0 plainfacts_v0 "${arm}_compact"; do
    "$PY" run.py compare "${R[@]}" --tags "$ref,${arm}_compactbuild" --dev-samples conv-50 \
      --out "$CMP/compare_${arm}_compactbuild_vs_$ref.md" > /dev/null
  done
done
"$PY" run.py compare "${R[@]}" --tags "lightmem_saved,lightmem,memvenus_v0,plainfacts_v0,memvenus_compact,plainfacts_compact$TAGS" \
  --dev-samples conv-50 --out "$CMP/compare_all.md" > /dev/null

# tokens per question, including the build each arm reads (see tools/tokens_per_question.py)
V0_PLAIN=$(dirname "$(awk '$1 == "plainfacts_v0" {print $3}' "${STEP1}_compare/sources.txt")")
SPEC=(--arm "memvenus v0|$V0_MEMVENUS|lightmem+memvenus|$V0_BUILD"
      --arm "plain facts v0|$V0_PLAIN|lightmem+plainfacts|$V0_BUILD"
      --arm "memvenus, compact read|${STEP1}_memvenus|lightmem+memvenus|$V0_BUILD"
      --arm "plain facts, compact read|${STEP1}_plainfacts|lightmem+plainfacts|$V0_BUILD")
for arm in "${ARM_LIST[@]}"; do
  SPEC+=(--arm "$arm, compact read + compact build|${OUT}_$arm|lightmem+$arm|$BUILD")
done
"$PY" tools/tokens_per_question.py --out "$CMP/tokens_per_question.md" --parse-run "$V0_MEMVENUS" "${SPEC[@]}"
echo "== written to $CMP"
