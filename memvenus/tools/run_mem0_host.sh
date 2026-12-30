#!/usr/bin/env bash
# Mem0 as a host for the component, on LoCoMo categories 1-4, configured exactly as the LightMem host run so that
# the two are a controlled comparison:
#   same entry store, same read profile (compact_kev_flat: Kev-0.8B, 12% / 35%, flat view), same insertion point
#   (the view goes right before the host template's "\n\nQuestion: "), same answering model and request shape
#   ([answer_lightmem]: whole prompt as one system message, temperature 0, thinking off), same 1,540 questions,
#   same judge prompt later. Only the host's own answer prompt differs, which is the point of the comparison.
#
#   tools/run_mem0_host.sh answer  <mem0-prompts.jsonl> <out-prefix> <categories>
#   tools/run_mem0_host.sh compare <out-prefix> <categories>          # Mem0 alone vs Mem0 + component
#
# The exported prompts (tools/dump_mem0_prompts.py) carry the run's own template as the run sent it; the answers
# without the component are paid here too, so both arms come from one run directory.
set -euo pipefail

cd "$(dirname "$0")/.."
STEP=${1:?usage: see the header}
PY=${PY:-python}
CFG=${MEMVENUS_CFG:-config.toml}
A=experiments/ablations/memvenus/locomo/qwen-plus-2025-12-01
BUILD=$A/memvenus_v0_locomo_qwenplus_compactbuild
WORKERS=${WORKERS:-3}
TAG=mem0_memvenus
export PYTHONDONTWRITEBYTECODE=1

case "$STEP" in
answer)
  PROMPTS=${2:?missing <mem0-prompts.jsonl>}; OUT=${3:?missing <out-prefix>}; CATS=${4:?missing <categories>}
  RUN="${OUT}_memvenus"
  ARGS=(--config "$CFG" --runs-dir "$(dirname "$RUN")" --run-id "$(basename "$RUN")"
        --memvenus-root "$(dirname "$BUILD")" --memvenus-run "$(basename "$BUILD")" --host-context "$PROMPTS"
        --categories "$CATS" --workers "$WORKERS" --read-profile compact_kev_flat --kev-offline)
  mkdir -p "$RUN"
  echo "== Mem0 alone (categories $CATS)"
  # shellcheck disable=SC2046
  "$PY" run.py answer "${ARGS[@]}" --mode mem0
  echo "== Mem0 + component (categories $CATS)"
  # shellcheck disable=SC2046
  "$PY" run.py answer "${ARGS[@]}" --mode mem0+memvenus
  "$PY" run.py score --config "$CFG" --runs-dir "$(dirname "$RUN")" --run-id "$(basename "$RUN")"
  ;;
compare)
  OUT=${2:?missing <out-prefix>}; CATS=${3:?missing <categories>}
  CMP="${OUT}_compare"
  [ -e "$CMP" ] && { echo "$CMP exists"; exit 1; }
  mkdir "$CMP"
  cp "${OUT}_memvenus/answers.mem0.jsonl" "$CMP/answers.mem0.jsonl"
  cp "${OUT}_memvenus/answers.mem0_memvenus.jsonl" "$CMP/answers.mem0_memvenus.jsonl"
  cp CODE_SHA256SUMS.txt "$CMP/"
  "$PY" run.py score --config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")"
  "$PY" run.py compare --config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")" \
    --tags mem0,mem0_memvenus --dev-samples conv-50 --out "$CMP/compare_mem0_host.md" > /dev/null
  cat "$CMP/compare_mem0_host.md"
  ;;
*)
  echo "unknown step $STEP"; exit 1;;
esac
