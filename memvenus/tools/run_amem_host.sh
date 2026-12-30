#!/usr/bin/env bash
# A-MEM as a host for the component, on LoCoMo categories 1-4, configured exactly as the LightMem, Mem0 and RAG host
# runs: same entry store, same read profile (compact_kev_flat), same insertion point (right before the template's
# "Question:" line), same answering model and request shape ([answer_lightmem]: whole prompt as one system message,
# temperature 0, thinking off), same 1,540 questions. Only the host differs: A-MEM's own answer prompt, rebuilt from
# the frozen A-MEM run (tools/dump_amem_prompts.py; LightMem's template over A-MEM's retrieved notes).
#
#   tools/run_amem_host.sh seed    <out-prefix>                                  # cache from the method runs
#   tools/run_amem_host.sh answer  <amem_prompts.jsonl> <out-prefix> [--keys k1,k2]
#   tools/run_amem_host.sh compare <amem_prompts.jsonl> <out-prefix>            # A-MEM alone vs A-MEM + component
#
# answer: A-MEM alone for categories 2-4 (the frozen run answered the 282 multi-hop questions with the same request,
# checked by request hash in the export, so its saved answers are used for them, as with LightMem), and A-MEM +
# component for categories 1-4. seed as in tools/run_rag_host.sh: the method's question parses and Kev probabilities
# first, so the notes are the LightMem host's and --kev-offline makes any missing Kev request fail.
set -euo pipefail

cd "$(dirname "$0")/.."
STEP=${1:?usage: see the header}
PY=${PY:-python}
CFG=${MEMVENUS_CFG:-config.toml}
A=experiments/ablations/memvenus/locomo/qwen-plus-2025-12-01
BUILD=$A/ledgerv0_locomo_qwenplus_compactbuild_20261113_084959
E1=$A/ledgerv0_locomo_qwenplus_e1cat234_20261117_ledger
KEVFLAT=$A/ledgerv0_locomo_qwenplus_kevflat_20261117_ledger
WORKERS=${WORKERS:-3}
export PYTHONDONTWRITEBYTECODE=1

case "$STEP" in
seed)
  OUT=${2:?missing <out-prefix>}
  RUN="${OUT}_ledger"
  [ -e "$RUN/cache" ] && { echo "$RUN/cache exists"; exit 1; }
  mkdir -p "$RUN/cache/kev"
  for src in "$E1" "$KEVFLAT"; do
    for d in "$src"/cache/??; do
      mkdir -p "$RUN/cache/$(basename "$d")"
      cp -n "$d"/* "$RUN/cache/$(basename "$d")/" 2>/dev/null || true
    done
  done
  cat "$E1/cache/kev/probs.jsonl" "$KEVFLAT/cache/kev/probs.jsonl" > "$RUN/cache/kev/probs.jsonl"
  { echo "seeded $(date -u +%FT%TZ) from:"
    for src in "$E1" "$KEVFLAT"; do
      echo "  $src/cache: $(find -L "$src/cache" -path '*/kev' -prune -o -type f -print | wc -l) response files"
      echo "  $src/cache/kev/probs.jsonl: $(wc -l < "$src/cache/kev/probs.jsonl") lines, $(sha256sum < "$src/cache/kev/probs.jsonl" | cut -c1-64)"
    done
    echo "  -> $(find "$RUN/cache" -path '*/kev' -prune -o -type f -print | wc -l) response files, $(wc -l < "$RUN/cache/kev/probs.jsonl") Kev lines"
  } | tee "$RUN/cache_seed.txt"
  ;;
answer)
  PROMPTS=${2:?missing <amem_prompts.jsonl>}; OUT=${3:?missing <out-prefix>}
  RUN="${OUT}_ledger"
  [ -f "$RUN/cache/kev/probs.jsonl" ] || { echo "seed the cache first"; exit 1; }
  ARGS=(--config "$CFG" --runs-dir "$(dirname "$RUN")" --run-id "$(basename "$RUN")"
        --memvenus-root "$(dirname "$BUILD")" --memvenus-run "$(basename "$BUILD")" --host-context "$PROMPTS"
        --workers "$WORKERS" --read-profile compact_kev_flat --kev-offline)
  if [ "${4:-}" = "--keys" ]; then ARGS+=(--keys "${5:?--keys needs a value}"); fi
  echo "== A-MEM alone (categories 2-4; multi-hop: the frozen run's answers)"
  "$PY" run.py answer "${ARGS[@]}" --categories 2,3,4 --mode amem
  echo "== A-MEM + component (categories 1-4)"
  "$PY" run.py answer "${ARGS[@]}" --categories 1,2,3,4 --mode amem+memvenus
  ;;
compare)
  PROMPTS=${2:?missing <amem_prompts.jsonl>}; OUT=${3:?missing <out-prefix>}
  CMP="${OUT}_compare"
  # an empty directory (or a link to one, from runs/new_run.sh) is fine; anything in it is refused
  if [ -e "$CMP" ] && [ -n "$(ls -A "$CMP")" ]; then echo "$CMP exists and is not empty"; exit 1; fi
  mkdir -p "$CMP"
  # A-MEM alone: the frozen run's multi-hop answers (same request, checked in the export) + this run's categories 2-4
  "$PY" tools/merge_saved_host.py "$PROMPTS" "${OUT}_ledger/answers.amem.jsonl" "$CMP/answers.amem.jsonl"
  cp "${OUT}_ledger/answers.amem_ledger.jsonl" "$CMP/answers.amem_ledger.jsonl"
  cp CODE_SHA256SUMS.txt "$CMP/"
  "$PY" run.py score --config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")"
  "$PY" run.py compare --config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")" \
    --tags amem,amem_ledger --dev-samples conv-50 --out "$CMP/compare_amem_host.md" > /dev/null
  "$PY" tools/host_report.py "$CMP" --base amem --tag amem_ledger \
    --same-notes-as "$A/ledgerv0_locomo_qwenplus_e1cat234_20261117_compare/answers.component.jsonl" \
    | tee "$CMP/host_report.md"
  ;;
*)
  echo "unknown step $STEP"; exit 1;;
esac
