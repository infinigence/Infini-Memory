#!/usr/bin/env bash
# A host alone vs the host + component on LoCoMo categories 1-4, configured exactly as the LightMem, Mem0 and RAG host
# runs: same entry store, same read profile (compact_kev_flat: Kev-0.8B, 12% / 35%, flat view), same answering model
# and request parameters ([answer_lightmem]: qwen-plus-2025-12-01, temperature 0, thinking off), same 1,540 questions.
# Only the host's own answer prompt differs; the notes go right before its question line ("Question: " for LightMem's
# template, "the question is: " in MemoryOS's user message). Generalises tools/run_rag_host.sh (kept for the RAG run).
#
#   tools/run_host.sh <host> seed    <out-prefix>                                  # cache from the method runs
#   tools/run_host.sh <host> answer  <prompts.jsonl> <out-prefix> <categories> [--keys k1,k2]
#   tools/run_host.sh <host> compare <out-prefix>                                  # host alone vs host + component
#
# <host> is a host prompt mode of run.py answer: memoryos, rag, mem0, ... (modes <host> and <host>+memvenus).
# seed: the method's question parses (LLM response cache) and Kev probabilities are copied in first, from the E1 run
# (categories 2-4) and the kevflat run (multi-hop), so the component's notes are those of the LightMem host, and
# --kev-offline makes any missing Kev request fail instead of being asked (a mismatch means a configuration
# difference: stop and look). The answers without the component are paid here too, so both arms come from one run.
set -euo pipefail

cd "$(dirname "$0")/.."
HOST=${1:?usage: see the header}
STEP=${2:?usage: see the header}
shift 2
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
  OUT=${1:?missing <out-prefix>}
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
  PROMPTS=${1:?missing <prompts.jsonl>}; OUT=${2:?missing <out-prefix>}; CATS=${3:?missing <categories>}
  RUN="${OUT}_ledger"
  [ -f "$RUN/cache/kev/probs.jsonl" ] || { echo "seed the cache first"; exit 1; }
  ARGS=(--config "$CFG" --runs-dir "$(dirname "$RUN")" --run-id "$(basename "$RUN")"
        --memvenus-root "$(dirname "$BUILD")" --memvenus-run "$(basename "$BUILD")" --host-context "$PROMPTS"
        --categories "$CATS" --workers "$WORKERS" --read-profile compact_kev_flat --kev-offline)
  if [ "${4:-}" = "--keys" ]; then ARGS+=(--keys "${5:?--keys needs a value}"); fi
  echo "== $HOST alone (categories $CATS)"
  "$PY" run.py answer "${ARGS[@]}" --mode "$HOST"
  echo "== $HOST + component (categories $CATS)"
  "$PY" run.py answer "${ARGS[@]}" --mode "$HOST+memvenus"
  ;;
compare)
  OUT=${1:?missing <out-prefix>}
  CMP="${OUT}_compare"
  # an empty directory (or a link to one, from runs/new_run.sh) is fine; anything in it is refused
  if [ -e "$CMP" ] && [ -n "$(ls -A "$CMP")" ]; then echo "$CMP exists and is not empty"; exit 1; fi
  mkdir -p "$CMP"
  cp "${OUT}_ledger/answers.$HOST.jsonl" "$CMP/answers.$HOST.jsonl"
  cp "${OUT}_ledger/answers.${HOST}_ledger.jsonl" "$CMP/answers.${HOST}_ledger.jsonl"
  cp CODE_SHA256SUMS.txt "$CMP/"
  "$PY" run.py score --config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")"
  "$PY" run.py compare --config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")" \
    --tags "$HOST,${HOST}_ledger" --dev-samples conv-50 --out "$CMP/compare_${HOST}_host.md" > /dev/null
  "$PY" tools/host_report.py "$CMP" --base "$HOST" --tag "${HOST}_ledger" \
    --same-notes-as "$A/ledgerv0_locomo_qwenplus_e1cat234_20261117_compare/answers.component.jsonl" \
    | tee "$CMP/host_report.md"
  ;;
*)
  echo "unknown step $STEP"; exit 1;;
esac
