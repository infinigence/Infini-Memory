#!/usr/bin/env bash
# RAG as a host for the component, on LoCoMo categories 1-4, configured exactly as the LightMem and Mem0 host runs:
#   same entry store, same read profile (compact_kev_flat: Kev-0.8B, 12% / 35%, flat view), same insertion point
#   (right before the template's "\n\nQuestion: "), same answering model and request shape ([answer_lightmem]: whole
#   prompt as one system message, temperature 0, thinking off), same 1,540 questions. Only the host differs: plain
#   dense retrieval of the raw turns (tools/build_rag_prompts.py) in LightMem's template.
#
#   tools/run_rag_host.sh seed    <out-prefix>                                 # cache from the method runs
#   tools/run_rag_host.sh answer  <rag_prompts.jsonl> <out-prefix> <categories> [--keys k1,k2]
#   tools/run_rag_host.sh compare <out-prefix>                                 # RAG alone vs RAG + component
#
# seed: the method's question parses (LLM response cache) and Kev probabilities are copied in first, from the E1 run
# (categories 2-4) and the kevflat run (multi-hop), so the component's notes are those of the LightMem host, and
# --kev-offline makes any missing Kev request fail instead of being asked (a mismatch means a configuration
# difference: stop and look). The answers without the component are paid here too, so both arms come from one run.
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
  PROMPTS=${2:?missing <rag_prompts.jsonl>}; OUT=${3:?missing <out-prefix>}; CATS=${4:?missing <categories>}
  RUN="${OUT}_ledger"
  [ -f "$RUN/cache/kev/probs.jsonl" ] || { echo "seed the cache first"; exit 1; }
  ARGS=(--config "$CFG" --runs-dir "$(dirname "$RUN")" --run-id "$(basename "$RUN")"
        --memvenus-root "$(dirname "$BUILD")" --memvenus-run "$(basename "$BUILD")" --host-context "$PROMPTS"
        --categories "$CATS" --workers "$WORKERS" --read-profile compact_kev_flat --kev-offline)
  if [ "${5:-}" = "--keys" ]; then ARGS+=(--keys "${6:?--keys needs a value}"); fi
  echo "== RAG alone (categories $CATS)"
  "$PY" run.py answer "${ARGS[@]}" --mode rag
  echo "== RAG + component (categories $CATS)"
  "$PY" run.py answer "${ARGS[@]}" --mode rag+memvenus
  ;;
compare)
  OUT=${2:?missing <out-prefix>}
  CMP="${OUT}_compare"
  # an empty directory (or a link to one, from runs/new_run.sh) is fine; anything in it is refused
  if [ -e "$CMP" ] && [ -n "$(ls -A "$CMP")" ]; then echo "$CMP exists and is not empty"; exit 1; fi
  mkdir -p "$CMP"
  cp "${OUT}_ledger/answers.rag.jsonl" "$CMP/answers.rag.jsonl"
  cp "${OUT}_ledger/answers.rag_ledger.jsonl" "$CMP/answers.rag_ledger.jsonl"
  cp CODE_SHA256SUMS.txt "$CMP/"
  "$PY" run.py score --config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")"
  "$PY" run.py compare --config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")" \
    --tags rag,rag_ledger --dev-samples conv-50 --out "$CMP/compare_rag_host.md" > /dev/null
  "$PY" tools/host_report.py "$CMP" --base rag --tag rag_ledger \
    --same-notes-as "$A/ledgerv0_locomo_qwenplus_e1cat234_20261117_compare/answers.component.jsonl" \
    | tee "$CMP/host_report.md"
  ;;
*)
  echo "unknown step $STEP"; exit 1;;
esac
