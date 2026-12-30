#!/usr/bin/env bash
# LightMem + alignment memvenus on LoCoMo multi-hop: answer, score and compare, in one go.
#
#   ./tools/run_lightmem_memvenus.sh <memvenus-run-dir> <answer-run-dir> [--reuse <saved-run-dir>]
#
# <memvenus-run-dir>   a finished build run (…/memvenus_v0_locomo_qwenplus_build_*)
# <answer-run-dir>   a run directory; existing answers are resumed, not redone
# --reuse            answer run that already holds answers.lightmem/.lightmem_saved
#                    (the prompt hash attached to each row is checked, so stale ones are refused)
#
# Environment: MEMVENUS_CFG (default: the formal config), LIGHTMEM_PROMPTS, LIGHTMEM_SAVED,
#              PY (default: the LightMem conda python), WORKERS_ANS (default 2)
set -euo pipefail

cd "$(dirname "$0")/.."
MEMVENUS_RUN=${1:?usage: run_lightmem_memvenus.sh <memvenus-run-dir> <answer-run-dir> [--reuse <dir>]}
ANSWER_RUN=${2:?usage: run_lightmem_memvenus.sh <memvenus-run-dir> <answer-run-dir> [--reuse <dir>]}
REUSE=""
if [ "${3:-}" = "--reuse" ]; then REUSE=${4:?--reuse needs a run directory}; fi

PY=${PY:-python}
export PYTHONDONTWRITEBYTECODE=1
CFG=${MEMVENUS_CFG:-config.toml}
COMPONENTS=experiments/components/memvenus/locomo/qwen-plus-2025-12-01
PROMPTS=${LIGHTMEM_PROMPTS:-$(ls -d "$COMPONENTS"/lightmem_locomo_qwenplus_multihop_prompts_* | tail -1)/lightmem_prompts.jsonl}
SAVED=${LIGHTMEM_SAVED:-$COMPONENTS/memvenus_v0_locomo_qwenplus_lightmemhost_multihop}
WORKERS_ANS=${WORKERS_ANS:-2}

# Every entry store must cover every session of its conversation; a partly built one would make the
# answer set inconsistent (some questions see more history than others).
"$PY" - "$MEMVENUS_RUN" <<'EOF'
import sys
from pathlib import Path
from memvenus.locomo import load_locomo
from memvenus.store import EntryStore
run = Path(sys.argv[1])
bad = []
convs = load_locomo('data/locomo10.json')
for c in convs:  # every conversation, as recorded by the session_done ops
    n = sum(1 for op in EntryStore.read_ops(run / 'store' / c.sample_id / 'ops.jsonl')[0] if op.get('op') == 'session_done')
    if n != len(c.sessions):
        bad.append(f"{c.sample_id} {n}/{len(c.sessions)}")
if bad:
    sys.exit("incomplete stores: " + ", ".join(bad))
print("stores complete for", len(convs), "conversations")
EOF

mkdir -p "$ANSWER_RUN"
for tag in lightmem lightmem_saved; do
  src="$SAVED/answers.$tag.jsonl"
  if [ -n "$REUSE" ] && [ -f "$REUSE/answers.$tag.jsonl" ]; then src="$REUSE/answers.$tag.jsonl"; fi
  if [ "$src" != "$ANSWER_RUN/answers.$tag.jsonl" ]; then cp -n "$src" "$ANSWER_RUN/answers.$tag.jsonl"; fi
done

RUN=(--config "$CFG" --runs-dir "$(dirname "$ANSWER_RUN")" --run-id "$(basename "$ANSWER_RUN")")
echo "== answers: LightMem + memvenus view"
"$PY" run.py answer "${RUN[@]}" --mode lightmem+memvenus \
  --memvenus-root "$(dirname "$MEMVENUS_RUN")" --memvenus-run "$(basename "$MEMVENUS_RUN")" \
  --host-context "$PROMPTS" --categories 1 --workers "$WORKERS_ANS"

echo "== official LoCoMo F1"
"$PY" run.py score "${RUN[@]}"

echo "== paired comparison (conv-50 was used during development)"
"$PY" run.py compare "${RUN[@]}" \
  --tags lightmem_saved,lightmem,lightmem_memvenus --dev-samples conv-50 \
  --out "$ANSWER_RUN/compare.md"
