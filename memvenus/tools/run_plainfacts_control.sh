#!/usr/bin/env bash
# Same-budget control for LightMem + memvenus: a plain-fact side channel (see memvenus_v0/plainfacts.py).
#
#   ./tools/run_plainfacts_control.sh <memvenus-build-dir> <memvenus-answer-dir> <control-answer-dir> [--keys k1,k2]
#
# <memvenus-build-dir>    the build whose extraction (per-window audit files) the control reuses
# <memvenus-answer-dir>   the finished LightMem + memvenus answer run: its three answer sets are copied
#                       (hash-checked) for the paired comparison, and its cached question-parse responses
#                       are copied so both arms read with the same parse (identical requests)
# <control-answer-dir>  new run directory for the control; answers are resumed, not redone
# --keys                pilot on a few questions only (no comparison)
set -euo pipefail

cd "$(dirname "$0")/.."
BUILD=${1:?usage: run_plainfacts_control.sh <memvenus-build-dir> <memvenus-answer-dir> <control-answer-dir> [--keys ...]}
MEMVENUS_ANS=${2:?missing <memvenus-answer-dir>}
CTRL=${3:?missing <control-answer-dir>}
KEYS=""
if [ "${4:-}" = "--keys" ]; then KEYS=${5:?--keys needs a value}; fi

PY=${PY:-python}
export PYTHONDONTWRITEBYTECODE=1
CFG=${MEMVENUS_CFG:-config.toml}
COMPONENTS=experiments/components/memvenus/locomo/qwen-plus-2025-12-01
PROMPTS=${LIGHTMEM_PROMPTS:-$(ls -d "$COMPONENTS"/lightmem_locomo_qwenplus_multihop_prompts_* | tail -1)/lightmem_prompts.jsonl}
WORKERS_ANS=${WORKERS_ANS:-3}

mkdir -p "$CTRL"
"$PY" - "$BUILD" "$MEMVENUS_ANS" "$CTRL" "${KEYS:-}" <<'EOF'
import hashlib, json, shutil, sys
from pathlib import Path
from memvenus.locomo import load_locomo
from memvenus.store import EntryStore
build, memvenus_ans, ctrl, keys = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
convs = load_locomo('data/locomo10.json')
bad = [f"{c.sample_id}" for c in convs
       if sum(1 for op in EntryStore.read_ops(build / 'store' / c.sample_id / 'ops.jsonl')[0] if op.get('op') == 'session_done')
       != len(c.sessions)]
if bad:
    sys.exit("incomplete stores: " + ", ".join(bad))
missing = [f"{c.sample_id}#{s.index}" for c in convs for s in c.sessions
           if not (build / 'store' / c.sample_id / 'sessions' / f'session_{s.index:02d}.json').exists()]
if missing:
    sys.exit("missing extraction audits: " + ", ".join(missing[:5]))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
if not keys:  # full run: bring the other arms in for the paired comparison
    for tag in ("lightmem_saved", "lightmem", "lightmem_memvenus"):
        src, dst = memvenus_ans / f"answers.{tag}.jsonl", ctrl / f"answers.{tag}.jsonl"
        if not dst.exists():
            shutil.copy2(src, dst)
        if sha(src) != sha(dst):
            sys.exit(f"{dst} differs from {src}")
# identical question-parse requests: reuse the memvenus arm's responses (copied, never written back)
n = 0
for r in map(json.loads, open(memvenus_ans / 'usage.jsonl')):
    if r['stage'] != 'parse':
        continue
    src = memvenus_ans / 'cache' / r['key'][:2] / f"{r['key']}.json"
    dst = ctrl / 'cache' / r['key'][:2] / f"{r['key']}.json"
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        n += 1
print(f"stores and audits complete; {n} parse responses copied from {memvenus_ans.name}")
EOF

# every command writes into CTRL itself and reads the build from BUILD itself, whatever the config's runs_dir
RUN=(--config "$CFG" --runs-dir "$(dirname "$CTRL")" --run-id "$(basename "$CTRL")")
ARGS=("${RUN[@]}" --mode lightmem+plainfacts --memvenus-root "$(dirname "$BUILD")" --memvenus-run "$(basename "$BUILD")"
      --host-context "$PROMPTS" --categories 1 --workers "$WORKERS_ANS")
if [ -n "$KEYS" ]; then ARGS+=(--keys "$KEYS"); fi
echo "== answers: LightMem + plain-fact notes (same-budget control)"
"$PY" run.py answer "${ARGS[@]}"

echo "== official LoCoMo F1"
"$PY" run.py score "${RUN[@]}"
if [ -n "$KEYS" ]; then exit 0; fi

echo "== paired comparison against LightMem (conv-50 was used during development)"
"$PY" run.py compare "${RUN[@]}" \
  --tags lightmem_saved,lightmem,lightmem_plainfacts,lightmem_memvenus --dev-samples conv-50 --out "$CTRL/compare.md"
echo "== memvenus against the same-budget control"
"$PY" run.py compare "${RUN[@]}" \
  --tags lightmem_plainfacts,lightmem_memvenus --dev-samples conv-50 --out "$CTRL/compare_memvenus_vs_control.md"
