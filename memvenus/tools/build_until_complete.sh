#!/usr/bin/env bash
# Keep building a memvenus run until every conversation has all of its sessions.
#
#   ./tools/build_until_complete.sh <run-id> <run-dir> [max-attempts]
#
# The build is resumable: each attempt skips finished sessions (as recorded by session_done ops
# in ops.jsonl) and reuses the response cache. It stops when every entry store is complete, after
# <max-attempts> (default 6), or as soon as an attempt finishes no new session: repeating a
# request that keeps failing the same way only spends tokens. BUILD_ARGS is passed on to
# `run.py build` (e.g. BUILD_ARGS="--write-profile compact").
set -uo pipefail

cd "$(dirname "$0")/.."
RUN_ID=${1:?usage: build_until_complete.sh <run-id> <run-dir> [max-attempts]}
RUN_DIR=${2:?usage: build_until_complete.sh <run-id> <run-dir> [max-attempts]}
MAX=${3:-6}
PY=${PY:-python}
CFG=${MEMVENUS_CFG:-config.toml}
export PYTHONDONTWRITEBYTECODE=1

# Prints "<sessions done> <sessions expected>" and lists incomplete stores on stderr.
progress() {
  "$PY" - "$RUN_DIR" <<'EOF'
import sys
from pathlib import Path
from memvenus.locomo import load_locomo
from memvenus.store import EntryStore
run = Path(sys.argv[1])
done = want = 0
for c in load_locomo('data/locomo10.json'):
    ops = run / 'store' / c.sample_id / 'ops.jsonl'
    n = sum(1 for op in EntryStore.read_ops(ops)[0] if op.get('op') == 'session_done')
    done += n
    want += len(c.sessions)
    if n != len(c.sessions):
        print(f'  {c.sample_id} {n}/{len(c.sessions)}', file=sys.stderr)
print(done, want)
EOF
}

read -r before total < <(progress 2>/dev/null)
for attempt in $(seq 1 "$MAX"); do
  echo "[attempt $attempt/$MAX] $(date -u +%H:%M:%S) starting; sessions done $before/$total"
  # shellcheck disable=SC2086
  timeout 14400 "$PY" run.py build --config "$CFG" --runs-dir "$(dirname "$RUN_DIR")" --run-id "$RUN_ID"     --workers 10 ${BUILD_ARGS:-}
  rc=$?
  read -r after total < <(progress)
  if [ "$after" -eq "$total" ]; then echo "[attempt $attempt] every memvenus complete ($after/$total)"; exit 0; fi
  echo "[attempt $attempt] exit=$rc, sessions done $after/$total"
  if [ "$after" -le "$before" ]; then echo "no progress in this attempt; stopping"; exit 1; fi
  before=$after
  sleep 60
done
echo "gave up after $MAX attempts"; exit 1
