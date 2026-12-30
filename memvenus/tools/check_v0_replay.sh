#!/usr/bin/env bash
# Regression check: with the default (v0) reader settings, a finished answer run is replayed from its own
# response cache only (--offline: any request that changed is a cache miss and fails), and every
# prediction and view must come out identical. No API calls.
#
#   ./tools/check_v0_replay.sh <answer-run-dir> <mode> <build-dir> <new-diagnostics-run-dir>
set -euo pipefail

cd "$(dirname "$0")/.."
SRC=${1:?answer run dir}
MODE=${2:?mode, e.g. lightmem+memvenus}
BUILD=${3:?memvenus build dir}
OUT=${4:?new diagnostics run dir}
PY=${PY:-python}
CFG=${MEMVENUS_CFG:-config.toml}
COMPONENTS=experiments/components/memvenus/locomo/qwen-plus-2025-12-01
PROMPTS=${LIGHTMEM_PROMPTS:-$(ls -d "$COMPONENTS"/lightmem_locomo_qwenplus_multihop_prompts_* | tail -1)/lightmem_prompts.jsonl}
export PYTHONDONTWRITEBYTECODE=1

if [ -e "$OUT" ]; then echo "$OUT exists"; exit 1; fi
mkdir -p "$OUT"
# read only: offline mode never writes to the cache. KEV_CACHE=<dir> replays the Kev answers from that
# directory instead of the run's own cache/kev (e.g. a cache converted by tools/compact_kev_cache.py)
if [ -n "${KEV_CACHE:-}" ]; then
  [ -f "$KEV_CACHE/probs.jsonl" ] || { echo "no probs.jsonl in $KEV_CACHE"; exit 1; }
  mkdir "$OUT/cache"
  SRC_CACHE=$(cd "$SRC/cache" && pwd)
  for e in "$SRC_CACHE"/*; do [ "$(basename "$e")" = kev ] || ln -s "$e" "$OUT/cache/"; done
  ln -s "$(cd "$KEV_CACHE" && pwd)" "$OUT/cache/kev"
else
  ln -s "$SRC/cache" "$OUT/cache"
fi
# READ_PROFILE=compact replays a compact run instead (default: the config's reader settings, i.e. v0)
"$PY" run.py answer --config "$CFG" --runs-dir "$(dirname "$OUT")" --run-id "$(basename "$OUT")" --mode "$MODE" \
  --memvenus-root "$(dirname "$BUILD")" --memvenus-run "$(basename "$BUILD")" --host-context "$PROMPTS" \
  --categories 1 --workers 8 --offline ${READ_PROFILE:+--read-profile "$READ_PROFILE"}

TAG=${MODE//+/_}
"$PY" - "$SRC/answers.$TAG.jsonl" "$OUT/answers.$TAG.jsonl" <<'EOF'
import json, sys
old, new = ({r["key"]: r for r in map(json.loads, open(p, encoding="utf-8"))} for p in sys.argv[1:3])
same_pred = sum(old[k]["prediction"] == new[k]["prediction"] for k in new if k in old)
same_view = sum(old[k]["memvenus"]["view"] == new[k]["memvenus"]["view"] for k in new if k in old)
print(f"replayed {len(new)} of {len(old)}; identical predictions {same_pred}, identical views {same_view}")
sys.exit(0 if len(new) == len(old) == same_pred == same_view else 1)
EOF
