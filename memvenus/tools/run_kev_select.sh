#!/usr/bin/env bash
# Kev as the per-entry selector (--read-profile compact_kev) on the compact build, LoCoMo multi-hop, in LightMem's
# frozen answer prompt. Kev-0.8B, served locally (python -m kev.serve), gives P(yes) for every entry of the scope;
# the top 12% are selected and the top 35% of those marked "yes" (what qwen-plus selected on average), so there
# are no qwen-plus selection calls. Everything else is the compact read. The question parse request is unchanged
# and copied in from the v0 run. Then official F1, the strict item-set F1 (wrong extra items count), paired
# comparisons with the current scheme and the earlier arms, and tokens per question.
#
#   KEV_URL=http://127.0.0.1:8029 ./tools/run_kev_select.sh <compact-build-dir> <v0-memvenus-answer-dir> \
#       <compact-compare-dir> <out-prefix> [--keys k1,k2]
#
# <compact-compare-dir>  the _compare run of run_compact_build_answer.sh; its answer sets are copied (hash-checked)
# Writes <out-prefix>_memvenus (answers; resumed, never redone) and, without --keys, <out-prefix>_compare.
set -euo pipefail

cd "$(dirname "$0")/.."
BUILD=${1:?usage: see the header}
V0_MEMVENUS=${2:?missing <v0-memvenus-answer-dir>}
CMP_SRC=${3:?missing <compact-compare-dir>}
OUT=${4:?missing <out-prefix>}
KEYS=""
if [ "${5:-}" = "--keys" ]; then KEYS=${6:?--keys needs a value}; fi

KEV_URL=${KEV_URL:-http://127.0.0.1:8029}
PY=${PY:-python}
CFG=${MEMVENUS_CFG:-config.toml}
COMPONENTS=experiments/components/memvenus/locomo/qwen-plus-2025-12-01
PROMPTS=${LIGHTMEM_PROMPTS:-$(ls -d "$COMPONENTS"/lightmem_locomo_qwenplus_multihop_prompts_* | tail -1)/lightmem_prompts.jsonl}
WORKERS_ANS=${WORKERS_ANS:-3}
export PYTHONDONTWRITEBYTECODE=1

RUN="${OUT}_memvenus"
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
ARGS=(--config "$CFG" --runs-dir "$(dirname "$RUN")" --run-id "$(basename "$RUN")" --mode lightmem+memvenus
      --memvenus-root "$(dirname "$BUILD")" --memvenus-run "$(basename "$BUILD")" --host-context "$PROMPTS"
      --categories 1 --workers "$WORKERS_ANS" --read-profile compact_kev --read-set "kev_url=$KEV_URL")
if [ -n "$KEYS" ]; then ARGS+=(--keys "$KEYS"); fi
echo "== memvenus on the compact build, Kev as the selector ($KEV_URL)"
"$PY" run.py answer "${ARGS[@]}"
"$PY" run.py score --config "$CFG" --runs-dir "$(dirname "$RUN")" --run-id "$(basename "$RUN")"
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
for tag in lightmem_saved lightmem memvenus_v0 plainfacts_v0 memvenus_compactbuild; do
  copy "$CMP_SRC/answers.$tag.jsonl" "$tag"
done
copy "$RUN/answers.lightmem_memvenus.jsonl" memvenus_kev
cp CODE_SHA256SUMS.txt "$CMP/"

R=(--config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")")
"$PY" run.py score "${R[@]}"
"$PY" run.py compare "${R[@]}" --tags memvenus_compactbuild,memvenus_kev --dev-samples conv-50 \
  --out "$CMP/compare_kev_vs_current.md" > /dev/null
"$PY" run.py compare "${R[@]}" --tags lightmem_saved,lightmem,memvenus_v0,plainfacts_v0,memvenus_compactbuild,memvenus_kev \
  --dev-samples conv-50 --out "$CMP/compare_all.md" > /dev/null

# strict item-set F1: predicted and gold items matched one to one, so wrong extra items count (tools/attribute_gain.py)
"$PY" - "$CMP" <<'EOF' | tee "$CMP/strict_item_set_f1.md"
import json, sys
from pathlib import Path
sys.path.insert(0, "tools")
from attribute_gain import set_f1
from memvenus.cli import _bootstrap_ci
from memvenus.locomo import load_locomo
cmp = Path(sys.argv[1])
qa = {q.key: q for c in load_locomo("data/locomo10.json") for q in c.qa}
tags = ["lightmem_saved", "lightmem", "memvenus_v0", "plainfacts_v0", "memvenus_compactbuild", "memvenus_kev"]
rows = {t: {r["key"]: r for r in map(json.loads, open(cmp / f"answers.{t}.jsonl", encoding="utf-8"))} for t in tags}
keys = sorted(rows["lightmem"])
held = [k for k in keys if not k.startswith("conv-50#")]
sf = {t: {k: set_f1(rows[t][k]["prediction"], qa[k].answer_raw) for k in keys} for t in tags}


def diff(t, ref, ks):
    d = [sf[t][k][2] - sf[ref][k][2] for k in ks]
    lo, hi = _bootstrap_ci(d)
    return f"{sum(d) / len(d) * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]"


print("# Strict item-set F1 (predicted and gold items matched one to one; wrong extra items count)\n")
print("| answers | precision | recall | item-set F1 | vs lightmem | vs memvenus_compactbuild | held-out vs memvenus_compactbuild |")
print("|---|---|---|---|---|---|---|")
for t in tags:
    p = sum(sf[t][k][0] for k in keys) / len(keys) * 100
    r = sum(sf[t][k][1] for k in keys) / len(keys) * 100
    f = sum(sf[t][k][2] for k in keys) / len(keys) * 100
    print(f"| {t} | {p:.1f} | {r:.1f} | {f:.2f} | {'-' if t == 'lightmem' else diff(t, 'lightmem', keys)} | "
          f"{'-' if t == 'memvenus_compactbuild' else diff(t, 'memvenus_compactbuild', keys)} | "
          f"{'-' if t == 'memvenus_compactbuild' else diff(t, 'memvenus_compactbuild', held)} |")
EOF

# tokens per question (build spread over the questions), and the Kev calls
CUR=$(dirname "$(awk '$1 == "memvenus_compactbuild" {print $3}' "$CMP_SRC/sources.txt")")
"$PY" tools/tokens_per_question.py --out "$CMP/tokens_per_question.md" --parse-run "$V0_MEMVENUS" \
  --arm "current (compact)|$CUR|lightmem+memvenus|$BUILD" --arm "Kev selector|$RUN|lightmem+memvenus|$BUILD"
"$PY" - "$RUN" <<'EOF' | tee -a "$CMP/tokens_per_question.md"
import json, sys
from pathlib import Path
rows = [json.loads(x) for x in (Path(sys.argv[1]) / "usage_kev.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
paid = [r for r in rows if not r.get("cached")]
tok = sum(r.get("input_tokens") or 0 for r in paid)
print(f"\nKev calls: {len(paid):,} ({len(paid) / 282:.0f} per question), {tok:,} input tokens "
      f"({tok / 282:,.0f} per question), local GPU only; {len(rows) - len(paid):,} served from the cache.")
EOF
echo "== written to $CMP"
