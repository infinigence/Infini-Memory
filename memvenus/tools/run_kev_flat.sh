#!/usr/bin/env bash
# View A/B on the Kev selector: the flat view (--read-profile compact_kev_flat) against the grouped view of a
# finished compact_kev run, with the very same selection. The Kev answers are read from that run's cache
# (linked; --kev-offline, so no Kev server and nothing written there), so only the view and its block header
# differ. Then official F1, the strict item-set F1, a check that every question's selection is identical, paired
# comparisons and tokens per question.
#
#   ./tools/run_kev_flat.sh <compact-build-dir> <v0-memvenus-answer-dir> <kevselect-out-prefix> <out-prefix> [--keys k1,k2]
#
# <kevselect-out-prefix>  the <out-prefix> given to run_kev_select.sh (its _memvenus and _compare runs)
set -euo pipefail

cd "$(dirname "$0")/.."
BUILD=${1:?usage: see the header}
V0_MEMVENUS=${2:?missing <v0-memvenus-answer-dir>}
KEV=${3:?missing <kevselect-out-prefix>}
OUT=${4:?missing <out-prefix>}
KEYS=""
if [ "${5:-}" = "--keys" ]; then KEYS=${6:?--keys needs a value}; fi

PY=${PY:-python}
CFG=${MEMVENUS_CFG:-config.toml}
COMPONENTS=experiments/components/memvenus/locomo/qwen-plus-2025-12-01
PROMPTS=${LIGHTMEM_PROMPTS:-$(ls -d "$COMPONENTS"/lightmem_locomo_qwenplus_multihop_prompts_* | tail -1)/lightmem_prompts.jsonl}
WORKERS_ANS=${WORKERS_ANS:-3}
export PYTHONDONTWRITEBYTECODE=1

RUN="${OUT}_memvenus"
mkdir -p "$RUN/cache"
[ -e "$RUN/cache/kev" ] || ln -s "${KEV}_memvenus/cache/kev" "$RUN/cache/kev"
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
      --categories 1 --workers "$WORKERS_ANS" --read-profile compact_kev_flat --kev-offline)
if [ -n "$KEYS" ]; then ARGS+=(--keys "$KEYS"); fi
echo "== memvenus on the compact build, Kev selection from ${KEV##*/}_memvenus, flat view"
"$PY" run.py answer "${ARGS[@]}"
"$PY" run.py score --config "$CFG" --runs-dir "$(dirname "$RUN")" --run-id "$(basename "$RUN")"

# the selection must be the grouped run's, question by question
"$PY" - "${KEV}_memvenus" "$RUN" <<'EOF'
import json, sys
from pathlib import Path
a, b = (Path(p) / "answers.lightmem_memvenus.jsonl" for p in sys.argv[1:3])
ga = {r["key"]: r["memvenus"]["selected"] for r in map(json.loads, open(a, encoding="utf-8"))}
gb = {r["key"]: r["memvenus"]["selected"] for r in map(json.loads, open(b, encoding="utf-8"))}


def picks(sel):
    return [(s["id"], s["verdict"]) for s in sel]


same = sum(picks(ga[k]) == picks(v) for k, v in gb.items())
prob = sum(picks(ga[k]) == picks(v) and ga[k] != v for k, v in gb.items())
# Two entries with the same text in one scope share one cached Kev answer; the live run may have received two
# slightly different probabilities for them, so a stored probability can differ while the selection does not.
print(f"selected entries and verdicts identical to the grouped run for {same} of {len(gb)} questions "
      f"({prob} of them differ only in a stored Kev probability of a duplicate entry text)")
sys.exit(0 if same == len(gb) else 1)
EOF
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
for tag in lightmem_saved lightmem memvenus_v0 plainfacts_v0 memvenus_compactbuild memvenus_kev; do
  copy "${KEV}_compare/answers.$tag.jsonl" "$tag"
done
copy "$RUN/answers.lightmem_memvenus.jsonl" memvenus_kev_flat
cp CODE_SHA256SUMS.txt "$CMP/"

R=(--config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")")
"$PY" run.py score "${R[@]}"
"$PY" run.py compare "${R[@]}" --tags memvenus_kev,memvenus_kev_flat --dev-samples conv-50 \
  --out "$CMP/compare_flat_vs_grouped.md" > /dev/null
"$PY" run.py compare "${R[@]}" \
  --tags lightmem_saved,lightmem,memvenus_v0,plainfacts_v0,memvenus_compactbuild,memvenus_kev,memvenus_kev_flat \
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
tags = ["lightmem_saved", "lightmem", "memvenus_v0", "plainfacts_v0", "memvenus_compactbuild", "memvenus_kev", "memvenus_kev_flat"]
rows = {t: {r["key"]: r for r in map(json.loads, open(cmp / f"answers.{t}.jsonl", encoding="utf-8"))} for t in tags}
keys = sorted(rows["lightmem"])
held = [k for k in keys if not k.startswith("conv-50#")]
sf = {t: {k: set_f1(rows[t][k]["prediction"], qa[k].answer_raw) for k in keys} for t in tags}


def diff(t, ref, ks):
    if t == ref:
        return "-"
    d = [sf[t][k][2] - sf[ref][k][2] for k in ks]
    lo, hi = _bootstrap_ci(d)
    return f"{sum(d) / len(d) * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]"


print("# Strict item-set F1 (predicted and gold items matched one to one; wrong extra items count)\n")
print("| answers | precision | recall | item-set F1 | vs lightmem | vs memvenus_kev (grouped) | held-out vs memvenus_kev |")
print("|---|---|---|---|---|---|---|")
for t in tags:
    p, r, f = (sum(sf[t][k][i] for k in keys) / len(keys) * 100 for i in range(3))
    print(f"| {t} | {p:.1f} | {r:.1f} | {f:.2f} | {diff(t, 'lightmem', keys)} | {diff(t, 'memvenus_kev', keys)} | "
          f"{diff(t, 'memvenus_kev', held)} |")
EOF

"$PY" tools/tokens_per_question.py --out "$CMP/tokens_per_question.md" --parse-run "$V0_MEMVENUS" \
  --arm "Kev selector, grouped view|${KEV}_memvenus|lightmem+memvenus|$BUILD" \
  --arm "Kev selector, flat view|$RUN|lightmem+memvenus|$BUILD"
echo "== written to $CMP"
