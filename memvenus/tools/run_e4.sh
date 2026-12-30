#!/usr/bin/env bash
# E4, the retrieve-then-filter control on LoCoMo. Same Kev selector, selection budget, flat view and LightMem
# prompts as the method (compact_kev_flat); only the candidates the selector judges differ: the k entries of the
# whole ledger closest to the question by bge-m3 (tools/embed_candidates.py) instead of the question's people and
# time scope. The selection keeps the scope's budget (12% of the scope, at least 10), capped at k.
#
#   tools/run_e4.sh views   <cand-dir> <out-prefix> [arm ...]        # read side, categories 1-4, no API call
#   tools/run_e4.sh answer  <cand-dir> <out-prefix> <categories> [k ...]  # paid: answers of the sim<k> arms
#   tools/run_e4.sh compare <out-prefix> <categories> [k ...]           # official F1 vs the method and LightMem
#
# views: arms (default scope, sim30 and sim90) in <out-prefix>_<arm>_ledger; the question parse responses and the
#   Kev answers of the method's runs (or KEV_SEED, a probs.jsonl) are copied in (so shared entries get the very same
#   Kev probability) and Kev is asked for the rest (server on 127.0.0.1:8029); with the default arms, report in
#   <out-prefix>_views_report.md.
# answer: in the same sim<k> runs, Kev from their cache only (no Kev server needed), answers resumed.
# compare: <out-prefix>_compare (or CMP=<dir>) with the method's E1 answers (component), LightMem's saved answers
#   and sim<k>.
set -euo pipefail

cd "$(dirname "$0")/.."
STEP=${1:?usage: see the header}
PY=${PY:-python}
CFG=${MEMVENUS_CFG:-config.toml}
A=experiments/ablations/memvenus/locomo/qwen-plus-2025-12-01
COMPONENTS=experiments/components/memvenus/locomo/qwen-plus-2025-12-01
BUILD=$A/ledgerv0_locomo_qwenplus_compactbuild_20261113_084959
KEVSEL=$A/ledgerv0_locomo_qwenplus_kevselect_20261117_ledger
KEVFLAT=$A/ledgerv0_locomo_qwenplus_kevflat_20261117_ledger
E1=$A/ledgerv0_locomo_qwenplus_e1cat234_20261117
PROMPTS=${LIGHTMEM_PROMPTS:-$(ls "$COMPONENTS"/lightmem_locomo_qwenplus_cat1234_prompts_*/lightmem_prompts.jsonl | tail -1)}
WORKERS=${WORKERS:-3}
export PYTHONDONTWRITEBYTECODE=1

common() {  # common <run-dir> <categories>
  echo --config "$CFG" --runs-dir "$(dirname "$1")" --run-id "$(basename "$1")" --mode lightmem+memvenus \
    --memvenus-root "$(dirname "$BUILD")" --memvenus-run "$(basename "$BUILD")" --host-context "$PROMPTS" \
    --categories "$2" --workers "$WORKERS" --read-profile compact_kev_flat
}
sim() {  # sim <cand-dir> <k>
  echo --read-set candidates=similarity --read-set "cand_k=$2" --read-set "cand_file=$1/candidates.jsonl"
}

case "$STEP" in
views)
  CAND=$(cd "${2:?missing <cand-dir>}" && pwd); OUT=${3:?missing <out-prefix>}
  shift 3
  ARMS=("$@"); DEFAULT_ARMS=0; [ ${#ARMS[@]} -gt 0 ] || { ARMS=(scope sim30 sim90); DEFAULT_ARMS=1; }
  SEED="${OUT}_kev_seed.jsonl"
  if [ -n "${KEV_SEED:-}" ]; then cp "$KEV_SEED" "$SEED"
  else [ -f "$SEED" ] || cat "$KEVSEL/cache/kev/probs.jsonl" "${E1}_ledger/cache/kev/probs.jsonl" > "$SEED"; fi
  for arm in "${ARMS[@]}"; do
    RUN="${OUT}_${arm}_ledger"
    mkdir -p "$RUN/cache/kev"
    [ -f "$RUN/cache/kev/probs.jsonl" ] || cp "$SEED" "$RUN/cache/kev/probs.jsonl"
    "$PY" - "$RUN" "$KEVFLAT" "${E1}_ledger" <<'EOF'
import json, shutil, sys
from pathlib import Path
dst, srcs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
n = 0
for src in srcs:
    for r in map(json.loads, open(src / "usage.jsonl", encoding="utf-8")):
        if r["stage"] != "parse":
            continue
        a = src / "cache" / r["key"][:2] / f"{r['key']}.json"
        b = dst / "cache" / r["key"][:2] / f"{r['key']}.json"
        if a.exists() and not b.exists():
            b.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(a, b)
            n += 1
print(f"{dst.name}: {n} question-parse responses copied")
EOF
    EXTRA=()
    case "$arm" in sim*) read -ra EXTRA <<< "$(sim "$CAND" "${arm#sim}")";; esac
    echo "== $arm: read side only"
    # shellcheck disable=SC2046
    "$PY" run.py answer $(common "$RUN" 1,2,3,4) "${EXTRA[@]}" --views-only
    gzip -f "$RUN/usage_kev.jsonl"  # ~0.3 GB for the scope arm otherwise
  done
  rm "$SEED"  # = the two caches above, concatenated (or a copy of KEV_SEED)
  [ "$DEFAULT_ARMS" = 1 ] || exit 0
  # the method's traces: multi-hop from the kevflat run, categories 2-4 from E1
  cat "$KEVFLAT/answers.lightmem_ledger.jsonl" "${E1}_ledger/answers.lightmem_ledger.jsonl" > "${OUT}_method_answers.jsonl"
  "$PY" tools/e4_report.py coverage "$OUT" "${OUT}_method_answers.jsonl" | tee "${OUT}_views_report.md"
  rm "${OUT}_method_answers.jsonl"
  ;;
answer)
  CAND=$(cd "${2:?missing <cand-dir>}" && pwd); OUT=${3:?missing <out-prefix>}; CATS=${4:?missing <categories>}
  shift 4
  KS=("$@"); [ ${#KS[@]} -gt 0 ] || KS=(30 90)
  for k in "${KS[@]}"; do
    RUN="${OUT}_sim${k}_ledger"
    [ -f "$RUN/views.lightmem_memvenus.jsonl" ] || { echo "run the views step first ($RUN)"; exit 1; }
    read -ra EXTRA <<< "$(sim "$CAND" "$k")"
    echo "== sim$k: answers, categories $CATS"
    # shellcheck disable=SC2046
    "$PY" run.py answer $(common "$RUN" "$CATS") "${EXTRA[@]}" --kev-offline
  done
  ;;
compare)
  OUT=${2:?missing <out-prefix>}; CATS=${3:?missing <categories>}
  shift 3
  KS=("$@"); [ ${#KS[@]} -gt 0 ] || KS=(30 90)
  CMP=${CMP:-${OUT}_compare}
  if [ -e "$CMP" ]; then echo "$CMP exists"; exit 1; fi
  mkdir "$CMP"
  "$PY" - "$CMP" "$CATS" "${E1}_compare" "$OUT" "${KS[@]}" <<'EOF'
import hashlib, json, sys
from pathlib import Path
cmp, cats, e1, out, ks = Path(sys.argv[1]), {int(c) for c in sys.argv[2].split(",")}, Path(sys.argv[3]), sys.argv[4], sys.argv[5:]
src = {"component": e1 / "answers.component.jsonl", "lightmem_saved": e1 / "answers.lightmem_saved.jsonl"}
src.update({f"sim{k}": Path(f"{out}_sim{k}_ledger") / "answers.lightmem_memvenus.jsonl" for k in ks})
keys = None
with open(cmp / "sources.txt", "w", encoding="utf-8") as f:
    for tag, p in src.items():
        rows = [r for r in map(json.loads, open(p, encoding="utf-8")) if r["category"] in cats]
        got = sorted(r["key"] for r in rows)
        if keys is None:
            keys = got
        elif got != keys:
            sys.exit(f"{tag}: {len(got)} answers for categories {sorted(cats)}, {len(keys)} for component")
        with open(cmp / f"answers.{tag}.jsonl", "w", encoding="utf-8") as g:
            for r in rows:
                g.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.write(f"{tag} {hashlib.sha256(p.read_bytes()).hexdigest()} {p} (categories {sorted(cats)})\n")
print(f"{len(keys)} questions, answer sets {list(src)}")
EOF
  cp CODE_SHA256SUMS.txt "$CMP/"
  "$PY" run.py score --config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")"
  ARMS=component; for k in "${KS[@]}"; do ARMS="$ARMS,sim$k"; done
  "$PY" tools/e4_report.py answers "$CMP" --arms "$ARMS" | tee "$CMP/e4_by_category.md"
  ;;
*)
  echo "unknown step $STEP"; exit 1;;
esac
