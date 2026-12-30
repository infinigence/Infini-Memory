#!/usr/bin/env bash
# E1: LightMem with and without the component (--read-profile compact_kev_flat) on LoCoMo categories 1-4.
# Categories 2-4 are answered here, in LightMem's frozen prompts (tools/dump_lightmem_prompts.py, categories 1-4);
# the multi-hop answers come from the finished compact_kev_flat run (same build, same profile, same prompts,
# checked). LightMem itself is its saved answers (no rerun). Then official F1 by category with paired bootstrap
# CIs (all and held-out), the strict item-set F1, evidence coverage, and tokens and Kev calls per question.
#
#   KEV_URL=http://127.0.0.1:8029 ./tools/run_e1_lightmem.sh <compact-build-dir> <kevflat-answer-run> <out-prefix> \
#       [--keys k1,k2]
#
# <kevflat-answer-run>  the multi-hop compact_kev_flat run (…_kevflat_20261117_ledger)
# Writes <out-prefix>_ledger (answers; resumed, never redone) and <out-prefix>_compare. With --keys only those
# questions are answered, into the same _ledger run (so the full run reuses them), and compared in
# <out-prefix>_trial_compare (the multi-hop answers are not merged in).
set -euo pipefail

cd "$(dirname "$0")/.."
BUILD=${1:?usage: see the header}
KEVFLAT=${2:?missing <kevflat-answer-run>}
OUT=${3:?missing <out-prefix>}
KEYS=""
if [ "${4:-}" = "--keys" ]; then KEYS=${5:?--keys needs a value}; fi

KEV_URL=${KEV_URL:-http://127.0.0.1:8029}
PY=${PY:-python}
CFG=${MEMVENUS_CFG:-config.toml}
COMPONENTS=experiments/components/memvenus/locomo/qwen-plus-2025-12-01
PROMPTS=${LIGHTMEM_PROMPTS:-$(ls "$COMPONENTS"/lightmem_locomo_qwenplus_cat1234_prompts_*/lightmem_prompts.jsonl | tail -1)}
[ -f "$PROMPTS" ] || { echo "no LightMem prompts file: $PROMPTS"; exit 1; }
LIGHTMEM_DIR=${LIGHTMEM_DIR:-experiments/baselines/lightmem/locomo/qwen-plus-2025-12-01/lightmem_qwenplus_512_07_full_20261111_173700/results}
WORKERS_ANS=${WORKERS_ANS:-3}
export PYTHONDONTWRITEBYTECODE=1

RUN="${OUT}_ledger"
CMP="${OUT}_compare"
if [ -n "$KEYS" ]; then CMP="${OUT}_trial_compare"; fi
if [ -e "$CMP" ]; then echo "$CMP exists"; exit 1; fi
mkdir -p "$RUN"
echo "== prompts: $PROMPTS ($(sha256sum "$PROMPTS" | cut -c1-16))"
ARGS=(--config "$CFG" --runs-dir "$(dirname "$RUN")" --run-id "$(basename "$RUN")" --mode lightmem+memvenus
      --memvenus-root "$(dirname "$BUILD")" --memvenus-run "$(basename "$BUILD")" --host-context "$PROMPTS"
      --categories 2,3,4 --workers "$WORKERS_ANS" --read-profile compact_kev_flat --read-set "kev_url=$KEV_URL")
if [ -n "$KEYS" ]; then ARGS+=(--keys "$KEYS"); fi
echo "== categories 2-4: LightMem + component, Kev selector at $KEV_URL, flat view"
"$PY" run.py answer "${ARGS[@]}"

mkdir "$CMP"
R=(--config "$CFG" --runs-dir "$(dirname "$CMP")" --run-id "$(basename "$CMP")")
"$PY" run.py import-lightmem "${R[@]}" --lightmem-dir "$LIGHTMEM_DIR" --categories 1,2,3,4
# answers.component: categories 2-4 from this run, multi-hop from the kevflat run (full run only)
"$PY" - "$RUN" "$KEVFLAT" "$CMP" "$PROMPTS" "$KEYS" <<'EOF'
import hashlib, json, sys
from pathlib import Path
run, kevflat, cmp, prompts, keys = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
rows = [json.loads(x) for x in open(run / "answers.lightmem_memvenus.jsonl", encoding="utf-8")]
host = {r["key"]: r["prompt_sha256"] for r in map(json.loads, open(prompts, encoding="utf-8"))}
problems = []
if keys:
    want = set(keys.split(","))
    rows = [r for r in rows if r["key"] in want]
    if len(rows) != len(want):
        problems.append(f"{len(rows)} of {len(want)} trial questions answered")
else:
    s_run, s_flat = (json.loads((p / "read_settings.json").read_text(encoding="utf-8")) for p in (run, kevflat))
    if s_run != s_flat:
        problems.append(f"read settings differ from the kevflat run: "
                        f"{ {k: (s_flat.get(k), s_run.get(k)) for k in set(s_run) | set(s_flat) if s_run.get(k) != s_flat.get(k)} }")
    mh = [json.loads(x) for x in open(kevflat / "answers.lightmem_ledger.jsonl", encoding="utf-8")]
    if len(rows) != 1258 or len(mh) != 282 or {r["category"] for r in mh} != {1}:
        problems.append(f"expected 1258 answers for categories 2-4 and 282 multi-hop, got {len(rows)} and {len(mh)}")
    rows = mh + rows
for r in rows:
    if r.get("host_prompt_sha256") != host.get(r["key"]):
        problems.append(f"{r['key']}: LightMem prompt differs from the categories 1-4 export")
if len({r["key"] for r in rows}) != len(rows):
    problems.append("duplicate keys")
if problems:
    sys.exit("refused: " + "; ".join(problems[:5]))
rows.sort(key=lambda r: (r["sample_id"], r["qa_index"]))
with open(cmp / "answers.component.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(cmp / "sources.txt", "w", encoding="utf-8") as f:
    for p in ([run / "answers.lightmem_memvenus.jsonl"] + ([] if keys else [kevflat / "answers.lightmem_ledger.jsonl"])
              + [prompts]):
        f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()} {p}\n")
print(f"answers.component: {len(rows)} questions")
EOF
cp CODE_SHA256SUMS.txt "$CMP/"
"$PY" run.py score "${R[@]}"

# by category: official F1 with paired CIs, strict item-set F1, answer length, evidence coverage, tokens
"$PY" - "$CMP" "$RUN" "$KEYS" <<'EOF' | tee "$CMP/e1_by_category.md"
import json, sys
from pathlib import Path
sys.path.insert(0, "tools")
from attribute_gain import set_f1
from memvenus.cli import _bootstrap_ci
from memvenus.locomo import load_locomo
cmp, run, keys = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
qa = {q.key: q for c in load_locomo("data/locomo10.json") for q in c.qa}
sc = {t: {r["key"]: r for r in map(json.loads, open(cmp / f"scores.{t}.jsonl", encoding="utf-8"))}
      for t in ("lightmem_saved", "component")}
ans = {r["key"]: r for r in map(json.loads, open(cmp / "answers.component.jsonl", encoding="utf-8"))}
ks = sorted(sc["component"])
names = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
strict = {t: {k: set_f1(sc[t][k]["prediction"], qa[k].answer_raw)[2] for k in ks} for t in sc}


def row(label, sub):
    if not sub:
        return
    out = [label, str(len(sub))]
    for metric in ("f1", "strict"):
        if metric == "strict" and any(sc["component"][k]["category"] != 1 for k in sub):
            out += ["-", "-", "-"]  # comma-split items: meaningful for the multi-hop lists only
            continue
        get = (lambda t, k: sc[t][k]["f1"]) if metric == "f1" else (lambda t, k: strict[t][k])
        a = sum(get("lightmem_saved", k) for k in sub) / len(sub)
        b = sum(get("component", k) for k in sub) / len(sub)
        d = [get("component", k) - get("lightmem_saved", k) for k in sub]
        lo, hi = _bootstrap_ci(d)
        out += [f"{a * 100:.2f}", f"{b * 100:.2f}", f"{(b - a) * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]"]
    tr = [ans[k]["memvenus"] for k in sub]
    cov = [t["read_coverage"] for t in tr if t.get("read_coverage") is not None]
    out.append(f"{sum(cov) / len(cov) * 100:.1f}" if cov else "-")
    words = [len(str(sc[t][k]["prediction"]).split()) for t in ("lightmem_saved", "component") for k in sub]
    out.append(f"{sum(words[:len(sub)]) / len(sub):.1f} / {sum(words[len(sub):]) / len(sub):.1f}")
    print("| " + " | ".join(out) + " |")


title = f"trial, {len(ks)} questions" if keys else f"{len(ks)} questions"
print(f"# E1: LightMem (saved answers) vs LightMem + component (compact_kev_flat), LoCoMo categories 1-4 ({title})\n")
head = ("| subset | n | F1 LightMem | F1 +component | diff [95% CI] | strict LightMem | strict +component | "
        "diff [95% CI] | evidence in view % | answer words LightMem / +comp |")
for name, pool in (("all", ks), ("held-out (excl. conv-50)", [k for k in ks if not k.startswith("conv-50#")])):
    print(f"## {name}\n\n{head}\n" + "|---" * 10 + "|")
    for c in (1, 2, 3, 4):
        row(f"{c} {names[c]}", [k for k in pool if sc["component"][k]["category"] == c])
    row("categories 2-4", [k for k in pool if sc["component"][k]["category"] != 1])
    row("all", pool)
    print()
print("Strict item-set F1 (items split at commas, matched one to one) is shown for multi-hop only; categories 2-4 have single answers such as dates, which commas would split.")
print()

usage = [json.loads(x) for x in open(run / "usage.jsonl", encoding="utf-8") if x.strip()]
paid = [u for u in usage if not u.get("cached")]
n = len({u["meta"]["key"] for u in usage if u["stage"] == "answer" and (u.get("meta") or {}).get("key")}) or 1
print(f"## Cost of this run's categories 2-4 answers ({n} questions answered; build not included)\n")
print("| stage | calls | prompt tokens / q | completion tokens / q |\n|---|---|---|---|")
tin = tout = 0
for st in sorted({u["stage"] for u in paid}):
    us = [u for u in paid if u["stage"] == st]
    i, o = sum(u.get("prompt_tokens") or 0 for u in us), sum(u.get("completion_tokens") or 0 for u in us)
    tin, tout = tin + i, tout + o
    print(f"| {st} | {len(us)} | {i / n:,.0f} | {o / n:,.0f} |")
print(f"\nAbout {(tin * 0.8 + tout * 2) / 1e6:.3f} yuan in total, {(tin * 0.8 + tout * 2) / 1e6 / n:.4f} per question "
      "(0.8 / 2 yuan per million input / output tokens).")
kev = [json.loads(x) for x in open(run / "usage_kev.jsonl", encoding="utf-8") if x.strip()]
kp = [r for r in kev if not r.get("cached")]
print(f"Kev: {len(kp):,} calls ({len(kp) / n:,.0f} per question), {sum(r.get('input_tokens') or 0 for r in kp) / n:,.0f} "
      f"input tokens per question, {sum(r.get('latency_ms') or 0 for r in kp) / 1000 / n:.2f} s model time per question "
      f"(summed over concurrent requests); {len(kev) - len(kp):,} served from the cache.")
EOF
echo "== written to $CMP"
