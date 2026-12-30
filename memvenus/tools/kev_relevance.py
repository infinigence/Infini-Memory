"""Kev as a cheap relevance filter in front of the per-entry selection (offline; no paid API calls).

For every question of a finished compact run, the entries of its scope are rebuilt exactly as the reader saw
them. A local Kev server (jaredpalmer/kev, a decision model that returns probabilities) scores each
(question, entry) pair with a yes/no question. The scores are compared with the gold evidence turns and with
qwen-plus's verdicts stored in the run's trace, and a two-stage selection is simulated: Kev keeps the most
likely entries and qwen-plus judges only those (its verdicts on the kept entries assumed unchanged).

  python tools/kev_relevance.py pairs  --out DIR [--keys k1,k2]
  python tools/kev_relevance.py score  --out DIR --variant A1|A2|B [--url http://127.0.0.1:8019] [--workers 48]
                                       [--keys k1,k2]
  python tools/kev_relevance.py report --out DIR

Variants (the request sent for one pair):
  A1  state = the entry ("Note from a conversation between A and B, told on <date>: <sentence>");
      question = 'Could a complete answer to the question "<q>" include or rely on this note?'
  A2  as A1, the question also gives what has to be found (the parsed focus) and any time restriction
  B   state = the question and its focus; one yes/no question per entry ("... this note, told on <date>: ...")
A requests group the questions that share an entry (the entry is read once); B requests carry a whole scope.
Kev scores every question against the state alone, so grouping does not change any score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memvenus.locomo import load_locomo  # noqa: E402
from memvenus.prompts import SELECT_SYSTEM_COMPACT, fill  # noqa: E402
from memvenus.reader import (READ_PROFILES, TOLD, LedgerReader, approx_tokens, compact_entity_line,  # noqa: E402
                              compact_record_line, numbered_batch)
from memvenus.store import EntryStore  # noqa: E402
from memvenus.text import LexicalIndex, tokens  # noqa: E402

LOCOMO = "data/locomo10.json"
ABL = Path("experiments/ablations/memvenus/locomo/qwen-plus-2025-12-01")
RUN = ABL / "ledgerv0_locomo_qwenplus_compactfull_20261116_ledger"
BUILD = ABL / "ledgerv0_locomo_qwenplus_compactbuild_20261113_084959"
VARIANTS = ("A1", "A2", "B")
FRACS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1.00)
THRESHOLDS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50)
SELECT_TOKENS_MEASURED = 16812  # select prompt tokens per question in RUN (usage ledger, retries included)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


# ----------------------------------------------------------------------------- pairs
def cmd_pairs(a) -> int:
    convs = {c.sample_id: c for c in load_locomo(LOCOMO)}
    qa = {q.key: q for c in convs.values() for q in c.qa}
    rows = read_jsonl(RUN / f"answers.lightmem_ledger.jsonl")
    if a.keys:
        want = set(a.keys.split(","))
        rows = [r for r in rows if r["key"] in want]
    ledgers = {s: EntryStore.load(BUILD / "ledgers" / s / "ops.jsonl", s) for s in {r["sample_id"] for r in rows}}
    out, problems = [], []
    for r in rows:
        conv, tr = convs[r["sample_id"]], r["memvenus"]
        led = ledgers[r["sample_id"]]
        reader = LedgerReader(None, conv, led, **READ_PROFILES["compact"])
        parsed = tr["parsed"]
        ents, recs = reader.scope(parsed)
        if (len(ents), len(recs)) != (tr["scope_entities"], tr["scope_records"]):
            problems.append(f"{r['key']}: scope {len(ents)}+{len(recs)} != trace {tr['scope_entities']}+{tr['scope_records']}")
        verdict = {s["id"]: s.get("verdict", "yes") for s in tr["selected"]}
        lines = [(e["id"], compact_entity_line(e), e) for e in ents] + [(x["id"], compact_record_line(x), x) for x in recs]
        idx = LexicalIndex()
        for i, text, _ in lines:
            idx.add(i, TOLD.sub("", text))
        qtok = tokens(f"{r['question']} {parsed['focus']}")
        entries = []
        for i, text, item in lines:
            m = TOLD.match(text)
            turns = sorted({t for mm in item["mentions"] for t in mm["turns"]})
            entries.append({"id": i, "date": m.group(1) if m else "", "text": text[m.end():] if m else text,
                            "line": text, "turns": turns, "qwen": verdict.get(i, "no"),
                            "lex": round(idx.score(qtok, i), 4)})
        missing = set(verdict) - {e["id"] for e in entries}
        if missing:
            problems.append(f"{r['key']}: {len(missing)} selected entries outside the rebuilt scope")
        out.append({"key": r["key"], "sample_id": r["sample_id"], "question": r["question"], "focus": parsed["focus"],
                    "qtype": parsed["qtype"], "time": [parsed["time_start"], parsed["time_end"]],
                    "speakers": [conv.speaker_a, conv.speaker_b], "evidence": list(qa[r["key"]].evidence),
                    "select_coverage_run": tr.get("select_coverage"), "entries": entries})
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "pairs.jsonl", "w", encoding="utf-8") as f:
        for q in out:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    n = sum(len(q["entries"]) for q in out)
    print(f"{len(out)} questions, {n} pairs ({n / max(1, len(out)):.0f} per question); problems: {problems[:5] or 'none'}")
    return 1 if problems else 0


# ----------------------------------------------------------------------------- score
def time_text(q: dict) -> str:
    ts, te = q["time"]
    return f" Time restriction: {ts or '...'} to {te or '...'}." if (ts or te) else ""


def requests_for(variant: str, qs: list[dict]) -> list[dict]:
    """[{rid, state, questions: {qid: instruction}, map: {qid: (key, entry id)}}]"""
    reqs = []
    if variant in ("A1", "A2"):
        groups: dict[tuple, dict] = {}
        for q in qs:
            a, b = q["speakers"]
            instr = f'Could a complete answer to the question "{q["question"]}" include or rely on this note?'
            if variant == "A2":
                instr += f" What has to be found: {q['focus']}.{time_text(q)}"
            for e in q["entries"]:
                g = groups.setdefault((q["sample_id"], e["id"]), {
                    "rid": f"{variant}|{q['sample_id']}|{e['id']}",
                    "state": f"Note from a conversation between {a} and {b}, told on {e['date']}: {e['text']}",
                    "questions": {}, "map": {}})
                qid = f"q{len(g['questions'])}"
                g["questions"][qid] = instr
                g["map"][qid] = (q["key"], e["id"])
        reqs = list(groups.values())
    elif variant == "B":
        for q in qs:
            a, b = q["speakers"]
            state = (f'Question about a conversation between {a} and {b}: "{q["question"]}"\n'
                     f"What has to be found: {q['focus']}.{time_text(q)}")
            reqs.append({"rid": f"B|{q['key']}", "state": state,
                         "questions": {f"e{n}": f"Could a complete answer to the question include or rely on this note, "
                                                f"told on {e['date']}: {e['text']}" for n, e in enumerate(q["entries"])},
                         "map": {f"e{n}": (q["key"], e["id"]) for n, e in enumerate(q["entries"])}})
    else:
        raise SystemExit(f"unknown variant {variant}")
    for r in reqs:  # the request id names the questions it carries, so a run over other questions resumes nothing
        qkeys = ",".join(sorted({k for k, _ in r["map"].values()}))
        r["rid"] += "|" + hashlib.sha256(qkeys.encode()).hexdigest()[:10]
    return reqs


def post(url: str, body: dict, timeout: float = 600, retries: int = 4) -> dict:
    data = json.dumps(body).encode("utf-8")
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url + "/v1/systemone", data=data, headers={"content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read()[:300]!r}"
            if e.code == 422:
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(last)


def cmd_score(a) -> int:
    d = Path(a.out)
    qs = read_jsonl(d / "pairs.jsonl")
    if a.keys:
        want = set(a.keys.split(","))
        qs = [q for q in qs if q["key"] in want]
    reqs = requests_for(a.variant, qs)
    path = d / f"kev.{a.variant}.jsonl"
    done = {r["rid"] for r in read_jsonl(path)} if path.exists() else set()
    todo = [r for r in reqs if r["rid"] not in done]
    info = json.loads(urllib.request.urlopen(a.url + "/v1/models", timeout=30).read())["models"][0]
    meta = {"variant": a.variant, "server": info, "n_requests": len(reqs), "n_pairs": sum(len(r["map"]) for r in reqs),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (d / f"kev.{a.variant}.meta.{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[{a.variant}] {len(reqs)} requests ({meta['n_pairs']} pairs), {len(done)} done, {len(todo)} to do; "
          f"server {info['run']} {info['device']} {info['dtype']}", flush=True)
    lock = threading.Lock()
    t0, n_pairs, failed = time.time(), 0, 0

    def one(r: dict) -> int:
        body = {"model": "kev-latest", "state": r["state"],
                "questions": {qid: {"type": "noul", "instructions": text} for qid, text in r["questions"].items()}}
        res = post(a.url, body)
        scores = [[*r["map"][qid], round(float(ans["noul"]), 6)] for qid, ans in res["answers"].items()]
        row = {"rid": r["rid"], "scores": scores, "usage": res.get("usage"), "latency_ms": res.get("latency_ms")}
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        return len(scores)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one, r) for r in todo]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                n_pairs += f.result()
            except Exception as e:  # reported and resumable
                failed += 1
                print(f"[{a.variant}] FAILED: {e}", file=sys.stderr, flush=True)
            if n % 200 == 0 or n == len(futs):
                el = time.time() - t0
                print(f"[{a.variant}] {n}/{len(futs)} requests, {n_pairs} pairs, {n_pairs / max(el, 1e-9):.0f} pairs/s, "
                      f"{failed} failed, {el:.0f}s", flush=True)
    return 1 if failed else 0


# ----------------------------------------------------------------------------- report
def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    vals = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = [0.0] * len(vals), 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1][0] == vals[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(r for r, (_, y) in zip(ranks, vals) if y)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def coverage(evidence: list[str], entries: list[dict]) -> float:
    turns = {t for e in entries for t in e["turns"]}
    return sum(d in turns for d in evidence) / len(evidence)


def select_tokens(q: dict, entries: list[dict], reader: LedgerReader) -> int:
    """Approximate prompt tokens of the compact selection over these entries (batches as the reader makes them)."""
    if not entries:
        return 0
    extra = [f"Question type: {q['qtype']}"]
    ts, te = q["time"]
    if ts or te:
        extra.append(f"Time restriction: {ts or '...'} to {te or '...'}")
    a, b = q["speakers"]
    system = fill(SELECT_SYSTEM_COMPACT, A=a, B=b, QUESTION=q["question"], FOCUS=q["focus"] or q["question"],
                  EXTRA="\n".join(extra) + "\n")
    return sum(approx_tokens(system) + approx_tokens(numbered_batch(batch))
               for batch in reader.batches([(e["id"], e["line"]) for e in entries]))


def cmd_report(a) -> int:
    d = Path(a.out)
    qs = read_jsonl(d / "pairs.jsonl")
    if a.keys:
        want = set(a.keys.split(","))
        qs = [q for q in qs if q["key"] in want]
    scores: dict[str, dict] = {}
    for v in VARIANTS:
        p = d / f"kev.{v}.jsonl"
        if p.exists():
            s = {}
            for row in read_jsonl(p):
                for key, eid, prob in row["scores"]:
                    s[key, eid] = prob
            scores[f"{a.label} {v}"] = s
    scores["lexical overlap"] = {(q["key"], e["id"]): e["lex"] for q in qs for e in q["entries"]}
    reader = LedgerReader(None, None, None, **READ_PROFILES["compact"])
    evq = [q for q in qs if q["evidence"]]
    out = ["# Kev as a relevance filter before the per-entry selection (LoCoMo multi-hop)", "",
           f"{len(qs)} questions of `{RUN.name}`, {sum(len(q['entries']) for q in qs):,} (question, entry) pairs, "
           f"{len(evq)} questions with gold evidence. No paid API calls: qwen-plus verdicts come from the run's trace.", ""]
    # qwen-plus as it ran
    sel_cov = sum(coverage(q["evidence"], [e for e in q["entries"] if e["qwen"] != "no"]) for q in evq) / len(evq)
    yes_cov = sum(coverage(q["evidence"], [e for e in q["entries"] if e["qwen"] == "yes"]) for q in evq) / len(evq)
    all_cov = sum(coverage(q["evidence"], q["entries"]) for q in evq) / len(evq)
    run_cov = [q["select_coverage_run"] for q in evq if q["select_coverage_run"] is not None]
    n_sel = sum(sum(e["qwen"] != "no" for e in q["entries"]) for q in qs) / len(qs)
    n_all = sum(len(q["entries"]) for q in qs) / len(qs)
    out += ["## Reference: qwen-plus judging every entry (the run)", "",
            f"- entries in scope per question: {n_all:.0f}; judged yes or maybe: {n_sel:.1f} ({n_sel / n_all * 100:.1f}%)",
            f"- evidence coverage: whole scope {all_cov * 100:.1f}%, yes or maybe {sel_cov * 100:.1f}% "
            f"(trace: {sum(run_cov) / len(run_cov) * 100:.1f}%), yes only {yes_cov * 100:.1f}%", ""]
    # ranking quality
    out += ["## Ranking quality (AUROC, pooled over all pairs)", "",
            "Positives: entries citing a gold evidence turn; entries qwen-plus judged yes; judged yes or maybe.", "",
            "| scorer | evidence vs rest | qwen yes vs no | qwen yes/maybe vs no |", "|---|---|---|---|"]
    for name, s in scores.items():
        cells = []
        for pos_f, neg_f in ((lambda q, e: bool(set(e["turns"]) & set(q["evidence"])),
                              lambda q, e: not set(e["turns"]) & set(q["evidence"])),
                             (lambda q, e: e["qwen"] == "yes", lambda q, e: e["qwen"] == "no"),
                             (lambda q, e: e["qwen"] != "no", lambda q, e: e["qwen"] == "no")):
            pos = [s[q["key"], e["id"]] for q in qs for e in q["entries"] if (q["key"], e["id"]) in s and pos_f(q, e)]
            neg = [s[q["key"], e["id"]] for q in qs for e in q["entries"] if (q["key"], e["id"]) in s and neg_f(q, e)]
            v = auroc(pos, neg)
            cells.append("-" if v is None else f"{v:.3f}")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    qwen_ev = [(e["qwen"] != "no", bool(set(e["turns"]) & set(q["evidence"]))) for q in qs for e in q["entries"]]
    tp = sum(1 for s_, ev in qwen_ev if s_ and ev) / max(1, sum(1 for _, ev in qwen_ev if ev))
    fp = sum(1 for s_, ev in qwen_ev if s_ and not ev) / max(1, sum(1 for _, ev in qwen_ev if not ev))
    out += ["", f"qwen-plus's own operating point on evidence entries: keeps {tp * 100:.1f}% of them and "
            f"{fp * 100:.1f}% of the others.", ""]
    # keep a fraction per question, then qwen-plus on the kept entries
    full_tok = sum(select_tokens(q, q["entries"], reader) for q in qs) / len(qs)
    scale = SELECT_TOKENS_MEASURED / full_tok
    out += ["## Two-stage selection: keep the top fraction of each scope, qwen-plus judges only those", "",
            "kept cov = evidence coverage of the kept entries (the most a second stage can reach); two-stage cov = "
            "coverage of the entries qwen-plus judged yes or maybe among the kept ones; select tokens = estimated "
            f"prompt tokens of the qwen-plus selection per question (all entries = {SELECT_TOKENS_MEASURED:,}, measured).", ""]
    for name, s in scores.items():
        if any((q["key"], e["id"]) not in s for q in qs for e in q["entries"]):
            out.append(f"({name}: not every pair is scored; left out)")
            continue
        out += [f"### {name}", "", "| keep | entries kept | kept cov | two-stage cov | qwen yes/maybe kept | select tokens |",
                "|---|---|---|---|---|---|"]
        for f in FRACS:
            kc = tc = ret = n_ret = kept_n = tok = 0.0
            for q in qs:
                order = sorted(range(len(q["entries"])), key=lambda i: (-s[q["key"], q["entries"][i]["id"]], i))
                kept = [q["entries"][i] for i in order[:max(1, math.ceil(f * len(q["entries"])))]]
                kept_n += len(kept)
                tok += select_tokens(q, kept, reader) * scale
                sel = [e for e in q["entries"] if e["qwen"] != "no"]
                if sel:
                    ret += sum(e["qwen"] != "no" for e in kept) / len(sel)
                    n_ret += 1
                if q["evidence"]:
                    kc += coverage(q["evidence"], kept)
                    tc += coverage(q["evidence"], [e for e in kept if e["qwen"] != "no"])
            out.append(f"| {f * 100:.0f}% | {kept_n / len(qs):.0f} | {kc / len(evq) * 100:.1f}% | {tc / len(evq) * 100:.1f}% | "
                       f"{ret / max(1, n_ret) * 100:.1f}% | {tok / len(qs):,.0f} |")
        out.append("")
        if name == "lexical overlap":
            continue
        out += [f"{name} with a fixed probability threshold (what a deployed filter would use; Kev alone = its "
                "kept entries taken as the selection):", "",
                "| threshold | entries kept | two-stage cov | select tokens | Kev alone cov |", "|---|---|---|---|---|"]
        for t in THRESHOLDS:
            kept_n = tc = kc = tok = 0.0
            for q in qs:
                kept = [e for e in q["entries"] if s[q["key"], e["id"]] >= t]
                kept_n += len(kept)
                tok += select_tokens(q, kept, reader) * scale
                if q["evidence"]:
                    kc += coverage(q["evidence"], kept)
                    tc += coverage(q["evidence"], [e for e in kept if e["qwen"] != "no"])
            out.append(f"| {t} | {kept_n / len(qs):.0f} | {tc / len(evq) * 100:.1f}% | {tok / len(qs):,.0f} | "
                       f"{kc / len(evq) * 100:.1f}% |")
        out.append("")
    text = "\n".join(out) + "\n"
    (d / (a.name or "report.md")).write_text(text, encoding="utf-8")
    print(text)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--out", required=True)
    p.add_argument("--keys")
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    s.add_argument("--variant", choices=VARIANTS, required=True)
    s.add_argument("--url", default="http://127.0.0.1:8019")
    s.add_argument("--workers", type=int, default=48)
    s.add_argument("--keys")
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--keys", help="only these questions (e.g. a pilot)")
    r.add_argument("--name", help="report file name in --out (default report.md)")
    r.add_argument("--label", default="Kev-4B", help="name of the model whose scores are in --out")
    a = ap.parse_args()
    return {"pairs": cmd_pairs, "score": cmd_score, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
