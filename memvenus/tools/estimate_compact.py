"""Offline estimate of the compact read profile on finished v0 answer runs (no API calls).

For every question of a v0 run, the question parse and the selection stored in its trace are
reused: the selection prompt is rebuilt both ways (v0 and compact lines and batches) and the view
is re-rendered with the compact view settings from the same selection. Characters are turned into
tokens with the ratio measured on the run's own select / answer calls.

  python tools/estimate_compact.py --config CFG --build <build-dir> \
      --memvenus-run <v0 memvenus answer dir> --plain-run <v0 plain-facts answer dir> [--out estimate.md]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memvenus.cli import load_config, read_jsonl  # noqa: E402
from memvenus.evaluate import coverage  # noqa: E402
from memvenus.locomo import load_locomo  # noqa: E402
from memvenus.plainfacts import PlainFactReader, load_plain_facts  # noqa: E402
from memvenus.prompts import SELECT_SYSTEM, SELECT_SYSTEM_COMPACT, fill  # noqa: E402
from memvenus.reader import (READ_PROFILES, MemVenusReader, compact_entity_line, compact_record_line,  # noqa: E402
                              entity_line, numbered_batch, record_line)
from memvenus.store import EntryStore  # noqa: E402

V0, COMPACT = READ_PROFILES["v0"], READ_PROFILES["compact"]
QUOTE_VARIANTS = [(2, 0), (2, 1), (3, 0), (3, 1)]  # (quotes per "yes" entry, per "maybe" entry), compact view


def select_chars(reader: MemVenusReader, question: str, parsed: dict, lines: list[tuple[str, str]],
                 compact: bool) -> tuple[int, int]:
    """(prompt characters, calls) of the selection step, as the reader would send it."""
    extra = [f"Question type: {parsed['qtype']}" + (f", counting {parsed['count_unit']}" if parsed["count_unit"] else "")]
    if parsed["time_start"] or parsed["time_end"]:
        extra.append(f"Time restriction: {parsed['time_start'] or '...'} to {parsed['time_end'] or '...'}")
    system = fill(SELECT_SYSTEM_COMPACT if compact else SELECT_SYSTEM, A=reader.conv.speaker_a,
                  B=reader.conv.speaker_b, QUESTION=question, FOCUS=parsed["focus"] or question,
                  EXTRA="\n".join(extra) + "\n")
    chars = 0
    batches = reader.batches(lines)
    for batch in batches:
        if compact:
            user = numbered_batch(batch)
        else:
            user = "Entries:\n" + "\n".join(t for _, t in batch)
        chars += len(system) + len(user)
    return chars, len(batches)


def usage_by_question(run: Path) -> dict:
    """Uncached tokens per (sample, question prefix) and stage; answer calls are keyed by question key."""
    out: dict = defaultdict(Counter)
    for r in read_jsonl(run / "usage.jsonl"):
        if r.get("cached"):
            continue
        m = r.get("meta") or {}
        k = m.get("key") or (m.get("sample_id"), m.get("question"))
        out[k][r["stage"] + ":prompt"] += r.get("prompt_tokens") or 0
        out[k][r["stage"] + ":completion"] += r.get("completion_tokens") or 0
        out[k][r["stage"] + ":calls"] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--memvenus-run", required=True)
    ap.add_argument("--plain-run", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    cfg = load_config(args.config)
    convs = {c.sample_id: c for c in load_locomo(cfg["locomo"])}
    qa = {q.key: q for c in convs.values() for q in c.qa}
    build = Path(args.build)
    stores = {s: EntryStore.load(build / "store" / s / "ops.jsonl", s) for s in convs}
    facts = {s: load_plain_facts(build, c) for s, c in convs.items()}
    report = []
    for arm, run in (("memvenus", Path(args.memvenus_run)), ("plainfacts", Path(args.plain_run))):
        rows = read_jsonl(run / f"answers.lightmem_{arm}.jsonl")
        usage = usage_by_question(run)
        t = Counter()
        for row in rows:
            tr, conv = row["memvenus"], convs[row["sample_id"]]
            q, parsed = row["question"], tr["parsed"]
            if arm == "memvenus":
                v0 = MemVenusReader(None, conv, stores[row["sample_id"]], **V0)
                cp = MemVenusReader(None, conv, stores[row["sample_id"]], **COMPACT)
                ents, recs = v0.scope(parsed)
                old_lines = [(e["id"], entity_line(e)) for e in ents] + [(r["id"], record_line(r)) for r in recs]
                new_lines = [(e["id"], compact_entity_line(e)) for e in ents] + [(r["id"], compact_record_line(r)) for r in recs]
            else:
                v0 = PlainFactReader(None, conv, facts[row["sample_id"]], **V0)
                cp = PlainFactReader(None, conv, facts[row["sample_id"]], **COMPACT)
                scope = v0.plain_scope(parsed)
                old_lines = [(f["id"], v0.fact_line(f)) for f in scope]
                new_lines = [(f["id"], cp.compact_fact_line(f)) for f in scope]
            oc, ob = select_chars(v0, q, parsed, old_lines, False) if old_lines else (0, 0)
            nc, nb = select_chars(cp, q, parsed, new_lines, True) if new_lines else (0, 0)
            selected = {s["id"]: s for s in tr["selected"]}

            def view_of(reader):
                if arm == "plainfacts":
                    return reader.render_plain(q, parsed, selected)
                groups = reader.group(q, parsed, selected) if parsed["qtype"] == "list" or (
                    parsed["qtype"] == "count" and parsed["count_unit"] == "things") else []
                return reader.render(q, parsed, selected, reader.aggregate(parsed, selected, groups))

            view, turns = view_of(cp)
            for y, m in QUOTE_VARIANTS:
                cp.quotes_per_entry, cp.quotes_maybe = y, m
                v, ts = view_of(cp)
                c = coverage(qa[row["key"]], ts)
                t.update({f"var{y}{m}_chars": len(v), f"var{y}{m}_cov": c or 0, f"var{y}{m}_n": c is not None})
            cp.quotes_per_entry, cp.quotes_maybe = COMPACT["quotes_per_entry"], COMPACT["quotes_maybe"]
            u = usage[(row["sample_id"], q[:120])]
            ua = usage[row["key"]]
            yes = sum(1 for s in tr["selected"] if s.get("verdict", "yes") == "yes")
            t.update(n=1, old_sel_chars=oc, new_sel_chars=nc, old_calls=ob, new_calls=nb,
                     old_sel_prompt=u["select:prompt"], old_sel_completion=u["select:completion"],
                     old_sel_calls=u["select:calls"], old_group_prompt=u["group:prompt"],
                     old_group_completion=u["group:completion"], old_parse_prompt=u["parse:prompt"],
                     old_parse_completion=u["parse:completion"],
                     old_answer_prompt=ua["answer:prompt"], old_view_chars=len(tr["view"]), new_view_chars=len(view),
                     old_answer_chars=row.get("context_chars", 0),
                     yes=yes, maybe=len(tr["selected"]) - yes)
            cov_old, cov_new = tr.get("read_coverage"), coverage(qa[row["key"]], turns)
            if cov_old is not None:
                t.update(cov_n=1, cov_old=cov_old, cov_new=cov_new)
        n = t["n"]
        # chars per token measured on this run: select (v0 prompts rebuilt above) and answer prompts
        sel_ratio = t["old_sel_chars"] / max(1, t["old_sel_prompt"])
        ans_ratio = t["old_answer_chars"] / max(1, t["old_answer_prompt"])
        new_sel_prompt = t["new_sel_chars"] / sel_ratio
        # compact output: ~7 tokens per "yes" ([12, "label"]), ~2 per "maybe", ~12 per call
        new_sel_completion = 7 * t["yes"] + 2 * t["maybe"] + 12 * t["new_calls"]
        new_answer = t["old_answer_prompt"] - (t["old_view_chars"] - t["new_view_chars"]) / ans_ratio
        old_total_in = t["old_sel_prompt"] + t["old_group_prompt"] + t["old_parse_prompt"] + t["old_answer_prompt"]
        old_total_out = t["old_sel_completion"] + t["old_group_completion"] + t["old_parse_completion"]
        new_total_in = new_sel_prompt + t["old_parse_prompt"] + new_answer
        new_total_out = new_sel_completion + t["old_parse_completion"]
        report += [f"## {arm} ({n} questions; chars per token: select {sel_ratio:.2f}, answer {ans_ratio:.2f})", "",
                   "| per question | v0 (measured) | compact (estimate) |", "|---|---|---|",
                   f"| select calls | {t['old_sel_calls'] / n:.2f} (batches {t['old_calls'] / n:.2f}) | {t['new_calls'] / n:.2f} |",
                   f"| select prompt tokens | {t['old_sel_prompt'] / n:,.0f} | {new_sel_prompt / n:,.0f} |",
                   f"| select completion tokens | {t['old_sel_completion'] / n:,.0f} | {new_sel_completion / n:,.0f} |",
                   f"| group prompt + completion | {(t['old_group_prompt'] + t['old_group_completion']) / n:,.0f} | 0 |",
                   f"| view characters | {t['old_view_chars'] / n:,.0f} | {t['new_view_chars'] / n:,.0f} |",
                   f"| answer prompt tokens | {t['old_answer_prompt'] / n:,.0f} | {new_answer / n:,.0f} |",
                   f"| read + answer: prompt / completion | {old_total_in / n:,.0f} / {old_total_out / n:,.0f} | "
                   f"{new_total_in / n:,.0f} / {new_total_out / n:,.0f} |",
                   f"| read coverage (same selection) | {t['cov_old'] / max(1, t['cov_n']) * 100:.1f}% | "
                   f"{t['cov_new'] / max(1, t['cov_n']) * 100:.1f}% |", "",
                   "Compact view with other quote budgets (each turn quoted once):", "",
                   "| quotes per yes / maybe entry | view characters | answer prompt tokens | read coverage |",
                   "|---|---|---|---|"]
        for y, m in QUOTE_VARIANTS:
            ans = t["old_answer_prompt"] - (t["old_view_chars"] - t[f"var{y}{m}_chars"]) / ans_ratio
            report.append(f"| {y} / {m} | {t[f'var{y}{m}_chars'] / n:,.0f} | {ans / n:,.0f} | "
                          f"{t[f'var{y}{m}_cov'] / max(1, t[f'var{y}{m}_n']) * 100:.1f}% |")
        report.append("")
    text = "\n".join(["# Compact read profile: offline estimate on the v0 runs", "",
                      "Same parse and same selection as the v0 runs; only the prompts and the view are rebuilt. "
                      "The selection itself (what the model picks from shorter lines in larger batches) is not "
                      "estimated here.", ""] + report)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
