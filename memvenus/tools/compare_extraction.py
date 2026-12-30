"""Window-by-window comparison of two ledger builds' extraction (no API calls): output tokens, records,
cited turns, and the share of LoCoMo evidence turns cited (write coverage), over the sessions both
builds have finished.

  python tools/compare_extraction.py <build-a> <build-b> [--samples conv-26,...]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memvenus.locomo import load_locomo  # noqa: E402

LOCOMO = "data/locomo10.json"


def windows(build: Path, sample: str) -> dict:
    out = {}
    for p in sorted((build / "ledgers" / sample / "sessions").glob("session_*.json")):
        a = json.loads(p.read_text(encoding="utf-8"))
        for w in a["windows"]:
            out[a["session"], w["part"]] = w
    return out


def usage(build: Path) -> Counter:
    t = Counter()
    for r in map(json.loads, (build / "usage.jsonl").read_text(encoding="utf-8").splitlines()):
        if r["stage"] == "extract" and not r.get("cached"):
            m = r["meta"]
            t[m["sample_id"], m["session"], m["part"], "out"] += r.get("completion_tokens") or 0
            t[m["sample_id"], m["session"], m["part"], "in"] += r.get("prompt_tokens") or 0
            t[m["sample_id"], m["session"], m["part"], "calls"] += 1
    return t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--samples")
    args = ap.parse_args()
    a, b = Path(args.a), Path(args.b)
    ua, ub = usage(a), usage(b)
    convs = [c for c in load_locomo(LOCOMO) if not args.samples or c.sample_id in args.samples.split(",")]
    t = Counter()
    for c in convs:
        wa, wb = windows(a, c.sample_id), windows(b, c.sample_id)
        common = sorted(set(wa) & set(wb))
        sessions = {s for s, _ in common}
        for key in common:
            for tag, w, u in (("a", wa[key], ua), ("b", wb[key], ub)):
                recs = w["extraction"]["records"]
                t[tag, "records"] += len(recs)
                t[tag, "entities"] += len(w["extraction"]["entities"])
                t[tag, "cited"] += len({d for r in recs for d in r["turns"]})
                t[tag, "out"] += u[c.sample_id, key[0], key[1], "out"]
                t[tag, "in"] += u[c.sample_id, key[0], key[1], "in"]
                t[tag, "calls"] += u[c.sample_id, key[0], key[1], "calls"]
                t[tag, "truncated"] += w["extraction"].get("truncated", 0)
            t["windows"] += 1
        for tag, ws in (("a", wa), ("b", wb)):
            cited = {d for k, w in ws.items() if k[0] in sessions for r in w["extraction"]["records"] for d in r["turns"]}
            for qa in c.qa:
                if qa.category == 1:
                    ev = [d for d in qa.evidence if int(d.split(":")[0][1:]) in sessions]
                    t[tag, "ev"] += len(ev)
                    t[tag, "ev_hit"] += sum(d in cited for d in ev)
    n = t["windows"]
    print(f"{n} windows in common")
    print("| build | records / window | entities / window | cited turns / window | extract calls | "
          "prompt tokens / window | output tokens / window | output tokens / record | truncated | "
          "multi-hop evidence turns cited |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for tag, path in (("a", a), ("b", b)):
        print(f"| {path.name} | {t[tag, 'records'] / n:.1f} | {t[tag, 'entities'] / n:.1f} | {t[tag, 'cited'] / n:.1f} | "
              f"{t[tag, 'calls']} | {t[tag, 'in'] / n:,.0f} | {t[tag, 'out'] / n:,.0f} | "
              f"{t[tag, 'out'] / max(1, t[tag, 'records'] + t[tag, 'entities']):.0f} | {t[tag, 'truncated']} | "
              f"{t[tag, 'ev_hit']}/{t[tag, 'ev']} ({t[tag, 'ev_hit'] / max(1, t[tag, 'ev']) * 100:.1f}%) |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
