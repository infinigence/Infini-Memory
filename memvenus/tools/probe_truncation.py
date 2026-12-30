"""Diagnose extraction calls that end with finish_reason=length.

For each conversation, find the first unfinished session of a build run, rebuild its extraction
requests as the current writer does (current prompt template), use the run's response cache to find the part that never
succeeded, and send that one request again with a smaller output cap. The raw output is saved and
summarised: does it hold a complete JSON object followed by filler, or does it loop on records?

  python tools/probe_truncation.py <build-run-dir> <out-dir> conv-41,conv-42 [max_tokens]
"""
import json
import re
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memvenus.llm import ChatClient, EndpointConfig  # noqa: E402
from memvenus.locomo import load_locomo  # noqa: E402
from memvenus.prompts import DOMAINS, EXTRACT_SYSTEM, EXTRACT_USER, fill  # noqa: E402
from memvenus.timeresolve import date_helper  # noqa: E402
from memvenus.writer import WEEKDAY_NAMES, chunk_turns, render_dialogue  # noqa: E402

CFG = "config.toml"
SECRETS = "secrets.toml"
LOCOMO = "data/locomo10.json"


def summarise(content: str) -> dict:
    stripped = content.rstrip()
    out = {"chars": len(content), "trailing_whitespace_chars": len(content) - len(stripped)}
    try:
        obj = json.loads(stripped)
        out.update(complete_json=True, records=len(obj.get("records", [])), entities=len(obj.get("entities", [])))
    except json.JSONDecodeError as e:
        out.update(complete_json=False, json_error=str(e)[:120])
    whats = re.findall(r'"what"\s*:\s*"((?:[^"\\]|\\.)*)"', content)
    out.update(what_fields=len(whats), distinct_whats=len(set(whats)))
    if whats:
        top = max(set(whats), key=whats.count)
        out.update(most_repeated_what=top[:120], most_repeated_count=whats.count(top))
    out["tail"] = content[-500:]
    return out


def main() -> int:
    run, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    sids = sys.argv[3].split(",")
    max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 6000
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.load(open(CFG, "rb"))
    secrets = tomllib.load(open(SECRETS, "rb"))["secrets"]
    settings = json.loads((run / "build_settings.json").read_text())
    run_client = ChatClient(EndpointConfig.from_dict("builder", cfg["builder"]), cache_dir=run / "cache")
    probe = ChatClient(EndpointConfig.from_dict("builder", {**cfg["builder"], "max_tokens": max_tokens,
                                                             "timeout_seconds": 900, "max_retries": 0}),
                       usage_path=out_dir / "usage.jsonl", secrets=secrets)
    convs = {c.sample_id: c for c in load_locomo(LOCOMO)}

    jobs = []
    for sid in sids:
        conv = convs[sid]
        done_dir = run / "ledgers" / sid / "sessions"
        done = {int(p.stem.split("_")[1]) for p in done_dir.glob("session_*.json")} if done_dir.is_dir() else set()
        session = next(s for s in conv.sessions if s.index not in done)
        system = fill(EXTRACT_SYSTEM, A=conv.speaker_a, B=conv.speaker_b, DOMAINS=", ".join(DOMAINS))
        parts = chunk_turns(session.turns, max_chars=settings["chunk_chars"], max_turns=settings["chunk_turns"])
        for n, part in enumerate(parts):
            user = fill(EXTRACT_USER, A=conv.speaker_a, B=conv.speaker_b, N=str(session.index),
                        DATE=session.date.isoformat(), WEEKDAY=WEEKDAY_NAMES[session.date.weekday()],
                        HELPER=date_helper(session.date), FIRST=part[0].dia_id, LAST=part[-1].dia_id,
                        NTURNS=str(len(part)), CAP=str(max(6, 2 * len(part))),
                        DIALOGUE=render_dialogue(session, part))
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            key = run_client.request_key(run_client.build_body(messages, want_json=True))
            if not (run / "cache" / key[:2] / f"{key}.json").exists():
                jobs.append((sid, session.index, n, len(part), messages))
                break

    def one(job):
        sid, idx, n, nturns, messages = job
        t0 = time.time()
        payload = probe._post(probe.build_body(messages, want_json=True))
        choice = payload["choices"][0]
        content = choice["message"].get("content") or ""
        (out_dir / f"{sid}_s{idx:02d}_p{n}.txt").write_text(content, encoding="utf-8")
        s = summarise(content)
        s.update(sample=sid, session=idx, part=n, turns=nturns, finish=choice.get("finish_reason"),
                 usage=payload.get("usage"), seconds=round(time.time() - t0, 1))
        return s

    with ThreadPoolExecutor(max_workers=len(jobs) or 1) as ex:
        results = list(ex.map(one, jobs))
    (out_dir / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in results:
        tail = s.pop("tail")
        print(json.dumps(s, ensure_ascii=False))
        print("   tail:", repr(tail[-220:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
