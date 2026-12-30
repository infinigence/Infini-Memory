"""Convert a one-file-per-request Kev cache (runs before 2026-11-17) into the compact cache, no Kev calls.

    python tools/compact_kev_cache.py <old cache/kev dir> <new, empty dir>

Keys and probabilities are kept as they are; the new directory gets probs.jsonl (one {"k", "p"} line per request),
requests_sample.jsonl (the full records of the 1,000 oldest requests) and conversion.json (counts and hashes).
The old directory is only read. Point a replay at the new directory before removing the old one
(KEV_CACHE=<new dir> tools/check_v0_replay.sh ...).
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memvenus.kev import CACHE_FILE, SAMPLE_FILE, SAMPLE_LIMIT, compact_legacy_cache  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", help="old cache directory (<2 hex>/<key>.json files)")
    ap.add_argument("dst", help="new directory (created; must not hold a cache)")
    ap.add_argument("--sample-limit", type=int, default=SAMPLE_LIMIT)
    args = ap.parse_args()
    src, dst = Path(args.src).resolve(), Path(args.dst)
    old_bytes = sum(p.stat().st_size for p in src.glob("[0-9a-f][0-9a-f]/*.json"))
    info = compact_legacy_cache(src, dst, args.sample_limit)
    info.update(source=str(src), source_json_bytes=old_bytes, converted_at=datetime.now(timezone.utc).isoformat(),
                sha256={CACHE_FILE: sha256(dst / CACHE_FILE), SAMPLE_FILE: sha256(dst / SAMPLE_FILE)})
    (dst / "conversion.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                                         newline="\n")
    print(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
