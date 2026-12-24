"""Atomic manifests and append-only recoverable predictions."""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


def digest(value: Any) -> str:
    """Stable JSON fingerprint of public data or non-secret run configuration."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def replace_with_retry(
    source: Path, target: Path, *, attempts: int = 20, delay: float = 0.1
) -> None:
    """Atomically replace target, retrying brief Windows sharing violations.

    On Windows a rename fails while another process (antivirus, indexer or a reader)
    holds the target open; POSIX never raises here, so retries are a no-op there.
    """
    for attempt in range(attempts):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


def write_json(path: Path, value: Any) -> None:
    """Publish a complete JSON document atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n"
    )
    replace_with_retry(temporary, path)


def append_json(path: Path, value: Any) -> None:
    """Flush each completed record for interruption recovery."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_records(path: Path) -> dict[str, dict[str, Any]]:
    """Recover torn tails, preserving terminated corrupt records for diagnosis."""
    records = {}
    if not path.exists():
        return records
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    offset = 0
    for index, line in enumerate(lines):
        try:
            record = json.loads(line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            # A nonempty line terminated by LF was fully delimited: invalid
            # JSON/UTF-8 is corruption, not evidence of an interrupted append.
            # Retain the existing tolerance for one trailing whitespace line.
            if index != len(lines) - 1 or (
                line.endswith(b"\n") and line.strip(b" \t\r\n")
            ):
                raise ValueError("Corrupted checkpoint record") from None
            import logging

            logging.getLogger("multimodal_memory").warning(
                "Discarding interrupted final JSONL record: %s", path
            )
            with path.open("r+b") as handle:
                handle.truncate(offset)
                handle.flush()
                os.fsync(handle.fileno())
            break
        records[record["id"]] = record
        offset += len(line)
    else:
        # A complete final JSON may survive a crash before its trailing LF.
        # Restore the delimiter before the next append can join two records.
        if raw and not raw.endswith(b"\n"):
            with path.open("ab") as handle:
                handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())
    return records


def code_digest() -> str:
    """Bind runs to active source and rubric snapshots."""
    root = Path(__file__).parents[1]
    values = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix in (".py", ".txt")
    }
    return digest(values)
