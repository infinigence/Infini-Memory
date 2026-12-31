"""Common preflight and checkpoint handling for optional reader and judge experiments."""

import argparse
import json
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from multimodal_memory.evaluation.artifacts import write_json


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Share the source and output arguments for paired evaluations."""
    parser.add_argument("--config", type=Path, required=True, help="Local service and cache configuration")
    parser.add_argument("--data", type=Path, required=True, help="Local dataset directory")
    parser.add_argument("--original-data", help="Original absolute dataset directory if moved")
    parser.add_argument("--base", type=Path, required=True, help="Calibrated base evaluation")
    parser.add_argument("--full", type=Path, required=True, help="Full InfiniSense evaluation")
    parser.add_argument("--output", type=Path, required=True, help="Separate private checkpoint directory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true", help="Send pending requests to the configured service")


def check_paths(output: Path, *sources: Path) -> None:
    """Never put checkpoints in a source directory or overwrite another run."""
    output = output.resolve()
    paths = [path.resolve() for path in sources]
    if len(set(paths)) != len(paths):
        raise ValueError("Supply distinct inputs")
    if any(path == output or path in output.parents or output in path.parents for path in paths):
        raise ValueError("Use an output directory separate from the dataset and evaluations")


@contextmanager
def checkpoints(folder: Path, manifest: dict, execute: bool) -> Iterator[None]:
    """Dry runs never write. Claim one output while submitting or resuming paid calls."""
    path = folder / "manifest.json"
    if execute:
        folder.mkdir(parents=True, exist_ok=True)
        lock = folder / ".replay.lock"
        try:
            lock.touch(exist_ok=False)
        except FileExistsError:
            raise ValueError("Replay in progress. Remove .replay.lock only after a stopped process") from None
    try:
        if path.is_file():
            existing = json.loads(path.read_bytes())
            if not isinstance(existing, dict) or any(existing.get(k) != v for k, v in manifest.items()):
                raise ValueError("Changed requests or service. Use a new output directory")
        else:
            if folder.exists() and any(p.name != ".replay.lock" for p in folder.iterdir()):
                raise ValueError("Nonempty output directory without a manifest")
            if execute:
                write_json(path, manifest)
        yield
    finally:
        if execute:
            lock.unlink()


def dispatch[T](operation: Callable[[T], Any], jobs: Iterable[T], workers: int) -> None:
    """Keep only one batch of image payloads in memory, including on Python 3.13."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for job in jobs:
            pending.append(pool.submit(operation, job))
            if len(pending) >= workers:
                pending.popleft().result()
        for future in pending:
            future.result()
