"""Client for a local Kev server (github.com/jaredpalmer/kev; `python -m kev.serve`), standard library only.

Kev reads a state and typed questions about it and returns probabilities instead of text; the reader uses
yes/no ("noul") questions, one per entry. Like llm.py, every response is cached on disk under a hash of the
pinned model run and the full request body, so reruns are free and --offline works; every call, cached or not,
is logged with the server's input tokens and model time (in its own file, next to the model usage store).

The cache is one file per cache directory, one line {"k": key, "p": P(yes)} per request (a LoCoMo run asks
about a million questions; one file per request took ~4 KB each). The full request and response are kept for the
first SAMPLE_LIMIT requests only. Caches of runs before 2026-11-17 (one <key>.json per request) are still read,
and compact_legacy_cache converts them.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE_FILE = "probs.jsonl"
SAMPLE_FILE = "requests_sample.jsonl"
SAMPLE_LIMIT = 1000


class KevError(RuntimeError):
    pass


def request_key(run: str, body: dict) -> str:
    material = json.dumps({"run": run, "body": body}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def load_cache(path: Path) -> tuple[dict[str, float], bool]:
    """Probabilities by key (a later line wins) and whether the last line is unfinished. A line cut short by a
    killed run is skipped, so that request is asked again."""
    probs: dict[str, float] = {}
    line = ""
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    probs[row["k"]] = float(row["p"])
                except (ValueError, KeyError, TypeError):
                    continue
    return probs, bool(line) and not line.endswith("\n")


class KevClient:
    def __init__(self, url: str, run: str, cache_dir: str | Path, usage_path: str | Path | None = None,
                 offline: bool = False, workers: int = 16, timeout: float = 300, retries: int = 4,
                 sample_limit: int = SAMPLE_LIMIT):
        """`run` pins the checkpoint (e.g. jaredpalmer/kev-0.8b@<revision>); a server serving another one is refused."""
        if not run:
            raise KevError("a pinned Kev run is required (e.g. jaredpalmer/kev-0.8b@<revision>)")
        self.url = url.rstrip("/")
        self.run = run
        self.cache_dir = Path(cache_dir)
        self.usage_path = Path(usage_path) if usage_path else None
        self.offline = offline
        self.workers = workers
        self.timeout = timeout
        self.retries = retries
        self.sample_limit = sample_limit
        self._lock = threading.Lock()
        self._probs, self._torn_tail = load_cache(self.cache_dir / CACHE_FILE)
        self._n_samples = 0
        if (self.cache_dir / SAMPLE_FILE).exists():
            with open(self.cache_dir / SAMPLE_FILE, encoding="utf-8") as f:
                self._n_samples = sum(1 for _ in f)
        self.server: dict | None = None
        if not offline:
            self.server = self._models()
            if self.server.get("run") != run:
                raise KevError(f"the Kev server at {self.url} serves {self.server.get('run')!r}, not {run!r}")

    def _models(self) -> dict:
        try:
            with urllib.request.urlopen(self.url + "/v1/models", timeout=30) as r:
                return json.loads(r.read())["models"][0]
        except (urllib.error.URLError, OSError, KeyError, IndexError, ValueError) as e:
            raise KevError(f"no Kev server at {self.url}: {e}") from None

    def _key(self, body: dict) -> str:
        return request_key(self.run, body)

    def _cached(self, key: str) -> float | None:
        p = self._probs.get(key)
        if p is None:
            legacy = self.cache_dir / key[:2] / f"{key}.json"
            if legacy.exists():
                p = json.loads(legacy.read_text(encoding="utf-8"))["p"]
        return p

    def _store(self, key: str, p: float, body: dict, res: dict) -> None:
        # under the lock, so that the file's last line for a key is the value kept in memory
        with self._lock:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with open(self.cache_dir / CACHE_FILE, "a", encoding="utf-8") as f:
                f.write(("\n" if self._torn_tail else "")
                        + json.dumps({"k": key, "p": p}, separators=(",", ":")) + "\n")
            self._torn_tail = False
            self._probs[key] = p
            if self._n_samples < self.sample_limit:
                self._n_samples += 1
                with open(self.cache_dir / SAMPLE_FILE, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "run": self.run, "p": p, "request": body, "response": res},
                                       ensure_ascii=False) + "\n")

    def _log(self, row: dict) -> None:
        if self.usage_path is None:
            return
        with self._lock:
            self.usage_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.usage_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _post(self, body: dict) -> dict:
        data = json.dumps(body).encode("utf-8")
        last = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.url + "/v1/systemone", data=data,
                                             headers={"content-type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code == 422:  # bad or oversized input: retrying does not help
                    break
            except (urllib.error.URLError, OSError, ValueError) as e:
                last = f"{type(e).__name__}: {e}"
            time.sleep(min(30.0, 2.0 ** attempt))
        raise KevError(f"Kev request failed: {last}")

    def noul(self, state: str, question: str, meta: dict | None = None) -> float:
        """P(yes) for one yes/no question about one state."""
        body = {"model": "kev-latest", "state": state, "questions": {"q": {"type": "noul", "instructions": question}}}
        key = self._key(body)
        p = self._cached(key)
        if p is not None:
            self._log({"stage": "select_kev", "key": key, "cached": True, "time": time.time(), "meta": meta or {}})
            return p
        if self.offline:
            raise KevError("offline mode and Kev request not cached")
        res = self._post(body)
        p = float(res["answers"]["q"]["noul"])
        self._store(key, p, body, res)
        self._log({"stage": "select_kev", "key": key, "cached": False, "time": time.time(), "meta": meta or {},
                   "input_tokens": (res.get("usage") or {}).get("input_tokens"), "latency_ms": res.get("latency_ms")})
        return p

    def noul_many(self, states: list[str], question: str, meta: dict | None = None) -> list[float]:
        """P(yes) of the same question for each state, in order (requests sent concurrently; the server batches)."""
        if not states:
            return []
        with ThreadPoolExecutor(max_workers=max(1, min(self.workers, len(states)))) as ex:
            return list(ex.map(lambda s: self.noul(s, question, meta), states))


def compact_legacy_cache(src: str | Path, dst: str | Path, sample_limit: int = SAMPLE_LIMIT) -> dict:
    """Convert a one-file-per-request cache (src/<2 hex>/<key>.json, runs before 2026-11-17) into dst/CACHE_FILE,
    keys and probabilities unchanged, plus the full records of the sample_limit oldest requests as dst/SAMPLE_FILE.
    Every file's key is recomputed from its stored run and request. src is only read."""
    src, dst = Path(src), Path(dst)
    if (dst / CACHE_FILE).exists() or (dst / SAMPLE_FILE).exists():
        raise KevError(f"{dst} already has a cache")
    probs: dict[str, float] = {}
    written: list[tuple[float, Path]] = []
    runs: Counter = Counter()
    for path in src.glob("[0-9a-f][0-9a-f]/*.json"):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if not rec["key"] == path.stem == request_key(rec["run"], rec["request"]) or path.parent.name != path.stem[:2]:
            raise KevError(f"{path}: key does not match the stored run and request")
        if float(rec["p"]) != float(rec["response"]["answers"]["q"]["noul"]):
            raise KevError(f"{path}: stored probability differs from the response")
        probs[rec["key"]] = float(rec["p"])
        written.append((path.stat().st_mtime, path))
        runs[rec["run"]] += 1
    if not probs:
        raise KevError(f"no cached Kev requests under {src}")
    dst.mkdir(parents=True, exist_ok=True)
    tmp = dst / f"{CACHE_FILE}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for key in sorted(probs):
            f.write(json.dumps({"k": key, "p": probs[key]}, separators=(",", ":")) + "\n")
    os.replace(tmp, dst / CACHE_FILE)
    oldest = [p for _, p in sorted(written, key=lambda t: (t[0], t[1].name))[:sample_limit]]
    tmp = dst / f"{SAMPLE_FILE}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for path in oldest:
            f.write(json.dumps(json.loads(path.read_text(encoding="utf-8")), ensure_ascii=False) + "\n")
    os.replace(tmp, dst / SAMPLE_FILE)
    reloaded, torn = load_cache(dst / CACHE_FILE)
    if reloaded != probs or torn:
        raise KevError(f"{dst / CACHE_FILE} does not read back as written")
    return {"requests": len(probs), "runs": dict(runs), "samples": len(oldest),
            "bytes": (dst / CACHE_FILE).stat().st_size, "sample_bytes": (dst / SAMPLE_FILE).stat().st_size}
