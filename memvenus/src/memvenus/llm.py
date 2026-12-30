"""Minimal OpenAI-compatible chat client (standard library only).

- Every request is cached on disk under a hash of its endpoint and full body, so reruns
  are free and every model output can be audited later.
- Every call, cached or not, is appended to a usage log with its stage tag.
- API keys are read from the environment variable named in the config; they are never
  written to disk.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


class TruncatedOutput(LLMError):
    """The model stopped at max_tokens. `content` is the partial output (already logged and cached)."""

    def __init__(self, message: str, content: str):
        super().__init__(message)
        self.content = content


def salvage_partial_json(text: str, list_keys: tuple[str, ...]) -> dict[str, Any]:
    """Recover what is complete from a JSON object cut off mid-way.

    Walks the top-level object key by key; for the keys in `list_keys` (arrays of objects) it keeps
    every element that parses completely and stops at the first broken one. A complete object
    followed by filler (e.g. endless whitespace) is returned whole.
    """
    s = str(text or "").strip()
    m = re.match(r"```(?:json)?\s*", s)
    if m:
        s = s[m.end():]
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    out: dict[str, Any] = {}

    def skip(i: int, chars: str = " \t\r\n") -> int:
        while i < len(s) and s[i] in chars:
            i += 1
        return i

    i = s.find("{")
    if i >= 0:
        i += 1
        while True:
            i = skip(i, " \t\r\n,")
            if i >= len(s) or s[i] == "}":
                break
            try:
                key, i = dec.raw_decode(s, i)
            except json.JSONDecodeError:
                break
            i = skip(i)
            if i >= len(s) or s[i] != ":":
                break
            i = skip(i + 1)
            if key in list_keys and i < len(s) and s[i] == "[":
                items, i = [], i + 1
                while True:
                    i = skip(i, " \t\r\n,")
                    if i >= len(s) or s[i] == "]":
                        i += 1
                        break
                    try:
                        item, i = dec.raw_decode(s, i)
                    except json.JSONDecodeError:
                        i = len(s)
                        break
                    items.append(item)
                out[key] = items
                if i >= len(s):
                    break
            else:
                try:
                    out[key], i = dec.raw_decode(s, i)
                except json.JSONDecodeError:
                    break
    for k in list_keys:
        out.setdefault(k, [])
    return out


@dataclass
class EndpointConfig:
    name: str
    base_url: str
    model: str
    api_key_env: str
    temperature: float | None = 0.0
    top_p: float | None = None
    max_tokens: int | None = None
    max_tokens_field: str = "max_tokens"
    extra_body: dict[str, Any] = field(default_factory=dict)
    json_mode: bool = True
    timeout_seconds: float = 120.0
    max_retries: int = 4
    max_rate_limit_retries: int = 20
    rate_limit_base_seconds: float = 10.0
    max_concurrency: int = 4
    min_interval_seconds: float = 0.0

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> "EndpointConfig":
        data = dict(data)
        data.pop("name", None)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"[{name}] unknown config keys: {sorted(unknown)}")
        for required in ("base_url", "model", "api_key_env"):
            if not data.get(required):
                raise ValueError(f"[{name}] missing '{required}'")
        return cls(name=name, **data)

    def public_dict(self) -> dict[str, Any]:
        """Config as recorded in run manifests (contains no secrets)."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


def parse_json_text(text: str | None) -> Any:
    """Parse a JSON object from model output, tolerating code fences and stray prose."""
    if text is None or not str(text).strip():
        raise ValueError("empty response")
    s = str(text).strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", s, re.S)
    if m:
        s = m.group(1)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start != -1 and end > start:
            return json.loads(s[start:end + 1])
        raise


class ChatClient:
    def __init__(self, cfg: EndpointConfig, cache_dir: str | Path | None = None,
                 usage_path: str | Path | None = None, offline: bool = False,
                 secrets: dict[str, str] | None = None):
        self.cfg = cfg
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.usage_path = Path(usage_path) if usage_path else None
        self.offline = offline
        self._secrets = dict(secrets or {})  # fallback key source (e.g. a [secrets] table); never logged
        self._sem = threading.BoundedSemaphore(max(1, int(cfg.max_concurrency)))
        self._pace_lock = threading.Lock()
        self._next_start = 0.0
        self._cooldown_until = 0.0
        self.rate_limit_events = 0
        self._usage_lock = threading.Lock()

    # ----- request construction -------------------------------------------------
    def build_body(self, messages: list[dict[str, str]], want_json: bool,
                   max_tokens: int | None = None) -> dict[str, Any]:
        cfg = self.cfg
        body: dict[str, Any] = {"model": cfg.model, "messages": messages}
        if cfg.temperature is not None:
            body["temperature"] = cfg.temperature
        if cfg.top_p is not None:
            body["top_p"] = cfg.top_p
        if max_tokens or cfg.max_tokens:
            body[cfg.max_tokens_field] = int(max_tokens or cfg.max_tokens)
        if want_json and cfg.json_mode:
            body["response_format"] = {"type": "json_object"}
        body.update(cfg.extra_body or {})
        return body

    def request_key(self, body: dict[str, Any]) -> str:
        material = json.dumps({"base_url": self.cfg.base_url.rstrip("/"), "body": body},
                              sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    # ----- cache and usage log --------------------------------------------------
    def _cache_path(self, key: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if not self.cache_dir:
            return None
        p = self._cache_path(key)
        if not p.exists():
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    def _cache_put(self, key: str, record: dict[str, Any]) -> None:
        if not self.cache_dir:
            return
        p = self._cache_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False)
        os.replace(tmp, p)

    def _log(self, stage: str, record: dict[str, Any], cached: bool, meta: dict | None) -> None:
        if not self.usage_path:
            return
        usage = record.get("usage") or {}
        row = {
            "time": time.time(), "endpoint": self.cfg.name, "model": self.cfg.model,
            "stage": stage, "cached": cached, "finish_reason": record.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "key": record.get("key"), "meta": meta or {},
        }
        with self._usage_lock:
            self.usage_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.usage_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ----- transport ------------------------------------------------------------
    def _pace(self) -> None:
        # a 429 seen by any thread pauses every thread of this client (shared quota)
        while True:
            with self._pace_lock:
                pause = self._cooldown_until - time.monotonic()
            if pause <= 0:
                break
            time.sleep(min(pause, 5.0))
        interval = float(self.cfg.min_interval_seconds or 0)
        if interval <= 0:
            return
        with self._pace_lock:
            now = time.monotonic()
            wait = self._next_start - now
            self._next_start = max(now, self._next_start) + interval
        if wait > 0:
            time.sleep(wait)

    def _rate_limited(self, n: int, retry_after: str | None) -> None:
        """Back off after the n-th rate-limit response (shared cooldown, growing wait, jitter)."""
        try:
            wait = float(retry_after) if retry_after else 0.0
        except ValueError:
            wait = 0.0
        base = float(self.cfg.rate_limit_base_seconds)
        wait = max(wait, min(120.0, base * (2 ** min(n, 4)))) + random.uniform(0, base / 2)
        with self._pace_lock:
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + wait)
            self.rate_limit_events += 1
        if self.usage_path:
            with self._usage_lock:
                with open(self.usage_path.with_name("rate_limits.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps({"time": time.time(), "endpoint": self.cfg.name, "n": n,
                                        "wait_seconds": round(wait, 1)}) + "\n")

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        api_key = os.environ.get(self.cfg.api_key_env, "") or str(self._secrets.get(self.cfg.api_key_env) or "")
        if not api_key:
            raise LLMError(f"[{self.cfg.name}] {self.cfg.api_key_env} is not set (environment or secrets file)")
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_err = "unknown error"
        attempt = rate_hits = 0
        while True:
            self._pace()
            req = urllib.request.Request(url, data=data, method="POST", headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
            try:
                with self._sem:
                    with urllib.request.urlopen(req, timeout=float(self.cfg.timeout_seconds)) as resp:
                        return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:500]
                if e.code not in RETRY_STATUS:
                    raise LLMError(f"[{self.cfg.name}] HTTP {e.code}: {detail}") from None
                last_err = f"HTTP {e.code}: {detail}"
                if e.code == 429:  # rate limit: does not use up the ordinary retry budget
                    rate_hits += 1
                    if rate_hits > int(self.cfg.max_rate_limit_retries):
                        break
                    self._rate_limited(rate_hits, e.headers.get("Retry-After") if e.headers else None)
                    continue
            except (urllib.error.URLError, TimeoutError, ConnectionError,
                    http.client.HTTPException, json.JSONDecodeError) as e:
                last_err = f"{type(e).__name__}: {e}"
            attempt += 1
            if attempt > int(self.cfg.max_retries):
                break
            time.sleep(min(60.0, 2.0 ** attempt + random.random()))
        raise LLMError(f"[{self.cfg.name}] request failed after retries: {last_err}")

    # ----- public API -----------------------------------------------------------
    def complete(self, messages: list[dict[str, str]], *, stage: str, want_json: bool = False,
                 meta: dict | None = None, max_tokens: int | None = None) -> str:
        body = self.build_body(messages, want_json, max_tokens)
        key = self.request_key(body)
        rec = self._cache_get(key)
        if rec is not None:
            self._log(stage, rec, True, meta)
            if rec.get("finish_reason") == "length":
                raise TruncatedOutput(f"[{self.cfg.name}] output truncated (cached, stage={stage})",
                                      rec.get("content") or "")
            return rec["content"]
        if self.offline:
            raise LLMError(f"[{self.cfg.name}] offline mode and request not cached (stage={stage})")
        payload = self._post(body)
        try:
            choice = payload["choices"][0]
            content = choice["message"].get("content")
            finish = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise LLMError(f"[{self.cfg.name}] malformed response: {str(payload)[:300]}") from None
        rec = {
            "key": key, "content": content if isinstance(content, str) else "", "finish_reason": finish,
            "usage": payload.get("usage"), "response_model": payload.get("model"),
            "response_id": payload.get("id"), "time": time.time(),
            "base_url": self.cfg.base_url, "request": body,
        }
        if finish == "length":
            # Paid for and kept: logged in the usage store, cached so a rerun sees the same partial
            # output for free, and handed to the caller, which may salvage it.
            self._cache_put(key, rec)
            self._log(stage, rec, False, meta)
            raise TruncatedOutput(f"[{self.cfg.name}] output truncated (finish_reason=length, stage={stage})",
                                  rec["content"])
        if not isinstance(content, str) or not content.strip():
            self._log(stage, rec, False, meta)
            raise LLMError(f"[{self.cfg.name}] empty content (finish_reason={finish}, stage={stage})")
        self._cache_put(key, rec)
        self._log(stage, rec, False, meta)
        return content

    def complete_json(self, messages: list[dict[str, str]], *, stage: str,
                      validate: Callable[[Any], Any] | None = None, format_retries: int = 2,
                      meta: dict | None = None, max_tokens: int | None = None) -> Any:
        """Call the model, parse JSON and validate; on failure show the error and retry."""
        msgs = list(messages)
        last: Exception | None = None
        for _ in range(format_retries + 1):
            content = self.complete(msgs, stage=stage, want_json=True, meta=meta, max_tokens=max_tokens)
            try:
                obj = parse_json_text(content)
                return validate(obj) if validate is not None else obj
            except (ValueError, TypeError, KeyError) as e:  # JSONDecodeError is a ValueError
                last = e
                msgs = list(messages) + [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"That output was not valid: {e}. Return the corrected JSON only."},
                ]
        raise LLMError(f"[{self.cfg.name}] invalid output after {format_retries + 1} attempts (stage={stage}): {last}")


class FakeClient:
    """Scripted stand-in for ChatClient, for tests and dry runs.

    `responder(stage, messages)` returns a str or a JSON-serialisable object.
    """

    def __init__(self, responder: Callable[[str, list[dict[str, str]]], Any]):
        self.responder = responder
        self.calls: list[tuple[str, list[dict[str, str]]]] = []

    def complete(self, messages, *, stage, want_json=False, meta=None, max_tokens=None) -> str:
        self.calls.append((stage, messages))
        out = self.responder(stage, messages)
        if isinstance(out, TruncatedOutput):
            raise out
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)

    def complete_json(self, messages, *, stage, validate=None, format_retries=2, meta=None, max_tokens=None):
        obj = parse_json_text(self.complete(messages, stage=stage, want_json=True, meta=meta, max_tokens=max_tokens))
        return validate(obj) if validate is not None else obj
