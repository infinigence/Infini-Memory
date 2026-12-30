"""Command line for MemVenus (see README.md for the workflow).

Every command writes into <runs_dir>/<run-id>/ and never overwrites earlier results:
answers are appended and resumed by question key; scores are recomputed from answers;
each invocation leaves its own manifest.<command>.<timestamp>.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as _dt
import hashlib
import json
import re
import sys
import threading
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from .evaluate import (HOST_PROMPT_MODES, JUDGE_PROMPT_SHA256, VIEW_BLOCK_HEADER, MEMORYOS_QUESTION_MARKER, MODES,
                       PLAIN_BLOCK_HEADER, answer_question, answer_with_host_messages,
                       answer_with_host_prompt, build_context, coverage, full_context, heuristic_type, item_recall,
                       judge_answer, lightmem_prompt_with_full, lightmem_prompt_with_view, load_lightmem_predictions,
                       relax_lightmem_prompt, summarize)
from .llm import ChatClient, EndpointConfig, LLMError
from .locomo import load_locomo, sha256_file
from .prompts import READ_PROMPTS, READ_PROMPTS_KEV, WRITE_PROMPTS, WRITE_PROMPTS_COMPACT, prompt_hash
from .plainfacts import PlainFactReader, load_plain_facts
from .reader import CANDIDATE_DEFAULTS, READ_PROFILES, SELECTOR_DEFAULTS, ReadPath, entity_line, record_line
from .store import EntryStore
from .writer import WritePath

PKG = Path(__file__).resolve().parent
ENDPOINTS = ("builder", "answer", "answer_lightmem", "judge")
READER_KEYS = tuple(READ_PROFILES["v0"])
# Build settings by profile; "v0" is the build behind the v0 results. A compact extraction that does not
# loop stays under ~1,300 output tokens per window (v0: 99% under 2,553, i.e. ~1,700 in compact keys),
# so 2,000 halves the cost of a looping call (v0: 7.8% of calls, 21% of extraction output).
WRITE_PROFILES = {"v0": {"extract_format": "full", "align": True, "align_trigger": "lexical", "extract_max_tokens": 4000},
                  "compact": {"extract_format": "compact", "align": False, "align_trigger": "strict",
                              "extract_max_tokens": 2000}}


# ----------------------------------------------------------------------------- config and provenance
def load_config(path: str, runs_dir: str | None = None) -> dict[str, Any]:
    p = Path(path).resolve()
    if not p.exists():
        raise SystemExit(f"config not found: {p} (copy config.example.toml to config.toml)")
    with open(p, "rb") as f:
        raw = tomllib.load(f)
    base = p.parent
    data, paths = raw.get("data", {}), raw.get("paths", {})
    if "cache_dir" not in paths:
        paths = {**paths, "cache_dir": "cache"}
    secrets: dict[str, str] = {}
    if paths.get("secrets_file"):
        sp = Path(paths["secrets_file"])
        sp = sp if sp.is_absolute() else (base / sp).resolve()
        with open(sp, "rb") as f:
            sraw = tomllib.load(f)
        table = sraw.get("secrets") if isinstance(sraw.get("secrets"), dict) else {}
        secrets = {k: str(v) for k, v in {**sraw, **table}.items() if isinstance(v, str)}
    return {
        "path": p, "base": base, "raw": raw, "secrets": secrets,
        "secrets_file": paths.get("secrets_file"),
        "locomo": (base / data.get("locomo_path", "data/locomo10.json")).resolve(),
        "runs": Path(runs_dir).resolve() if runs_dir else (base / paths.get("runs_dir", "runs")).resolve(),
        # cache_dir = "" keeps the response cache inside each run directory (runs/<run-id>/cache)
        "cache": (base / paths["cache_dir"]).resolve() if paths.get("cache_dir", "cache") else None,
        "endpoints": {n: EndpointConfig.from_dict(n, raw[n]) for n in ENDPOINTS if n in raw},
        "writer": raw.get("writer", {}), "reader": raw.get("reader", {}),
    }


def _sha_files(files: list[Path]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def code_sha256() -> str:
    return _sha_files(sorted(PKG.glob("*.py")) + sorted(PKG.glob("*.txt")))


def prompts_sha256() -> str:
    return _sha_files([PKG / "prompts.py"])


def write_manifest(run_dir: Path, cfg: dict, args: argparse.Namespace, extra: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    now = _dt.datetime.now()
    manifest = {
        "created": now.isoformat(timespec="seconds"), "command": sys.argv,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"},
        "config_path": str(cfg["path"]), "secrets_file": cfg["secrets_file"],
        "code_sha256": code_sha256(), "prompts_sha256": prompts_sha256(),
        "write_prompts_sha256": prompt_hash(WRITE_PROMPTS), "read_prompts_sha256": prompt_hash(READ_PROMPTS),
        "judge_prompt_sha256": JUDGE_PROMPT_SHA256,
        "locomo_path": str(cfg["locomo"]), "locomo_sha256": sha256_file(cfg["locomo"]),
        "endpoints": {n: e.public_dict() for n, e in cfg["endpoints"].items()}, **extra,
    }
    stamp = now.strftime("%Y%m%d_%H%M%S")
    path, i = run_dir / f"manifest.{args.cmd}.{stamp}.json", 1
    while path.exists():
        path, i = run_dir / f"manifest.{args.cmd}.{stamp}_{i}.json", i + 1
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def make_client(cfg: dict, name: str, run_dir: Path, offline: bool) -> ChatClient:
    ep = cfg["endpoints"].get(name)
    if ep is None:
        raise SystemExit(f"the config has no [{name}] section")
    return ChatClient(ep, cache_dir=cfg["cache"] or run_dir / "cache", usage_path=run_dir / "usage.jsonl",
                      offline=offline, secrets=cfg["secrets"])


# ----------------------------------------------------------------------------- small helpers
def select_convs(convs: list, samples: str | None) -> list:
    if not samples:
        return convs
    want = [s.strip() for s in samples.split(",") if s.strip()]
    by = {c.sample_id: c for c in convs}
    missing = [s for s in want if s not in by]
    if missing:
        raise SystemExit(f"unknown sample ids: {missing}")
    return [by[s] for s in want]


def parse_categories(text: str | None) -> set[int] | None:
    return {int(c) for c in text.split(",") if c.strip()} if text else None


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    p = Path(path)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


class JsonlAppender:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def write(self, row: dict) -> None:
        with self.lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_pool(items: list, fn: Callable, workers: int, label: str, key: Callable) -> int:
    failed = 0
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(fn, it): it for it in items}
        for n, f in enumerate(cf.as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:  # keep going; failures are reported and can be resumed
                failed += 1
                print(f"[{label}] FAILED {key(futs[f])}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            if n % 20 == 0 or n == len(items):
                print(f"[{label}] {n}/{len(items)} done, {failed} failed, {time.time() - t0:.0f}s", flush=True)
    return failed


def _resolve(cfg: dict, path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (cfg["base"] / p).resolve()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve_read_settings(rcfg: dict, profile: str | None = None, overrides: list[str] | None = None) -> dict[str, Any]:
    """Reader settings: a profile from READ_PROFILES, then the config's [reader] keys (only when the
    profile also comes from the config: --read-profile takes the profile as it is), then
    --read-set key=value overrides. Also records the hash of the read prompts these settings use."""
    unknown = set(rcfg) - set(READER_KEYS) - {"profile", "batch_workers"}
    if unknown:
        raise SystemExit(f"[reader] has unknown keys: {sorted(unknown)}")
    from_config = profile is None
    profile = str(rcfg.get("profile", "v0")) if from_config else profile
    if profile not in READ_PROFILES:
        raise SystemExit(f"unknown read profile {profile!r}; one of {sorted(READ_PROFILES)}")
    settings = dict(READ_PROFILES[profile])
    if from_config:
        settings.update({k: rcfg[k] for k in READER_KEYS if k in rcfg})
    for kv in overrides or []:
        k, _, v = kv.partition("=")
        if k not in READER_KEYS:
            raise SystemExit(f"--read-set: unknown key {k!r}; one of {list(READER_KEYS)}")
        settings[k] = type(READ_PROFILES["v0"][k])(v)
    if settings["selector"] == "kev":
        names = READ_PROMPTS_KEV
    else:
        names = ("PARSE_SYSTEM", "SELECT_SYSTEM_COMPACT" if settings["verdict_format"] == "compact" else "SELECT_SYSTEM")
    if settings["group_mode"] == "model":
        names += ("GROUP_SYSTEM",)
    return {"profile": profile, **settings, "read_prompts_sha256": prompt_hash(names)}


def _check_settings(path: Path, settings: dict, old_defaults: dict | None = None) -> None:
    """A run keeps the settings it started with: write them once, refuse to continue with others."""
    if path.exists():
        old = {**(old_defaults or {}), **json.loads(path.read_text(encoding="utf-8"))}
        if old != settings:
            diff = {k: (old.get(k), settings.get(k)) for k in sorted(set(old) | set(settings)) if old.get(k) != settings.get(k)}
            raise SystemExit(f"{path.parent.name} was run with other settings {diff} (old, new); use a new --run-id")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------- build
def cmd_build(args, cfg) -> int:
    run_dir = cfg["runs"] / args.run_id
    convs = select_convs(load_locomo(cfg["locomo"]), args.samples)
    wcfg = cfg["writer"]
    prof = WRITE_PROFILES[args.write_profile]
    align = prof["align"] if args.align is None else args.align == "on"
    settings = {"align": align and not args.no_align, "k_records": int(wcfg.get("k_records", 6)),
                "k_entities": int(wcfg.get("k_entities", 6)),
                "chunk_chars": int(wcfg.get("chunk_chars", 2000)), "chunk_turns": int(wcfg.get("chunk_turns", 10)),
                "extract_max_tokens": int(wcfg.get("extract_max_tokens", prof["extract_max_tokens"])),
                "extract_format": prof["extract_format"], "align_trigger": prof["align_trigger"],
                "write_prompts_sha256": prompt_hash(WRITE_PROMPTS if prof["extract_format"] == "full"
                                                    else WRITE_PROMPTS_COMPACT),
                "builder_model": cfg["endpoints"]["builder"].model if "builder" in cfg["endpoints"] else None}
    # builds from before extract_format / align_trigger existed used the v0 values
    _check_settings(run_dir / "build_settings.json", settings, {"extract_format": "full", "align_trigger": "lexical"})
    client = make_client(cfg, "builder", run_dir, args.offline)
    write_manifest(run_dir, cfg, args, {"kind": "memvenus_build", "settings": settings,
                                         "samples": [c.sample_id for c in convs]})

    def one(conv) -> None:
        t0 = time.time()
        w = WritePath(client, conv, run_dir / "store" / conv.sample_id, align=settings["align"],
                         k_records=settings["k_records"], k_entities=settings["k_entities"],
                         chunk_chars=settings["chunk_chars"], chunk_turns=settings["chunk_turns"],
                         extract_max_tokens=settings["extract_max_tokens"],
                         extract_format=settings["extract_format"], align_trigger=settings["align_trigger"])
        led = w.build(limit_sessions=args.limit_sessions)
        print(f"[build] {conv.sample_id}: {len(led.sessions_done)}/{len(conv.sessions)} sessions, "
              f"{len(led.entities)} entities, {len(led.records)} records, {time.time() - t0:.0f}s", flush=True)

    return 1 if run_pool(convs, one, args.workers, "build", key=lambda c: c.sample_id) else 0


# ----------------------------------------------------------------------------- answer
def cmd_answer(args, cfg) -> int:
    run_dir = cfg["runs"] / args.run_id
    convs = select_convs(load_locomo(cfg["locomo"]), args.samples)
    cats = parse_categories(args.categories)
    questions = [qa for c in convs for qa in c.qa if cats is None or qa.category in cats]
    if args.keys:
        keys = {k.strip() for k in args.keys.split(",") if k.strip()}
        questions = [qa for qa in questions if qa.key in keys]
    if args.limit:
        questions = questions[: args.limit]
    by_id = {c.sample_id: c for c in convs}
    uses_view = args.mode.endswith("memvenus")
    uses_plain = args.mode.endswith("plainfacts")  # same-budget control: facts from the store build, flattened
    host_prompt_mode = args.mode.startswith(HOST_PROMPT_MODES)  # the host has its own answer prompt

    host: dict[str, dict] = {}
    if args.mode.startswith(("host", *HOST_PROMPT_MODES)):
        if not args.host_context:
            raise SystemExit("--host-context is required for host and memory-system modes")
        src = _resolve(cfg, args.host_context)
        host = {r["key"]: r for r in read_jsonl(src)}
        missing = [q.key for q in questions if q.key not in host]
        if missing:
            raise SystemExit(f"{len(missing)} questions have no host context in {src}, e.g. {missing[:3]}")
        bad = [q.key for q in questions if host[q.key].get("question", q.question).strip() != q.question.strip()]
        if bad:
            raise SystemExit(f"host context question text differs for {bad[:3]}")
        if host_prompt_mode:
            for q in questions:
                h = host[q.key]
                if "prompt" not in h or _sha(h["prompt"]) != h.get("prompt_sha256", _sha(h["prompt"])):
                    raise SystemExit(f"host prompt missing or corrupted for {q.key}")
                # a host with a system message of its own (MemoryOS): "prompt" is its user message
                if "system" in h and _sha(h["system"]) != h.get("system_sha256", _sha(h["system"])):
                    raise SystemExit(f"host system message corrupted for {q.key}")
                if args.mode.startswith("memoryos") != ("system" in h):
                    raise SystemExit(f"{q.key}: memoryos modes need host rows with a system message, other modes none")

    readers: dict[str, ReadPath] = {}
    store_turns: dict[str, set[str]] = {}
    read_settings = None
    kev_server = None
    if uses_view or uses_plain:
        if not args.memvenus_run:
            raise SystemExit("--memvenus-run is required for MemVenus and plainfacts modes")
        memvenus_root = (Path(args.memvenus_root).resolve() if args.memvenus_root else cfg["runs"]) / args.memvenus_run
        # views only: the model's read-side responses come from the cache (no API call); Kev is asked as usual
        builder = make_client(cfg, "builder", run_dir, args.offline or args.views_only)
        read_settings = resolve_read_settings(cfg["reader"], args.read_profile, args.read_set)
        cand_lists: dict[str, dict[str, list[str]]] = {}
        if read_settings["candidates"] == "similarity":
            cand_path = _resolve(cfg, read_settings["cand_file"])
            read_settings["cand_file_sha256"] = sha256_file(cand_path)
            for r in read_jsonl(cand_path):
                cand_lists.setdefault(r["sample_id"], {})[r["question"]] = r["ranked"]
            missing = [q.key for q in questions if q.question not in cand_lists.get(q.sample_id, {})]
            if missing:
                raise SystemExit(f"{len(missing)} questions have no candidate list in {cand_path}, e.g. {missing[:3]}")
        # runs from before the selector and candidate settings existed used the model as the selector, on the scope
        _check_settings(run_dir / "read_settings.json", read_settings, {**SELECTOR_DEFAULTS, **CANDIDATE_DEFAULTS})
        opts = {k: read_settings[k] for k in READER_KEYS}
        opts["batch_workers"] = int(cfg["reader"].get("batch_workers", 3))
        if read_settings["selector"] == "kev":
            from .kev import KevClient, KevError
            try:
                kev = KevClient(read_settings["kev_url"], read_settings["kev_run"],
                                cache_dir=(cfg["cache"] or run_dir / "cache") / "kev",
                                usage_path=run_dir / "usage_kev.jsonl", offline=args.offline or args.kev_offline)
            except KevError as e:
                raise SystemExit(str(e)) from None
            opts["kev_client"], kev_server = kev, kev.server
        for c in {q.sample_id: by_id[q.sample_id] for q in questions}.values():
            ops = memvenus_root / "store" / c.sample_id / "ops.jsonl"
            if not ops.exists():
                raise SystemExit(f"no entry store for {c.sample_id}: {ops}")
            led = EntryStore.load(ops, c.sample_id)
            if len(led.sessions_done) < len(c.sessions) and not args.allow_partial:
                raise SystemExit(f"entry store {c.sample_id} covers {len(led.sessions_done)}/{len(c.sessions)} sessions; "
                                 "finish the build or pass --allow-partial")
            if uses_plain:
                facts = load_plain_facts(memvenus_root, c, allow_partial=args.allow_partial)
                readers[c.sample_id] = PlainFactReader(builder, c, facts, **opts)
                store_turns[c.sample_id] = readers[c.sample_id].all_turns()
            else:
                readers[c.sample_id] = ReadPath(builder, c, led, **opts,
                                                    cand_lists=cand_lists.get(c.sample_id) if cand_lists else None)
                store_turns[c.sample_id] = led.all_turns()
    endpoint = "answer_lightmem" if host_prompt_mode else "answer"  # one system message, temperature 0
    if args.views_only and not (uses_view or uses_plain):
        raise SystemExit("--views-only needs a MemVenus or plainfacts mode")
    answerer = None if args.views_only else make_client(cfg, endpoint, run_dir, args.offline)
    out = JsonlAppender(run_dir / f"{'views' if args.views_only else 'answers'}.{args.mode.replace('+', '_')}.jsonl")
    done = {r["key"] for r in read_jsonl(out.path)}
    todo = [qa for qa in questions if qa.key not in done]
    write_manifest(run_dir, cfg, args, {"kind": "answer", "mode": args.mode, "answer_endpoint": endpoint,
                                         "n_questions": len(questions), "n_todo": len(todo),
                                         "read_settings": read_settings, "kev_server": kev_server,
                                         "views_only": args.views_only})
    print(f"[answer] mode={args.mode}: {len(questions)} questions, {len(questions) - len(todo)} already done, "
          f"{len(todo)} to do", flush=True)

    def one(qa) -> None:
        conv, t0, trace = by_id[qa.sample_id], time.time(), None
        if uses_view or uses_plain:
            trace = readers[qa.sample_id].augment(qa.question)
        view = trace["view"] if trace else None
        row = {"key": qa.key, "sample_id": qa.sample_id, "qa_index": qa.qa_index, "category": qa.category,
               "question": qa.question, "gold": qa.answer, "evidence": qa.evidence,
               "type_heuristic": heuristic_type(qa.question, qa.answer), "mode": args.mode}
        if args.views_only:
            pass  # the trace and its coverage only
        elif host_prompt_mode:
            base = host[qa.key]["prompt"]
            if args.mode.startswith("lightmem_relaxed"):
                base = relax_lightmem_prompt(base)
            if args.mode == "lightmem_full":  # full-context baseline: whole conversation instead of the memories
                prompt = lightmem_prompt_with_full(base, full_context(conv))
            else:
                # notes, not a store view with counts (no read settings: plain LightMem, nothing is inserted)
                flat = uses_plain or (read_settings is not None and read_settings["view_format"] == "flat")
                marker = MEMORYOS_QUESTION_MARKER if args.mode.startswith("memoryos") else "\n\nQuestion: "
                prompt = lightmem_prompt_with_view(base, view, PLAIN_BLOCK_HEADER if flat else VIEW_BLOCK_HEADER,
                                                   marker=marker)
            system = host[qa.key].get("system")
            row.update(host_prompt_sha256=_sha(base), prompt_sha256=_sha(prompt), context_chars=len(prompt))
            if system is not None:  # MemoryOS: its system message unchanged, the notes in its user message
                row.update(host_system_sha256=_sha(system), context_chars=len(system) + len(prompt))
                pred = answer_with_host_messages(answerer, system, prompt, meta={"key": qa.key, "mode": args.mode})
            else:
                pred = answer_with_host_prompt(answerer, prompt, meta={"key": qa.key, "mode": args.mode})
        else:
            ctx = build_context(args.mode, conv, qa, view=view, host=host.get(qa.key, {}).get("context"))
            row.update(context_chars=len(ctx))
            pred = answer_question(answerer, conv, qa, ctx, meta={"key": qa.key, "mode": args.mode})
        if not args.views_only:
            row["prediction"] = pred
        row["seconds"] = round(time.time() - t0, 2)
        if trace:
            cand = trace.pop("candidate_turns", None)
            if cand is not None:
                trace["candidate_coverage"] = coverage(qa, cand)
            trace["write_coverage"] = coverage(qa, store_turns[qa.sample_id])
            trace["read_coverage"] = coverage(qa, trace["view_turns"])
            trace["select_coverage"] = coverage(qa, trace["selected_turns"])
            row["memvenus"] = trace
        out.write(row)

    return 1 if run_pool(todo, one, args.workers, "answer", key=lambda q: q.key) else 0


# ----------------------------------------------------------------------------- scoring
def _answers_files(run_dir: Path, tags: list[str] | None) -> list[tuple[str, Path]]:
    files = sorted(run_dir.glob("answers.*.jsonl"))
    out = [(p.name[len("answers."): -len(".jsonl")], p) for p in files]
    return [(t, p) for t, p in out if not tags or t in tags]


def cmd_score(args, cfg) -> int:
    """Official LoCoMo F1 (no API calls): answers.<tag>.jsonl -> scores.<tag>.jsonl."""
    from . import locomo_f1  # needs nltk; imported here so the rest works without it

    run_dir = cfg["runs"] / args.run_id
    qa_by_key = {qa.key: qa for c in load_locomo(cfg["locomo"]) for qa in c.qa}
    files = _answers_files(run_dir, args.tags.split(",") if args.tags else None)
    if not files:
        raise SystemExit(f"no answers.*.jsonl in {run_dir}")
    metric_sha = _sha_files([PKG / "locomo_f1.py"])
    for tag, path in files:
        rows = read_jsonl(path)
        keys = [r["key"] for r in rows]
        if len(keys) != len(set(keys)):
            raise SystemExit(f"{path} has duplicate question keys")
        scored = []
        for r in rows:
            qa = qa_by_key[r["key"]]
            s = {"key": r["key"], "sample_id": r["sample_id"], "qa_index": r["qa_index"], "category": qa.category,
                 "type_heuristic": heuristic_type(qa.question, qa.answer), "gold": qa.answer,
                 "prediction": r["prediction"],
                 "f1": locomo_f1.official_score(r["prediction"], qa.answer_raw, qa.category)}
            if "lightmem_qa_index" in r:
                s["lightmem_qa_index"] = r["lightmem_qa_index"]
            if r.get("memvenus"):
                s["memvenus"] = {k: r["memvenus"].get(k) for k in ("write_coverage", "select_coverage", "read_coverage",
                                                               "scope_records")}
                s["memvenus"]["qtype"] = r["memvenus"]["parsed"]["qtype"]
            if qa.category == 1 or s["type_heuristic"] == "list":
                s["item_recall"] = list(item_recall(qa.answer, r["prediction"]))
            scored.append(s)
        write_jsonl(run_dir / f"scores.{tag}.jsonl", scored)
        summ = summarize(scored, value=lambda x: x["f1"])
        summ.update(metric="official LoCoMo F1 (task_eval/evaluation.py)",
                    official_source_sha256=locomo_f1.OFFICIAL_SOURCE_SHA256, metric_code_sha256=metric_sha,
                    answers_file=str(path), answers_sha256=sha256_file(path))
        (run_dir / f"scores.{tag}.summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1),
                                                            encoding="utf-8")
        o = summ["overall"]
        print(f"[score] {tag}: n={o['n']} official F1 = {o['mean'] * 100:.2f}", flush=True)
    return 0


def cmd_import_lightmem(args, cfg) -> int:
    """Copy LightMem's stored predictions into answers.lightmem_saved.jsonl (no API calls)."""
    run_dir = cfg["runs"] / args.run_id
    out = run_dir / "answers.lightmem_saved.jsonl"
    if out.exists():
        raise SystemExit(f"{out} already exists")
    preds = load_lightmem_predictions(_resolve(cfg, args.lightmem_dir))
    cats = parse_categories(args.categories)
    convs = select_convs(load_locomo(cfg["locomo"]), args.samples)
    # LightMem numbers questions within its own dataset copy, which drops category 5; where a category-5
    # question precedes others (conv-30) its qa_index is shifted, so questions are matched by their text.
    by_text: dict[tuple[str, str], list] = defaultdict(list)
    for c in convs:
        for qa in c.qa:
            by_text[(qa.sample_id, qa.question.strip())].append(qa)
    wanted = {c.sample_id for c in convs}
    rows, unmatched, remapped, used = [], [], [], set()
    for lkey, p in sorted(preds.items(), key=lambda kv: (kv[0].split("#")[0], int(kv[0].split("#")[1]))):
        sid, lidx = lkey.split("#")[0], int(lkey.split("#")[1])
        if sid not in wanted:
            continue
        cands = [q for q in by_text.get((sid, p["question"].strip()), []) if q.key not in used]
        same = [q for q in cands if q.qa_index == lidx]
        qa = same[0] if same else (cands[0] if len(cands) == 1 else None)
        if qa is None:
            unmatched.append(lkey)
            continue
        if cats is not None and qa.category not in cats:
            continue
        used.add(qa.key)
        if qa.qa_index != lidx:
            remapped.append(f"{lkey}->{qa.key}")
        rows.append({"key": qa.key, "sample_id": qa.sample_id, "qa_index": qa.qa_index, "lightmem_qa_index": lidx,
                     "category": qa.category, "question": qa.question, "gold": qa.answer, "evidence": qa.evidence,
                     "type_heuristic": heuristic_type(qa.question, qa.answer), "mode": "lightmem_saved",
                     "prediction": p["prediction"],
                     "baseline_judge": {"model": args.baseline_judge_model, "correct": p["baseline_judge_correct"]}})
    if unmatched:
        raise SystemExit(f"{len(unmatched)} LightMem rows match no LoCoMo question unambiguously, e.g. {unmatched[:3]}")
    rows.sort(key=lambda r: (r["sample_id"], r["qa_index"]))
    write_jsonl(out, rows)
    write_manifest(run_dir, cfg, args, {"kind": "import_lightmem", "n_rows": len(rows), "remapped": remapped,
                                         "source": str(_resolve(cfg, args.lightmem_dir))})
    print(f"[import-lightmem] {len(rows)} stored LightMem predictions -> {out}; "
          f"{len(remapped)} re-indexed by question text: {remapped}", flush=True)
    return 0


def cmd_judge(args, cfg) -> int:
    """Optional LLM judge (same prompt as the baselines); the main metric is the official F1."""
    run_dir = cfg["runs"] / args.run_id
    files = _answers_files(run_dir, args.tags.split(",") if args.tags else None)
    if not files:
        raise SystemExit(f"no answers.*.jsonl in {run_dir}")
    qa_by_key = {qa.key: qa for c in load_locomo(cfg["locomo"]) for qa in c.qa}
    judge = make_client(cfg, "judge", run_dir, args.offline)
    failed = 0
    for tag, src in files:
        rows = read_jsonl(src)
        out = JsonlAppender(run_dir / f"judged.{tag}.jsonl")
        done = {r["key"] for r in read_jsonl(out.path)}
        todo = [r for r in rows if r["key"] not in done]
        write_manifest(run_dir, cfg, args, {"kind": "judge", "source": str(src), "tag": tag, "n_todo": len(todo)})
        print(f"[judge] {tag}: {len(rows)} answers, {len(todo)} to judge", flush=True)

        def one(row: dict) -> None:
            qa = qa_by_key[row["key"]]
            correct = judge_answer(judge, qa.question, qa.answer_raw, row["prediction"],
                                   meta={"key": row["key"], "tag": tag})
            out.write({"key": row["key"], "category": row["category"], "type_heuristic": row["type_heuristic"],
                       "prediction": row["prediction"],
                       "judge": {"model": judge.cfg.model, "correct": correct, "prompt_sha256": JUDGE_PROMPT_SHA256}})

        failed += run_pool(todo, one, args.workers, "judge", key=lambda r: r["key"])
    return 1 if failed else 0


# ----------------------------------------------------------------------------- report
def _usage_summary(path: Path) -> dict[str, Any]:
    by_stage: dict[str, Counter] = defaultdict(Counter)
    for r in read_jsonl(path):
        c = by_stage[f"{r['endpoint']}:{r['stage']}"]
        c["calls"] += 1
        if r.get("cached"):
            c["cached"] += 1
            continue
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            c[k] += r.get(k) or 0
    return {k: dict(v) for k, v in sorted(by_stage.items())}


def cmd_report(args, cfg) -> int:
    cats = parse_categories(args.categories)
    results: dict[str, Any] = {}
    lines = ["| run / answers | n | official F1 | list | count | single | temporal | item recall | write cov | select cov | read cov | judge acc |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda d: f"{d['mean'] * 100:.2f}" if d and d.get("n") else "-"
    pct = lambda v: f"{v * 100:.1f}%" if isinstance(v, (int, float)) else "-"
    for run_id in args.run_ids:
        run_dir = cfg["runs"] / run_id
        for p in sorted(run_dir.glob("scores.*.jsonl")):
            tag = p.name[len("scores."): -len(".jsonl")]
            rows = [r for r in read_jsonl(p) if cats is None or r["category"] in cats]
            if not rows:
                continue
            s = summarize(rows, value=lambda x: x["f1"])
            judged = [r for r in read_jsonl(run_dir / f"judged.{tag}.jsonl") if cats is None or r["category"] in cats]
            j = summarize(judged) if judged else None
            if j:
                s["judge"] = j
            results[f"{run_id}/{tag}"] = s
            bt = s["by_type"]
            lines.append(f"| {run_id} / {tag} | {s['overall']['n']} | {f(s['overall'])} | {f(bt.get('list'))} | "
                         f"{f(bt.get('count'))} | {f(bt.get('single'))} | {f(bt.get('temporal'))} | "
                         f"{pct(s.get('list_item_recall'))} | {pct(s.get('write_coverage'))} | "
                         f"{pct(s.get('select_coverage'))} | {pct(s.get('read_coverage'))} | "
                         f"{pct(j['overall']['mean']) if j else '-'} |")
        results[f"{run_id}/usage"] = _usage_summary(run_dir / "usage.jsonl")
    print("\n".join(lines))
    if args.out:
        out = _resolve(cfg, args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"written {out.with_suffix('.md')} and {out.with_suffix('.json')}")
    return 0


# ----------------------------------------------------------------------------- compare
def _bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    import random
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def cmd_compare(args, cfg) -> int:
    """Paired comparison of official F1 between answer sets of one run (no API calls)."""
    run_dir = cfg["runs"] / args.run_id
    tags = args.tags.split(",")
    scores = {}
    for t in tags:
        p = run_dir / f"scores.{t}.jsonl"
        if not p.exists():
            raise SystemExit(f"missing {p}; run `score` first")
        scores[t] = {r["key"]: r for r in read_jsonl(p)}
    keys = sorted(set.intersection(*(set(v) for v in scores.values())))
    dev = set(args.dev_samples.split(",")) if args.dev_samples else set()
    subsets = {"all": keys}
    if dev:
        subsets["held-out (excl. " + ",".join(sorted(dev)) + ")"] = [k for k in keys if k.split("#")[0] not in dev]
        subsets["dev (" + ",".join(sorted(dev)) + ")"] = [k for k in keys if k.split("#")[0] in dev]
    base = tags[0]
    out = [f"# Official LoCoMo F1 comparison ({args.run_id})", "",
           f"Answer sets: {', '.join(tags)}. Paired over {len(keys)} questions; differences are against {base}.", ""]
    for name, ks in subsets.items():
        if not ks:
            continue
        out += [f"## {name}: n={len(ks)}", "",
                "| answers | F1 | diff vs " + base + " | 95% CI (paired bootstrap) | better / worse / same |",
                "|---|---|---|---|---|"]
        for t in tags:
            m = sum(scores[t][k]["f1"] for k in ks) / len(ks)
            if t == base:
                out.append(f"| {t} | {m * 100:.2f} | - | - | - |")
                continue
            d = [scores[t][k]["f1"] - scores[base][k]["f1"] for k in ks]
            lo, hi = _bootstrap_ci(d)
            better = sum(x > 1e-9 for x in d)
            worse = sum(x < -1e-9 for x in d)
            out.append(f"| {t} | {m * 100:.2f} | {sum(d) / len(d) * 100:+.2f} | [{lo * 100:+.2f}, {hi * 100:+.2f}] | "
                       f"{better} / {worse} / {len(d) - better - worse} |")
        out.append("")
    out += ["## By rough question type (all questions)", "", "| type | n | " + " | ".join(tags) + " |",
            "|---|---|" + "---|" * len(tags)]
    by_type = defaultdict(list)
    for k in keys:
        by_type[scores[base][k]["type_heuristic"]].append(k)
    for ty in ("list", "count", "single", "temporal"):
        ks = by_type.get(ty, [])
        if ks:
            out.append(f"| {ty} | {len(ks)} | " + " | ".join(
                f"{sum(scores[t][k]['f1'] for k in ks) / len(ks) * 100:.2f}" for t in tags) + " |")
    out += ["", "## Answer length (words, mean)", "", "| " + " | ".join(tags) + " |", "|" + "---|" * len(tags),
            "| " + " | ".join(f"{sum(len(str(scores[t][k]['prediction']).split()) for k in keys) / len(keys):.1f}"
                              for t in tags) + " |", ""]
    for t in [t for t in tags if any(scores[t][k].get("memvenus") for k in keys)]:
        rows = [scores[t][k]["memvenus"] for k in keys if scores[t][k].get("memvenus")]
        cov = {c: [r[c] for r in rows if r.get(c) is not None]
               for c in ("write_coverage", "select_coverage", "read_coverage")}
        out += [f"## EntryStore trace for {t}", "",
                "Evidence-turn coverage (share of gold evidence turns): " + ", ".join(
                    f"{c.replace('_coverage', '')} {sum(v) / len(v) * 100:.1f}%" for c, v in cov.items() if v),
                "", "| parsed qtype | n | " + " | ".join(tags) + " |", "|---|---|" + "---|" * len(tags)]
        by_q = defaultdict(list)
        for k in keys:
            if scores[t][k].get("memvenus"):
                by_q[scores[t][k]["memvenus"].get("qtype")].append(k)
        for q, ks in sorted(by_q.items(), key=lambda kv: -len(kv[1])):
            out.append(f"| {q} | {len(ks)} | " + " | ".join(
                f"{sum(scores[x][k]['f1'] for k in ks) / len(ks) * 100:.2f}" for x in tags) + " |")
        out.append("")
    text = "\n".join(out)
    print(text)
    if args.out:
        o = _resolve(cfg, args.out)
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(text + "\n", encoding="utf-8")
        print(f"written {o}")
    return 0


# ----------------------------------------------------------------------------- inspect / stats
def _load_store(cfg: dict, memvenus_run: str, sample: str) -> EntryStore:
    ops = cfg["runs"] / memvenus_run / "store" / sample / "ops.jsonl"
    if not ops.exists():
        raise SystemExit(f"no entry store: {ops}")
    return EntryStore.load(ops, sample)


def cmd_inspect(args, cfg) -> int:
    led = _load_store(cfg, args.memvenus_run, args.sample)
    conv = next(c for c in load_locomo(cfg["locomo"]) if c.sample_id == args.sample) if args.quotes else None
    pat = re.compile(args.grep, re.I) if args.grep else None
    for item in list(led.entities.values()) + list(led.records.values()):
        line = entity_line(item) if item["id"].startswith("N") else record_line(item)
        if pat and not pat.search(line):
            continue
        print(line)
        if conv:
            for m in item["mentions"]:
                for t in m["turns"]:
                    if t in conv.turn_index:
                        turn, _ = conv.turn_index[t]
                        print(f"      {t} {turn.speaker}: {turn.render()[:200]}")
    return 0


def cmd_stats(args, cfg) -> int:
    root = cfg["runs"] / args.memvenus_run / "store"
    if not root.exists():
        raise SystemExit(f"no entry stores under {root}")
    total = Counter()
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        led = EntryStore.load(d / "ops.jsonl", d.name)
        rec_dec, ent_dec, cov = Counter(), Counter(), Counter()
        for st in led.sessions_done.values():
            rec_dec.update(st.get("record_decisions", {}))
            ent_dec.update(st.get("entity_decisions", {}))
            cov["turns"] += st.get("turns", 0)
            cov["covered"] += st.get("turns_covered", 0)
        kinds = Counter(r["kind"] for r in led.records.values())
        print(f"{d.name}: sessions {len(led.sessions_done)}, entities {len(led.entities)}, records {len(led.records)} "
              f"{dict(kinds)}; record decisions {dict(rec_dec)}; entity decisions {dict(ent_dec)}; "
              f"turns cited {cov['covered']}/{cov['turns']}")
        total.update({"entities": len(led.entities), "records": len(led.records),
                      **{f"rec_{k}": v for k, v in rec_dec.items()}})
    print(f"total: {dict(total)}")
    return 0


# ----------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="run.py", description="MemVenus: decide late for cross-session questions over long-term conversational memory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--config", default="config.toml")
        p.add_argument("--runs-dir", help="override paths.runs_dir (e.g. a diagnostics directory)")
        p.add_argument("--offline", action="store_true", help="use cached responses only; never call an API")
        return p

    b = common(sub.add_parser("build", help="build entry stores (write path)"))
    b.add_argument("--run-id", required=True)
    b.add_argument("--samples", help="comma-separated sample ids, default all 10")
    b.add_argument("--limit-sessions", type=int, help="only the first N sessions of each conversation (smoke tests)")
    b.add_argument("--no-align", action="store_true", help="ablation: every extracted item becomes a new entry")
    b.add_argument("--write-profile", choices=sorted(WRITE_PROFILES), default="v0",
                   help="v0: full extraction keys, alignment on; compact: short keys, no model dates, alignment off")
    b.add_argument("--align", choices=("on", "off"), help="override the profile's alignment switch")
    b.add_argument("--workers", type=int, default=10)

    a = common(sub.add_parser("answer", help="answer questions in one context mode"))
    a.add_argument("--run-id", required=True)
    a.add_argument("--mode", choices=MODES, required=True)
    a.add_argument("--memvenus-run", help="run id whose entry store to read (MemVenus modes)")
    a.add_argument("--memvenus-root", help="directory holding --memvenus-run if it is not under runs_dir")
    a.add_argument("--host-context", help="JSONL from a host system: {key, question, context} or, for lightmem "
                                          "modes, {key, question, prompt, prompt_sha256}")
    a.add_argument("--samples")
    a.add_argument("--categories", default="1", help="LoCoMo categories, default 1 (multi-hop)")
    a.add_argument("--keys", help="only these question keys, e.g. conv-50#3,conv-50#5")
    a.add_argument("--limit", type=int)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--allow-partial", action="store_true", help="allow entry stores that do not cover every session")
    a.add_argument("--read-profile", choices=sorted(READ_PROFILES),
                   help="reader settings (default: [reader] profile in the config, else v0); given here, the "
                        "profile is used as it is, without the config's [reader] keys")
    a.add_argument("--read-set", action="append", metavar="KEY=VALUE", help="override one reader setting")
    a.add_argument("--kev-offline", action="store_true",
                   help="Kev selector: cached Kev responses only, no Kev server (model calls are made as usual)")
    a.add_argument("--views-only", action="store_true",
                   help="read side only: write views.<mode>.jsonl (traces and evidence coverage), no answer; the "
                        "model's read-side responses must be cached (no API call), Kev is asked as usual")

    sc = common(sub.add_parser("score", help="official LoCoMo F1 for answers files (no API calls)"))
    sc.add_argument("--run-id", required=True)
    sc.add_argument("--tags", help="comma-separated answers tags, default all")

    il = common(sub.add_parser("import-lightmem", help="copy LightMem's stored predictions (no API calls)"))
    il.add_argument("--run-id", required=True)
    il.add_argument("--lightmem-dir", required=True, help="LightMem run directory holding its stored results")
    il.add_argument("--samples")
    il.add_argument("--categories", default="1")
    il.add_argument("--baseline-judge-model", default="qwen-plus-2025-12-01")

    j = common(sub.add_parser("judge", help="optional LLM judge with the baselines' prompt"))
    j.add_argument("--run-id", required=True)
    j.add_argument("--tags", help="comma-separated answers tags, default all")
    j.add_argument("--workers", type=int, default=8)

    r = common(sub.add_parser("report", help="F1 (and judge) tables over runs"))
    r.add_argument("run_ids", nargs="+")
    r.add_argument("--categories")
    r.add_argument("--out", help="write <out>.md and <out>.json")

    cp = common(sub.add_parser("compare", help="paired F1 comparison between answer sets (no API calls)"))
    cp.add_argument("--run-id", required=True)
    cp.add_argument("--tags", required=True, help="comma-separated answers tags; the first is the reference")
    cp.add_argument("--dev-samples", help="conversations used during development, reported separately")
    cp.add_argument("--out", help="write the markdown table to this file")

    i = common(sub.add_parser("inspect", help="print an entry store"))
    i.add_argument("--memvenus-run", required=True)
    i.add_argument("--sample", required=True)
    i.add_argument("--grep", help="regex filter on entry lines")
    i.add_argument("--quotes", action="store_true", help="also print the cited dialogue turns")

    s = common(sub.add_parser("stats", help="entry store size and alignment decisions"))
    s.add_argument("--memvenus-run", required=True)

    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.runs_dir)
    handlers = {"build": cmd_build, "answer": cmd_answer, "score": cmd_score, "import-lightmem": cmd_import_lightmem,
                "judge": cmd_judge, "report": cmd_report, "compare": cmd_compare, "inspect": cmd_inspect,
                "stats": cmd_stats}
    try:
        return handlers[args.cmd](args, cfg) or 0
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
