"""Answer contexts, the LoCoMo judge, metrics and evidence coverage."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .locomo import CATEGORY_NAMES, QA, Conversation
from .prompts import ANSWER_TEMPLATE, fill

# The judge prompt is a byte-exact copy of the one used for the LightMem / Mem0 baselines
# (.lightmem_work/llm_judge.py, ACCURACY_PROMPT); the hash below is the one stored in their results.
JUDGE_PROMPT_SHA256 = "0ad06404dca415983f7c733af49e058f32d6d97ec3fa36dfed8e3ed1c72dd8d2"
JUDGE_PROMPT = Path(__file__).with_name("judge_prompt_locomo.txt").read_text(encoding="utf-8")
if hashlib.sha256(JUDGE_PROMPT.encode("utf-8")).hexdigest() != JUDGE_PROMPT_SHA256:
    raise RuntimeError("judge_prompt_locomo.txt differs from the baseline judge prompt")

MODES = ("memvenus", "full", "full+memvenus", "oracle", "host", "host+memvenus", "lightmem", "lightmem+memvenus",
         "lightmem_relaxed", "lightmem_relaxed+memvenus", "lightmem+plainfacts", "lightmem_full",
         # further memory systems as hosts: their own frozen answer prompt, the view inserted the same way
         "mem0", "mem0+memvenus",
         # plain RAG over the raw turns (tools/build_rag_prompts.py), in LightMem's template
         "rag", "rag+memvenus",
         # MemoryOS: its own system + user messages (tools/dump_memoryos_prompts.py)
         "memoryos", "memoryos+memvenus",
         # A-MEM: its run's answer prompt (LightMem's template over A-MEM notes), one system message
         # (tools/dump_amem_prompts.py)
         "amem", "amem+memvenus")
# modes whose host has its own answer prompt and request format
HOST_PROMPT_MODES = ("lightmem", "mem0", "rag", "memoryos", "amem")

# Sensitivity analysis only: LightMem's rule 8 caps answers at 5-6 words, which truncates list answers.
LIGHTMEM_RULE8 = "8. The answer should be less than 5-6 words."
LIGHTMEM_RULE8_RELAXED = ("8. Keep the answer concise. If the question asks for several items, list each of them, "
                          "separated by commas.")


def relax_lightmem_prompt(prompt: str) -> str:
    if prompt.count(LIGHTMEM_RULE8) != 1:
        raise ValueError("LightMem prompt does not contain rule 8 exactly once")
    return prompt.replace(LIGHTMEM_RULE8, LIGHTMEM_RULE8_RELAXED)

# ---- LightMem as the host: its own frozen prompt and request format, plus (optionally) the store view.
VIEW_BLOCK_HEADER = ("Cross-session memory view (built from all sessions of this conversation: matching entries are "
                       "gathered across sessions, counts are computed from the listed entries, and quoted lines are "
                       "the original dialogue):")
PLAIN_BLOCK_HEADER = ("Memory notes (facts extracted from all sessions of this conversation and selected for this "
                      "question; quoted lines are the original dialogue):")
_QUESTION_MARKER = "\n\nQuestion: "
# MemoryOS's user message ends with "the question is: {query}" and its answer instructions
MEMORYOS_QUESTION_MARKER = "\n\nthe question is: "


def lightmem_prompt_with_view(prompt: str, view: str | None, header: str = VIEW_BLOCK_HEADER,
                              marker: str = _QUESTION_MARKER) -> str:
    """Insert a side-channel view right before the host's 'Question:' line; everything else is untouched.

    LightMem's and Mem0's frozen answer templates both end with '

Question: {question}' (Mem0 followed by
    '

Answer:'), so one function serves both hosts; a template without that line is refused."""
    if view is None:
        return prompt
    i = prompt.rfind(marker)
    if i < 0:
        raise ValueError(f"host prompt has no {marker!r} line")
    return prompt[:i] + "\n\n" + header + "\n\n" + view + prompt[i:]


FULL_BLOCK_HEADER = ("Full conversation (every session in order, each with its date; the lines are the original "
                     "dialogue):")
_MEMORIES_MARKER = "Memories for user "


def lightmem_prompt_with_full(prompt: str, conversation: str) -> str:
    """Full-context baseline in LightMem's frame: the retrieved memories are replaced by the whole
    conversation; the instructions, the question line and the request format stay as they are.

    LightMem's frozen prompt is <instructions> "Memories for user A: ... Memories for user B: ..."
    "\\n\\nQuestion: <q>\\n\\nAnswer:".
    """
    i = prompt.find(_MEMORIES_MARKER)
    j = prompt.rfind(_QUESTION_MARKER)
    if i < 0 or j < i:
        raise ValueError("LightMem prompt does not have the 'Memories for user ...' / 'Question:' layout")
    return prompt[:i] + FULL_BLOCK_HEADER + "\n\n" + conversation + prompt[j:]


def answer_with_host_messages(client, system: str, user: str, meta: dict | None = None) -> str:
    """A host that answers with a system and a user message (MemoryOS's generate_system_response_with_meta)."""
    return client.complete([{"role": "system", "content": system}, {"role": "user", "content": user}],
                           stage="answer", meta=meta).strip()


def answer_with_host_prompt(client, prompt: str, meta: dict | None = None) -> str:
    """LightMem's answer request: the whole prompt as one system message (see its generate_answer_cache.py)."""
    return client.complete([{"role": "system", "content": prompt}], stage="answer", meta=meta).strip()


# ----------------------------------------------------------------------------- contexts
def _session_block(session, turns) -> list[str]:
    return [f"## Session {session.index} - {session.date_raw}"] + [f"[{t.dia_id}] {t.speaker}: {t.render()}" for t in turns]


def full_context(conv: Conversation) -> str:
    out: list[str] = []
    for s in conv.sessions:
        out += _session_block(s, s.turns)
    return "\n".join(out)


def oracle_context(conv: Conversation, qa: QA) -> str:
    by_session: dict[int, tuple[Any, list]] = {}
    for d in qa.evidence:
        if d in conv.turn_index:
            turn, sess = conv.turn_index[d]
            by_session.setdefault(sess.index, (sess, []))[1].append(turn)
    out: list[str] = []
    for _, (sess, turns) in sorted(by_session.items(), key=lambda kv: kv[1][0].dt):
        out += _session_block(sess, turns)
    return "\n".join(out) if out else "(no evidence turns)"


def build_context(mode: str, conv: Conversation, qa: QA, view: str | None = None, host: str | None = None) -> str:
    if mode not in MODES or mode.startswith(HOST_PROMPT_MODES):
        raise ValueError(f"build_context does not handle mode {mode!r}")
    blocks = []
    if mode.startswith("host"):
        blocks.append("## Retrieved memories\n" + (host or "(none)"))
    if mode.startswith("full"):
        blocks.append("## Full conversation\n" + full_context(conv))
    if mode == "oracle":
        blocks.append("## Relevant dialogue turns\n" + oracle_context(conv, qa))
    if mode.endswith("memvenus"):
        blocks.append("## Cross-session memory view\n" + (view or "(empty)"))
    return "\n\n".join(blocks)


def answer_question(client, conv: Conversation, qa: QA, context: str, meta: dict | None = None) -> str:
    prompt = fill(ANSWER_TEMPLATE, A=conv.speaker_a, B=conv.speaker_b, CONTEXT=context, QUESTION=qa.question)
    return client.complete([{"role": "user", "content": prompt}], stage="answer", meta=meta).strip()


# ----------------------------------------------------------------------------- judge
def judge_messages(question: str, gold: Any, generated: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": JUDGE_PROMPT.rstrip("\n")},
            {"role": "user", "content": json.dumps({"question": question, "gold_answer": gold,
                                                    "generated_answer": generated}, ensure_ascii=False)}]


def _judge_label(obj: Any) -> str:
    if not isinstance(obj, dict) or obj.get("label") not in ("CORRECT", "WRONG"):
        raise ValueError('expected {"label":"CORRECT"} or {"label":"WRONG"}')
    return obj["label"]


def judge_answer(client, question: str, gold: Any, generated: str, meta: dict | None = None) -> int:
    label = client.complete_json(judge_messages(question, gold, generated), stage="judge",
                                 validate=_judge_label, meta=meta)
    return 1 if label == "CORRECT" else 0


# ----------------------------------------------------------------------------- metrics
def heuristic_type(question: str, answer: str) -> str:
    """Rough question type from the wording and the gold answer (for reporting only)."""
    q = question.lower().strip()
    if q.startswith(("how many", "how much")) or "how many times" in q:
        return "count"
    if q.startswith(("when", "how long", "what year", "what month", "what date")):
        return "temporal"
    items = [t for t in re.split(r",|;|\band\b", str(answer)) if t.strip()]
    return "list" if len(items) >= 2 else "single"


_ITEM_STOP = set("the a an of to in on at for with and or her his their its is was are were has have had by from as "
                 "that this be been into about some".split())


def _item_tokens(s: str) -> list[str]:
    from .text import stem
    return [stem(w) for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _ITEM_STOP and len(w) > 2]


def item_recall(gold: str, pred: str) -> tuple[int, int]:
    """Gold list items whose content words mostly appear in the prediction (keyword heuristic)."""
    items = [p.strip(" .\"'") for p in re.split(r",|;|\band\b|/", str(gold)) if p.strip(" .\"'")]
    pt = set(_item_tokens(pred or ""))
    hits = 0
    for it in items:
        toks = _item_tokens(it)
        if not toks or sum(t in pt for t in toks) / len(toks) >= 0.5:
            hits += 1
    return hits, len(items)


def coverage(qa: QA, turns: set[str] | list[str]) -> float | None:
    if not qa.evidence:
        return None
    ts = set(turns)
    return sum(1 for d in qa.evidence if d in ts) / len(qa.evidence)


def summarize(rows: list[dict[str, Any]], value=lambda r: r["judge"]["correct"]) -> dict[str, Any]:
    """Mean of `value` (official F1 or judge correctness) overall, by category and by rough type."""
    def acc(sub: list[dict]) -> dict[str, Any]:
        n = len(sub)
        s = sum(value(r) for r in sub)
        return {"n": n, "sum": round(s, 6), "mean": round(s / n, 6) if n else None}

    out: dict[str, Any] = {"overall": acc(rows), "by_category": {}, "by_type": {}}
    by_cat, by_type = defaultdict(list), defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
        by_type[r["type_heuristic"]].append(r)
    for c in sorted(by_cat):
        out["by_category"][CATEGORY_NAMES.get(c, str(c))] = acc(by_cat[c])
    for t in ("list", "count", "single", "temporal"):
        if by_type.get(t):
            out["by_type"][t] = acc(by_type[t])
    lists = [r for r in rows if r["type_heuristic"] == "list" and r.get("item_recall")]
    if lists:
        out["list_item_recall"] = round(sum(r["item_recall"][0] / r["item_recall"][1] for r in lists) / len(lists), 4)
    for key in ("write_coverage", "select_coverage", "read_coverage"):
        vals = [r["memvenus"][key] for r in rows if r.get("memvenus") and r["memvenus"].get(key) is not None]
        if vals:
            out[key] = round(sum(vals) / len(vals), 4)
    return out


# ----------------------------------------------------------------------------- baselines
def load_lightmem_predictions(results_dir: str | Path) -> dict[str, dict[str, Any]]:
    """LightMem per-question results (results/sample_*.json) keyed like QA.key."""
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(Path(results_dir).glob("sample_*.json")):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        for r in d["results"]:
            out[f"{d['sample_id']}#{r['qa_index']}"] = {
                "question": r["question"], "prediction": r["prediction"],
                "baseline_judge_correct": (r.get("metrics") or {}).get("judge_correct"),
            }
    return out
