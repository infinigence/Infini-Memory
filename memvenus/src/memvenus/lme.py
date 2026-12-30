'''LongMemEval adapter: one question is one conversation, user turns only.

LongMemEval_S gives every question its own history of about 48 sessions between a user and an assistant.
The store is built per question from the user turns: the evidence of the multi-session, knowledge-update
and temporal-reasoning questions is in them (has_answer). The assistant turns are not shown to the
extractor, as in LightMem with messages_use=user_only. The prompts are the LoCoMo ones with the speakers
User and Assistant; none of them was changed for LongMemEval.

  load_lme(path, ids)                 -> [LmeConversation], one QA each, evidence = user turns with has_answer
  LmeConversation.last_date           -> the question date (what now means for relative dates in the question)
  lme_prompt_with_view(prompt, view)  -> LightMem LongMemEval prompt with the notes after its memories
  conv_stats(conv)                    -> sessions, turns, characters, extraction windows (offline cost check)
'''
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime

from .locomo import QA, Conversation, Session, Turn

USER, ASSISTANT = 'User', 'Assistant'
TYPE_CODE = {'multi-session': 1, 'knowledge-update': 2, 'temporal-reasoning': 3}
_DATE = re.compile(r'([0-9]{4})/([0-9]{1,2})/([0-9]{1,2}) *[(][^)]*[)] *([0-9]{1,2}):([0-9]{2})')
NL = chr(10)
LME_BLOCK_HEADER = ('Memory notes (facts extracted from all sessions of this chat history and selected for this '
                    'question; quoted lines are original messages of the user):')
_MEMORIES_MARKER = 'Please answer the question based on the following memories:'


def parse_lme_datetime(raw: str) -> datetime:
    m = _DATE.match(str(raw).strip())
    if not m:
        raise ValueError('unrecognised LongMemEval date: ' + repr(raw))
    y, mo, d, h, mi = (int(x) for x in m.groups())
    return datetime(y, mo, d, h, mi)


@dataclass
class LmeConversation(Conversation):
    question_date: date | None = None
    session_ids: list[str] = field(default_factory=list)
    assistant_evidence: int = 0  # has_answer turns of the assistant, which the extractor never sees

    @property
    def last_date(self) -> date:
        # relative dates in the question (last week, two months ago) count back from the question date
        return self.question_date or Conversation.last_date.fget(self)


def load_lme_item(e: dict) -> LmeConversation:
    order = sorted(range(len(e['haystack_sessions'])),
                   key=lambda i: (parse_lme_datetime(e['haystack_dates'][i]), i))
    sessions, sids, evidence, lost = [], [], [], 0
    for i in order:
        k = len(sessions) + 1
        turns = []
        for m in e['haystack_sessions'][i]:
            text = (m.get('content') or '').strip()
            if m.get('role') != 'user':
                lost += int(bool(m.get('has_answer')))
            elif text:
                dia = 'D%d:%d' % (k, len(turns) + 1)
                turns.append(Turn(dia, USER, text))
                if m.get('has_answer'):
                    evidence.append(dia)
        if turns:
            sessions.append(Session(k, e['haystack_dates'][i], parse_lme_datetime(e['haystack_dates'][i]), turns))
            sids.append(str(e['haystack_session_ids'][i]))
    qa = QA(e['question_id'], 0, e['question'], str(e['answer']), TYPE_CODE.get(e['question_type'], 0),
            evidence, e['answer'])
    return LmeConversation(sample_id=e['question_id'], speaker_a=USER, speaker_b=ASSISTANT, sessions=sessions,
                           qa=[qa], question_date=parse_lme_datetime(e['question_date']).date(),
                           session_ids=sids, assistant_evidence=lost)


def load_lme(path: str, ids: list[str] | None = None) -> list[LmeConversation]:
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    by = {e['question_id']: e for e in data}
    if ids is None:
        ids = [e['question_id'] for e in data if e['question_type'] in TYPE_CODE]
    missing = [q for q in ids if q not in by]
    if missing:
        raise ValueError('unknown question ids: %s' % missing[:3])
    return [load_lme_item(by[q]) for q in ids]


def lme_prompt_with_view(prompt: str, view: str | None, header: str = LME_BLOCK_HEADER) -> str:
    # LightMem LongMemEval template: question line first, memories last; the notes go after the memories
    if view is None:
        return prompt
    if prompt.count(_MEMORIES_MARKER) != 1:
        raise ValueError('host prompt does not have the LightMem LongMemEval layout')
    return prompt.rstrip() + NL + NL + header + NL + NL + view


def conv_stats(conv: Conversation, max_chars: int = 2000, max_turns: int = 10) -> dict:
    from .writer import chunk_turns
    turns = [t for s in conv.sessions for t in s.turns]
    return {'sessions': len(conv.sessions), 'turns': len(turns), 'chars': sum(len(t.text) for t in turns),
            'max_turn_chars': max((len(t.text) for t in turns), default=0),
            'windows': sum(len(chunk_turns(s.turns, max_chars, max_turns)) for s in conv.sessions),
            'evidence': len(conv.qa[0].evidence)}
