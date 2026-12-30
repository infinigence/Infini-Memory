"""LoCoMo's official QA F1, reimplemented line by line from
snap-research/locomo task_eval/evaluation.py (sha256 8e3be5d57ff2ff9e..., git blob 8f597dd6...).

Only normalize_answer, f1_score, f1 and the per-category branch of eval_question_answering
are needed; the official module also imports bert_score/regex/numpy at import time, so it
is not imported directly. Like the original, tokens are stemmed with nltk's PorterStemmer
and articles are removed with the `regex` package (both ship with nltk).
"""
from __future__ import annotations

import string
from collections import Counter

try:
    import regex  # the official script uses the third-party `regex` module
    from nltk.stem import PorterStemmer
except ImportError as e:  # pragma: no cover - depends on the environment
    raise ImportError("the official LoCoMo F1 needs nltk (which also installs `regex`): pip install nltk") from e

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

OFFICIAL_SOURCE_SHA256 = "8e3be5d57ff2ff9ec5cd05939592f468c5f3f1fd95d13e431932bdf6bf0fd6fd"
ps = PorterStemmer()


def normalize_answer(s):
    s = s.replace(',', "")

    def remove_articles(text):
        return regex.sub(r'\b(a|an|the|and)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    prediction_tokens = [ps.stem(w) for w in normalize_answer(prediction).split()]
    ground_truth_tokens = [ps.stem(w) for w in normalize_answer(ground_truth).split()]
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def _mean(values):
    return float(_np.mean(values)) if _np is not None else sum(values) / len(values)


def f1(prediction, ground_truth):
    predictions = [p.strip() for p in prediction.split(',')]
    ground_truths = [g.strip() for g in ground_truth.split(',')]
    return _mean([max([f1_score(prediction, gt) for prediction in predictions]) for gt in ground_truths])


def official_score(prediction, answer, category):
    """Per-question score exactly as in eval_question_answering (metric='f1')."""
    if type(prediction) == list:  # noqa: E721  (mirrors the original type check)
        answer = answer
    else:
        answer = str(answer)
    if category == 3:
        answer = answer.split(';')[0].strip()
    output = prediction
    if category in [2, 3, 4]:
        return float(f1_score(output, answer))
    if category in [1]:
        return float(f1(output, answer))
    if category in [5]:
        return 1.0 if ('no information available' in output.lower() or 'not mentioned' in output.lower()) else 0.0
    raise ValueError(f"unknown LoCoMo category {category!r}")
