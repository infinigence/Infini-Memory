"""Official MemEye scoring: rotated MCQ letter match and open-ended judge bands.

Ported from MinghoKwok/MemEye commit 0358e70d (benchmark/evaluator.py, Apache-2.0).
"""

import re
import string

JUDGE_BANDS = (0, 0.25, 0.5, 0.75, 1)


def extract_choice(text: str, valid_keys: set[str]) -> str:
    """Return the selected option letter with the official precedence, or INVALID."""
    t = text.strip().upper()
    keys = {k.upper() for k in valid_keys} or set(string.ascii_uppercase)
    if t in keys:
        return t
    pattern = "|".join(re.escape(k) for k in sorted(keys))
    match = re.match(rf"^({pattern})[\.\)\:\s,]", t)
    if match:
        return match.group(1)
    # Kept verbatim: upstream lowercases this pattern after uppercasing t,
    # so it never matches and step 4 decides; changing it would change scores.
    match = re.search(rf"(?:answer|choice)\s*(?:is|:)\s*({pattern})\b", t)
    if match:
        return match.group(1)
    match = re.search(rf"\b({pattern})\b", t)
    return match.group(1) if match else "INVALID"


def judge_effective(raw: float) -> float:
    """Official coercion: below 0.25 is 0, below 0.75 is 0.5, otherwise 1."""
    return 0.0 if raw < 0.25 else 0.5 if raw < 0.75 else 1.0
