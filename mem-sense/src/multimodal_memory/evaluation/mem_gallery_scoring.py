"""Mem-Gallery image-finding questions score by image ID, not by the open-ended rubric.

A VS question ("find the image that ...") has a ground truth such as ``D3:IMG_001`` or
``D5:IMG_002, D5:IMG_003``. Every method sees the same IDs next to the history images, so
the only fair check is whether the answer names exactly the required image IDs. Listing an
extra image (even a plausible one) is wrong; answering with a description alone is wrong
because the ID is the answer. Other question types keep the dataset's rubric scoring.
"""

import re

IMAGE_ID = re.compile(r"D\d+\s*:\s*IMG_\d+", re.IGNORECASE)


def image_ids(text: object) -> frozenset[str]:
    """Return the normalized image IDs written in ``text``."""
    return frozenset(
        match.group(0).replace(" ", "").upper() for match in IMAGE_ID.finditer(str(text))
    )


def vs_correct(prediction: object, answer: object) -> float:
    """1.0 when the prediction names exactly the ground-truth image IDs, else 0.0."""
    gold = image_ids(answer)
    return float(bool(gold) and image_ids(prediction) == gold)
