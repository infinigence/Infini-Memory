"""Choose one integer low-difference straight seam from original RGB pixels."""
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field


class Boundary(BaseModel):
    """Record the fixed public-pixel decision without a semantic interpretation."""
    model_config = ConfigDict(frozen=True, extra='forbid')
    axis: Literal['x', 'y']
    edge: int = Field(ge=2)
    original: int = Field(ge=1)
    selected: int = Field(ge=1)
    first: int = Field(ge=1)
    last: int = Field(ge=1)
    original_difference: int = Field(ge=0)
    selected_difference: int = Field(ge=0)


def choose_boundary(image: Image.Image) -> Boundary:
    """Minimize exact adjacent-pixel L1 difference in the fixed central quarter."""
    width, height = image.size
    axis = 'x' if width >= height else 'y'
    edge = max(width, height)
    if edge < 2:
        raise ValueError('Two nonempty crops require a long edge of at least two')
    middle = edge // 2
    first, last = max(1, 3 * edge // 8), min(edge - 1, 5 * edge // 8)
    with image.convert('RGB') as rgb:
        pixels = np.asarray(rgb)
        energies: dict[int, int] = {}
        for start in range(first, last + 1, 32):
            stop = min(last + 1, start + 32)
            if axis == 'x':
                before = pixels[:, start - 1:stop - 1].astype(np.int16)
                after = pixels[:, start:stop].astype(np.int16)
                sums = np.abs(after - before).sum(axis=(0, 2), dtype=np.int64)
            else:
                before = pixels[start - 1:stop - 1].astype(np.int16)
                after = pixels[start:stop].astype(np.int16)
                sums = np.abs(after - before).sum(axis=(1, 2), dtype=np.int64)
            energies.update((start + index, int(value)) for index, value in enumerate(sums))
    selected = min(energies, key=lambda seam: (energies[seam], abs(seam - middle), seam))
    return Boundary(axis=axis, edge=edge, original=middle, selected=selected, first=first,
                    last=last, original_difference=energies[middle], selected_difference=energies[selected])


def rectangles(size: tuple[int, int], seam: int) -> tuple[tuple[int, int, int, int], ...]:
    """Cover the complete upright source exactly once with two nonempty rectangles."""
    width, height = size
    if not 0 < seam < max(width, height):
        raise ValueError('Seam must lie strictly inside the long edge')
    if width >= height:
        return ((0, 0, seam, height), (seam, 0, width, height))
    return ((0, 0, width, seam), (0, seam, width, height))
