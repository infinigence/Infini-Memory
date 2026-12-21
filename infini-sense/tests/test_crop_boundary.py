"""Check exact arithmetic, fixed tie order, orientation and complete source coverage."""
import numpy as np
from PIL import Image
import pytest

from multimodal_memory.crop_boundary import choose_boundary, rectangles


@pytest.mark.parametrize('size', [(16, 8), (8, 16), (9, 9), (2, 1), (1, 2)])
def test_uniform_source_keeps_middle(size: tuple[int, int]) -> None:
    with Image.new('RGB', size, (255, 0, 127)) as image:
        result = choose_boundary(image)
    assert result.selected == max(size) // 2
    assert result.original_difference == result.selected_difference == 0


@pytest.mark.parametrize('transpose', [False, True])
def test_exact_integer_energy_and_nearest_tie(transpose: bool) -> None:
    # Central middle seam is a contrast transition; equal minima bracket it.
    pixels = np.zeros((8, 16, 3), dtype=np.uint8)
    pixels[:, 8:] = 255
    if transpose:
        pixels = pixels.transpose(1, 0, 2)
    with Image.fromarray(pixels) as image:
        result = choose_boundary(image)
        untouched = np.asarray(image).copy()
        energies = {}
        for seam in range(result.first, result.last + 1):
            before = untouched[:, seam - 1] if not transpose else untouched[seam - 1]
            after = untouched[:, seam] if not transpose else untouched[seam]
            energies[seam] = sum(abs(int(a) - int(b)) for a, b in zip(before.flat, after.flat))
        assert result.selected == min(energies, key=lambda s: (energies[s], abs(s - 8), s)) == 7
        assert result.original_difference == 8 * 3 * 255
        assert result.selected_difference == 0
        assert np.array_equal(np.asarray(image), untouched)


@pytest.mark.parametrize('size', [(16, 8), (8, 16), (9, 9)])
def test_rectangles_partition_every_source_pixel(size: tuple[int, int]) -> None:
    for seam in range(max(1, 3 * max(size) // 8), min(max(size) - 1, 5 * max(size) // 8) + 1):
        visits = np.zeros((size[1], size[0]), dtype=np.uint8)
        for x0, y0, x1, y1 in rectangles(size, seam):
            assert x1 > x0 and y1 > y0
            visits[y0:y1, x0:x1] += 1
        assert np.all(visits == 1)


def test_empty_partition_is_rejected() -> None:
    with Image.new('RGB', (1, 1)) as image:
        with pytest.raises(ValueError):
            choose_boundary(image)
    with pytest.raises(ValueError):
        rectangles((16, 8), 16)
