"""Image-finding questions require exactly the ground-truth image IDs."""

from multimodal_memory.evaluation.mem_gallery_scoring import image_ids, vs_correct


def test_single_id_with_surrounding_text() -> None:
    assert vs_correct("The image is D3:IMG_001.", "D3:IMG_001") == 1.0
    assert vs_correct("d3 : img_001", "D3:IMG_001") == 1.0


def test_multiple_ids_must_match_as_a_set() -> None:
    assert vs_correct("D5:IMG_002 and D5:IMG_003", "D5:IMG_002, D5:IMG_003") == 1.0
    assert vs_correct("D5:IMG_003, D5:IMG_002", "D5:IMG_002, D5:IMG_003") == 1.0


def test_extra_or_missing_ids_are_wrong() -> None:
    assert vs_correct("D3:IMG_001, D3:IMG_002", "D3:IMG_001") == 0.0
    assert vs_correct("D5:IMG_002", "D5:IMG_002, D5:IMG_003") == 0.0


def test_description_without_an_id_is_wrong() -> None:
    assert vs_correct("The photo with the white puppy on a chair", "D3:IMG_001") == 0.0
    assert vs_correct("", "D3:IMG_001") == 0.0


def test_a_missing_ground_truth_is_never_correct() -> None:
    assert vs_correct("D3:IMG_001", "") == 0.0
    assert image_ids("no ids here") == frozenset()
