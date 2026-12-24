"""Strict native media path resolution and flexible array normalization."""

from pathlib import Path
from typing import Any

from multimodal_memory.adapters.media import media_ref
from multimodal_memory.models import MediaRef


def as_list(value: Any) -> list[Any]:
    """Normalize native optional one-or-many fields."""
    if value is None or value == "":
        return []
    return value if isinstance(value, list) else [value]


def resolve_media(
    root: Path, value: str, source_id: str, *, relative_to: Path, caption: str = ""
) -> MediaRef:
    """Resolve only paths confined to this dataset release."""
    normalized = value.removeprefix("../image/")
    for candidate in (
        relative_to / value,
        root / value,
        root / "data/image" / normalized,
        root / "image" / normalized,
        root / "release_images" / value,
    ):
        path = candidate.resolve()
        if path.is_relative_to(root.resolve()) and path.is_file():
            return media_ref(path, source_id, caption)
    raise FileNotFoundError(f"Missing source image: {value}")
