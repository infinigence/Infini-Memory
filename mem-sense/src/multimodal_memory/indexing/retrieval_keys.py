"""Derived visual retrieval keys: index-time text that never replaces the pixels.

A key names what a picture contains — printed text, people, objects and their
attributes — so the source image becomes findable by words. It is a retrieval
key only: evidence delivery keeps the original image, and `retrieval_keys =
"evidence"` exists solely as the contrast that delivers the key text instead.
"""

import hashlib
import json
import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import RLock
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from multimodal_memory.adapters.media import encode_media
from multimodal_memory.models import MediaRef
from multimodal_memory.runtime.config import Settings
from multimodal_memory.runtime.retry import ServiceError

LOGGER = logging.getLogger("multimodal_memory")
KEY_CHARACTERS = 800

KEY_PROMPT = (
    "Describe this image only as a search index. Report in plain prose, under "
    "400 characters: every readable word and number (chat titles, message text, "
    "labels, dashboard numbers, prices, signs); the names of people, characters, "
    "brands or products that appear; the main objects with their color, count "
    "and position; and the scene type. Do not interpret, guess, or explain. "
    'Return JSON {"key": "the description"}.'
)


class KeyExtractor(Protocol):
    """Provider-independent visual key extraction with stable identity."""

    identity: str

    def extract(self, images: Sequence[MediaRef]) -> list[str]:
        """Return one bounded key per image, in input order."""
        ...


class CachedKeyStore:
    """Append-only key cache keyed by image content and extractor identity."""

    def __init__(self, directory: Path, identity: str) -> None:
        self.path = directory / f"{hashlib.sha256(identity.encode()).hexdigest()[:16]}.jsonl"
        self.lock = RLock()
        self.entries: dict[str, str] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.entries[row["sha256"]] = row["key"]
        self.hits = self.misses = 0

    def get(self, digest: str) -> str | None:
        """Read one published key without touching the network."""
        with self.lock:
            return self.entries.get(digest)

    def put(self, digest: str, key: str) -> None:
        """Durably record a key before its vectors are published."""
        with self.lock:
            if digest in self.entries:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"sha256": digest, "key": key}) + "\n")
            self.entries[digest] = key


def key_identity(settings: Settings) -> str:
    """Everything that changes a key: model, prompt version and transmitted pixels."""
    return (
        f"{settings.retrieval_key_model}:v1:{settings.retrieval_key_reasoning_effort}:"
        f"{settings.retrieval_key_max_edge}:{settings.image_bytes}"
    )


def key_store(settings: Settings) -> CachedKeyStore:
    """Open the durable key cache for these settings without any model client."""
    return CachedKeyStore(settings.root / "retrieval_keys", key_identity(settings))


class RetrievalKeyExtractor:
    """Extract missing keys once per image content, bounded by model and concurrency."""

    def __init__(self, settings: Settings, client: "KeyClient") -> None:
        self.settings = settings
        self.client = client
        self.identity = key_identity(settings)
        self.store = key_store(settings)

    def extract(self, images: Sequence[MediaRef]) -> list[str]:
        """Return validated keys; only images missing from the cache reach the model."""
        missing = [image for image in images if self.store.get(image.sha256) is None]
        unique = {image.sha256: image for image in missing}
        self.store.misses += len(unique)
        self.store.hits += len(images) - len(missing)
        LOGGER.info("Retrieval keys: %d cached, %d to extract", len(images) - len(missing), len(unique))
        failures: list[BaseException] = []
        if unique:
            with ThreadPoolExecutor(max_workers=self.settings.retrieval_key_concurrency) as pool:
                futures = {pool.submit(self._one, image): image for image in unique.values()}
                for future in as_completed(futures):
                    # Keep every finished key, so a failed build resumes where it stopped.
                    try:
                        self.store.put(futures[future].sha256, future.result())
                    except Exception as exc:  # noqa: BLE001 - re-raised below
                        failures.append(exc)
        if failures:
            raise failures[0]
        return [self.store.get(image.sha256) or "" for image in images]

    def _one(self, image: MediaRef) -> str:
        """Send at most one bounded request per uncached image."""
        url = encode_media(
            image, self.settings.retrieval_key_max_edge, self.settings.image_bytes
        )[0]
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": KEY_PROMPT},
                {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
            ],
        }]
        parsed, _ = self.client.complete(
            messages, self.settings.retrieval_key_model, operation="key"
        )
        try:
            return _validated_key(parsed)
        except ServiceError:
            # One fresh request for a malformed key; a second failure stops the build.
            parsed, _ = self.client.complete(
                messages, self.settings.retrieval_key_model, operation="key"
            )
            return _validated_key(parsed)


class _ParsedKey(BaseModel):
    """Strict shape of one extractor response."""

    model_config = ConfigDict(strict=True, extra="forbid")
    key: str = Field(min_length=1)

    @field_validator("key")
    @classmethod
    def bounded(cls, value: str) -> str:
        """Normalize whitespace and cap a verbose key at a word boundary."""
        value = " ".join(value.split())
        if len(value) > KEY_CHARACTERS:
            cut = value.rfind(" ", 0, KEY_CHARACTERS)
            value = value[: cut if cut > KEY_CHARACTERS // 2 else KEY_CHARACTERS]
        if not value:
            raise ValueError("empty key")
        return value


def _validated_key(parsed: dict) -> str:
    """Validate the model's key or fail the image, never store an empty key."""
    try:
        return _ParsedKey.model_validate(parsed).key
    except Exception as exc:
        raise ServiceError(f"Invalid retrieval key: {exc}", retryable=True) from None


class KeyClient(Protocol):
    """The narrow completion surface the extractor needs."""

    def complete(
        self, messages: list, model: str, *, operation: str = "reader"
    ) -> tuple[dict, dict]:
        """Return a validated JSON object and usage."""
        ...
