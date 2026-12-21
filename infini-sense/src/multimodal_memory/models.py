"""Validated public memory contracts, independent of datasets and SDKs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator


class Contract(BaseModel):
    """Immutable strict boundary."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class MediaRef(Contract):
    """Public source pixels and stable content identity."""

    id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)
    byte_size: int = Field(gt=0)
    mime: str
    caption: str = ""


class Observation(Contract):
    """One dated public turn; attachments retain their relationship."""

    corpus_id: str = Field(min_length=1)
    sample_id: str = Field(min_length=1)
    id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    timestamp: str = ""
    speaker: str = ""
    text: str = ""
    media: tuple[MediaRef, ...] = ()


class MemoryScope(Contract):
    """Mandatory sample isolation and optional history bounds."""

    corpus_id: str = Field(min_length=1)
    sample_id: str = Field(min_length=1)
    max_sequence: int | None = Field(default=None, ge=0)
    allowed_session_ids: tuple[str, ...] | None = None

    @model_validator(mode="after")
    def valid_sessions(self) -> MemoryScope:
        """Reject accidental empty/duplicate visibility sets."""
        if self.allowed_session_ids is not None and (
            not self.allowed_session_ids
            or len(set(self.allowed_session_ids)) != len(self.allowed_session_ids)
        ):
            raise ValueError("allowed sessions must be non-empty and unique")
        return self

    def allows(self, observation: Observation) -> bool:
        """Evaluate the same visibility rule in all channels."""
        return (
            observation.corpus_id == self.corpus_id
            and observation.sample_id == self.sample_id
            and (self.max_sequence is None or observation.sequence <= self.max_sequence)
            and (
                self.allowed_session_ids is None
                or observation.session_id in self.allowed_session_ids
            )
        )


class MemoryUnit(Contract):
    """One text slice or image/text pair, with its original observation.

    A ``retrieval_key`` unit holds derived text describing ``image``: it is
    embedded and BM25-indexed as text only, and a hit still delivers the
    original observation text and the original image, never the key.
    """

    id: str
    observation: Observation
    text: str = ""
    image: MediaRef | None = None
    kind: Literal["source", "retrieval_key"] = "source"

    @model_validator(mode="after")
    def key_has_image(self) -> MemoryUnit:
        """A retrieval key must point at the image it was derived from."""
        if self.kind == "retrieval_key" and (
            self.image is None or self.image not in self.observation.media
        ):
            raise ValueError("retrieval key must reference its source image")
        return self

    @model_serializer(mode="wrap")
    def _omit_default_kind(self, handler: Any) -> Any:
        """Keep source-unit serialization, and so published versions, unchanged."""
        data = handler(self)
        if isinstance(data, dict) and data.get("kind") == "source":
            data.pop("kind")
        return data


class EmbeddingInput(Contract):
    """Exactly one service input, optionally combining image and text."""

    text: str = ""
    image: MediaRef | None = None

    @model_validator(mode="after")
    def nonempty(self) -> EmbeddingInput:
        """Reject empty requests."""
        if not self.text.strip() and self.image is None:
            raise ValueError("embedding input is empty")
        return self


class MemoryQuery(Contract):
    """Public query; gold annotations cannot cross this boundary."""

    text: str = Field(min_length=1)
    scope: MemoryScope
    images: tuple[MediaRef, ...] = ()
    timestamp: str = ""
    options: dict[str, str] = Field(default_factory=dict)


class SearchHit(Contract):
    """A ranked candidate with explainable channel scores."""

    unit: MemoryUnit
    score: float
    channels: dict[str, dict[str, float]] = Field(default_factory=dict)


class Evidence(Contract):
    """Budgeted original records with source references."""

    text: str = ""
    images: tuple[MediaRef, ...] = ()
    citations: tuple[str, ...] = ()
    truncated: bool = False
    omitted_images: tuple[str, ...] = ()
    estimated_tokens: int = 0
    # Delivered history image ID -> ID of the observation it is attached to.
    image_sources: dict[str, str] = Field(default_factory=dict)
    # Contrast arm only (retrieval_keys = "evidence"): image ID -> derived key text.
    image_keys: dict[str, str] = Field(default_factory=dict)


class AnswerResult(Contract):
    """Prediction, reliability status and observable execution evidence."""

    status: Literal["ok", "insufficient_evidence", "service_error"] = "ok"
    text: str = ""
    citations: tuple[str, ...] = ()
    usage: dict[str, int] = Field(default_factory=dict)
    timing: dict[str, float] = Field(default_factory=dict)
    trace: dict[str, Any] = Field(default_factory=dict)
