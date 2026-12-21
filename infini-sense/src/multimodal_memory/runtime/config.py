"""TOML run settings; credentials come from environment variables."""

import subprocess
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    """Versioned strategies and bounded service budgets."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    embedding_model: str = "qwen3-vl-embedding"
    dimension: int = Field(default=2048, ge=1)
    model_namespace: str = "qwen3-vl-embedding-v1"
    root: Path = Field(default_factory=lambda: data_root())
    base_url: str = "https://cloud.infini-ai.com/maas/v1"
    reader_model: str = "deepseek-v4.1-flash-1017"
    judge_model: str = "deepseek-v4.1-flash-1017"
    mode: Literal["hybrid", "vector", "lexical"] = "hybrid"
    fusion: Literal["rrf"] = "rrf"
    strategy_version: str = "hybrid-v1"
    image_mode: Literal["image_text", "image"] = "image_text"
    vector_limit: int = Field(default=40, ge=1)
    lexical_limit: int = Field(default=40, ge=1)
    final_limit: int = Field(default=32, ge=1)
    rerank_enabled: bool = False
    rerank_model: str = Field(default="qwen3-vl-rerank", min_length=1)
    rerank_candidates: int = Field(default=80, ge=1, le=500)
    rerank_batch_size: int = Field(default=20, ge=1, le=100)
    rerank_concurrency: int = Field(default=4, ge=1, le=16)
    rrf_constant: int = Field(default=60, ge=1)
    vector_weight: float = Field(default=1, gt=0)
    lexical_weight: float = Field(default=1, gt=0)
    per_observation: int = Field(default=2, ge=1)
    chunk_characters: int = Field(default=2000, ge=100)
    image_text_characters: int = Field(default=1500, ge=0)
    max_characters: int = Field(default=24000, ge=100)
    max_tokens: int = Field(default=16000, ge=100)
    max_images: int = Field(default=8, ge=0)
    # Token allowance charged per delivered image against max_tokens. 2048 keeps
    # every earlier run reproducible; measured high-detail cost with the current
    # Reader is 450-950 tokens per image at image_max_edge 1536.
    image_token_estimate: int = Field(default=2048, ge=1)
    # Image slots base assembly leaves free for session image supplementation,
    # which returns early once max_images is reached. 0 keeps earlier behavior.
    supplement_image_slots: int = Field(default=0, ge=0, le=2)
    max_image_bytes: int = Field(default=2097152, ge=16384)
    image_max_edge: int = Field(default=1536, ge=64)
    image_bytes: int = Field(default=262144, ge=16384)
    workers: int = Field(default=16, ge=1, le=32)
    embedding_concurrency: int = Field(default=8, ge=1, le=16)
    reader_concurrency: int = Field(default=16, ge=1, le=32)
    judge_concurrency: int = Field(default=16, ge=1, le=32)
    timeout: float = Field(default=90, gt=0)
    attempts: int = Field(default=4, ge=1, le=10)
    max_completion_tokens: int = Field(default=4096, ge=32)
    reasoning_effort: str = "low"
    # Derived visual retrieval keys: "index" adds text units that point back to the
    # source image so it becomes word-searchable; "evidence" also delivers the key
    # text as evidence and exists only as the contrast that loses pixel detail.
    retrieval_keys: Literal["off", "index", "evidence"] = "off"
    retrieval_key_model: str = Field(default="deepseek-v4.1-flash-1017", min_length=1)
    retrieval_key_concurrency: int = Field(default=8, ge=1, le=16)
    retrieval_key_max_edge: int = Field(default=1024, ge=64)
    # Keys are transcription, not reasoning; "low" can spend the whole output
    # budget on hidden reasoning for text-dense images and return no JSON.
    retrieval_key_reasoning_effort: str = "none"
    # Reader prompt variant; "original" restores the prompt before temporal-v4.
    reader_prompt_variant: Literal[
        "original", "temporal-v1", "temporal-v2", "temporal-v3", "temporal-v4"
    ] = "temporal-v4"
    # Label each delivered history image with the observation ID it is attached to;
    # false restores the label used before binding (history image ID only).
    reader_image_binding: bool = True
    ocr_enabled: bool = False
    ocr_model: str = Field(default="deepseek-ocr-2", min_length=1)
    ocr_timeout: float = Field(default=30, gt=0, le=300)
    ocr_attempts: int = Field(default=2, ge=1, le=10)
    ocr_concurrency: int = Field(default=4, ge=1, le=16)
    ocr_failure_policy: Literal["error", "image_only"] = "image_only"
    ocr_max_completion_tokens: int = Field(default=2048, ge=32, le=16384)
    ocr_max_characters: int = Field(default=6000, ge=100, le=64000)
    subagent_enabled: bool = False
    subagent_model: str = Field(default="deepseek-v4.1-flash-1017", min_length=1)
    subagent_concurrency: int = Field(default=4, ge=1, le=16)
    subagent_batch_images: int = Field(default=4, ge=1, le=8)
    subagent_max_images: int = Field(default=32, ge=1, le=1024)
    subagent_max_calls: int = Field(default=16, ge=1, le=256)
    subagent_context_characters: int = Field(default=6000, ge=100, le=24000)
    subagent_context_tokens: int = Field(default=16000, ge=100, le=64000)
    subagent_max_image_bytes: int = Field(default=2097152, ge=16384)
    subagent_summary_characters: int = Field(default=1024, ge=32, le=8192)
    subagent_max_completion_tokens: int = Field(default=1024, ge=32, le=8192)
    analysis_max_characters: int = Field(default=4096, ge=100, le=24000)

    @model_validator(mode="after")
    def analysis_budget(self) -> "Settings":
        """Reserve derived text inside the existing final evidence envelope."""
        if (self.ocr_enabled or self.subagent_enabled) and (
            self.analysis_max_characters > min(self.max_characters, self.max_tokens) - 100
        ):
            raise ValueError("Analysis text must leave at least 100 original evidence characters/tokens")
        return self


def repository_root() -> Path:
    """Find the Git main worktree so temporary worktrees share durable data."""
    source = Path(__file__).resolve()
    for parent in source.parents:
        if (parent / ".git").exists():
            common = subprocess.check_output(
                ["git", "rev-parse", "--git-common-dir"], cwd=parent, text=True
            ).strip()
            return (parent / common).resolve().parent
    return Path.cwd()


def data_root() -> Path:
    """Default ignored local data directory."""
    return repository_root() / "data/multimodal_memory"


def load_settings(path: Path | None = None) -> Settings:
    """Read strict non-secret runtime TOML, with deterministic relative paths."""
    if path is None:
        return Settings()
    with path.open("rb") as handle:
        settings = Settings.model_validate(tomllib.load(handle))
    if not settings.root.is_absolute():
        settings = settings.model_copy(
            update={"root": repository_root() / settings.root}
        )
    return settings
