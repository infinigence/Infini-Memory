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
    # Reader image detail for session-supplement images; base assembly images
    # are always high. "low" keeps earlier behavior.
    supplement_detail: Literal["low", "high"] = "low"
    # Visual curator subagent: it only chooses which candidate images to deliver
    # (and which region to enlarge); its text never reaches the reader.
    curator_enabled: bool = False
    curator_model: str = Field(default="deepseek-v4.1-flash-1017", min_length=1)
    # One request over the whole pool: smaller batches bias picks toward the
    # earliest ones, so the first batches win regardless of content.
    curator_batch_images: int = Field(default=48, ge=1, le=64)
    curator_max_requests: int = Field(default=2, ge=1, le=32)
    curator_concurrency: int = Field(default=4, ge=1, le=16)
    curator_slots: int = Field(default=2, ge=0, le=4)
    # Empty means every sample; otherwise only these sample IDs use the curator.
    curator_samples: tuple[str, ...] = ()
    # "replace": curated picks take the supplement slots ahead of the reranker.
    # "add": the reranker supplement stays as is; curated picks are appended
    # on top (up to curator_slots), so they can never displace a reranker pick.
    curator_mode: Literal["replace", "add"] = "replace"
    curator_max_edge: int = Field(default=768, ge=64)
    curator_reasoning_effort: str = "none"
    # Timeline navigation: for questions with a temporal operator, a text-only
    # locator names the turns of the asked moment and a verifier picks the frame
    # that shows it from low-detail previews; frames are appended, never replaced.
    timeline_enabled: bool = False
    timeline_model: str = Field(default="deepseek-v4.1-flash-1017", min_length=1)
    timeline_reasoning_effort: str = "low"
    timeline_concurrency: int = Field(default=8, ge=1, le=32)
    timeline_slots: int = Field(default=2, ge=1, le=4)
    timeline_candidates: int = Field(default=10, ge=1, le=32)
    timeline_turn_characters: int = Field(default=1200, ge=100)
    timeline_verify_characters: int = Field(default=600, ge=50)
    timeline_max_edge: int = Field(default=768, ge=64)
    # Referent resolution: a text-only decomposer lists the items a question names,
    # a matcher maps each to one image among the retrieved sessions' previews, and
    # images that were not delivered are appended (at most referent_slots).
    referent_enabled: bool = False
    referent_model: str = Field(default="deepseek-v4.1-flash-1017", min_length=1)
    referent_reasoning_effort: str = "low"
    # The matcher reasons over up to 60 previews and several descriptions; with 4096 tokens
    # it was cut off on 6% of MemEye questions, so referent calls get a larger limit, and a
    # matcher call that still fails is retried once with reasoning off.
    referent_max_completion_tokens: int = Field(default=16384, ge=32)
    referent_fallback_reasoning_effort: str = "none"
    # Control arms for "pointing vs giving more": the matcher still decides how many images
    # to append, but "random" picks that many undelivered candidates at random and "rerank"
    # the reranker's best undelivered ones. "matcher" is the method itself.
    referent_pick: Literal["matcher", "random", "rerank"] = "matcher"
    referent_concurrency: int = Field(default=8, ge=1, le=32)
    referent_slots: int = Field(default=2, ge=1, le=4)
    referent_candidates: int = Field(default=60, ge=1, le=128)
    # Per-request cap on previews in one matcher call: gpt-6-luna rejects more than 50 images
    # with HTTP 400 invalid_parameter, so the same candidate set is shown in consecutive
    # windows and each description is matched in the first window that resolves it. 0 keeps
    # every candidate in one call (DeepSeek-V4.1-Flash takes all 60).
    referent_matcher_images: int = Field(default=0, ge=0, le=128)
    referent_turn_characters: int = Field(default=200, ge=0)
    referent_max_edge: int = Field(default=768, ge=64)
    # False keeps the matcher's pointers for zoom but appends nothing (zoom-only ablation).
    referent_append: bool = True
    # Question-directed zoom, after referent resolution: targets are the matcher's images
    # that are in the final evidence; a subagent gives at most one box per target, which
    # is cropped from the original, enlarged and delivered at high detail after its source.
    zoom_enabled: bool = False
    zoom_model: str = Field(default="deepseek-v4.1-flash-1017", min_length=1)
    zoom_reasoning_effort: str = "low"
    zoom_concurrency: int = Field(default=8, ge=1, le=32)
    zoom_images: int = Field(default=2, ge=1, le=4)
    # Preview size the zoom subagent sees when it chooses a box.
    zoom_max_edge: int = Field(default=1024, ge=64)
    zoom_max_scale: float = Field(default=2.0, ge=1.0, le=4.0)
    # Boxes covering more of the image than this are skipped: nothing to enlarge.
    zoom_max_area: float = Field(default=0.64, gt=0, le=1)
    # Send zoom targets that the session supplement delivered at low detail at high detail.
    zoom_raise_detail: bool = True
    # Control arm: "halves" skips the subagent and sends each target cut into two halves,
    # without looking at the question. "agent" is the method itself.
    zoom_box: Literal["agent", "halves"] = "agent"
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
