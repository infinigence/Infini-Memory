"""Generation model defaults stay consistent across runtime entry points."""

from pathlib import Path

import pytest

from multimodal_memory.runtime.config import load_settings


@pytest.mark.parametrize(
    "filename", [None, "config.example.toml", "config.ocr-subagent.example.toml"]
)
def test_default_and_example_generation_models(filename: str | None) -> None:
    path = Path(__file__).parents[1] / filename if filename else None
    settings = load_settings(path)

    assert settings.reader_model == "deepseek-v4.1-flash-1017"
    assert settings.judge_model == "deepseek-v4.1-flash-1017"
    assert settings.subagent_model == "deepseek-v4.1-flash-1017"
    assert settings.embedding_model == "qwen3-vl-embedding"
    assert settings.rerank_model == "qwen3-vl-rerank"
    assert settings.ocr_model == "deepseek-ocr-2"


def test_partial_local_config_uses_new_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('reader_model = "custom-reader"\nsubagent_enabled = true\n')

    settings = load_settings(path)

    assert settings.reader_model == "custom-reader"
    assert settings.judge_model == "deepseek-v4.1-flash-1017"
    assert settings.subagent_model == "deepseek-v4.1-flash-1017"
