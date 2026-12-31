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


def test_infinisense_presets_share_only_compatible_indexes() -> None:
    from multimodal_memory.evaluation.cli import index_digest

    folder = Path(__file__).parents[1]
    base, full, luna = (
        load_settings(folder / f"config.infinisense{suffix}.example.toml")
        for suffix in ("-base", "", "-luna")
    )
    assert not base.referent_enabled and not base.zoom_enabled
    assert len({cfg.strategy_version for cfg in (base, full, luna)}) == 3
    assert base.root == full.root != luna.root
    assert index_digest(base) == index_digest(full) != index_digest(luna)
    switches = {"strategy_version", "referent_enabled", "zoom_enabled"}
    assert base.model_dump(exclude=switches) == full.model_dump(exclude=switches)
    for cfg, model, window in ((full, "deepseek-v4.1-flash-1017", 0), (luna, "gpt-6-luna", 50)):
        assert cfg.reader_model == cfg.retrieval_key_model == cfg.referent_model == cfg.zoom_model == model
        assert cfg.judge_model == "gpt-5.5"
        assert cfg.retrieval_keys == "index" and cfg.retrieval_key_reasoning_effort == "none"
        assert cfg.reader_image_binding and cfg.reader_prompt_variant == "temporal-v4"
        assert cfg.mode == "hybrid" and (cfg.vector_limit, cfg.lexical_limit, cfg.rrf_constant) == (40, 40, 60)
        assert (cfg.final_limit, cfg.per_observation) == (32, 2)
        assert (cfg.max_images, cfg.supplement_image_slots, cfg.supplement_detail) == (12, 2, "low")
        assert (cfg.max_image_bytes, cfg.max_tokens, cfg.image_token_estimate) == (4 * 1024**2, 16000, 1024)
        assert cfg.referent_enabled and cfg.referent_append and cfg.zoom_enabled and cfg.zoom_raise_detail
        assert (cfg.referent_candidates, cfg.referent_matcher_images, cfg.referent_slots) == (60, window, 2)
        assert (cfg.referent_max_completion_tokens, cfg.max_completion_tokens) == (16384, 4096)
        assert (cfg.zoom_images, cfg.zoom_max_edge, cfg.zoom_max_area, cfg.zoom_max_scale) == (2, 1024, .64, 2)
        assert not any((cfg.curator_enabled, cfg.timeline_enabled, cfg.ocr_enabled, cfg.subagent_enabled))
