# Infini-Sense

**English** · [中文](README_zh.md) · [Repository](../README.md)

Infini-Sense gives an agent access to images and text from earlier conversations. Imagine a user asking, “What was the mileage in the last dashboard photo I sent before the trip?” Finding the right conversation is only the first step. Several photos might show the same dashboard, and a resized image might make the digits illegible.

## How visual evidence reaches the model

1. **Keep the source.** Each `Observation` binds a turn to its session, sequence and image references. Each `MediaRef` records a file path and content hash. Keep the original files accessible after indexing.
2. **Find the right frame.** A `MemoryScope` limits the visible history. Hybrid search fuses multimodal vector matches with BM25 text matches. A supplementary search can bring in a missing image from the same session.
3. **Make details readable.** The reader receives selected source images and text under image and token limits. For heavily downscaled images the pipeline can append crops tied to the original image ID. The reader can inspect a small detail while retaining the full scene.

The design separates locating an image from reading it. For example, setting `retrieval_keys = "index"` lets a generated description help find a photo while keeping that description out of the reader's evidence. OCR and additional image analysis are optional.

## Try it locally

From `infini-sense/`, use Python 3.13+ and uv. These checks use synthetic inputs and require no model credentials.

```bash
uv sync --locked --group eval
uv run --locked --group eval pytest -q tests/test_memory.py tests/test_detail_crops.py
uv run --locked --group eval multimodal-memory --help
```

The distribution is named `infini-sense`. The Python import remains `multimodal_memory`. See [the memory tests](tests/test_memory.py) for a local Qdrant example with stand-in models. Call `service.ingest(scope, observations)` with the complete history for that scope, then call `service.query(MemoryQuery(text=question, scope=scope))` on the same instance.

## Connect model services

Copy [config.example.toml](config.example.toml) to `config.toml` and pass it with `--config config.toml`. Check the model names and `base_url` before sending content. The default reader endpoint is Infini-AI MaaS. Set `OPENAI_API_KEY` for the configured OpenAI-compatible endpoint and `DASHSCOPE_API_KEY` for DashScope embeddings and optional reranking. Keep credentials in the environment. Images and text may be sent to those services.

The CLI supports downloading, indexing and evaluating separately obtained datasets. Use the `eval` group for downloads and set `HF_TOKEN` if access requires it. The default storage location is `data/multimodal_memory/` in the main Git checkout. [Scoring prompts and licenses](src/multimodal_memory/evaluation/datasets/NOTICE.md) are included. Datasets are downloaded separately.
