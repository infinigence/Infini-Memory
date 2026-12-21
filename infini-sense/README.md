# InfiniSense

**English** · [中文](README_zh.md) · [Repository](../README.md)

InfiniSense gives agents long-term memory for text and images. A question can point to one photo through a clue in another. Consider three routes shared in separate conversations.

> On the route that started with a boxy light-blue car on the left, what color was the traffic light in the last photo?

## How visual evidence reaches the model

### Find the route, then the frame

![Three rows of street scenes by date. The first and last photos on April 24 are outlined in teal and gold.](images/route-history.jpg)

Each row shows photos from one conversation in chronological order. The light-blue car identifies the **first photo on April 24** (teal). The words “last photo” point to a different frame in that conversation (gold). Ranking images by their similarity to the car alone could leave the model looking at the start of the route.

InfiniSense keeps each turn’s session, sequence, and image references in an `Observation`. Within a `MemoryScope`, hybrid search combines multimodal vector and BM25 rankings. If the initial selection misses a relevant frame, [session supplementation](src/multimodal_memory/supplement.py) can add another image from a retrieved conversation.

### Inspect the detail in context

![The final street scene beside a close-up of the traffic light above the crossing. The left lamp is green.](images/signal-detail.jpg)

The full frame shows where the signal sits above the crossing. A crop from the same photo makes the illuminated lamp easier to see. Keeping both views lets the model associate the detail with the right intersection.

The paper’s design uses image IDs to select frames and bounding boxes to locate details. The yellow box illustrates that design. In this repository, [detail crops](src/multimodal_memory/detail_crops.py) split a heavily downscaled image near its midpoint and retain the source image ID. The split follows a low-contrast boundary and does not depend on the question.

### Keep the original images available

A `MediaRef` stores a file path and content hash. Keep the original files accessible after indexing so the model can revisit them. In the [A2 example](config.a2.example.toml), `retrieval_keys = "index"` lets generated descriptions guide search without passing them to the answering model. The configuration also reserves two image slots for session supplementation.

*Both illustrations adapt the outdoor navigation example from the InfiniSense paper.*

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
