<h1 align="center">InfiniSense</h1>

<p align="center"><strong>Multimodal memory that brings past conversations and original images back into view.</strong></p>

<p align="center">
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB">
  <a href="../LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README_zh.md">中文</a> · <a href="../README.md">Repository</a></p>

<p align="center"><a href="#visual-memory">Visual memory</a> &nbsp;·&nbsp; <a href="#try-it-locally">Try it locally</a> &nbsp;·&nbsp; <a href="#python-api">Python API</a> &nbsp;·&nbsp; <a href="#model-services">Model services</a></p>

## Visual memory

A question can point to one photo through a clue in another. Imagine a user who shared three routes in separate conversations.

> On the route that started with a boxy light-blue car on the left, what color was the traffic light in the last photo?

### Find the route, then the frame

![Three rows of street scenes by date. The first and last photos on April 24 are outlined in teal and gold.](images/route-history.jpg)

Each row shows photos from one conversation in chronological order. The light-blue car identifies the **first photo on April 24** (teal). The words “last photo” point to a different frame in that conversation (gold). Ranking images by their similarity to the car alone could leave the model looking at the start of the route.

InfiniSense keeps each turn’s session, sequence, and image references in an `Observation`. Within a `MemoryScope`, hybrid search combines multimodal vector and BM25 rankings. If the initial selection misses a relevant frame, [session supplementation](src/multimodal_memory/supplement.py) can add another image from a retrieved conversation.

### Inspect the detail in context

![The final street scene beside a close-up of the traffic light above the crossing. The left lamp is green.](images/signal-detail.jpg)

The full frame shows where the signal sits above the crossing. A crop from the same photo makes the illuminated lamp easier to see. Keeping both views lets the model associate the detail with the right intersection.

The paper’s design uses image IDs to select frames and bounding boxes to locate details. The yellow box illustrates that design. In this repository, [detail crops](src/multimodal_memory/detail_crops.py) split a heavily downscaled image near its midpoint and retain the source image ID. The split follows a low-contrast boundary and does not depend on the question.

*Both illustrations adapt the outdoor navigation example from the InfiniSense paper.*

## Try it locally

From `infini-sense/`, use Python 3.13+ and uv. These checks use synthetic inputs and require no model credentials.

```bash
uv sync --locked --group eval
uv run --locked --group eval pytest -q tests/test_memory.py tests/test_detail_crops.py
uv run --locked --group eval multimodal-memory --help
```

## Python API

The `infini-sense` package exposes the `multimodal_memory` module and the `multimodal-memory` command. This example uses the bundled street scene. Pass in a configured [MemoryService](src/multimodal_memory/service.py) or use the local Qdrant setup with stand-in models in [test_memory.py](tests/test_memory.py).

Publish the **complete history for one scope** with `ingest`, then call `query` on the same service. A new ingestion replaces the previous batch for that scope.

```python
from pathlib import Path
from multimodal_memory.adapters.media import media_ref
from multimodal_memory.models import MemoryQuery, MemoryScope, Observation
from multimodal_memory.service import MemoryService


def ask_about_route(service: MemoryService) -> str:
    scope = MemoryScope(corpus_id="routes", sample_id="april")
    frame = Observation(
        corpus_id=scope.corpus_id, sample_id=scope.sample_id,
        session_id="april-24", id="last-view", sequence=0,
        text="Last photo on the route.",
        media=(media_ref(Path("images/signal-detail.jpg"), "crossing"),),
    )
    service.ingest(scope, [frame])
    question = "What color is the traffic light?"
    return service.query(MemoryQuery(text=question, scope=scope)).text
```

Keep the original files accessible after indexing. A `MediaRef` records a path and a content hash. The reader needs the file itself to examine the image.

## Model services

Copy [config.example.toml](config.example.toml) to `config.toml` and pass `--config config.toml` to the CLI. Check the model names and `base_url` before sending text or images. The default reader endpoint is Infini-AI MaaS.

| Environment variable | Used for |
| --- | --- |
| `OPENAI_API_KEY` | The configured OpenAI-compatible reader |
| `DASHSCOPE_API_KEY` | Image and text embeddings, plus optional reranking |
| `HF_TOKEN` | Dataset downloads that require authorization |

The [A2 example](config.a2.example.toml) reserves two image slots for session supplementation. With `retrieval_keys = "index"`, generated descriptions guide retrieval while the reader sees the source images.

### Data and licensing

Use the `eval` dependency group to download, index, and evaluate datasets separately. Data defaults to `data/multimodal_memory/` in the main Git checkout. The code uses [Apache 2.0](../LICENSE). Third-party scoring prompts have [separate notices](src/multimodal_memory/evaluation/datasets/NOTICE.md).
