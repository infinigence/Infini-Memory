<h1 align="center">Mem-Sense</h1>

<p align="center"><strong>InfiniSense: Bridging the Visual Evidence Gap in Multimodal Memory</strong></p>

<p align="center">
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB">
  <a href="../LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README_zh.md">中文</a> · <a href="../README.md">Repository</a></p>

<p align="center"><a href="results/infinisense.md">Paper results</a> · <a href="#reproduce-offline">Reproduce offline</a> · <a href="tools/README.md">Run experiments</a> · <a href="#architecture">Architecture</a> · <a href="#python-api">Python API</a></p>

Mem-Sense implements **InfiniSense**. A search can find the right conversation and still leave the decisive photo out of the reader’s input. The paper measures retrieval, image delivery and answer quality separately.

> On the route that begins beside a light-blue car, what dominates the final view?

![Route 7. The base has the first three checkpoints. InfiniSense adds the last photo, which shows a pedestrian crossing.](images/route.svg)

The car identifies the route. “Final view” identifies a different photo. In this MemEye example the last frame ranks 14th and misses both the ten regular slots and the two session picks. All three runs add it. Only the third also adds a crop.

## Reproduce offline

From `mem-sense/`, use standard CPython 3.13 or 3.14. The [verification kit](tools/infinisense/README.md) is already unpacked, including [the numerical inputs](tools/infinisense/outcomes.json). No install, API key or benchmark download is needed. Choose fresh output filenames on each run.

```bash
mkdir -p runs
python3 -I -S tools/infinisense/reproduce.py --output runs/report.json --summary runs/results.md
python3 -I -S tools/infinisense/intervene.py --paper tools/infinisense/outcomes.json --output runs/panel.json
```

Compare `runs/results.md` with the [checked-in scorecard](results/infinisense.md). The second command reconstructs 56 eligible omissions and 144 alternative views. The numerical records retain order and local groupings that may be linkable to public benchmarks. They contain no images, dialogue, questions or answers. [Run new evaluations or audit your own selector](tools/README.md).

## What reaches the reader?

<p align="center"><img src="images/delivery.svg" width="460" alt="All clue images were retrieved for 295 questions. Of these, 234 reached the reader in full and 61 did not. Fifteen gaps were repaired on all three runs."></p>

On **371 open MemEye questions**, the retrieved turns contained every annotated image for 295 questions. The calibrated base missed at least one of those images on 61. Two extra slots could close 57 of the gaps. InfiniSense closed **16, 18 and 22** in the three runs.

In a separate experiment, replacing exactly as many images as were added raised complete coverage from 238 to 259 questions (**+5.66 percentage points**). Mean answer credit changed by **−0.54 points** (paired 95% interval −3.50 to +2.29). The gains in coverage did not establish an improvement in answers.

| Benchmark and measure | Calibrated base | InfiniSense |
| --- | ---: | ---: |
| MemEye, DeepSeek, multiple-choice macro EM | 84.21 | 88.96 |
| MemEye, DeepSeek, open macro J | 78.82 | 79.81 |
| MemEye, GPT-6-luna, multiple-choice macro EM | — | 91.29 |
| MemEye, GPT-6-luna, open macro J | — | 78.55 |
| Mem-Gallery, direct-answer EM | 56.28 | 55.99 |
| MEMLENS 32K, accuracy across four judges | 68.44–70.34 | 71.48–73.26 |

All scores are percentages. MemEye averages 12 cells equally. EM is exact match and J is rubric credit from GPT-5.5. The GPT-6-luna base was measured in a [separate paired replay](results/infinisense.md#gpt-6-luna-on-paired-frozen-inputs). The MEMLENS ranges show variation across judges on the same answers.

## Architecture

![Indexing and hybrid retrieval feed the calibrated base. Locator returns image IDs and Zoomer returns crop boxes. Original pixels reach the reader.](images/architecture.png)

1. **Index and retrieve.** [Image descriptions](src/multimodal_memory/indexing/retrieval_keys.py) are searchable with `retrieval_keys = "index"` and stay out of the reader prompt. [Reciprocal rank fusion](src/multimodal_memory/retrieval/fusion.py) combines vector and BM25 results within the query’s visible history.
2. **Build the base.** [Ranked evidence](src/multimodal_memory/evidence.py) uses up to ten images including query images. [Session supplementation](src/multimodal_memory/supplement.py) reserves two more slots. The two stages share a 4 MiB image budget. Automatic detail views can accompany the originals.
3. **Locate missing views.** [Locator](src/multimodal_memory/referents.py) decomposes the question into references by appearance or order and matches them against the first 60 previews from retrieved sessions. It can append up to two new originals with up to 512 characters of source text each, preserving the base order.
4. **Inspect details.** [Zoomer](src/multimodal_memory/zoom.py) chooses a box or no crop for each of up to two matched images. Each crop follows its original. Matched low-detail images can move to high detail even if a box request fails. Neither helper supplies an answer to the reader.

## Try it locally

From `mem-sense/`, use uv with Python 3.13 or newer. The tests use local data and stand-in services.

```bash
uv sync --locked --group eval
uv run --locked --group eval pytest -q tests/test_infinisense.py tests/test_retrieval_keys.py
uv run --locked --group eval multimodal-memory --help
```

The [paper preset](config.infinisense.example.toml) enables Locator and Zoomer. The [matched base](config.infinisense-base.example.toml) shares its index and disables both. The [GPT-6-luna preset](config.infinisense-luna.example.toml) has its own index and processes up to 50 previews per call. [Experiment guide](tools/README.md) · [Complete numerical protocol](tools/infinisense/README.md)

## Python API

The `mem-sense` package exposes the `multimodal_memory` module and the `multimodal-memory` command. This one-photo API example asks a separate question about the [traffic signal](images/signal-detail.jpg). Pass in a configured [MemoryService](src/multimodal_memory/service.py) or use the local Qdrant setup with stand-in models in [test_memory.py](tests/test_memory.py).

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

### Inspect a query

To replay a question at an earlier point, restrict `allowed_session_ids` and set `max_sequence` to the last visible turn, inclusive. Keep the full history indexed. In the example above, replace the final `return` with the following lines to inspect the April 24 query.

```python
    visible = MemoryScope(
        corpus_id=scope.corpus_id, sample_id=scope.sample_id,
        allowed_session_ids=("april-24",), max_sequence=0,
    )
    result = service.query(MemoryQuery(text=question, scope=visible))
    for hit in result.trace.get("hits", []):
        print(hit["observation_id"], hit["unit_id"], hit["channels"])
    print(result.citations)
    return result.text
```

Look for `last-view` in the ranked hits. The same observation can appear twice because its text and image have distinct unit IDs. Each hit records which search channels found it. A hit can still fall outside the reader’s budget. Citations identify observations referenced in the answer, so they need not list every image the model saw.

## Model services

Copy [config.example.toml](config.example.toml) to `config.toml` and pass `--config config.toml` to the CLI. Check the model names and `base_url` before sending text or images. The default reader endpoint is Infini-AI MaaS.

| Environment variable | Used for |
| --- | --- |
| `OPENAI_API_KEY` | Reader, index descriptions, Locator, Zoomer and rubric scoring at the configured endpoint |
| `DASHSCOPE_API_KEY` | Image and text embeddings, session reranking and the optional Qwen3-VL-Plus judge |
| `HF_TOKEN` | Dataset downloads that require authorization |

### How the image budget works

The [A2 example](config.a2.example.toml) sets `max_images = 12` and `supplement_image_slots = 2`. For a text-only question, the initial pass can select up to ten images. Two slots remain for session supplementation. The byte and token limits may reduce that count further. Use the same retrieval key setting when building and querying the index.

### Data and licensing

Use the `eval` dependency group to download, index, and evaluate datasets separately. Data defaults to `data/multimodal_memory/` in the main Git checkout. The code uses [Apache 2.0](../LICENSE). The [numerical records](tools/infinisense/README.md#scope) are for scientific review and noncommercial research only. Source media and scoring prompts retain their [upstream terms](src/multimodal_memory/evaluation/datasets/NOTICE.md).
