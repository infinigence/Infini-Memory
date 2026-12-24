<h1 align="center">InfiniSense</h1>

<p align="center"><strong>Multimodal memory that brings past conversations and original images back into view.</strong></p>

<p align="center">
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB">
  <a href="../LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README_zh.md">中文</a> · <a href="../README.md">Repository</a></p>

<p align="center"><a href="#visual-memory">Visual memory</a> &nbsp;·&nbsp; <a href="#architecture">Architecture</a> &nbsp;·&nbsp; <a href="#try-it-locally">Try it locally</a> &nbsp;·&nbsp; <a href="#python-api">Python API</a> &nbsp;·&nbsp; <a href="#model-services">Model services</a></p>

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

*Both illustrations adapt the outdoor navigation example from the InfiniSense paper. The yellow box illustrates question-guided zoom in the paper.*

## Architecture

The route example needs two kinds of information. The car helps **find the conversation**. The signal in the final frame provides **evidence for the answer**. InfiniSense preserves the link between searchable units and their sources throughout the pipeline.

![InfiniSense paper architecture showing indexing, hybrid recall, image selection and targeted zoom.](images/architecture.png)

*[View full size](images/architecture.png) · The paper uses the same route but asks which traffic feature dominates the final view. The example above asks about the signal color.*

### From a conversation to an answer

1. **Write.** [Chunking](src/multimodal_memory/indexing/chunking.py) splits long turns into text units and creates a visual unit for each image. Each unit points back to its observation. With `retrieval_keys = "index"`, an image description can match “light-blue car” even when the user never typed those words. The description stays in the index.
2. **Recall.** [MemoryScope](src/multimodal_memory/models.py) selects the visible history. Vector search finds visually or semantically similar items, while BM25 matches words. [Reciprocal rank fusion](src/multimodal_memory/retrieval/fusion.py) combines positions in the two lists and caps the number of hits from any one observation. This leaves room for other turns in the same route.
3. **Deliver.** [Evidence assembly](src/multimodal_memory/evidence.py) follows the ranked units back to their sources. The image count, byte limit, and token budget determine what fits. The [application pipeline](src/multimodal_memory/runtime/application.py) can supplement the selection from retrieved sessions and attach detail views to their original image IDs.

### How the paper directs attention

The paper gives two helpers a narrow task. One returns **image IDs** from a set of previews. The other returns **bounding boxes** on selected images. The system adds missing frames or crops to the existing evidence and preserves its order. If a helper fails or produces invalid output, the original evidence remains available.

The implementation here follows that design. With `referent_enabled = true`, the **Locator** ([referents.py](src/multimodal_memory/referents.py)) runs a text-only decomposer that lists the items a question names, then a matcher that sees low-detail previews of every image in the retrieved sessions and returns one image ID per item, or null. Matched images that were not delivered are appended with the first 512 characters of their turn text (at most `referent_slots`). With `zoom_enabled = true`, the **Zoomer** ([zoom.py](src/multimodal_memory/zoom.py)) sees the matched images that are in the final evidence, up to `zoom_images`, and returns one box per image or null. The box is cut from the original, enlarged (at most `zoom_max_scale`, long side at most `image_max_edge`) and delivered at high detail right after its source image. Both helpers return only identifiers or boxes; their generated descriptions stay internal, and any failure leaves the evidence unchanged. Both switches are off by default; session reranking still selects supplementary images, and the earlier [low-contrast boundary](src/multimodal_memory/crop_boundary.py) split remains for legacy detail crops.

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
| `OPENAI_API_KEY` | The configured OpenAI-compatible reader |
| `DASHSCOPE_API_KEY` | Image and text embeddings, plus optional reranking |
| `HF_TOKEN` | Dataset downloads that require authorization |

### How the image budget works

The [A2 example](config.a2.example.toml) sets `max_images = 12` and `supplement_image_slots = 2`. For a text-only question, the initial pass can select up to ten images. Two slots remain for session supplementation. The byte and token limits may reduce that count further. Use the same retrieval key setting when building and querying the index.

### Data and licensing

Use the `eval` dependency group to download, index, and evaluate datasets separately. Data defaults to `data/multimodal_memory/` in the main Git checkout. The code uses [Apache 2.0](../LICENSE). Third-party scoring prompts have [separate notices](src/multimodal_memory/evaluation/datasets/NOTICE.md).
