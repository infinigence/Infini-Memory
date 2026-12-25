<h1 align="center">InfiniMemory</h1>

<p align="center"><strong>A long-term memory manager that organizes agent memories by topic in Markdown.</strong></p>

<p align="center">
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB">
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
  <a href="https://pypi.org/project/infini-memory/"><img alt="PyPI" src="https://img.shields.io/pypi/v/infini-memory"></a>
  <a href="https://arxiv.org/abs/2606.10677"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2606.10677-b31b1b"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README_zh.md">中文</a> · <a href="../README.md">Repository</a></p>

<p align="center"><a href="#quick-start">Quick Start</a> &nbsp;·&nbsp; <a href="#document-management">Document Management</a> &nbsp;·&nbsp; <a href="#configuration">Configuration</a> &nbsp;·&nbsp; <a href="#storage-backends">Storage Backends</a> &nbsp;·&nbsp; <a href="#architecture">Architecture</a> &nbsp;·&nbsp; <a href="#citation">Citation</a></p>

A user who once wanted daily briefings now asks for a weekly summary. InfiniMemory keeps related preferences together so an agent can update the schedule and still find the original request.

| Stage | What happens |
| --- | --- |
| Write | Extract facts from conversation turns and append them to the `CURRENT` buffer. |
| Maintain | Review related entries together, reconcile changes, and split or merge topic documents. |
| Read | Search the buffer and topic documents using agent tools or BM25, with timestamps and sources for context. |

## Quick Start

Install the Python package and set `OPENAI_API_KEY` in your environment. The default model is `gpt-5-mini`. The example stores files locally and sends text to the configured model.

```bash
python -m pip install infini-memory
```

Use the same `store` and `user_id` across sessions. Here, Alice and other users can share a store while keeping separate memories.

```python
from infini_memory_classic import Memory

memory = Memory()
scope = dict(store="briefings", user_id="alice")
memory.add("Send my weekly briefing on Fridays.", **scope)
results = memory.search("When should I send the briefing?", **scope)
print(results)
```

**Try it across sessions.** From `infini-memory-manager/`, run [the chat example](examples/chat_with_memory.py) with `uv run python examples/chat_with_memory.py`. Tell it a preference, type `exit`, then restart and ask about it. The example extracts memories after every turn. Applications can batch turns to reduce model calls.

For separate extraction, maintenance, and retrieval schedules, see the [mem_flow engine](src/mem_flow/README.md).

## Document Management

Use the same `memory` and `scope` as above to inspect the stored documents.

```python
docs = memory.list(**scope)
print(memory.count(**scope), memory.stats(**scope))
if docs:
    doc = memory.get(docs[0]["id"], **scope)
    print(doc["content"])
```

| Task | API |
| --- | --- |
| Read all documents or inspect changes | `get_all(**scope)` · `history(**scope)` |
| Revise a document | `update(doc_id, content, summary, **scope)` |
| List users in a store | `list_users(store="briefings")` |

<details>
<summary>Deletion methods and their scope</summary>

- `delete(doc_id, **scope)` removes one document.
- `delete_all(**scope)` clears the user’s documents and keeps the directory.
- `delete_user(**scope)` removes the user’s data in that store.
- **`reset()` deletes every store and all users’ data.**

</details>

## Configuration

### Programmatic (recommended for library use)

```python
from infini_memory_classic import Memory

memory = Memory(
    base_url="https://api.openai.com/v1",  # custom endpoint
    model="gpt-5-mini",                   # LLM model
    data_root="my_memory_data",            # where documents are stored
    search_strategy="AGENTIC",             # retrieval strategy
    markdown_length=2000,                  # document token limit before splitting
)
```

### TOML config file (for standalone deployment)

Copy [the template](config/config.example.toml) to `config/config.toml`. Remove empty `openai_api_key` and `openai_base_url` entries to use environment defaults.

```python
from pathlib import Path
from infini_memory_classic import InfiniMemory, InfiniMemoryConfig

cfg = InfiniMemoryConfig(config_file=Path("config/config.toml"))
mem = InfiniMemory()

mem.add("Weekly briefing on Fridays", store="briefings", user_id="alice", cfg=cfg)
result = mem.search("briefing", store="briefings", user_id="alice", cfg=cfg)
```

Key fields in `config.toml`:

```toml
[llm]
model = "gpt-5-mini"

[memory]
enabled = true
data_root = "data"
markdown_length = 1000
search_strategy = "AGENTIC"
```

## Storage Backends

InfiniMemory supports two storage backends:

### Local Filesystem (default)

No extra configuration needed. Documents are stored as plain files on disk:

```python
memory = Memory(data_root="my_data")
```

### S3-Compatible Object Storage

Works with AWS S3, SeaweedFS, MinIO, and other S3-compatible services.

Install the S3 dependency:

```bash
python -m pip install "infini-memory[s3]"
```

Configure programmatically:

```python
memory = Memory(
    storage_type="s3",
    s3_endpoint="http://your-s3-endpoint:8333",
    s3_bucket="infini-memory",
    s3_access_key="your-access-key",
    s3_secret_key="your-secret-key",
)
```

Or via `config.toml`:

```toml
[storage]
storage_type = "s3"
s3_endpoint = "http://your-s3-endpoint:8333"
s3_bucket = "infini-memory"
s3_access_key = ""
s3_secret_key = ""
```

The bucket is auto-created if it does not exist.

## Architecture

### Topic Document Format

InfiniMemory stores persistent memory as topic documents, where each document groups related facts, preferences, and event cues under a shared topic. A document contains a metadata header (`id`, `summary`, `token_count`, `created_time`, `update_log`, `aux`) and a hierarchical body. The body uses topic and subtopic headings to organize memory entries, each prefixed with a parsable signature `<seq=..., time=..., source=...>` that preserves temporal order, provenance, and revision context.

<p align="center">
  <img src="images/Memory_Document_Format.svg" width="500" alt="Topic Document Format">
</p>

### Write Path

The writing and consolidation pipeline separates high-frequency writes from low-frequency structural maintenance. New memories are first appended to a `CURRENT` buffer, then periodically consolidated into the topic document library.

<p align="center">
  <img src="images/Memory_Extraction_Consolidation.svg" width="500" alt="Memory Writing and Consolidation Pipeline">
</p>

1. **Extract**: LLM extracts salient information from conversations into structured Markdown
2. **Append**: New content is appended to the `CURRENT` buffer document
3. **Rewrite**: When the buffer exceeds a token threshold or a time window, content is aggregated by topic into `REWRITE_CURRENT`
4. **Split & Update**: A planner routes rewritten content into topic documents (new or existing), reconciling contradictions and preserving metadata
5. **Merge**: Small documents on similar topics are periodically merged; summaries and metadata are refreshed

### Read Path

InfiniMemory supports two retrieval variants.

**Hybrid Retrieval (LLM Summary + BM25 Partitions):** The LLM selects candidate documents by summary relevance, and BM25 supplements with lexically matched partitions from the remaining documents.

<p align="center">
  <img src="images/Memory_Retrieval_BM25.svg" width="500" alt="Hybrid Retrieval: LLM Summary + BM25 Partitions">
</p>

**Agentic Retrieval:** The LLM agent iteratively calls memory tools (`grep`, `grep_doc`, `search`, `list_docs`, `read_lines`) to search, verify, and expand evidence across topic documents and the `CURRENT` buffer before generating the final answer. When the agent returns insufficient evidence, BM25-based partition retrieval supplements the results.

<p align="center">
  <img src="images/Memory_Retrieval_Agentic.svg" width="500" alt="Agentic Retrieval">
</p>

## Citation

```bibtex
@misc{ji2026infinimemorymaintainabletopic,
      title={InfiniMemory: Maintainable Topic Documents for Long-Term LLM Agent Memory},
      author={Suozhao Ji and Baodong Wu and Zehao Wang and Lei Xia and Qingping Li and Ruisong Wang and Wenbo Ding and Zhenhua Zhu and Boxun Li and Guohao Dai and Yu Wang},
      year={2026},
      eprint={2606.10677},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2606.10677},
}
```

## License

[Apache License 2.0](LICENSE)
