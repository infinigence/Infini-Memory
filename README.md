# Infini Memory

**English** · [中文](README_zh.md)

This repository contains two independent Python projects for agents that need to recall earlier conversations.

| Project | When to use it | How it works |
| --- | --- | --- |
| [Infini Memory](infini-memory/README.md) | A user changes a preference over several conversations. Which instruction still applies? | Maintains topic-based Markdown documents, consolidates updates and retrieves supporting entries. |
| [Infini-Sense](infini-sense/README.md) | A user asks about a small detail in a photo shared last week. Which image and region should the model see? | Searches text and images together and supplies source images and detail crops to the answering model. |

## Run locally

Use Python 3.13 or later and uv. Each project has its own dependencies, lockfile and virtual environment. From the repository root, run either command to install the corresponding dependencies and run its tests.

```bash
(cd infini-memory && uv run --locked pytest -q -o log_cli=false)
(cd infini-sense && uv run --locked --group eval pytest -q)
```

For application examples and model settings, follow the project links above. The [PyPI workflow](.github/workflows/publish.yml) builds and publishes only `infini-memory` on `v*` tags.

## License

[Apache 2.0](LICENSE). Third-party scoring templates have [separate notices](infini-sense/src/multimodal_memory/evaluation/datasets/NOTICE.md).
