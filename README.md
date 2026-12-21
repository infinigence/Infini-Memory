# Infini Memory

**English** · [中文](README_zh.md)

This repository contains two independent Python projects for long-term agent memory. Both help agents trace what they remember back to the conversations or images users shared.

| Project | Overview |
| --- | --- |
| [Infini Memory](infini-memory/README.md) | Organizes facts, preferences, and events from conversations into Markdown documents by topic. When new information arrives, the agent reviews the full topic document to reconcile conflicting entries. It can follow links back to the original conversation to recover details omitted from the notes. |
| [Infini-Sense](infini-sense/README.md) | Retrieves text and images together to answer questions about past conversations. It can search the same conversation for a missed image and show the answering model an enlarged crop alongside the original, so small details remain legible in context. |

## License

[Apache 2.0](LICENSE). Third-party scoring templates have [separate notices](infini-sense/src/multimodal_memory/evaluation/datasets/NOTICE.md).

## Citation

```bibtex
@misc{ji2026infinimemorymaintainabletopic,
      title={Infini Memory: Maintainable Topic Documents for Long-Term LLM Agent Memory},
      author={Suozhao Ji and Baodong Wu and Zehao Wang and Lei Xia and Qingping Li and Ruisong Wang and Wenbo Ding and Zhenhua Zhu and Boxun Li and Guohao Dai and Yu Wang},
      year={2026},
      eprint={2606.10677},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2606.10677},
}
```
