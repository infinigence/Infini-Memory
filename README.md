<h1 align="center">
  <img src="docs/images/infini-memory.svg" alt="InfiniMemory" width="100%">
</h1>

<p align="center"><strong>Long-term memory for agents, from changing preferences to fine details in past images.</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2606.10677"><img alt="InfiniMemory on arXiv" src="https://img.shields.io/badge/arXiv-2606.10677-b31b1b"></a>
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB">
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README_zh.md">中文</a></p>

## Projects

Each project has its own Python package, dependencies, and documentation. You can use either one on its own.

| Project | Overview |
| --- | --- |
| **[InfiniMemory](infini-memory/README.md)**<br>Memory manager | Organizes facts, preferences, and events into Markdown documents by topic. It reviews each relevant document in full to resolve conflicting updates and links entries to the original conversations for later reference. |
| **[InfiniSense](infini-sense/README.md)**<br>Multimodal memory | Searches text and images together to locate a particular photo among similar shots from the same session. The model can inspect an enlarged crop alongside the original to read small details, such as dashboard digits, in context. |

## License

This repository is licensed under [Apache 2.0](LICENSE). Third-party scoring templates have [separate notices](infini-sense/src/multimodal_memory/evaluation/datasets/NOTICE.md).

## Citation

If you use InfiniMemory in your research, please cite [the paper](https://arxiv.org/abs/2606.10677).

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
