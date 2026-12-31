<h1 align="center">
  <img src="docs/images/infini-memory.svg" alt="InfiniMemory" width="100%">
</h1>

<p align="center"><strong>Memory gives intelligence continuity.</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2606.10677"><img alt="InfiniMemory on arXiv" src="https://img.shields.io/badge/arXiv-2606.10677-b31b1b"></a>
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB">
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README_zh.md">中文</a></p>

## Projects

| Project | Overview |
| --- | --- |
| **[infini-memory-manager](infini-memory-manager/README.md)**<br>Memory manager | Organizes facts, preferences, and events into Markdown documents by topic. It reviews each relevant document in full to resolve conflicting updates and links entries to the original conversations for later reference. |
| **[mem-sense](mem-sense/README.md)**<br>Multimodal memory | **InfiniSense** locates images that a search retrieved but the reader missed. It uses image IDs and crop coordinates to deliver original visual evidence. [Results](mem-sense/results/infinisense.md) · [Reproduce offline](mem-sense/tools/README.md) |
| **[memvenus](memvenus/README.md)**<br>Cross-session memory | Appends every session as dated entries without merging and, once a question is known, judges every entry in the question's scope with a small local model. The selected dated notes are added to the host's answer prompt, leaving the host memory system unchanged. |

## License

The code is licensed under [Apache 2.0](LICENSE). See the [InfiniSense data terms](mem-sense/tools/infinisense/README.md#scope) for its numerical records.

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
