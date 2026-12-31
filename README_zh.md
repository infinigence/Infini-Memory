<h1 align="center">
  <img src="docs/images/infini-memory.svg" alt="InfiniMemory" width="100%">
</h1>

<p align="center"><strong>记忆，让智能延续。</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2606.10677"><img alt="InfiniMemory on arXiv" src="https://img.shields.io/badge/arXiv-2606.10677-b31b1b"></a>
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB">
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>中文</strong></p>

## 项目

| 项目 | 简介 |
| --- | --- |
| **[infini-memory-manager](infini-memory-manager/README_zh.md)**<br>记忆管理器 | 将事实、偏好和事件按主题整理成 Markdown 文档。更新时，记忆管理器会通读相关文档，核对新旧信息并修订冲突条目。智能体可以通过条目的来源链接回查原始对话。 |
| **[mem-sense](mem-sense/README_zh.md)**<br>多模态记忆 | **InfiniSense** 定位检索已命中、回答模型却没看到的图片，通过图片 ID 和裁剪坐标补充原始视觉证据。[论文结果](mem-sense/results/infinisense.md) · [离线复算](mem-sense/tools/README_zh.md) |
| **[memvenus](memvenus/README_zh.md)**<br>跨会话记忆 | 把每个会话作为带日期的条目追加进条目库，从不合并；问题给出后，用一个小判断模型对问题所限定范围内的每个条目逐条判断，把选中的带日期笔记加入宿主的作答提示词，宿主本身的记忆与检索保持不变。 |

## 许可

代码采用 [Apache 2.0](LICENSE) 许可。InfiniSense 逐题数值的使用范围见[数据说明](mem-sense/tools/infinisense/README.md#scope)。

## 引用

如在研究中使用 InfiniMemory，请引用[原论文](https://arxiv.org/abs/2606.10677)。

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
