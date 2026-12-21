<h1 align="center">
  <img src="docs/images/infini-memory.svg" alt="Infini Memory" width="100%">
</h1>

<p align="center"><strong>让智能体跨会话记住事实与偏好，也能回看原图中的细节。</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2606.10677"><img alt="Infini Memory on arXiv" src="https://img.shields.io/badge/arXiv-2606.10677-b31b1b"></a>
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB">
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>中文</strong></p>

## 项目

两个项目各自维护 Python 包、依赖和文档，均可独立使用。

| 项目 | 简介 |
| --- | --- |
| **[Infini Memory](infini-memory/README_zh.md)**<br>文本记忆 | 将事实、偏好和事件按主题整理成 Markdown 文档。更新时，智能体通读相关文档，核对新旧信息并修订冲突条目。回答时，可回查原始对话，补足笔记中省略的细节。 |
| **[Infini-Sense](infini-sense/README_zh.md)**<br>多模态记忆 | 联合检索文本和图像，从同一会话的多张相似图片中定位目标。模型可以同时查看原图和局部放大图，既能看到完整场景，也能读清仪表盘上的数字等细节。 |

### 开发资源

- **Infini Memory** · [快速开始](infini-memory/README_zh.md#快速开始) · [带记忆的对话示例](infini-memory/examples/chat_with_memory.py) · [系统架构](infini-memory/README_zh.md#架构)
- **Infini-Sense** · [图像检索与细节识别](infini-sense/README_zh.md#模型如何看到关键细节) · [记忆服务示例](infini-sense/tests/test_memory.py) · [A2 配置](infini-sense/config.a2.example.toml)

## 许可

本仓库采用 [Apache 2.0](LICENSE) 许可。第三方评分模板的许可见[单独声明](infini-sense/src/multimodal_memory/evaluation/datasets/NOTICE.md)。

## 引用

如在研究中使用 Infini Memory，请引用[原论文](https://arxiv.org/abs/2606.10677)。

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
