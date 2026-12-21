# Infini Memory

[English](README.md) · **中文**

本仓库包含两个可独立使用的 Python 项目，帮助智能体跨会话保留记忆，并在回答问题时回查用户分享的原始对话或图片。

| 项目 | 简介 |
| --- | --- |
| [Infini Memory](infini-memory/README_zh.md) | 将对话中的事实、偏好和事件按主题整理成 Markdown 文档。收到新信息时，智能体会结合整篇主题文档核对并更新有冲突的条目。回答问题时，智能体可以沿着条目的来源链接回查原始对话，找回笔记中省略的细节。 |
| [Infini-Sense](infini-sense/README_zh.md) | 联合检索历史对话中的文字和图片，定位用户提到的图像。系统可以从同一次会话中补找遗漏的图片，并将局部放大图与原图一同交给回答模型，让模型在保留画面全貌的同时看清细节。 |

## 许可

本项目采用 [Apache 2.0](LICENSE) 许可。第三方评分模板的许可见[单独声明](infini-sense/src/multimodal_memory/evaluation/datasets/NOTICE.md)。

## 引用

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
