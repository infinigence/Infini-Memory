# Infini Memory

[English](README.md) · **中文**

本仓库包含两个可独立使用的 Python 项目，帮助智能体在多轮会话后找回相关信息。

| 项目 | 适用场景 | 工作方式 |
| --- | --- | --- |
| [Infini Memory](infini-memory/README_zh.md) | 用户在几次对话中修改了偏好，哪些要求仍然有效？ | 按主题维护 Markdown 文档，合并更新，检索有来源的记忆条目。 |
| [Infini-Sense](infini-sense/README_zh.md) | 用户问起上周发过的一张照片中的细节，模型需要看哪张图的哪个区域？ | 联合检索文本与图像，将原图和局部放大图交给回答模型。 |

## 本地运行

需要 Python 3.13 或更高版本和 uv。两个项目各自维护依赖、锁文件和虚拟环境。在仓库根目录任选一条命令，即可安装对应项目的依赖并运行测试。

```bash
(cd infini-memory && uv run --locked pytest -q -o log_cli=false)
(cd infini-sense && uv run --locked --group eval pytest -q)
```

接入示例和模型配置见上方各项目文档。推送 `v*` 标签时，[PyPI 工作流](.github/workflows/publish.yml) 仅构建并发布 `infini-memory`。

## 许可

本项目采用 [Apache 2.0](LICENSE) 许可。第三方评分模板的许可见[单独声明](infini-sense/src/multimodal_memory/evaluation/datasets/NOTICE.md)。
