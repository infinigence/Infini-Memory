# Infini-Sense

[English](README.md) · **中文** · [仓库首页](../README_zh.md)

Infini-Sense 让智能体能够回看历史对话中的图像和文字。比如用户问“出发前我发的最后一张仪表盘照片里，里程是多少？”找到那次对话只是第一步。同一次对话里可能有多张相似的仪表盘照片，即使选对了照片，缩小后也可能看不清数字。

## 模型如何看到关键细节

1. **保留来源。** 每条 `Observation` 记录对话内容、会话、顺序和图片引用。`MediaRef` 保存文件路径和内容哈希，建立索引后仍需保留可访问的原图。
2. **找到对应的照片。** `MemoryScope` 限定可见的历史范围。混合检索融合多模态向量和 BM25 文本检索的排名，还可以从同一会话中补找遗漏的图片。
3. **看清局部。** 系统在图片数量和 token 预算内选取图文证据。如果原图被大幅缩小，可以追加带有原图 ID 的局部裁剪图。回答模型既能看到仪表盘全貌，也能查看里程表上的数字。

定位图片和解读图片是两个步骤。例如，设置 `retrieval_keys = "index"` 后，模型生成的描述只参与检索，回答模型仍依据检索到的原始图文作答。OCR 和额外的图像分析功能可以按需开启。

## 本地试用

在 `infini-sense/` 目录下使用 Python 3.13 或更高版本和 uv。以下检查使用合成样例，无需模型密钥。

```bash
uv sync --locked --group eval
uv run --locked --group eval pytest -q tests/test_memory.py tests/test_detail_crops.py
uv run --locked --group eval multimodal-memory --help
```

发行包名为 `infini-sense`，Python 导入名保留为 `multimodal_memory`。[记忆服务测试](tests/test_memory.py) 展示了如何使用本地 Qdrant 和模拟模型。先调用 `service.ingest(scope, observations)` 写入该范围内的完整历史，再用同一实例调用 `service.query(MemoryQuery(text=question, scope=scope))` 提问。

## 接入模型服务

将 [config.example.toml](config.example.toml) 复制为 `config.toml`，运行命令时传入 `--config config.toml`。发送内容前请核对模型名和 `base_url`。默认回答服务为 Infini-AI MaaS。通过环境变量 `OPENAI_API_KEY` 提供所配置的 OpenAI 兼容服务凭据，通过 `DASHSCOPE_API_KEY` 提供 DashScope 向量模型和可选重排服务的凭据。图像和文本可能发送至这些服务。

命令行工具支持下载数据集、建立索引和评测。下载时使用 `eval` 依赖组，如需授权可设置环境变量 `HF_TOKEN`。数据默认保存在 Git 主工作树的 `data/multimodal_memory/` 下。仓库包含[评分提示词及许可声明](src/multimodal_memory/evaluation/datasets/NOTICE.md)，数据集需另行下载。
