# InfiniSense

[English](README.md) · **中文** · [仓库首页](../README_zh.md)

InfiniSense 让智能体能够回看历史对话中的文字和图片。有时，用户会用一张照片里的线索指代另一张照片。假设用户在三次对话中分别分享了三条路线，后来问道：

> 有条路线，出发时路左边有一辆方方正正的浅蓝色小车。这条路线的最后一张照片里，信号灯亮的是什么颜色？

## 模型如何看到关键细节

### 先找到路线，再选对照片

![三行街景按日期排列，青绿色和黄色边框分别标出 4 月 24 日的首张和末张照片。](images/route-history.jpg)

每行照片来自一次对话，按拍摄顺序从左到右排列。浅蓝色小车出现在 **4 月 24 日的第一张照片**里（青绿色框），而“最后一张”指向同一次对话的另一张照片（黄色框）。如果只按照片与小车描述的相似度排序，模型可能一直在看起点。

InfiniSense 用 `Observation` 记录每轮对话所属的会话、先后顺序和图片引用。在 `MemoryScope` 限定的范围内，系统融合多模态向量检索与 BM25 文本检索的排名。如果初选图片遗漏了关键画面，[会话补图](src/multimodal_memory/supplement.py)可以从已召回的会话中再选一张图片。

### 对照原图，看清局部

![左侧是路线终点的街景，右侧放大了斑马线上方的信号灯，可以看清左侧亮起的绿灯。](images/signal-detail.jpg)

原图交代了信号灯与斑马线的位置关系。将同一张照片中的信号灯放大，就能看清哪盏灯亮着。模型同时看到这两个视图，可以把局部细节和对应的路口联系起来。

论文中的设计用图片 ID 指定照片，再用边界框标出需要放大的区域。图中的黄框展示了这一思路。当前仓库的[局部裁剪实现](src/multimodal_memory/detail_crops.py)会在大幅缩小的图片中部附近，沿像素差异较小的边界切分原图，并为裁剪图保留来源图片 ID。切分位置与问题内容无关。

### 保留可访问的原图

`MediaRef` 保存文件路径和内容哈希，建立索引后仍需保留原图，供模型回看。[A2 示例配置](config.a2.example.toml)设置了 `retrieval_keys = "index"`，生成的图片描述只参与检索，不会传给回答模型。该配置还为会话补图预留了两个图片名额。

*两张插图均改编自 InfiniSense 论文中的户外导航示例。*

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
