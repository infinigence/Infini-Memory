<h1 align="center">InfiniSense</h1>

<p align="center"><strong>让智能体回看历史对话与原图，在完整场景中辨认细节。</strong></p>

<p align="center">
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB">
  <a href="../LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>中文</strong> · <a href="../README_zh.md">仓库首页</a></p>

<p align="center"><a href="#图文记忆">图文记忆</a> &nbsp;·&nbsp; <a href="#本地试用">本地试用</a> &nbsp;·&nbsp; <a href="#python-接口">Python 接口</a> &nbsp;·&nbsp; <a href="#模型服务">模型服务</a></p>

## 图文记忆

有时，用户会用一张照片里的线索指代另一张照片。假设用户在三次对话中分别分享了三条路线，想知道其中一个路口的信号灯颜色。

> 有条路线，出发时路左边有一辆方方正正的浅蓝色小车。这条路线的最后一张照片里，信号灯亮的是什么颜色？

### 先找到路线，再选对照片

![三行街景按日期排列，青绿色和黄色边框分别标出 4 月 24 日的首张和末张照片。](images/route-history.jpg)

每行照片来自一次对话，按拍摄顺序从左到右排列。浅蓝色小车出现在 **4 月 24 日的第一张照片**里（青绿色框），而“最后一张”指向同一次对话的另一张照片（黄色框）。如果只按照片与小车描述的相似度排序，模型可能一直在看起点。

InfiniSense 用 `Observation` 记录每轮对话所属的会话、先后顺序和图片引用。在 `MemoryScope` 限定的范围内，系统融合多模态向量检索与 BM25 文本检索的排名。如果初选图片遗漏了关键画面，[会话补图](src/multimodal_memory/supplement.py)可以从已召回的会话中再选一张图片。

### 对照原图，看清局部

![左侧是路线终点的街景，右侧放大了斑马线上方的信号灯，可以看清左侧亮起的绿灯。](images/signal-detail.jpg)

原图交代了信号灯与斑马线的位置关系。将同一张照片中的信号灯放大，就能看清哪盏灯亮着。模型同时看到这两个视图，可以把局部细节和对应的路口联系起来。

论文中的设计用图片 ID 指定照片，再用边界框标出需要放大的区域。图中的黄框展示了这一思路。当前仓库的[局部裁剪实现](src/multimodal_memory/detail_crops.py)会在大幅缩小的图片中部附近，沿像素差异较小的边界切分原图，并为裁剪图保留来源图片 ID。切分位置与问题内容无关。

*两张插图均改编自 InfiniSense 论文中的户外导航示例。*

## 本地试用

在 `infini-sense/` 目录下使用 Python 3.13 或更高版本和 uv。以下检查使用合成样例，无需模型密钥。

```bash
uv sync --locked --group eval
uv run --locked --group eval pytest -q tests/test_memory.py tests/test_detail_crops.py
uv run --locked --group eval multimodal-memory --help
```

## Python 接口

安装包名为 `infini-sense`，导入模块为 `multimodal_memory`，命令行为 `multimodal-memory`。下面的示例使用仓库自带的街景图片。可传入已配置的 [MemoryService](src/multimodal_memory/service.py)，也可以参考[本地测试](tests/test_memory.py)使用 Qdrant 和模拟模型。

用 `ingest` 写入**指定范围的完整历史**，再用同一服务实例调用 `query`。再次写入同一范围时，新批次会替换上一批数据。

```python
from pathlib import Path
from multimodal_memory.adapters.media import media_ref
from multimodal_memory.models import MemoryQuery, MemoryScope, Observation
from multimodal_memory.service import MemoryService


def ask_about_route(service: MemoryService) -> str:
    scope = MemoryScope(corpus_id="routes", sample_id="april")
    frame = Observation(
        corpus_id=scope.corpus_id, sample_id=scope.sample_id,
        session_id="april-24", id="last-view", sequence=0,
        text="路线的最后一张照片。",
        media=(media_ref(Path("images/signal-detail.jpg"), "crossing"),),
    )
    service.ingest(scope, [frame])
    question = "信号灯亮的是什么颜色？"
    return service.query(MemoryQuery(text=question, scope=scope)).text
```

索引建立后请保留可访问的原图。`MediaRef` 记录文件路径和内容哈希，回答模型查看图片时仍需读取文件。

## 模型服务

将 [config.example.toml](config.example.toml) 复制为 `config.toml`，运行命令时传入 `--config config.toml`。文本和图片可能发送至模型服务，使用前请核对模型名和 `base_url`。默认回答服务为 Infini-AI MaaS。

| 环境变量 | 用途 |
| --- | --- |
| `OPENAI_API_KEY` | 访问已配置的 OpenAI 兼容回答服务 |
| `DASHSCOPE_API_KEY` | 图文向量化和可选的重排序 |
| `HF_TOKEN` | 下载需要授权的数据集 |

[A2 示例配置](config.a2.example.toml)为会话补图预留了两个图片名额。启用 `retrieval_keys = "index"` 后，生成的图片描述只用于检索，回答模型仍查看原图。

### 数据与许可

使用 `eval` 依赖组可分别下载数据集、建立索引和评测。数据默认保存在 Git 主工作树的 `data/multimodal_memory/` 下。代码采用 [Apache 2.0](../LICENSE) 许可，第三方评分提示词的许可见[单独声明](src/multimodal_memory/evaluation/datasets/NOTICE.md)。
