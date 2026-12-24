<h1 align="center">InfiniSense</h1>

<p align="center"><strong>让智能体回看历史对话与原图，在完整场景中辨认细节。</strong></p>

<p align="center">
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB">
  <a href="../LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>中文</strong> · <a href="../README_zh.md">仓库首页</a></p>

<p align="center"><a href="#图文记忆">图文记忆</a> &nbsp;·&nbsp; <a href="#系统架构">系统架构</a> &nbsp;·&nbsp; <a href="#本地试用">本地试用</a> &nbsp;·&nbsp; <a href="#python-接口">Python 接口</a> &nbsp;·&nbsp; <a href="#模型服务">模型服务</a></p>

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

*两张插图均改编自 InfiniSense 论文中的户外导航示例。黄框展示了论文中根据问题定位放大区域的思路。*

## 系统架构

路线问题中，浅蓝色小车是**定位会话的线索**，最后一张照片里的信号灯才是**回答问题的依据**。InfiniSense 在写入、召回和交付三个阶段保留检索单元与原始对话的关联，让模型能从线索回到原图。

![InfiniSense 论文架构图，展示写入、混合召回、图片定位与局部放大。](images/architecture.png)

*[查看高清原图](images/architecture.png) · 论文原图沿用同一条路线，问的是最后一张照片中最显眼的交通设施，上文示例问的是信号灯颜色。*

### 从对话到回答

1. **写入。** [切分模块](src/multimodal_memory/indexing/chunking.py)将长对话拆成文本片段，为每张图片创建独立的视觉单元，并保留它们所属的原始记录。设置 `retrieval_keys = "index"` 后，即使用户没有在对话里写过“浅蓝色小车”，系统也可以通过图片描述找到它。描述只用于检索。
2. **召回。** [MemoryScope](src/multimodal_memory/models.py) 限定可见历史。向量检索寻找画面或语义相近的内容，BM25 匹配关键词。[倒数排名融合（RRF）](src/multimodal_memory/retrieval/fusion.py)根据候选项在两份列表中的名次合并排序，再限制同一条记录入选的数量，给路线中的其他对话留出位置。
3. **交付。** [证据组装模块](src/multimodal_memory/evidence.py)根据排序结果回查原始图文，在图片数量、字节数和 token 预算内选择内容。[应用层](src/multimodal_memory/runtime/application.py)还可以从已召回的会话中补图，并为局部裁剪图标注原图 ID。

### 论文如何引导模型查看细节

论文把定位任务交给两个辅助智能体。一个从候选缩略图中选出**图片 ID**，另一个在选中的图片上标出**局部边界框**。系统按指示追加遗漏的照片或裁剪图，保留已有证据及其顺序。辅助调用失败或返回格式无效时，模型仍可使用原有证据。

当前实现遵循这一设计。开启 `referent_enabled = true` 后，**指称解析（Locator）**（[referents.py](src/multimodal_memory/referents.py)）先由一个纯文本分解器列出问题指名的条目，再由匹配器查看已召回会话中每张图片的低清预览，为每个条目返回一个图片 ID 或 null；尚未交付的匹配图片会连同其原 turn 文本的前 512 个字符一起追加（最多 `referent_slots` 张）。开启 `zoom_enabled = true` 后，**放大（Zoomer）**（[zoom.py](src/multimodal_memory/zoom.py)）查看最终证据中已匹配的图片（最多 `zoom_images` 张）和问题，为每张图返回一个框或 null；系统从原图裁出该框，放大（不超过 `zoom_max_scale`，长边不超过 `image_max_edge`），以高细节紧跟在原图之后交付。两个辅助模块只返回图片 ID 或框，生成的描述不进入回答模型；任何失败都不会改变原有证据。两个开关默认关闭；补充图片仍由会话内重排序选择，旧的[低对比度边界](src/multimodal_memory/crop_boundary.py)切分仍用于历史裁剪。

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

### 检查一次查询

要回看某个时间点的记忆，可以用 `allowed_session_ids` 限定会话，用 `max_sequence` 指定最后一条可见记录（含该条），无需重新写入历史。把上例中最后的 `return` 替换为以下代码，即可检查 4 月 24 日这次查询。

```python
    visible = MemoryScope(
        corpus_id=scope.corpus_id, sample_id=scope.sample_id,
        allowed_session_ids=("april-24",), max_sequence=0,
    )
    result = service.query(MemoryQuery(text=question, scope=visible))
    for hit in result.trace.get("hits", []):
        print(hit["observation_id"], hit["unit_id"], hit["channels"])
    print(result.citations)
    return result.text
```

先在候选列表中查找 `last-view`，再看哪些检索通道命中了这条记录。文本和图片各有独立的单元 ID，因此同一条记录可能出现两次。命中后，图片仍可能因预算限制而未进入模型上下文。`citations` 记录回答引用的来源，不能据此还原模型看过的全部图片。

## 模型服务

将 [config.example.toml](config.example.toml) 复制为 `config.toml`，运行命令时传入 `--config config.toml`。文本和图片可能发送至模型服务，使用前请核对模型名和 `base_url`。默认回答服务为 Infini-AI MaaS。

| 环境变量 | 用途 |
| --- | --- |
| `OPENAI_API_KEY` | 访问已配置的 OpenAI 兼容回答服务 |
| `DASHSCOPE_API_KEY` | 图文向量化和可选的重排序 |
| `HF_TOKEN` | 下载需要授权的数据集 |

### 图片预算如何分配

[A2 示例配置](config.a2.example.toml)设置了 `max_images = 12` 和 `supplement_image_slots = 2`。问题只含文字时，首轮最多选入十张图，另留两个位置给会话补图。字节数和 token 预算可能进一步减少入选数量。建索引和查询时，请保持检索键配置一致。

### 数据与许可

使用 `eval` 依赖组可分别下载数据集、建立索引和评测。数据默认保存在 Git 主工作树的 `data/multimodal_memory/` 下。代码采用 [Apache 2.0](../LICENSE) 许可，第三方评分提示词的许可见[单独声明](src/multimodal_memory/evaluation/datasets/NOTICE.md)。
