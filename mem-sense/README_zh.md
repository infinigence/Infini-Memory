<h1 align="center">Mem-Sense</h1>

<p align="center"><strong>InfiniSense: Bridging the Visual Evidence Gap in Multimodal Memory</strong></p>

<p align="center">
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB">
  <a href="../LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>中文</strong> · <a href="../README_zh.md">仓库首页</a></p>

<p align="center"><a href="results/infinisense.md">论文结果</a> · <a href="#离线复算">离线复算</a> · <a href="tools/README_zh.md">重跑实验</a> · <a href="#系统架构">系统架构</a> · <a href="#python-接口">Python 接口</a></p>

Mem-Sense 是 **InfiniSense** 的开源实现。检索找到了正确的对话，回答模型仍可能看不到关键照片。论文分别检查检索命中了什么、模型实际看到了什么，以及回答得分发生了怎样的变化。

> 在起点有一辆浅蓝色小车的那条路线上，最后一张照片里最显眼的是什么？

![路线 7 的案例。基线只交付了前三个位置的照片，InfiniSense 补上最后一张，画面中是人行横道。](images/route.svg)

小车用来确定路线，“最后一张”指向另一幅画面。在这道 MemEye 导航题中，末张照片排在第 14 位，既没进入前十个常规位置，也没被两个会话补图位置选中。InfiniSense 三轮都补回了它，只有第三轮用到了局部放大。

## 离线复算

在 `mem-sense/` 下使用标准 CPython 3.13 或 3.14。[复算工具包](tools/infinisense/README.md)和[逐题数值](tools/infinisense/outcomes.json)已经解包，无需安装依赖、配置密钥或下载基准。每次运行请使用新的输出文件名。

```bash
mkdir -p runs
python3 -I -S tools/infinisense/reproduce.py --output runs/report.json --summary runs/results.md
python3 -I -S tools/infinisense/intervene.py --paper tools/infinisense/outcomes.json --output runs/panel.json
```

将 `runs/results.md` 与[仓库内的结果摘要](results/infinisense.md)对照。第二条 Python 命令会重新筛出 56 道符合条件的遗漏题和 144 张候选对照图。逐题数值保留了顺序和局部分组，可能与公开基准关联，不含图像、对话、题干或答案。若要重新运行模型或检查自己的选图策略，请看[实验指南](tools/README_zh.md)。

## 模型实际看到了什么

<p align="center"><img src="images/delivery.svg" width="460" alt="295 道题的检索结果包含全部线索图，其中 234 道交付完整，61 道有遗漏。三轮都补齐的有 15 道。"></p>

在 **371 道 MemEye 开放题**中，295 道题的检索结果包含全部标注图，但校准基线在其中 61 道题上漏掉了至少一张。如果允许追加两张图，有 57 道题可以补齐。InfiniSense 三轮分别补齐了 **16、18、22 道**。

另一项实验保持每题的图片总数不变，每补入一张图就移除末尾的一张。完整覆盖题数从 238 增至 259，**提高 5.66 个百分点**。回答得分平均变化 **−0.54 分**，配对 95% 区间为 −3.50 至 +2.29。该结果尚不能说明覆盖率提高会带来回答得分提升。

| 基准与指标 | 校准基线 | InfiniSense |
| --- | ---: | ---: |
| MemEye，DeepSeek，选择题宏平均 EM | 84.21 | 88.96 |
| MemEye，DeepSeek，开放题宏平均 J | 78.82 | 79.81 |
| MemEye，GPT-6-luna，选择题宏平均 EM | — | 91.29 |
| MemEye，GPT-6-luna，开放题宏平均 J | — | 78.55 |
| Mem-Gallery，直接回答 EM | 56.28 | 55.99 |
| MEMLENS 32K，四位裁判的准确率范围 | 68.44–70.34 | 71.48–73.26 |

表中均为百分制。MemEye 对 12 个分组等权平均，EM 表示精确匹配，J 为 GPT-5.5 按评分规则给出的得分。GPT-6-luna 的基线来自[单独的配对重读实验](results/infinisense.md#gpt-6-luna-on-paired-frozen-inputs)。MEMLENS 的范围反映四位裁判对同一批回答的评分差异。

## 系统架构

![图文索引和混合检索产生基线证据。Locator 返回图片 ID，Zoomer 返回局部坐标，回答模型看到原始像素。](images/architecture.png)

1. **索引与检索。** 设为 `retrieval_keys = "index"` 后，[图片描述](src/multimodal_memory/indexing/retrieval_keys.py)只用于检索，不进入回答提示词。[倒数排名融合](src/multimodal_memory/retrieval/fusion.py)合并可见历史内的向量和 BM25 排名。
2. **组装基线证据。** [按排名选图](src/multimodal_memory/evidence.py)时最多容纳十张图，含问题自带的图片。[会话补图](src/multimodal_memory/supplement.py)另有两个位置。两步共享 4 MiB 图片预算，原图还可附带自动生成的细节图。
3. **定位缺失画面。** [Locator](src/multimodal_memory/referents.py)提取问题中的外观与顺序线索，在已召回会话的前 60 张预览图中匹配图片 ID。它保留基线顺序，最多追加两张原图，每张附带最多 512 个字符的来源文本。
4. **查看局部细节。** [Zoomer](src/multimodal_memory/zoom.py)最多查看两张已经交付的匹配图，各返回一个边界框或空值。放大图紧跟对应原图。即使取框失败，已经匹配的低清图也可提升为高清。两个辅助模块都不向回答模型提供答案。

## 本地试用

在 `mem-sense/` 下使用 uv 和 Python 3.13 或更高版本。以下测试使用本地数据和模拟服务。

```bash
uv sync --locked --group eval
uv run --locked --group eval pytest -q tests/test_infinisense.py tests/test_retrieval_keys.py
uv run --locked --group eval multimodal-memory --help
```

[论文完整配置](config.infinisense.example.toml)开启 Locator 和 Zoomer，[配对基线](config.infinisense-base.example.toml)共用同一索引并关闭二者。[GPT-6-luna 配置](config.infinisense-luna.example.toml)单独建索引，每次调用最多查看 50 张预览图。[实验指南](tools/README_zh.md) · [复算协议与数据字典](tools/infinisense/README.md)

## Python 接口

安装包名为 `mem-sense`，导入模块为 `multimodal_memory`，命令行为 `multimodal-memory`。以下单图示例用[信号灯图片](images/signal-detail.jpg)演示另一个问题。可传入已配置的 [MemoryService](src/multimodal_memory/service.py)，也可以参考[本地测试](tests/test_memory.py)使用 Qdrant 和模拟模型。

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
| `OPENAI_API_KEY` | 配置端点上的回答、索引描述、定位、放大和评分服务 |
| `DASHSCOPE_API_KEY` | 图文向量化、会话重排序及可选的 Qwen3-VL-Plus 裁判 |
| `HF_TOKEN` | 下载需要授权的数据集 |

### 图片预算如何分配

[A2 示例配置](config.a2.example.toml)设置了 `max_images = 12` 和 `supplement_image_slots = 2`。问题只含文字时，首轮最多选入十张图，另留两个位置给会话补图。字节数和 token 预算可能进一步减少入选数量。建索引和查询时，请保持检索键配置一致。

### 数据与许可

使用 `eval` 依赖组可分别下载数据集、建立索引和评测。数据默认保存在 Git 主工作树的 `data/multimodal_memory/` 下。代码采用 [Apache 2.0](../LICENSE) 许可。[逐题数值](tools/infinisense/README.md#scope)仅供科学审查和非商业研究。图片和评分提示词保留[上游条款](src/multimodal_memory/evaluation/datasets/NOTICE.md)。
