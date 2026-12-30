<h1 align="center">MemVenus</h1>

<p align="center"><strong>面向长期对话记忆中跨会话问题的延后判断</strong></p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB">
  <a href="../LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>中文</strong> · <a href="../README_zh.md">仓库首页</a></p>

<p align="center"><a href="#工作方式">工作方式</a> &nbsp;·&nbsp; <a href="#结果">结果</a> &nbsp;·&nbsp; <a href="#安装">安装</a> &nbsp;·&nbsp; <a href="#快速开始">快速开始</a> &nbsp;·&nbsp; <a href="#仓库结构">仓库结构</a> &nbsp;·&nbsp; <a href="#引用">引用</a></p>

MemVenus 是一种用于长期对话记忆的非侵入式边车记忆。它把每个会话作为带日期的条目追加进条目库、从不合并，并且只有在问题已知之后才决定展示哪些条目。

在 [LoCoMo](https://github.com/snap-research/locomo) 上，它使五个宿主平均提高 **10.4 F1 分**；在 LongMemEval 上，使两个宿主的准确率分别提高 **4.9 和 14.2 分**。

![MemVenus 总览](images/architecture.png)

## 工作方式

记忆系统把判断放在代价低的地方，而不是信息充分的地方：写入时，在任何问题出现之前就抽取、合并、压缩；读取时，只展示与问题最相似的条目。当一道题的证据散在多个会话里时，写入时被折叠掉的细节无法找回，相似度排序返回的也只是“像问题”的内容，而不是“能回答”的内容。

MemVenus 把判断推迟到问题已知之后：

1. **写入端（离线）。** 每个会话被切分为窗口，抽成带日期的条目，经过规范化（实体、来源轮次、相对时间）后追加进条目库。条目从不合并。
2. **读取端（在线）。** 问题被解析出它提到的人物与时间段；条目库被限定到这一范围；一个本地判断模型对范围内的每个条目打分，分为*相关*、*可能相关*或*其他*；选中的条目作为带日期的笔记（附来源原话）插在宿主作答提示词的问题行之前。

宿主的记忆、检索和指令保持不变，因此同一个组件可以挂到不同的记忆系统上，与宿主的对比也是受控的。

## 结果

LoCoMo 总体官方 F1（%），作答模型为 qwen-plus-2025-12-01：

| 宿主 | 单独运行 | + MemVenus | Δ |
|------|------:|-----------:|--:|
| RAG (BGE-M3) | 54.90 | 62.60 | +7.70 |
| LightMem | 50.78 | 60.86 | +10.08 |
| Mem0 | 56.91 | 60.96 | +4.05 |
| MemoryOS | 45.37 | 62.75 | +17.38 |
| A-MEM | 47.88 | 60.46 | +12.58 |
| **平均** | | | **+10.4** |

LongMemEval_S 准确率（%），344 题，gpt-5.5 判分：

| 宿主 | 单独运行 | + MemVenus | Δ |
|------|------:|-----------:|--:|
| LightMem | 80.52 | 85.47 | +4.94 |
| MemoryOS | 51.74 | 65.99 | +14.24 |

给宿主同样长度的提示词只能找回不到三分之一的增益：关键在展示*哪些*条目，而不是展示多少条。

<img src="images/radar.png" width="640" alt="LoCoMo 上按类别的分数，取五个宿主的平均">

LoCoMo 上（1,540 题）按类别的分数，取五个宿主的平均，分别为宿主单独运行，以及以 MemR³（恢复长度规则）或 MemVenus 作为读取端；每个类别依次给出官方 F1 与 gpt-5.5 判定的 ACC（0–96 量程）。MemVenus 在全部八根轴上都位于宿主平均值之外。

<img src="images/cost_quality.png" width="420" alt="LoCoMo 上的开销与效果">

LoCoMo 上的开销与效果（1,540 题，qwen-plus）：总体官方 F1 与问题已知之后每题消耗的 token 数；记忆构建不计入。颜色区分宿主；空心圆为宿主单独运行，空心方块为加 MemR³（恢复长度规则），实心三角为加 MemVenus。

## 安装

需要 Python 3.11 及以上。核心包只用标准库；只有官方 LoCoMo F1 需要 `nltk`。

```bash
git clone https://github.com/infinigence/Infini-Memory.git
cd Infini-Memory/memvenus
cp config.example.toml config.toml
```

把 `locomo10.json`（[LoCoMo](https://github.com/snap-research/locomo)）放到 `data/locomo10.json`，然后修改 `config.toml`：

- `data.locomo_path` — `locomo10.json` 的路径；
- 每个接口的 `api_key_env` — 存放密钥的环境变量名，例如 `export DASHSCOPE_API_KEY=...`。任何 OpenAI 兼容接口都可以（`base_url`、`model`、`api_key_env`）。

### 本地判断模型（Kev）

`compact_kev` 和 `compact_kev_flat` 两种读取设置用 [Kev](https://github.com/jaredpalmer/kev) 逐条判断：它是一个小模型，对每条返回一个概率，不生成文字。模型权重在 Hugging Face 上：[jaredpalmer/kev-0.8b](https://huggingface.co/jaredpalmer/kev-0.8b)（Apache-2.0，底座 Qwen3.5-0.8B-Base）。它是可选的：默认读取设置调用 OpenAI 兼容接口，不需要它。

代码固定了模型版本 `bf75a6a8848ea6960ff2ed108d9ed44c2941174f`，服务端加载的版本不对会拒绝运行。在本地 GPU 上启动（首次启动会从 Hugging Face 下载权重）：

```bash
git clone https://github.com/jaredpalmer/kev.git
cd kev && uv sync --extra serve
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f --port 8029 --device cuda
```

然后给 `run.py answer` 加上 `--read-profile compact_kev_flat --read-set kev_url=http://127.0.0.1:8029`。

运行离线测试（不调用 API）：

```bash
python -m unittest discover -s tests -t .
```

## 快速开始

```bash
# 1. 建条目库（写入端，调用构建模型）
python run.py build  --config config.toml --run-id demo-build

# 2. 带上 MemVenus 视图作答（读取端）
python run.py answer --config config.toml --run-id demo --mode memvenus --memvenus-run demo-build

# 3. 官方 LoCoMo F1
python run.py score  --config config.toml --run-id demo
```

把 MemVenus 接到各宿主（LightMem、Mem0、MemoryOS、A-MEM、MemR3、RAG）以及复现论文实验的完整步骤，见[运行手册](docs/runbook_zh.md)和 `tools/` 下的脚本。

## 仓库结构

```
src/memvenus/       核心包
  writer.py         写入端：抽取 -> 规范化 -> 对齐 -> 追加
  reader.py         读取端：解析 -> 范围 -> 选择 -> 分组 -> 视图
  store.py          只追加的条目库与操作日志
  prompts.py        全部提示词，含合成示例
  llm.py            OpenAI 兼容客户端、按请求哈希的缓存、限速
  locomo.py         LoCoMo 数据加载
  lme.py            LongMemEval 数据加载
  timeresolve.py    相对时间（"last weekend"、"two months ago"）-> 日期区间
  evaluate.py       作答上下文、指标、可选的 LLM 判分
  kev.py            本地逐条判断模型（Kev）
  cli.py            命令行
tests/              离线测试（脚本化的假模型，不调用 API）
tools/              论文用到的实验脚本
docs/
  design_zh.md      架构说明
  runbook_zh.md     完整操作手册
images/             图片
run.py              入口
config.example.toml 示例配置
```

## 测试

```bash
python -m unittest discover -s tests -t .
```

共 59 个测试；其中 5 个需要本地 Kev 服务在运行，否则跳过。不调用 API。

## 引用

```bibtex
@misc{wu2026memvenus,
  title  = {MemVenus: Deciding Late for Cross-Session Questions over Long-Term Conversational Memory},
  author = {Yuxuan Wu and Suozhao Ji and Baodong Wu and Zehao Wang and Lei Xia and Zhenhua Zhu and Boxun Li and Guohao Dai and Yu Wang},
  year   = {2026},
  note   = {Preprint}
}
```

## 许可

本目录代码由 Infinigence-AI 发布，采用 [Apache 2.0](../LICENSE) 许可。
