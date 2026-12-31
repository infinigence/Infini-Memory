# 复现 InfiniSense

[English](README.md) · [项目说明](../README_zh.md) · [结果摘要](../results/infinisense.md) · [数据字典](infinisense/README.md)

在源码仓库的 `mem-sense/` 目录下运行以下命令。前两节只用 Python 标准库。后面的实验需要本地基准数据，部分步骤会调用外部服务。

## 核对论文数值

使用 CPython 3.13 或 3.14，每次选择新的输出文件名。论文的软件和数据附件已解包为[六个文件](infinisense/)，可跳过独立工具包说明中的解压步骤。请将六个文件放在同一目录。程序会先按 [SHA256SUMS](infinisense/SHA256SUMS) 校验五个输入文件。

```bash
mkdir -p runs
python3 -I -S tools/infinisense/reproduce.py --output runs/report.json --summary runs/results.md
python3 -I -S tools/infinisense/intervene.py --paper tools/infinisense/outcomes.json --output runs/panel.json
diff -u results/infinisense.md runs/results.md
```

| 核对内容 | 输出位置 | 预期结果 |
| --- | --- | --- |
| 检索完整时，基线交付完整和不完整的题数 | `report.json` → `delivery_path.base_complete_incomplete.all` | 234、61 |
| 固定图片总数时，Locator 减去基线的得分 | `report.json` → `fixed.arms.base.locator_minus.delta` | −0.54 分 |
| 真实遗漏中，每种输入重读五次后，目标图与最近对照图的得分差 | `panel.json` → `shared.target_minus.nearest` | −0.89 分，95% 区间 [−6.61, 5.54] |
| 满足匹配要求的全部对照图 | `panel.json` → `all` | 56 道题、144 张对照图 |

[outcomes.json](infinisense/outcomes.json) 含 51 组数组，值为数字、布尔值或空值。[逐题数值仅供科学审查和非商业研究](infinisense/README.md#scope)。题目顺序、局部分组和轮次位置可能与公开基准关联。数值文件不含原图、对话、题干、答案或密钥。离线复算不能重新生成回答或判断语义评分是否正确。[结果摘要](../results/infinisense.md)列出本研究测得的数值，前人工作需查阅各自论文。

## 评测自己的选图策略

```bash
mkdir -p runs
python3 -I -S tools/infinisense/diagnose.py --example --output runs/examples.jsonl
python3 -I -S tools/infinisense/diagnose.py --input runs/examples.jsonl --summary --output runs/summary.json
python3 -I -S tools/infinisense/intervene.py --example --output runs/cases.json
python3 -I -S tools/infinisense/intervene.py --input runs/cases.json --all --draws 3 --output runs/jobs.json
```

按[选图记录格式](infinisense/README.md#audit-a-different-selector)替换示例数据，可以区分已有名额下选错了图，还是需要更多名额。[干预实验工具](infinisense/README.md#construct-and-score-matched-additions-on-a-new-system)会生成追加目标图、追加对照图和不追加图片的任务清单。请在本地保留清单和 ID 映射。新得分需要另行调用回答模型和裁判。

## 运行新实验

[完整系统](../config.infinisense.example.toml)与[校准基线](../config.infinisense-base.example.toml)共用 DeepSeek 索引，MemEye 开放题均由 GPT-5.5 判分。[第二套配置](../config.infinisense-luna.example.toml)使用 GPT-6-luna 生成检索键并单独建索引。从建索引到评测，请固定数据路径和相关配置。通用示例和 A2 示例保留原有默认值。

**调用模型可能产生费用。** 请先确认有权发送相关文本和图片，核对模型别名和服务地址。兼容端点使用 `OPENAI_API_KEY`，向量化和会话重排序使用 `DASHSCOPE_API_KEY`。下载数据时可能需要 `HF_TOKEN`。原始数据和输出请放在 Git 忽略的 `data/` 或 `runs/` 目录。运行记录可能含预测、图像引用、私有标注和本地路径。

```bash
uv sync --locked --group eval
mkdir -p runs
full=config.infinisense.example.toml
base=config.infinisense-base.example.toml
data="$PWD/runs/data/memeye"
uv run --locked --group eval multimodal-memory download --dataset memeye \
  --revision f139f89d08bf0f66986153b5ff010cac24ba383d --data "$data"
```

已有数据时，直接将 `data` 设为数据目录的绝对路径，跳过下载。以下步骤会访问模型服务。每种数据集、切分与索引配置组合只需建一次索引。各次独立运行使用不同的输出目录。沿用原目录可从中断处继续。

```bash
uv run --locked --group eval multimodal-memory build --dataset memeye --split open --data "$data" --config "$full"
uv run --locked --group eval multimodal-memory evaluate --dataset memeye --split open --data "$data" --config "$base" --output runs/base
uv run --locked --group eval multimodal-memory evaluate --dataset memeye --split open --data "$data" --config "$full" --output runs/full
```

下面两条命令先在本地检查已有记录。第一条生成汇总报告。第二条重建固定图数下的两组输入，同一题内相同的列表共用一次回答。如需重新作答和评分，在第二条命令末尾加 `--execute`。

```bash
uv run --locked --group eval python -m tools.audit_runs --data "$data" \
  --runs runs/full --base-runs runs/base --output runs/audit.json
uv run --locked --group eval python -m tools.memeye_fixed --data "$data" \
  --config "$full" --base runs/base --full runs/full --output runs/fixed
```

- 对应 MemEye 主表时，完整系统跑三轮，校准基线在开放题跑两轮、选择题跑一轮。按轮次在 `--runs` 和 `--base-runs` 后依次列出各目录。选择题从建索引开始就用 `--split mcq`，每题有四种选项顺序。使用第二套配置时单独建索引和评测，非配对分析省略 `--base-runs`。
- `memeye.macro_pct` 对 12 个分组等权平均，每个输入先平均可用的重复结果。缺失整个分组时，宏平均为空。原生 `overall_accuracy` 对成功评分的输入取平均。覆盖率和缺口修复见 `runs`、`coverage_pct` 和 `gap_repairs_across_runs`。`paired_credit` 只统计有标注图且配对评分成功的记录。
- 工具检查输入指纹、候选图范围和实际交付顺序。迁移数据后，使用 `--original-data` 指定原数据目录的绝对路径。配对归因要求各基线交付的图片和顺序一致。论文第二轮开放题基线有两题的图片列表不同。离线工具包保留了原始双轮分析、仅用首轮基线的敏感性分析和历史评分失败记录。新调用与重试可能改变结果。

### 固定回答，更换裁判

在类 Unix 系统上，沿用原运行配置并给新一轮评分单独指定目录。裁判会收到评分提示、预测及相应参考信息，原始回答保持不变。以下示例使用 DeepSeek 复评一轮开放题。

```bash
uv run --locked --group eval multimodal-memory rescore --dataset memeye --split open \
  --data "$data" --config "$full" --output runs/full --rescore-output runs/rejudged \
  --judge-model deepseek-v4.1-flash-1017
uv run --locked --group eval python -m tools.audit_runs --data "$data" \
  --runs runs/full --rescores runs/rejudged --output runs/audit-rejudged.json
```

每个来源和裁判组合使用独立的评分目录。包含基线时也要按相同顺序传入 `--base-rescores`。同一次汇总的裁判必须一致，数据要保留在原路径。选择题直接比较选项字母，无需裁判。

### Mem-Gallery 和 MEMLENS

按下表替换下载、建索引和评测命令的基准、版本和切分，每项使用独立的数据目录和输出目录。评分来源见[第三方说明](../src/multimodal_memory/evaluation/datasets/NOTICE.md)。

| 基准 | 切分 | 固定数据版本 | 配对工具的输入 |
| --- | --- | --- | --- |
| `mem-gallery` | `all` | `af912daba984e896e253016b7c7e334ef92c2a6f` | 20 段对话中的 1,711 道题 |
| `memlens` | `32k` | `afa101a1907cc37db40b50d649547964387b96b7` | 789 道题 |

Mem-Gallery 需保留建索引时的检索键缓存。原生评测用裁判打分，[直接回答工具](gallery_direct.py)重建证据，换用基准要求的回答格式，计算整条回答的精确匹配率。MEMLENS 如要复现最初的 JSON 判分，请先在**两份配置的本地副本**中都设为 `judge_model = "deepseek-v4.1-flash-1017"`，再建索引和评测。`accuracy_pct_missing_as_zero` 使用全部问题作分母。另外[三位裁判](memlens_judges.py)对相同的预测使用公开评分提示词。

```bash
uv run --locked --group eval python -m tools.gallery_direct --config "$full" \
  --data "$PWD/runs/data/mem-gallery" --base runs/gallery-base --full runs/gallery-full --output runs/direct
uv run --locked --group eval python -m tools.memlens_judges --config "$full" --judge gpt-5.5 \
  --data "$PWD/runs/data/memlens" --base runs/lens-base --full runs/lens-full --output runs/lens-gpt
```

两条命令默认只在本地检查，加 `--execute` 才会发起新请求。`gpt-5.5`、`qwen4-max`、`qwen3-vl-plus` 分别使用不同输出目录。前两者访问配置中的端点，最后一个使用百炼和 `DASHSCOPE_API_KEY`。中断后用相同输入和配置恢复，可复用已经完成的记录。这些配对工具比较校准基线与完整系统，其他历史对照和单独的 GPT-6-luna 重读实验请用离线工具包核对。
