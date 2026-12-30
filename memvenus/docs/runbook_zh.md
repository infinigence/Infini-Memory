# MemVenus 运行手册（LoCoMo 实验）

本文件是从项目 README 拆出的完整操作细节：配置、与各宿主的对接、同预算对照、Kev 设置、指标与约定。返回 [README](../README.md)。

## 准备

1. `cp config.example.toml config.toml`。密钥不写进配置：每个接口写一个密钥名（`api_key_env`），先查环境变量，再查 `paths.secrets_file` 指向的 TOML（`secrets.toml` 里的 `[secrets]` 表）。
2. 跑离线测试：`python -m unittest discover -s tests -t .`

正式运行时把实际配置放在 `config.toml`，代码目录即为本仓库的 `memvenus/`。

## LightMem + 条目库（LoCoMo 多跳，官方 F1）

```
# 1. 重建 LightMem 当时的多跳作答提示词（不调接口；逐题核对 answer_cache 里的哈希或存档的检索数）
python tools/dump_lightmem_prompts.py <LightMem 冻结 run 目录> <输出目录> --categories 1 --gpu 4
# 2. 建条目库（10 段对话并行，每段按时间顺序逐会话处理；中断后同一个 run id 续跑）
python run.py build --config $CFG --run-id <条目库 run>
# 3. 作答：LightMem 存档答案 / 原版重跑 / 原版 + 条目库视图
python run.py import-lightmem --config $CFG --run-id <作答 run> --categories 1
python run.py answer --config $CFG --run-id <作答 run> --mode lightmem --host-context <提示词 jsonl>
python run.py answer --config $CFG --run-id <作答 run> --mode lightmem+memvenus --memvenus-run <条目库 run> --host-context <提示词 jsonl>
# 4. 官方 F1 和逐题配对比较
python run.py score --config $CFG --run-id <作答 run>
python run.py compare --config $CFG --run-id <作答 run> --tags lightmem_saved,lightmem,lightmem_memvenus --dev-samples conv-50
```

- `lightmem+memvenus` 的请求和 LightMem 原版完全一样（整段提示词作为一条 system 消息，温度 0，关思考），只在 `Question:` 一行之前插入条目库视图，LightMem 的检索结果和作答规则都不动。
- `lightmem_relaxed` / `lightmem_relaxed+memvenus` 是敏感性分析：把 LightMem 的第 8 条规则（答案不超过 5–6 个词）换成"清单题逐项列出"。官方多跳 F1 按逗号切分、每个标准项取最好的匹配，多列不扣分，所以这条规则会压住清单题的分数。两组都换，比较才公平。
- `compare` 按题配对，给出差值和 bootstrap 95% 置信区间，并把开发用的对话（conv-50）单独列出。
- 一键流程：`tools/run_lightmem_memvenus.sh <条目库 run 目录> <作答 run 目录>`（先核对条目库齐全，再作答、打分、比较）。

### 同预算对照：普通事实旁路（`lightmem+plainfacts`）

```
tools/run_plainfacts_control.sh <条目库 run 目录> <条目库组作答 run 目录> <对照组作答 run 目录>
```

对照组只拿掉条目库结构，其余都和条目库组一样：
- **抽取相同**：事实直接从条目库 run 的审计文件 `sessions/session_XX.json` 读出（每个窗口抽到的记录和实体），不调接口，和条目库组的抽取完全一致。
- **拿掉的结构**：
  - 不对齐，同一件事说几次就有几条；
  - 每条只留"讲述日期 + 一句话"，去掉主语、类型、时间段、实体字段和代码算出的日期；
  - 不做按项合并，也不做代码计数。
- **读取花费相同**：
  - 同样解析问题，直接复用条目库组的缓存响应，两组完全一致；
  - 同样按人名圈定范围（在事实文本里找名字）；
  - 同样的逐条 yes / maybe / no 判断，同样每批 80 行；
  - 视图同样最多 60 条，每条同样带原话（是 3 句，可能 1 句）。
- **插入位置相同**：插在 LightMem 提示词里同一个位置，只有标题不同（"Memory notes…"）。

脚本会把另外三组答案（LightMem 存档、重跑、条目库）拷进对照组目录并核对哈希，最后输出两份比较：对 LightMem 的 `compare.md`，以及条目库对对照组的 `compare_memvenus_vs_control.md`。

### 省 token 的设置（`compact`）

读取和写入各有两套设置：`v0` 是上面结果用的那套，也是默认值；`compact` 做同样的步骤，但少花 token。

**读取**（`answer --read-profile compact`，单项可用 `--read-set key=value` 覆盖，见 `reader.READ_PROFILES`）：
- 条目行变短：只留讲述日期和一句话，去掉编号、类型、时间段、会话号；同一天讲的条目共用一个日期标题。
- 每批按长度装（约 3200 token，最多 150 行），批数尽量少、各批大小相近。
- 条目在批内按 1..N 编号；模型只列"是"（带标签）和"可能"（只给编号），"否"只报数量。三者加起来要等于 N（允许 10% 误差），对不上就带着错误重问；第三次仍对不上就照收。
- 不再调模型合并：按标签在代码里归组。
- 视图里每句原话只引一次；"是"的条目最多引 2 句，"可能"的 1 句。
- 条目库没有对齐时（`--write-profile compact`），计数题不再给"Entry count"，只说列出的条目可能重复。
- `prefilter_k`：按词重合只判断前 k 条，默认关。在 LoCoMo 多跳上，每个 k 都会丢证据。

**写入**（`build --write-profile compact`）：
- 抽取用短键（`who`、`when`、`ents`、`aka`、`desc`、`qty`），不要领域、记录编号和模型估的日期；相对时间仍由代码按"when"换算。
- 单次抽取上限 2000 token。不复读的窗口一般不到 1,300 token；复读循环截断后的处理和 v0 相同。
- 默认不对齐（`--align on` 可打开）。打开时只把同名、同别名的实体和同条目名、共享实体的记录当候选，没有候选就不调模型（`align_trigger = strict`）。

每个 run 会把读取设置写进 `read_settings.json`、写入设置写进 `build_settings.json`；同一个 run 不能换设置续跑。

```
tools/check_v0_replay.sh <v0 作答 run> <mode> <条目库 run> <新诊断目录>   # 默认设置离线重放，答案和视图须逐字一致
tools/estimate_compact.py ...                                          # 不调接口，用 v0 的筛选结果估算 compact 读取的 token
tools/run_compact_read.sh <条目库 run> <v0 条目库作答> <v0 平铺作答> <输出前缀>       # 第 1 步：只换读取
tools/run_compact_build_answer.sh <compact 条目库> <v0 条目库> <v0 条目库作答> <第 1 步前缀> <输出前缀> [arms]
                                                                       # 第 2 步：compact 建库 + compact 读取
tools/compare_extraction.py <条目库 run A> <条目库 run B>                   # 两次建库逐窗口比较抽取
```

### 用 Kev 做逐条判断（`compact_kev`）

`--read-profile compact_kev` 和 compact 一样，只是逐条判断交给本地的 [Kev](https://github.com/jaredpalmer/kev)，不再调 qwen-plus。权重在 Hugging Face 上（[jaredpalmer/kev-0.8b](https://huggingface.co/jaredpalmer/kev-0.8b)），启动命令见 README。Kev 是只输出概率的判断模型，用 `python -m kev.serve` 启动。
- 每条记录单独问一次"能否用来回答这道题"，Kev 返回概率。
- 取范围内前 12% 的条目（至少 10 条）：其中前 35% 记"相关"，其余记"可能"。
- 模型版本固定在 `kev_run`，服务端加载的不是这个版本就拒绝运行。
- Kev 的结果缓存在 `cache/kev/probs.jsonl`，每个请求一行（键和概率），调用记录写进 `usage_kev.jsonl`。前 1,000 个请求的完整请求和回复另存在 `cache/kev/requests_sample.jsonl`。
- 较早的运行是每个请求一个 `<键>.json`，仍能直接读取；`tools/compact_kev_cache.py <旧目录> <新目录>` 把它转成紧凑格式，键和概率不变。
- 服务地址用 `--read-set kev_url=...` 指定。

```
KEV_URL=http://127.0.0.1:8029 tools/run_kev_select.sh <compact 条目库> <v0 条目库作答> <compact 比较目录> <输出前缀>
tools/kev_relevance.py pairs|score|report ...                          # 不调接口，离线比较 Kev 和 qwen-plus 的选择
READ_PROFILE=compact tools/check_v0_replay.sh ...                       # 用指定的读取设置离线重放
KEV_CACHE=<新目录> READ_PROFILE=compact_kev tools/check_v0_replay.sh ...  # 用转换后的 Kev 缓存离线重放
```

### E1：LightMem 加组件，类别 1–4

`tools/run_e1_lightmem.sh` 在类别 2–4 上跑 LightMem + 组件（`compact_kev_flat`），多跳沿用 kevflat 那次的答案，对照 LightMem 存档答案，按类别报官方 F1 和配对置信区间（全部和留出）。LightMem 的作答提示词用 `tools/dump_lightmem_prompts.py --categories 1,2,3,4` 导出。结果见 `results/e1_lightmem_cat1234.md`。

```
KEV_URL=http://127.0.0.1:8029 tools/run_e1_lightmem.sh <compact 条目库> <kevflat 作答 run> <输出前缀> [--keys k1,k2]
tools/register_e1.py <输出前缀> [--write]                               # 核对并登记进 index.json（先备份）
```

### E4：检索后过滤的对照（`candidates=similarity`）

和当前架构只差“怎么选候选”：不按问题里的人和时间圈定范围，而是用 bge-m3 从整本条目库里取和问题最相似的 k 条（`tools/embed_candidates.py` 事先排好，存成 `candidates.jsonl`），再交给同一个 Kev 判断，选中条数沿用圈定范围的预算（范围的 12%、至少 10 条，不超过 k），生成同一种平铺视图。
- 读取设置：`--read-profile compact_kev_flat --read-set candidates=similarity --read-set cand_k=90 --read-set cand_file=<目录>/candidates.jsonl`；候选文件的 sha256 记进 `read_settings.json`。
- `answer --views-only` 只生成视图和证据覆盖率（`views.<mode>.jsonl`），不作答，也不调模型接口（解析问题的回复必须已在缓存里）。
- 每题的 trace 里新增 `candidate_coverage`：送去判断的候选背后的证据轮次占比。

```
tools/embed_candidates.py <compact 条目库> <新目录> --categories 1,2,3,4 --gpu 7      # bge-m3 排序，不调接口
tools/run_e4.sh views   <候选目录> <输出前缀>                                    # 三组（scope / sim30 / sim90）的视图和覆盖率
tools/run_e4.sh answer  <候选目录> <输出前缀> <类别> [k ...]                       # 花钱：sim 组作答
tools/run_e4.sh compare <输出前缀> <类别> [k ...]                                  # 和当前架构、LightMem 按类别比官方 F1
tools/register_e4.py <输出前缀> <读取侧目录> [--write]                            # 核对并登记进 index.json（先备份）
```

结果见 `results/e4_retrieve_then_filter.md`。

### 平铺视图（当前架构）

`view_format = "flat"` 的视图里，每条记录的写法和 compact 一样，但不按项归组，也不给"Matching items"或"Entry count"之类的数字：
- 先列"相关"的条目，再列"可能相关"的条目，各按讲述日期排序；
- 插进宿主提示词时，用笔记的标题。

对应的读取设置：
- **`compact_kev_flat`：当前架构**，Kev 逐条判断；
- `compact_flat`：备选，qwen-plus 逐条判断，不需要 GPU。

配置文件里的默认读取设置仍是 `v0`，这样不带 `--read-profile` 的命令（比如 `check_v0_replay.sh`）照旧能复现旧结果。跑当前架构时，要显式加上 `--read-profile compact_kev_flat`。

`tools/run_kev_flat.sh` 用同一份 Kev 结果（`--kev-offline`）比较平铺和归组两种视图。结果见 `results/flat_vs_grouped_view.md`：官方 F1 +3.44，严格分数 +4.16，两项都显著。

## 其他作答方式（不依赖宿主）

| mode | 作答模型看到的上下文 | 用途 |
|---|---|---|
| `memvenus` | 只有条目库视图（附原话） | 条目库本身能做到什么 |
| `oracle` | 标注的证据轮次 | 上限 |
| `full` | 整段对话 | 强基线 |
| `full+memvenus` | 整段对话 + 条目库视图 | 原文全在，加上结构化视图还能不能涨分 |
| `host` / `host+memvenus` | 任意宿主的检索结果（+ 视图），`--host-context` 每行 `{"key", "question", "context"}` | 其他宿主 |

`judge` 是可选的 LLM 判分（提示词和基线逐字相同）；主指标是官方 F1。

## 指标

- 官方 F1：多跳题按逗号切成子答案，对每个标准子答案取预测里最好的 token F1（Porter 词干），再取平均。
- 写入覆盖率：标注证据轮次有多少进了条目库；筛选覆盖率：有多少属于被选中的条目；读取覆盖率：有多少作为原话出现在视图里。三者分开，才能看出漏在写入、筛选还是展示。
- 清单题条目召回率：关键词粗匹配，辅助参考。

## 约定

- 每次命令都写进 `<runs_dir>/<run-id>/`，留一份 `manifest.<命令>.<时间>.json`（代码、提示词、数据哈希和模型配置）；建条目库和作答时把代码打包成 `code_snapshot*.tgz`。
- 答案只追加，按题号断点续跑；`score` 从答案重新计算。同一个条目库 run 不能换写入设置或写入提示词续建。
- 响应按请求哈希缓存在 run 目录下，同样的请求不再花钱；`--offline` 只用缓存。
- 开发时看过 conv-50（前 5 个会话的条目库和它的 3 道多跳题），提示词规则也参考了 LightMem 在 LoCoMo 多跳上的错题类别。所以 conv-50 算开发集，其余 9 段对话的结果才是干净的。
- 建条目库并发 8，并限制每秒最多 1 个请求；短请求（作答）并发 3。
- 抽取会死循环：qwen-plus 用接近贪心的采样（温度 0.1、top_p 0.1）加 JSON 模式时，某些片段会把已经覆盖过的轮次反复改写成"X feels…""X values…"之类的记录，一直写到 max_tokens 上限。重试同一请求会得到同样的结果。现在的处理：
  - 每个窗口限定记录条数，单次抽取最多 4000 token；
  - 截断后不丢弃，用 `salvage_partial_json` 取回完整的记录，从最后一条引用新轮次的记录处截掉复述循环，再把之后没覆盖到的轮次单独重抽（最多两层）；
  - 截断的响应也记进用量条目库和缓存。

  每个会话的截断次数、截掉的条数、重抽的轮次数都记在 session_done 的 stats 里。诊断见 `tools/probe_truncation.py`。
- `tools/build_until_complete.sh`：建条目库中断就续跑，按 ops.jsonl 里的 session_done 判断是否完成；某一轮没有新完成的会话就停，不白花钱。

## 消融（待做）

- `build --no-align`：抽取完全一样，只跳过对齐，读取不变。用来单独衡量对齐这一步，而上面的普通事实旁路拿掉的是整个条目库结构。
- 视图去掉原话：衡量涨分里有多少只是因为把原始对话又给了一遍。
