<h1 align="center">InfiniMemory</h1>

<p align="center"><strong>面向智能体的长期记忆管理器，用 Markdown 文档按主题组织记忆。</strong></p>

<p align="center">
  <img alt="Python 3.13+" src="https://img.shields.io/badge/Python-3.13%2B-3776AB">
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
  <a href="https://pypi.org/project/infini-memory/"><img alt="PyPI" src="https://img.shields.io/pypi/v/infini-memory"></a>
  <a href="https://arxiv.org/abs/2606.10677"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2606.10677-b31b1b"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>中文</strong> · <a href="../README_zh.md">仓库首页</a></p>

<p align="center"><a href="#快速开始">快速开始</a> &nbsp;·&nbsp; <a href="#文档管理">文档管理</a> &nbsp;·&nbsp; <a href="#配置">配置</a> &nbsp;·&nbsp; <a href="#存储后端">存储后端</a> &nbsp;·&nbsp; <a href="#架构">架构</a> &nbsp;·&nbsp; <a href="#引用">引用</a></p>

用户原本希望每天收到简报，后来改成了每周一次。InfiniMemory 把相关偏好放在一起维护，让智能体既能按新频率安排简报，也能回查最初的要求。

| 阶段 | 记忆如何变化 |
| --- | --- |
| 写入 | 从对话中提取事实，追加到 `CURRENT` 缓冲文档。 |
| 维护 | 结合已有条目核对新旧信息，更新偏好，按需拆分或合并主题文档。 |
| 读取 | 使用智能体工具或 BM25 检索缓冲区和主题文档，根据时间与来源理解上下文。 |

## 快速开始

安装 Python 包，并在环境中设置 `OPENAI_API_KEY`。默认模型为 `gpt-5-mini`。示例在本地保存文件，并将文本发送给配置的模型。

```bash
python -m pip install infini-memory
```

跨会话读写时保持 `store` 和 `user_id` 一致。同一存储空间中的不同用户各自维护独立的记忆。

```python
from infini_memory_classic import Memory

memory = Memory()
scope = dict(store="briefings", user_id="alice")
memory.add("请在每周五给我发简报。", **scope)
results = memory.search("应该什么时候发简报？", **scope)
print(results)
```

**验证跨会话记忆。** 在 `infini-memory-manager/` 下运行 `uv run python examples/chat_with_memory.py` 启动[对话示例](examples/chat_with_memory.py)。告诉助手一项偏好，输入 `exit`，重新启动后再询问这项偏好。示例每轮都提取记忆，实际应用可以合并多轮对话以减少模型调用。

如需分别调度提取、维护和检索，请参阅 [mem_flow 引擎](src/mem_flow/README_zh.md)。

## 文档管理

沿用上面的 `memory` 和 `scope` 查看已存储的文档。

```python
docs = memory.list(**scope)
print(memory.count(**scope), memory.stats(**scope))
if docs:
    doc = memory.get(docs[0]["id"], **scope)
    print(doc["content"])
```

| 操作 | API |
| --- | --- |
| 读取所有文档或查看变更历史 | `get_all(**scope)` · `history(**scope)` |
| 修订文档 | `update(doc_id, content, summary, **scope)` |
| 列出存储空间中的用户 | `list_users(store="briefings")` |

<details>
<summary>删除方法及影响范围</summary>

- `delete(doc_id, **scope)` 删除单篇文档。
- `delete_all(**scope)` 清空用户文档，保留用户目录。
- `delete_user(**scope)` 删除该用户在指定存储空间中的数据。
- **`reset()` 删除所有存储空间中全部用户的数据。**

</details>

## 配置

### 编程方式（推荐用于库集成）

```python
from infini_memory_classic import Memory

memory = Memory(
    base_url="https://api.openai.com/v1",  # 自定义端点
    model="gpt-5-mini",                   # LLM 模型
    data_root="my_memory_data",            # 文档存储位置
    search_strategy="AGENTIC",             # 检索策略
    markdown_length=2000,                  # 文档拆分 token 阈值
)
```

### TOML 配置文件（用于独立部署）

将[模板](config/config.example.toml)复制为 `config/config.toml`。如需读取环境变量，请删除值为空的 `openai_api_key` 和 `openai_base_url` 配置项。

```python
from pathlib import Path
from infini_memory_classic import InfiniMemory, InfiniMemoryConfig

cfg = InfiniMemoryConfig(config_file=Path("config/config.toml"))
mem = InfiniMemory()

mem.add("请在每周五给我发简报。", store="briefings", user_id="alice", cfg=cfg)
result = mem.search("简报", store="briefings", user_id="alice", cfg=cfg)
```

`config.toml` 中的关键字段：

```toml
[llm]
model = "gpt-5-mini"

[memory]
enabled = true
data_root = "data"
markdown_length = 1000
search_strategy = "AGENTIC"
```

## 存储后端

InfiniMemory 支持两种存储后端：

### 本地文件系统（默认）

无需额外配置，文档以普通文件存储在磁盘上：

```python
memory = Memory(data_root="my_data")
```

### S3 兼容对象存储

支持 AWS S3、SeaweedFS、MinIO 等 S3 兼容服务。

安装 S3 依赖：

```bash
python -m pip install "infini-memory[s3]"
```

编程方式配置：

```python
memory = Memory(
    storage_type="s3",
    s3_endpoint="http://your-s3-endpoint:8333",
    s3_bucket="infini-memory",
    s3_access_key="your-access-key",
    s3_secret_key="your-secret-key",
)
```

或通过 `config.toml` 配置：

```toml
[storage]
storage_type = "s3"
s3_endpoint = "http://your-s3-endpoint:8333"
s3_bucket = "infini-memory"
s3_access_key = ""
s3_secret_key = ""
```

如果 bucket 不存在会自动创建。

## 架构

### 主题文档格式

InfiniMemory 将持久化记忆存储为主题文档，每个文档将相关的事实、偏好和事件线索分组到一个共享主题下。文档包含元数据头（`id`、`summary`、`token_count`、`created_time`、`update_log`、`aux`）和分层正文。正文使用主题和子主题标题来组织记忆条目，每个条目以可解析的签名 `<seq=..., time=..., source=...>` 作为前缀，保留时间顺序、来源信息和修订上下文。

<p align="center">
  <img src="images/Memory_Document_Format.svg" width="500" alt="主题文档格式">
</p>

### 写入路径

写入与整合流水线将高频写入与低频结构维护分离。新记忆首先追加到 `CURRENT` 缓冲区，然后定期整合到主题文档库中。

<p align="center">
  <img src="images/Memory_Extraction_Consolidation.svg" width="500" alt="记忆写入与整合流水线">
</p>

1. **提取**：LLM 从对话中提取关键信息，转为结构化 Markdown
2. **追加**：新内容追加到 `CURRENT` 缓冲文档
3. **重写**：当缓冲区超过 token 阈值或时间窗口时，按主题聚合内容为 `REWRITE_CURRENT`
4. **拆分更新**：规划器将重写后的内容路由到主题文档（新建或更新已有文档），解决矛盾并保留元数据
5. **合并**：相似主题的小文档定期合并，刷新摘要和元数据

### 读取路径

InfiniMemory 支持两种检索变体。

**混合检索（LLM 摘要 + BM25 分区）：** LLM 通过摘要相关性选择候选文档，BM25 从剩余文档中补充词法匹配的分区。

<p align="center">
  <img src="images/Memory_Retrieval_BM25.svg" width="500" alt="混合检索：LLM 摘要 + BM25 分区">
</p>

**智能检索（Agentic Retrieval）：** LLM 代理迭代调用记忆工具（`grep`、`grep_doc`、`search`、`list_docs`、`read_lines`）来搜索、验证和扩展主题文档和 `CURRENT` 缓冲区中的证据，然后生成最终回答。当智能体返回的证据不足时，BM25 分区检索会补充结果。

<p align="center">
  <img src="images/Memory_Retrieval_Agentic.svg" width="500" alt="智能检索">
</p>

## 引用

```bibtex
@misc{ji2026infinimemorymaintainabletopic,
      title={InfiniMemory: Maintainable Topic Documents for Long-Term LLM Agent Memory},
      author={Suozhao Ji and Baodong Wu and Zehao Wang and Lei Xia and Qingping Li and Ruisong Wang and Wenbo Ding and Zhenhua Zhu and Boxun Li and Guohao Dai and Yu Wang},
      year={2026},
      eprint={2606.10677},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2606.10677},
}
```

## 许可证

[Apache License 2.0](LICENSE)
