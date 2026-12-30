<h1 align="center">MemVenus</h1>

<p align="center"><strong>Deciding Late for Cross-Session Questions over Long-Term Conversational Memory</strong></p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB">
  <a href="../LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-087F73"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README_zh.md">中文</a> · <a href="../README.md">Repository</a></p>

<p align="center"><a href="#how-it-works">How it works</a> &nbsp;·&nbsp; <a href="#results">Results</a> &nbsp;·&nbsp; <a href="#installation">Installation</a> &nbsp;·&nbsp; <a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="#repository-layout">Repository layout</a> &nbsp;·&nbsp; <a href="#citation">Citation</a></p>

MemVenus is a non-invasive sidecar memory for long-term conversational memory. It stores sessions as dated entries that are appended and never merged, and decides which entries to show only after a question is known.

On [LoCoMo](https://github.com/snap-research/locomo), it improves five hosts by **10.4 F1 points** on average; on LongMemEval, it improves two hosts by **4.9 and 14.2 accuracy points**.

![MemVenus overview](images/architecture.png)

## How it works

Memory systems make their judgments where they are cheap rather than where they are informed: they extract, merge and compress at write time, before any question is known, and at read time show only the entries most similar to the question. When the evidence for a question is scattered across sessions, details folded away at write time cannot be recovered, and a similarity ranking returns what resembles the question rather than everything that answers it.

MemVenus decides late:

1. **Write path (offline).** Each session is cut into windows, extracted into dated entries, normalized (entities, turns, relative dates), and appended to the entry store. Entries are never merged.
2. **Read path (online).** The question is parsed into the people and period it names; the store is restricted to that scope; a local judgment model scores every entry in the scope as *relevant*, *possibly relevant* or *other*; the selected entries are inserted as dated notes, with supporting quotes, into the host's answer prompt before the question line.

The host's memory, retrieval and instructions stay unchanged, so the same component can be attached to different memory systems and the comparison with the host stays controlled.

## Results

LoCoMo overall official F1 (%), with qwen-plus-2025-12-01 as the answering model:

| Host | Alone | + MemVenus | Δ |
|------|------:|-----------:|--:|
| RAG (BGE-M3) | 54.90 | 62.60 | +7.70 |
| LightMem | 50.78 | 60.86 | +10.08 |
| Mem0 | 56.91 | 60.96 | +4.05 |
| MemoryOS | 45.37 | 62.75 | +17.38 |
| A-MEM | 47.88 | 60.46 | +12.58 |
| **Average** | | | **+10.4** |

LongMemEval_S accuracy (%), 344 questions, judged by gpt-5.5:

| Host | Alone | + MemVenus | Δ |
|------|------:|-----------:|--:|
| LightMem | 80.52 | 85.47 | +4.94 |
| MemoryOS | 51.74 | 65.99 | +14.24 |

A prompt of equal length recovers under a third of the gain: what matters is *which* entries are shown, not how many.

<img src="images/radar.png" width="640" alt="Per-category scores on LoCoMo, averaged over the five hosts">

Per-category scores on LoCoMo (1,540 questions), averaged over the five hosts, for the host alone and with MemR³ (length rule restored) or MemVenus as the read side; each category shows official F1 and then gpt-5.5 ACC (0–96 scale). MemVenus lies outside the host average on all eight axes.

<img src="images/cost_quality.png" width="420" alt="Cost against effectiveness on LoCoMo">

Cost against effectiveness on LoCoMo (1,540 questions, qwen-plus): overall official F1 against tokens per question spent after the question is known; memory construction is excluded. Colour marks the host; open circle, the host alone; open square, with MemR³ (length rule restored); filled triangle, with MemVenus.

## Installation

Python 3.11 or newer. The package uses only the standard library; `nltk` is needed only for the official LoCoMo F1.

```bash
git clone https://github.com/infinigence/Infini-Memory.git
cd Infini-Memory/memvenus
cp config.example.toml config.toml
```

Put `locomo10.json` ([LoCoMo](https://github.com/snap-research/locomo)) at `data/locomo10.json`, then edit `config.toml`:

- `data.locomo_path` — path to `locomo10.json`;
- each endpoint's `api_key_env` — the name of an environment variable holding the key, e.g. `export DASHSCOPE_API_KEY=...`. Any OpenAI-compatible endpoint works (`base_url`, `model`, `api_key_env`).

### Local judgment model (Kev)

The `compact_kev` and `compact_kev_flat` read profiles judge each entry with [Kev](https://github.com/jaredpalmer/kev), a small model that returns a probability per entry instead of generating text. The checkpoint is [jaredpalmer/kev-0.8b](https://huggingface.co/jaredpalmer/kev-0.8b) on Hugging Face (Apache-2.0, built on Qwen3.5-0.8B-Base). It is optional: the default read profiles call an OpenAI-compatible API and do not need it.

The code pins revision `bf75a6a8848ea6960ff2ed108d9ed44c2941174f` and refuses a server that serves another one. To serve it on a local GPU (the first start downloads the checkpoint from Hugging Face):

```bash
git clone https://github.com/jaredpalmer/kev.git
cd kev && uv sync --extra serve
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f --port 8029 --device cuda
```

Then pass `--read-profile compact_kev_flat --read-set kev_url=http://127.0.0.1:8029` to `run.py answer`.

Run the offline tests (no API calls):

```bash
python -m unittest discover -s tests -t .
```

## Quick start

```bash
# 1. Build the entry store (write path, calls the builder model)
python run.py build  --config config.toml --run-id demo-build

# 2. Answer with the MemVenus view (read path)
python run.py answer --config config.toml --run-id demo --mode memvenus --memvenus-run demo-build

# 3. Official LoCoMo F1
python run.py score  --config config.toml --run-id demo
```

To plug MemVenus into a host (LightMem, Mem0, MemoryOS, A-MEM, MemR3, RAG) and to reproduce the paper's experiments, see the [runbook](docs/runbook_zh.md) (in Chinese) and the scripts under `tools/`.

## Repository layout

```
src/memvenus/       core package
  writer.py         write path: extract -> normalize -> align -> append
  reader.py         read path: parse -> scope -> select -> group -> view
  store.py          append-only entry store and operation log
  prompts.py        all prompts, with synthetic examples
  llm.py            OpenAI-compatible client, request-hash cache, rate limiting
  locomo.py         LoCoMo loader
  lme.py            LongMemEval loader
  timeresolve.py    relative time ("last weekend", "two months ago") -> date ranges
  evaluate.py       answer contexts, metrics, optional LLM judge
  kev.py            local per-entry judgment model (Kev)
  cli.py            command line
tests/              offline tests (scripted fake model, no API calls)
tools/              experiment scripts used in the paper
docs/
  design_zh.md      architecture note (Chinese)
  runbook_zh.md     full operational guide (Chinese)
images/             figures
run.py              entry point
config.example.toml sample configuration
```

## Tests

```bash
python -m unittest discover -s tests -t .
```

59 tests; 5 are skipped unless a local Kev service is running. No API calls.

## Citation

```bibtex
@misc{wu2026memvenus,
  title  = {MemVenus: Deciding Late for Cross-Session Questions over Long-Term Conversational Memory},
  author = {Yuxuan Wu and Suozhao Ji and Baodong Wu and Zehao Wang and Lei Xia and Zhenhua Zhu and Boxun Li and Guohao Dai and Yu Wang},
  year   = {2026},
  note   = {Preprint}
}
```

## License

The code in this directory is released by Infinigence-AI under the [Apache 2.0 License](../LICENSE).
