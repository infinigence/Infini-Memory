# Reproducing InfiniSense

[中文](README_zh.md) · [Project](../README.md) · [Scorecard](../results/infinisense.md) · [Data dictionary](infinisense/README.md)

Run all commands from `mem-sense/` in a source checkout. The first two sections work offline with the Python standard library. The later sections use your own local benchmark files and, where indicated, hosted models.

## Verify the paper numbers

Use CPython 3.13 or 3.14 and new output names. The [six files](infinisense/) are the unpacked software and numerical data from the study. Skip the extraction step in the standalone README. Keep all six files together. The script checks the five hashes in [SHA256SUMS](infinisense/SHA256SUMS) before computing the report.

```bash
mkdir -p runs
python3 -I -S tools/infinisense/reproduce.py --output runs/report.json --summary runs/results.md
python3 -I -S tools/infinisense/intervene.py --paper tools/infinisense/outcomes.json --output runs/panel.json
diff -u results/infinisense.md runs/results.md
```

| Check | Output field | Expected result |
| --- | --- | --- |
| All clues retrieved, base complete or incomplete | `report.json` → `delivery_path.base_complete_incomplete.all` | 234, 61 |
| Fixed image count, Locator minus base | `report.json` → `fixed.arms.base.locator_minus.delta` | −0.54 J points |
| Actual omissions, five readings per input | `panel.json` → `shared.target_minus.nearest` | −0.89 J points, 95% interval [−6.61, 5.54] |
| All eligible alternatives | `panel.json` → `all` | 56 questions, 144 alternative images |

The 51 arrays in [outcomes.json](infinisense/outcomes.json) contain numbers, flags and nulls. [Use these data for scientific review and noncommercial research only](infinisense/README.md#scope). Question order, local equality classes and turn positions may be linkable to public benchmarks. No original image files, questions, dialogue, model answers or service credentials are included in the arrays. This calculation cannot check semantic judgments or regenerate answers. The [scorecard](../results/infinisense.md) includes the study’s own measurements. Literature comparisons require the original publications.

## Audit a different selector

```bash
mkdir -p runs
python3 -I -S tools/infinisense/diagnose.py --example --output runs/examples.jsonl
python3 -I -S tools/infinisense/diagnose.py --input runs/examples.jsonl --summary --output runs/summary.json
python3 -I -S tools/infinisense/intervene.py --example --output runs/cases.json
python3 -I -S tools/infinisense/intervene.py --input runs/cases.json --all --draws 3 --output runs/jobs.json
```

Replace the examples with your own [selection records](infinisense/README.md#audit-a-different-selector). The diagnostic distinguishes a wrong choice at the observed count from a shortage of slots. The [intervention planner](infinisense/README.md#construct-and-score-matched-additions-on-a-new-system) schedules a target, other eligible images and omission. It makes no predictions. Keep the job list and ID mapping private. Use independent reader and grader calls to obtain new scores.

## Run new evaluations

The [primary](../config.infinisense.example.toml) and [base](../config.infinisense-base.example.toml) presets share a DeepSeek index. Both use GPT-5.5 as the open MemEye judge. The [second reader](../config.infinisense-luna.example.toml) uses its own GPT-6-luna keys and index. Use the same input path and settings from build through evaluation. The generic and A2 examples retain their original defaults.

**Service calls can incur charges.** Confirm permission to send the relevant text and images and check the model aliases and endpoint before running. Set `OPENAI_API_KEY` for the configured compatible endpoint and `DASHSCOPE_API_KEY` for embeddings and session reranking. Downloads may require `HF_TOKEN`. Keep raw data and outputs under the ignored `data/` or `runs/` directories. The run files can contain predictions, visual references, private labels and local paths.

```bash
uv sync --locked --group eval
mkdir -p runs
full=config.infinisense.example.toml
base=config.infinisense-base.example.toml
data="$PWD/runs/data/memeye"
uv run --locked --group eval multimodal-memory download --dataset memeye \
  --revision f139f89d08bf0f66986153b5ff010cac24ba383d --data "$data"
```

For an existing dataset, set `data` to its absolute directory and skip the download. The commands below call hosted services. Build once for each dataset, split and index configuration. Use a separate output for each repeat. Running with the same output resumes an interrupted run.

```bash
uv run --locked --group eval multimodal-memory build --dataset memeye --split open --data "$data" --config "$full"
uv run --locked --group eval multimodal-memory evaluate --dataset memeye --split open --data "$data" --config "$base" --output runs/base
uv run --locked --group eval multimodal-memory evaluate --dataset memeye --split open --data "$data" --config "$full" --output runs/full
```

The following commands use the saved runs locally. The first writes a new aggregate report. The second checks the two fixed-count inputs per question, sharing identical lists within each question. For a new paired reading and grading, add `--execute` to the second command.

```bash
uv run --locked --group eval python -m tools.audit_runs --data "$data" \
  --runs runs/full --base-runs runs/base --output runs/audit.json
uv run --locked --group eval python -m tools.memeye_fixed --data "$data" \
  --config "$full" --base runs/base --full runs/full --output runs/fixed
```

- For the main MemEye comparison, use three full runs and two open or one multiple-choice base run. Supply directories in order after `--runs` and `--base-runs`. Use `--split mcq` throughout for the four option rotations. Use the second preset for a separate build and evaluation, and omit `--base-runs` for an unpaired audit.
- Read `memeye.macro_pct` for the equally weighted 12-cell score. Each input averages available repeats before cell aggregation. A missing cell gives a null macro. The native `overall_accuracy` averages successfully scored inputs. For coverage, check `runs`, `coverage_pct` and `gap_repairs_across_runs`. Only scored, paired draws with image targets enter `paired_credit`.
- The audit checks fingerprints, preview membership and delivered image order. If a dataset moved, pass `--original-data` with the original absolute dataset path. Paired credit requires identical ordered pre-append images in every supplied base. Two historical base lists differed in the paper’s second open run. The numerical kit preserves the original two-run analysis, its first-base sensitivity and the archived grading failures. Fresh calls and retry behavior can change scores.

### Change the judge on saved predictions

On a Unix-like system, start a separate scoring round using the original run configuration. This sends the judge the scoring prompt, prediction and applicable references. It leaves the reader’s answers in place. The following example regrades one open run with DeepSeek.

```bash
uv run --locked --group eval multimodal-memory rescore --dataset memeye --split open \
  --data "$data" --config "$full" --output runs/full --rescore-output runs/rejudged \
  --judge-model deepseek-v4.1-flash-1017
uv run --locked --group eval python -m tools.audit_runs --data "$data" \
  --runs runs/full --rescores runs/rejudged --output runs/audit-rejudged.json
```

Use one new scoring directory per source and judge. Supply `--base-rescores` in matching order when including bases. All scoring rounds in one audit must have the same judge. Keep the data at the original path for this workflow. Multiple choice uses exact match without a judge.

### Mem-Gallery and MEMLENS

Use the same download, build and evaluation commands with the dataset, revision and split below. Change the data and output directories for each benchmark. The [upstream notices](../src/multimodal_memory/evaluation/datasets/NOTICE.md) identify the scoring sources.

| Dataset | Split | Pinned dataset revision | Input for paired tools |
| --- | --- | --- | --- |
| `mem-gallery` | `all` | `af912daba984e896e253016b7c7e334ef92c2a6f` | 1,711 questions in 20 histories |
| `memlens` | `32k` | `afa101a1907cc37db40b50d649547964387b96b7` | 789 questions |

For Mem-Gallery, keep the index’s retrieval-key cache. The native evaluation uses a rubric. [Direct generation](gallery_direct.py) rebuilds evidence, inserts the benchmark’s response instructions and measures whole-answer exact match. For MEMLENS, set `judge_model = "deepseek-v4.1-flash-1017"` in local copies of **both** presets before building and evaluating to match the original JSON judge. Use `accuracy_pct_missing_as_zero` for the full denominator. The three additional [judges](memlens_judges.py) use the public grading prompt on the same predictions.

```bash
uv run --locked --group eval python -m tools.gallery_direct --config "$full" \
  --data "$PWD/runs/data/mem-gallery" --base runs/gallery-base --full runs/gallery-full --output runs/direct
uv run --locked --group eval python -m tools.memlens_judges --config "$full" --judge gpt-5.5 \
  --data "$PWD/runs/data/memlens" --base runs/lens-base --full runs/lens-full --output runs/lens-gpt
```

Both commands validate locally by default. Add `--execute` only for new calls. Use separate output directories for `gpt-5.5`, `qwen4-max` and `qwen3-vl-plus`. The first two use the configured endpoint. Qwen3-VL-Plus uses DashScope and `DASHSCOPE_API_KEY`. An interrupted execution can reuse completed checkpoints with the same inputs and configuration. The paired tools compare the calibrated base and full system. Use the numerical kit to inspect the other historical arms and the separate GPT-6-luna replay.
