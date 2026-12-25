# AMI data preparation

[English](#english) · [中文](#中文)

## English

The preprocessor exports speaker-labelled AMI meetings from the QMSum Product
collection. Each output row represents one distinct meeting and uses its first
general-summary reference. By default, the script keeps all transcript lengths
and samples at most 100 eligible meetings without replacement using seed 7.

### Run

From the repository root, clone QMSum if it is not already available locally.

```bash
git clone https://github.com/Yale-LILY/QMSum.git external/QMSum
```

With the project environment active, run:

```bash
python -m data_preprocess.prepare_ami
```

The default input is `external/QMSum/data/Product/all`. It includes multiple
QMSum splits. To use a particular Product split, pass its file with `--input`.
The default output is `input/experiment_1_unfiltered_cap100/ami.jsonl`. Use
`--output` to choose another path or `--overwrite` to replace an existing export.
`--max-records 0` exports all eligible meetings.

JSONL fields include `id`, `transcript`, `summary`, `question`, and
`transcript_tokens`. The adjacent `.jsonl.report.json` records the sampling
configuration, token counts, and exclusions. Counting uses the Qwen3-8B
tokenizer on the entire normalized transcript.

See the [Experiment 1 AMI command](../experiment_1/README.md#english)
for running the first three paired samples after preprocessing.

## 中文

数据预处理只保留 AMI 入口，从 QMSum 的 Product 数据读取发言和总体参考摘要。
默认不按长度筛选，通过固定种子 7 无放回抽取最多 100 场。不足 100 场时导出全部合格会议。
在项目根目录运行 `python -m data_preprocess.prepare_ami`。输出的 JSONL、样本数量和逐项
配置均可在对应输出目录查看。已有输出可用 `--overwrite` 显式覆盖。
