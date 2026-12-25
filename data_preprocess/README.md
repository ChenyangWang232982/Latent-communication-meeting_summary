# AMI data preparation

[简体中文](README.zh-CN.md)

The preprocessor exports speaker-labelled AMI meetings from the QMSum Product
collection. Each output row represents one distinct meeting and uses its first
general-summary reference. By default, the script keeps all transcript lengths
and samples at most 100 eligible meetings without replacement using seed 7.

## Run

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

See the [Experiment 1 AMI command](../experiment_1/README.md)
for running the first three paired samples after preprocessing.
