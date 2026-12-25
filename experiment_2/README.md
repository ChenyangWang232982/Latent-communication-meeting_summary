# Experiment 2 · Full-transcript baseline

[English](#english) · [中文](#中文)

## English

Generate one summary per meeting from the full transcript using the same Qwen3 model as the workflow. The baseline uses one generation stage.

```bash
python -m experiment_2 \
  --input input/experiment_1_unfiltered_cap100/ami.jsonl \
  --benchmark ami --num-samples 3 --device cuda
```

Use `--narrative-summary` for prose and `--num-samples 0` for all input records. Existing timestamped runs can be resumed with `--resume` and the same inputs/settings. Saved summaries can be rescored with `python -m experiment_2.rescore --run-dir "$DIRECT_RUN"`.

Use the [final narrative replay](../experiment_3/README.md) to compare `direct_narrative` with the thesis decision-status workflow. [Experiment 3 scoring](../experiment_3/AMI100.md) compares the earlier AMI controls and matches completed samples by ID.

## 中文

这个实验将整场原文送入同一个 Qwen3 模型，生成一次摘要，作为单 Agent 基线。示例运行 3 条 AMI，`--num-samples 0` 运行全部。`--narrative-summary` 使用自然语言叙事。已有结果可续跑或离线补评分。

论文正式对照见[最终 Narrative 回放](../experiment_3/README.md#中文)。早期分节摘要的 AMI 对照见 [AMI100 批次](../experiment_3/AMI100.md#中文)。
