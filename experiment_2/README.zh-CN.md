# 实验 2 · 全文单 Agent 基线

[English](README.md)

这个实验将整场原文送入同一个 Qwen3 模型，生成一次摘要，作为单 Agent 基线。示例运行 3 条 AMI，`--num-samples 0` 运行全部。`--narrative-summary` 使用自然语言叙事。已有结果可续跑或离线补评分。

论文正式对照见[最终 Narrative 回放](../experiment_3/README.zh-CN.md)。早期分节摘要的 AMI 对照见 [AMI100 批次](../experiment_3/AMI100.zh-CN.md)。

## 命令示例

```bash
python -m experiment_2 \
  --input input/experiment_1_unfiltered_cap100/ami.jsonl \
  --benchmark ami --num-samples 3 --device cuda
```
