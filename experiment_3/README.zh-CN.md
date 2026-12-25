# 实验 3 · Narrative 会议摘要

[English](README.md)

论文正式对照在 AMI 上比较按窗口汇总的 `narrative_status` 与全文单 Agent `direct_narrative`。按窗口版复用已保存的全局证据位置和语义补充窗口，为每个窗口生成局部报告，再按时间顺序结合选中的原文 KV 汇总。提示词区分提议、确认、修订和待定事项。单 Agent 直接读取相同的全文。

将下方命令中的 `SOURCE_RUN` 设为实验 3 的运行目录。它需要包含运行清单和逐会议的原文、证据位置与语义窗口。没有已有运行时，按 [AMI100 指南](AMI100.zh-CN.md)准备。可以用 `--num-samples 0` 跑整批或用 `--sample-id` 筛选。

逐样本目录保存摘要、各阶段记录和失败原因。回放计时从已保存的证据开始。[离线指标](../meeting_evaluation/README.zh-CN.md)和 [LLM 盲评](../llm_judge/README.zh-CN.md)可以复用这些摘要。[AMI100 队列](TASK_QUEUE.zh-CN.md)另用于原窗口对照和等量随机补充。

## 命令示例

```bash
SOURCE_RUN=/path/to/saved/ami/workflow/run

python -m experiment_3.incremental_replay \
  --source-run "$SOURCE_RUN" \
  --output-dir test_result/narrative_ami \
  --modes narrative_status direct_narrative \
  --num-samples 3 --device cuda
```
