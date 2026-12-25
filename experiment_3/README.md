# Experiment 3 · Narrative meeting summarization

[English](#english) · [中文](#中文)

## English

The final thesis comparison evaluates `narrative_status` against `direct_narrative` on AMI meetings.

| Condition | Inputs and generation |
|---|---|
| `narrative_status` | Saved global evidence and supplemented windows. One specialist per window, followed by chronological report synthesis with the selected source KV. The prompts distinguish proposals, confirmations, changes and open decisions. |
| `direct_narrative` | The same full transcript and model settings, with one narrative generation stage. |

Set `SOURCE_RUN` to an Experiment 3 timestamp directory containing `manifest.json` and per-meeting semantic artifacts such as `source.json`, `selection.json` and `semantic.specialists.json`. The [AMI100 guide](AMI100.md) shows how to generate these artifacts. Start with three meetings:

```bash
SOURCE_RUN=/path/to/saved/ami/workflow/run

python -m experiment_3.incremental_replay \
  --source-run "$SOURCE_RUN" \
  --output-dir test_result/narrative_ami \
  --modes narrative_status direct_narrative \
  --num-samples 3 --device cuda
```

Set `--num-samples 0` for all meetings or repeat `--sample-id` to select specific IDs. Each generated pair has a summary file and stage details under its numbered sample directory. Failed cases record a `failure.json`. Replay time excludes the original selection and semantic retrieval.

Prepare paired evaluations using the [offline metrics guide](../meeting_evaluation/README.md). Use [the LLM judge](../llm_judge/README.md) to score key decisions and actions. The [AMI100 queue](TASK_QUEUE.md) separately supports the original window and length-matched random supplementation controls.

## 中文

论文正式对照在 AMI 上比较按窗口汇总的 `narrative_status` 与全文单 Agent `direct_narrative`。按窗口版复用已保存的全局证据位置和语义补充窗口，为每个窗口生成局部报告，再按时间顺序结合选中的原文 KV 汇总。提示词区分提议、确认、修订和待定事项。单 Agent 直接读取相同的全文。

将上面命令中的 `SOURCE_RUN` 设为实验 3 的运行目录。它需要包含运行清单和逐会议的原文、证据位置与语义窗口。没有已有运行时，按 [AMI100 指南](AMI100.md#中文)准备。可以用 `--num-samples 0` 跑整批或用 `--sample-id` 筛选。

逐样本目录保存摘要、各阶段记录和失败原因。回放计时从已保存的证据开始。[离线指标](../meeting_evaluation/README.md#中文)和 [LLM 盲评](../llm_judge/README.md#中文)可以复用这些摘要。[AMI100 队列](TASK_QUEUE.md#中文)另用于原窗口对照和等量随机补充。
