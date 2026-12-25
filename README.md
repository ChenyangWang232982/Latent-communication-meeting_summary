# Evidence-Guided Meeting Synthesis via Semantic-Assisted KV Communication

[English](#english) · [中文](#中文)

## English

This workflow summarizes long, speaker-labelled meeting transcripts. It selects evidence from a full-transcript KV cache, distributes that evidence across chronological windows, and supplements each window with related distant speaker blocks. Local specialists write short reports. The synthesis model reads those reports in window order alongside the selected source KV.

### Quick start

Run from the repository root in an environment with PyTorch and Transformers. Create the project environment with `conda env create -f requirements.yml` if needed.

```bash
conda activate latent-agents
python -m pip install -r requirements.txt
python -m vector.download

python -m receiver_kv_workflow.run \
  --transcript input/meeting1.txt \
  --output output/meeting1.txt \
  --device cuda \
  --vector-routing
```

Use a UTF-8 transcript with speaker labels such as `Alice: We agreed to ship on Friday.` The model produces a text summary and stage-level artifacts. See the [CLI guide](receiver_kv_workflow/README.md) for flags and outputs.

### Reproduce the AMI evaluation

| Step | Guide |
|---|---|
| Prepare speaker-labelled AMI meetings from QMSum Product | [AMI data preparation](data_preprocess/README.md) |
| Run window-ordered narrative synthesis and the full-transcript baseline | [Final Narrative replay](experiment_3/README.md) |
| Score paired summaries with ROUGE, BERTScore or AlignScore | [Offline evaluation](meeting_evaluation/README.md) |
| Evaluate decision and action coverage and final decision state | [Blinded LLM evaluation](llm_judge/README.md) |

The final thesis comparison uses `narrative_status` and `direct_narrative`. The replay inherits the recorded source selection, semantic windows and model settings. The standalone CLI starts from a transcript and performs selection itself.

Earlier AMI experiments compare [KV and text handoffs](experiment_1/README.md), a [full-transcript baseline](experiment_2/README.md), and [semantic and length-matched random supplementation](experiment_3/AMI100.md). The [WebSocket service](meeting_stream/README.md) provides an optional streaming interface.

## 中文

本项目面向带说话人标签的长会议文本。系统从全文 KV cache 中选取证据，按原文时间顺序划分窗口，为窗口补充远端相关发言，再由局部 specialist 生成报告。最终汇总按窗口顺序读取这些报告，并使用选中的原文 KV 核对内容。

### 快速运行

在项目根目录执行上面的 Bash 命令。输入为 UTF-8 文本，每行以 `Alice:` 等说话人标签开头。模型输出最终摘要及逐阶段记录。参数和文件说明见 [CLI 指南](receiver_kv_workflow/README.md#中文)。

### 复现 AMI 评估

1. 按 [AMI 预处理指南](data_preprocess/README.md#中文)准备 QMSum Product 的会议及人工参考摘要。
2. 按[最终 Narrative 回放指南](experiment_3/README.md#中文)运行按窗口工作流 `narrative_status` 和全文单 Agent 对照 `direct_narrative`。回放使用已保存的证据位置、语义窗口和模型配置。单会议 CLI 则从原文重新选取证据。
3. 用[离线评分入口](meeting_evaluation/README.md#中文)补算 ROUGE、BERTScore 和 AlignScore。
4. 用 [LLM 盲评入口](llm_judge/README.md#中文)比较关键决策与行动覆盖率，以及最终决策状态正确率。

历史实验仍可复现，包括 [KV 与文本传递](experiment_1/README.md#中文)、[全文单 Agent](experiment_2/README.md#中文)和[语义补充与等量随机对照](experiment_3/AMI100.md#中文)。需要连接其他应用时，可使用 [WebSocket 服务](meeting_stream/README.md#中文)。
