# 基于语义辅助 KV 通信的证据引导式会议摘要

[English](README.md)

本项目面向带说话人标签的长会议文本。系统从全文 KV cache 中选取证据，按原文时间顺序划分窗口，为窗口补充远端相关发言，再由局部 specialist 生成报告。最终汇总按窗口顺序读取这些报告，并使用选中的原文 KV 核对内容。

## 快速运行

在项目根目录执行下方的 Bash 命令。输入为 UTF-8 文本，每行以 `Alice:` 等说话人标签开头。模型输出最终摘要及逐阶段记录。参数和文件说明见 [CLI 指南](receiver_kv_workflow/README.zh-CN.md)。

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

## 复现 AMI 评估

1. 按 [AMI 预处理指南](data_preprocess/README.zh-CN.md)准备 QMSum Product 的会议及人工参考摘要。
2. 按[最终 Narrative 回放指南](experiment_3/README.zh-CN.md)运行按窗口工作流 `narrative_status` 和全文单 Agent 对照 `direct_narrative`。回放使用已保存的证据位置、语义窗口和模型配置。单会议 CLI 则从原文重新选取证据。
3. 用[离线评分入口](meeting_evaluation/README.zh-CN.md)补算 ROUGE、BERTScore 和 AlignScore。
4. 用 [LLM 盲评入口](llm_judge/README.zh-CN.md)比较关键决策与行动覆盖率，以及最终决策状态正确率。

历史实验仍可复现，包括 [KV 与文本传递](experiment_1/README.zh-CN.md)、[全文单 Agent](experiment_2/README.zh-CN.md)和[语义补充与等量随机对照](experiment_3/AMI100.zh-CN.md)。需要连接其他应用时，可使用 [WebSocket 服务](meeting_stream/README.zh-CN.md)。
