# Meeting summarization CLI

[English](#english) · [中文](#中文)

## English

Provide a UTF-8 transcript with one speaker-labelled turn per line.

```bash
python -m receiver_kv_workflow.run \
  --transcript input/meeting1.txt \
  --output output/meeting1.txt \
  --model Qwen/Qwen3-8B \
  --device cuda \
  --vector-routing \
  --variants chunk_kv
```

The runner prefills the source once and keeps the source KV cache available for each stage. The default role budget ratio is 0.25, neighbor expansion includes one block on each side, and windows use 12.5% overlap. `--vector-routing` enables semantic assistance during global selection. The local supplementation stage selects related blocks from the resulting evidence.

Use `--variants chunk_kv chunk_text` to compare both communication paths. `--narrative-summary` enables chronological prose. `--no-summary-thinking` disables reasoning during final synthesis. See the [thesis replay](../experiment_3/README.md) for the evaluated decision-status prompts.

| Output | Contents |
|---|---|
| Requested text file | Final meeting summary |
| `.specialists.json` | Windows, supplementary blocks, reports and generation measurements |
| Partial and thinking files | In-progress output and recorded final-stage reasoning where available |
| `test_result/receiver_kv/<run>/` | Metrics and optional source audit with `--routing-audit` |

The runner targets dense full-attention Qwen3 models with standard RoPE. Generation stops at EOS or reports a context-cap failure.

## 中文

用上面的命令对一份 UTF-8、带说话人标签的会议原文生成摘要。默认每个角色的预算比例为 0.25，选中的发言块前后各扩一块，窗口重叠为 12.5%。`--vector-routing` 启用全局选择的语义辅助。局部补充从最终选中的证据中查找相关块。

`--variants chunk_kv chunk_text` 同时运行 KV 和文本对照，`--narrative-summary` 启用按时间组织的自然语言摘要，`--no-summary-thinking` 关闭最终汇总的思考。`--routing-audit` 可额外保存原文坐标。正式论文使用的决策状态提示词见[回放指南](../experiment_3/README.md#中文)。
