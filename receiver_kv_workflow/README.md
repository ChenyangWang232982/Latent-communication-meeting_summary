# Meeting summarization CLI

[简体中文](README.zh-CN.md)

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
