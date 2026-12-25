# 会议摘要命令行工具

[English](README.md)

用下方的命令对一份 UTF-8、带说话人标签的会议原文生成摘要。默认每个角色的预算比例为 0.25，选中的发言块前后各扩一块，窗口重叠为 12.5%。`--vector-routing` 启用全局选择的语义辅助。局部补充从最终选中的证据中查找相关块。

`--variants chunk_kv chunk_text` 同时运行 KV 和文本对照，`--narrative-summary` 启用按时间组织的自然语言摘要，`--no-summary-thinking` 关闭最终汇总的思考。`--routing-audit` 可额外保存原文坐标。正式论文使用的决策状态提示词见[回放指南](../experiment_3/README.zh-CN.md)。

## 命令示例

```bash
python -m receiver_kv_workflow.run \
  --transcript input/meeting1.txt \
  --output output/meeting1.txt \
  --model Qwen/Qwen3-8B \
  --device cuda \
  --vector-routing \
  --variants chunk_kv
```
