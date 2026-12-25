# Semantic routing and supplementation

[English](#english) · [中文](#中文)

## English

Use Qwen3-Embedding-0.6B to encode speaker turns.

```bash
python -m vector.download
```

The command saves the default model under `models/Qwen3-Embedding-0.6B`. Use `--embedding-model` to specify another path or a Qwen3 embedding model ID. The runner's device applies to the embedder.

- **Global selection** with `--vector-routing` combines normalized role-attention scores with similarity to attention seed blocks. `--vector-weight` defaults to 0.3. Selection preserves whole speaker blocks before neighbor expansion.
- **Window supplementation** ranks distant passages within the global selection by relative semantic advantage and diversity. Each specialist receives the matching original KV positions.
- **Measurements** record encoder token events and elapsed time separately from the generation model. Neighbor expansion can change the final KV count.

Long speaker turns are encoded in consecutive windows and pooled using token-count weights. Similarity helps retrieve related evidence. Decision status, attribution and negation are resolved during summarization.

## 中文

运行上面的命令可下载默认的 Qwen3-Embedding-0.6B。使用 `--embedding-model` 可指定本地路径或 Qwen3 embedding 模型。模型与生成工作流使用同一个设备设置。

`--vector-routing` 将归一化的角色注意力和语义相似度用于全局选择，默认向量权重为 0.3。窗口补充在全局选中的发言块中按相对匹配优势和多样性选择远端证据，传递对应的原始 KV。编码器 token 和运行时间单独记录。决策状态、归属和否定关系由摘要阶段判断。
