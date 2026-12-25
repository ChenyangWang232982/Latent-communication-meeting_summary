# Semantic routing and supplementation

[简体中文](README.zh-CN.md)

Use Qwen3-Embedding-0.6B to encode speaker turns.

```bash
python -m vector.download
```

The command saves the default model under `models/Qwen3-Embedding-0.6B`. Use `--embedding-model` to specify another path or a Qwen3 embedding model ID. The runner's device applies to the embedder.

- **Global selection** with `--vector-routing` combines normalized role-attention scores with similarity to attention seed blocks. `--vector-weight` defaults to 0.3. Selection preserves whole speaker blocks before neighbor expansion.
- **Window supplementation** ranks distant passages within the global selection by relative semantic advantage and diversity. Each specialist receives the matching original KV positions.
- **Measurements** record encoder token events and elapsed time separately from the generation model. Neighbor expansion can change the final KV count.

Long speaker turns are encoded in consecutive windows and pooled using token-count weights. Similarity helps retrieve related evidence. Decision status, attribution and negation are resolved during summarization.
