# 语义路由与证据补充

[English](README.md)

运行下方的命令可下载默认的 Qwen3-Embedding-0.6B。使用 `--embedding-model` 可指定本地路径或 Qwen3 embedding 模型。模型与生成工作流使用同一个设备设置。

`--vector-routing` 将归一化的角色注意力和语义相似度用于全局选择，默认向量权重为 0.3。窗口补充在全局选中的发言块中按相对匹配优势和多样性选择远端证据，传递对应的原始 KV。编码器 token 和运行时间单独记录。决策状态、归属和否定关系由摘要阶段判断。

## 命令示例

```bash
python -m vector.download
```
