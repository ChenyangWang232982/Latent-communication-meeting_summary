# 会议摘要 WebSocket 服务

[English](README.md)

此服务将带说话人标签的会议原文送入 KV 摘要工作流，通过 WebSocket 返回 AG-UI 状态事件和最终摘要。按下方的命令启动，默认监听 `ws://127.0.0.1:8765/ws`，健康检查路径为 `/health`。跨机器连接可在桥接机上使用 SSH 端口转发。

服务在一个进程内复用模型并串行处理推理。首轮请求会加载模型。一条连接接收一个 AG-UI 请求，最终摘要以一条完整文本消息返回。单连接输入限制为 5 MiB。

## 命令示例

### 安装和启动服务

```bash
conda activate latent-agents
python -m pip install -r meeting_stream/requirements.txt
python -m meeting_stream \
  --model Qwen/Qwen3-8B \
  --device cuda \
  --role-budget-ratio 0.25 \
  --speaker-neighbor-blocks 1 \
  --vector-routing \
  --seed 12 \
  --summary-seed 42 \
  --summary-temperature 0.3 \
  --summary-top-p 0.9
```

### 连接 AG-UI

```bash
ssh -L 8765:127.0.0.1:8765 user@meeting-host
```

### 在不加载模型的情况下验证

```bash
python -m unittest meeting_stream.test_service -v
```
