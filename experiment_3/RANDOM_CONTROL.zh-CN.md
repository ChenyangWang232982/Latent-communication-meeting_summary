# 长度匹配的随机补充

[English](RANDOM_CONTROL.md)

随机对照复用全局选择和窗口，逐窗口匹配语义组补充的发言块数量，并从 token 数最接近的组合中用固定种子抽样。每条发言保持完整。实际 token 偏差和同块重合记录在 `window_matching.csv`。

源运行需包含同版本的原窗口和语义补充两组。生成配置与 seed 从源运行继承。下方的命令加 `--plan-only` 可只核对匹配方案。随机重放只计 prefill 和生成，配对评分见 [AMI100 指南](AMI100.zh-CN.md)。

## 命令示例

```bash
python -m experiment_3.random_control \
  --source-run "$WORKFLOW_RUN" \
  --output-dir test_result/ami100_random \
  --num-samples 100 --random-seed 7 --device cuda
```
