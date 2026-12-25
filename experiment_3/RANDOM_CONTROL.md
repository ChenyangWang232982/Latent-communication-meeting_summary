# Length-matched random supplementation

[English](#english) · [中文](#中文)

## English

The AMI control tests how much the semantic supplementation policy matters when local evidence volume is similar. It uses saved global selection and windows and adds the same number of supplementary blocks as the semantic condition. Seeded sampling chooses among combinations closest to the target token count. Complete speaker blocks are preserved. Actual token differences and overlaps are recorded per window.

```bash
python -m experiment_3.random_control \
  --source-run "$WORKFLOW_RUN" \
  --output-dir test_result/ami100_random \
  --num-samples 100 --random-seed 7 --device cuda
```

The source run must contain both original and semantic conditions from matching generation code. Model settings and generation seeds come from the source run. `--plan-only` audits the length match without generation. `window_matching.csv` records length differences and repeated selections. Random replay timing covers prefill and generation only.

Use [AMI100 scoring](AMI100.md) to compare saved summaries by meeting ID.

## 中文

随机对照复用全局选择和窗口，逐窗口匹配语义组补充的发言块数量，并从 token 数最接近的组合中用固定种子抽样。每条发言保持完整。实际 token 偏差和同块重合记录在 `window_matching.csv`。

源运行需包含同版本的原窗口和语义补充两组。生成配置与 seed 从源运行继承。上面的命令加 `--plan-only` 可只核对匹配方案。随机重放只计 prefill 和生成，配对评分见 [AMI100 指南](AMI100.md#中文)。
