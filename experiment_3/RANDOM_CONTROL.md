# Length-matched random supplementation

[简体中文](RANDOM_CONTROL.zh-CN.md)

The AMI control tests how much the semantic supplementation policy matters when local evidence volume is similar. It uses saved global selection and windows and adds the same number of supplementary blocks as the semantic condition. Seeded sampling chooses among combinations closest to the target token count. Complete speaker blocks are preserved. Actual token differences and overlaps are recorded per window.

```bash
python -m experiment_3.random_control \
  --source-run "$WORKFLOW_RUN" \
  --output-dir test_result/ami100_random \
  --num-samples 100 --random-seed 7 --device cuda
```

The source run must contain both original and semantic conditions from matching generation code. Model settings and generation seeds come from the source run. `--plan-only` audits the length match without generation. `window_matching.csv` records length differences and repeated selections. Random replay timing covers prefill and generation only.

Use [AMI100 scoring](AMI100.md) to compare saved summaries by meeting ID.
