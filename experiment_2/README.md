# Experiment 2 · Full-transcript baseline

[简体中文](README.zh-CN.md)

Generate one summary per meeting from the full transcript using the same Qwen3 model as the workflow. The baseline uses one generation stage.

```bash
python -m experiment_2 \
  --input input/experiment_1_unfiltered_cap100/ami.jsonl \
  --benchmark ami --num-samples 3 --device cuda
```

Use `--narrative-summary` for prose and `--num-samples 0` for all input records. Existing timestamped runs can be resumed with `--resume` and the same inputs/settings. Saved summaries can be rescored with `python -m experiment_2.rescore --run-dir "$DIRECT_RUN"`.

Use the [final narrative replay](../experiment_3/README.md) to compare `direct_narrative` with the thesis decision-status workflow. [Experiment 3 scoring](../experiment_3/AMI100.md) compares the earlier AMI controls and matches completed samples by ID.
