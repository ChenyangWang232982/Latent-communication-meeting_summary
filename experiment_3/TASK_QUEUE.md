# AMI100 serial task queue

[简体中文](TASK_QUEUE.zh-CN.md)

The queue runs the original AMI100 controls in order: pin the model snapshot, generate both window conditions, generate the full-transcript baseline, run the length-matched random control, and score all completed pairs.

```bash
python -m pip install -r experiment_1/requirements-quality.txt

python -m experiment_3.task_queue \
  --input input/experiment_1_unfiltered_cap100/ami.jsonl \
  --output-dir test_result/ami100_task_queue \
  --num-samples 100 --random-seeds 7 --device cuda
```

Find the printed timestamp directory. It contains `queue.json` for task state, `logs/` for per-attempt logs, and `runs/` for saved outputs.

```bash
python -m experiment_3.task_queue --resume "$QUEUE_DIR"
```

Resume uses the saved input and settings. Completed stages are reused when their recorded dependencies match. Failed attempts retain their logs. Use the resulting workflow timestamp directory as input for the [final Narrative replay](README.md).
