# AMI100 serial task queue

[English](#english) · [中文](#中文)

## English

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

## 中文

队列依次固定模型快照、生成原窗口和语义补充、运行全文单 Agent、生成等量随机补充，并统一配对评分。该队列服务于早期 AMI100 对照。论文最终 Narrative 比较单独使用[回放入口](README.md#中文)。

执行上面的命令后，查看时间戳目录中的 `queue.json`、`logs/` 和 `runs/`。将 `QUEUE_DIR` 指向该目录即可续跑。续跑沿用保存的输入和配置，已完成且依赖匹配的阶段会复用。
