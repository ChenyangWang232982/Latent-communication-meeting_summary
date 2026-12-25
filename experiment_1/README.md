# Experiment 1 · KV versus text handoff

[English](#english) · [中文](#中文)

## English

Compare two workflows using the same evidence coordinates, windows, prompts and decoding settings. `chunk_kv` reads states from the original source cache. `chunk_text` re-encodes the selected speaker text. The KV path retains its original source context and position history.

```bash
python -m experiment_1 \
  --input input/experiment_1_unfiltered_cap100/ami.jsonl \
  --benchmark ami --num-samples 3 --device cuda --vector-routing
```

Prepare the input with the [AMI exporter](../data_preprocess/README.md). Set `--num-samples 0` to process all input records. Use `--resume <run-directory>` with matching settings and code to continue a saved run.

Each completed pair has summaries, local reports, token counts, runtime and allocator measurements. Reported token events and KV bytes describe model execution and tensor size. Network use and billing are outside these measurements.

To add reference-based BERTScore to a saved run:

```bash
python -m experiment_1.rescore --run-dir "$RUN_DIR" \
  --bertscore-model allenai/longformer-base-4096 --bertscore-layers 12 --device cuda
```

## 中文

实验比较相同证据位置下的 KV 与文本传递。两组使用相同窗口、提示词和解码设置。KV 来自原始全文缓存，文本路径重新编码选中的发言。

先准备 [AMI 数据](../data_preprocess/README.md#中文)，再执行上述命令。默认示例运行 3 对，`--num-samples 0` 运行全部，`--resume` 可在配置和代码匹配时续跑。输出包含摘要、单阶段测量和成对统计，已保存的摘要可以单独补算 BERTScore。
