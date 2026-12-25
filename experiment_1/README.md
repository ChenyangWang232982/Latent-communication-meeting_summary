# Experiment 1 · KV versus text handoff

[简体中文](README.zh-CN.md)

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
