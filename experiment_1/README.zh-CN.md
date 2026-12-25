# 实验 1 · KV 与文本传递对比

[English](README.md)

实验比较相同证据位置下的 KV 与文本传递。两组使用相同窗口、提示词和解码设置。KV 来自原始全文缓存，文本路径重新编码选中的发言。

先准备 [AMI 数据](../data_preprocess/README.zh-CN.md)，再执行下方的命令。默认示例运行 3 对，`--num-samples 0` 运行全部，`--resume` 可在配置和代码匹配时续跑。输出包含摘要、单阶段测量和成对统计，已保存的摘要可以单独补算 BERTScore。

## 命令示例

```bash
python -m experiment_1 \
  --input input/experiment_1_unfiltered_cap100/ami.jsonl \
  --benchmark ami --num-samples 3 --device cuda --vector-routing
```

```bash
python -m experiment_1.rescore --run-dir "$RUN_DIR" \
  --bertscore-model allenai/longformer-base-4096 --bertscore-layers 12 --device cuda
```
