# LLM 盲评

[English](README.md)

盲评读取已保存的摘要，将会议原文、参考和匿名候选发送至配置的 DeepSeek API，无需重新生成摘要。使用根目录 `.env` 配置模型与凭据。同一次比较应固定模型、提示词和设置。

用[离线评分](../meeting_evaluation/README.zh-CN.md)准备配对目录，再执行下方的命令。论文使用 `mesa` 单轮规则，两份候选共享同一份原文清单，会议间交替 A/B。关键决策与行动覆盖率只计完整保留项。最终决策状态正确率的分母包括遗漏的适用事项。`standard` 提供双顺序的覆盖和事实一致性评分。

`--num-samples 0` 评全部，原命令可凭检查点续接。均值、逐样本分数和裁判证据分别保存在汇总表、CSV 和 `judgments/`。

## 命令示例

```bash
python -m pip install -r llm_judge/requirements.txt
```

```dotenv
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-pro
DEEPSEEK_THINKING=enabled
DEEPSEEK_REASONING_EFFORT=high
DEEPSEEK_MAX_TOKENS=16384
```

```bash
python -m llm_judge \
  --eval-dir "$EVAL_DIR" \
  --conditions narrative_status direct_narrative \
  --num-samples 10 --rubric mesa
```
