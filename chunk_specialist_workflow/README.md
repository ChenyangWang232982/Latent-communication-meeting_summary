# Window specialists and final synthesis

[English](#english) · [中文](#中文)

## English

1. The source runner prefills the transcript and selects source positions in whole speaker blocks.
2. The window builder targets one window per 1,024 transcript tokens, rounded to the nearest integer with a minimum of one. It preserves speaker blocks and defaults to 12.5% overlap.
3. Semantic supplementation selects up to two related distant blocks from the global selection for each local specialist.
4. Specialists produce natural-language reports. Final synthesis receives the reports in chronological window order and the full selected source KV.

In the experimental text control, each agent receives the text at the same selected positions. The KV handoff preserves source prefill context and original positions. Use [Experiment 1](../experiment_1/README.md) to compare the two workflows.

`generation.py` handles local and final decoding. `windows.py` builds windows. `narrative.py` contains the narrative and decision-status prompts used by the [thesis replay](../experiment_3/README.md).

## 中文

系统先对全文做 prefill，并按完整发言块选取证据。窗口目标数为原文 token 数除以 1,024 后四舍五入，至少一个窗口，默认重叠比例为 12.5%。语义补充从全局已选证据中为每个窗口加入最多两个远端相关块。各窗口生成自然语言报告，最终按窗口顺序结合全部已选 KV 汇总。

[实验 1](../experiment_1/README.md#中文)的文本对照在相同位置使用选中原文。KV 路径保留全文预填充形成的上下文和原始位置。[论文回放](../experiment_3/README.md#中文)使用 `narrative.py` 中的叙事和决策状态提示词。
