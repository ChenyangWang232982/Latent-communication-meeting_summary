# Window specialists and final synthesis

[简体中文](README.zh-CN.md)

1. The source runner prefills the transcript and selects source positions in whole speaker blocks.
2. The window builder targets one window per 1,024 transcript tokens, rounded to the nearest integer with a minimum of one. It preserves speaker blocks and defaults to 12.5% overlap.
3. Semantic supplementation selects up to two related distant blocks from the global selection for each local specialist.
4. Specialists produce natural-language reports. Final synthesis receives the reports in chronological window order and the full selected source KV.

In the experimental text control, each agent receives the text at the same selected positions. The KV handoff preserves source prefill context and original positions. Use [Experiment 1](../experiment_1/README.md) to compare the two workflows.

`generation.py` handles local and final decoding. `windows.py` builds windows. `narrative.py` contains the narrative and decision-status prompts used by the [thesis replay](../experiment_3/README.md).
