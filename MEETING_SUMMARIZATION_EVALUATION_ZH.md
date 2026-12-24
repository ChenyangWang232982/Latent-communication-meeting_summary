# 会议摘要评估文献与指标选型

论文题目：Design and Evaluation of a Semantic-Assisted Latent Communication Workflow for Long-Form Meeting Summarization

## 一、会议摘要评估相关文献

### 1. MESA（COLING 2025）

**Is my Meeting Summary Good? Estimating Quality with a Multi-LLM Evaluator**

- 作者：Frederic Kirstein、Terry Ruas、Bela Gipp。
- 发表：Proceedings of the 31st International Conference on Computational Linguistics: Industry Track, 2025, pp. 561–574。
- [ACL Anthology](https://aclanthology.org/2025.coling-industry.48/) · [PDF](https://aclanthology.org/2025.coling-industry.48.pdf)

研究指出，ROUGE、BERTScore 等常用指标与人工判断的相关性有限，尤其难以反映会议摘要中的具体错误及其严重程度。MESA 通过分类检查错误、多 Agent 讨论和反馈学习来改善评估，在作者的实验中，使用 GPT-4o 的 MESA 相较此前方法平均提升了约 0.25 的相关性指标。

**与本论文的关系**：在 Related Work 和 Evaluation Methodology 中引用，用于说明为何需要同时考察参考摘要相似性、信息保留和事实一致性。在 Discussion 中用于解释自动评分与人工核对可能不一致的现象。MESA 本身是评估框架，本论文引用其研究结论作为方法选择的依据。

```bibtex
@inproceedings{kirstein-etal-2025-meeting,
  title = {Is my Meeting Summary Good? Estimating Quality with a Multi-LLM Evaluator},
  author = {Kirstein, Frederic and Ruas, Terry and Gipp, Bela},
  booktitle = {Proceedings of the 31st International Conference on Computational Linguistics: Industry Track},
  year = {2025},
  pages = {561--574},
  publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2025.coling-industry.48/}
}
```

### 2. SIEVE（IJCNLP-AACL 2026 Findings）

**SIEVE: Slot-wise Evaluation of Information-Role Retention in Fixed-Length Meeting Summarization**

- 作者：Jumpei Nagasawa、Seiya Shibayama。
- 发表：Findings of the Association for Computational Linguistics: IJCNLP-AACL 2026, pp. 3671–3699。
- [ACL Anthology](https://aclanthology.org/2026.findings-aacl.184/) · [PDF](https://aclanthology.org/2026.findings-aacl.184.pdf)

研究针对七种会议信息角色，分别评估该角色是否得到保留（Presence），以及相关内容是否与会议原文矛盾（Fact Check）。实验包括 MeetingBank 的 50 个市政会议片段和 2,250 份摘要，覆盖不同模型与长度条件。研究发现，ROUGE-L 和 BERTScore 与 SIEVE 的信息角色保留指标仅有较弱甚至负向的相关性，这与参考摘要本身对不同信息角色的覆盖不均有关。

**与本论文的关系**：本项目同样使用 MeetingBank，并关注长距离证据、决策、负责人及未解决问题，因此该论文可用于讨论参考摘要的覆盖局限，同时为人工要点覆盖和信息一致性评分以及可控挑战集提供文献依据。引用时区分 SIEVE 论文报告的测量方式与本项目自行设计的挑战集指标。

```bibtex
@inproceedings{nagasawa-shibayama-2026-sieve,
  title = {{SIEVE}: Slot-wise Evaluation of Information-Role Retention in Fixed-Length Meeting Summarization},
  author = {Nagasawa, Jumpei and Shibayama, Seiya},
  booktitle = {Findings of the Association for Computational Linguistics: IJCNLP-AACL 2026},
  year = {2026},
  pages = {3671--3699},
  publisher = {Association for Computational Linguistics},
  doi = {10.18653/2026.findings-aacl.184},
  url = {https://aclanthology.org/2026.findings-aacl.184/}
}
```

## 二、选定的四项自动摘要质量指标

| 指标 | 评估对象 | 输出 | 当前项目状态 |
|---|---|---|---|
| ROUGE | 生成摘要与人工参考摘要 | ROUGE-1、ROUGE-2、ROUGE-L F1，可同时报告 P/R | 已实现、已有实验结果 |
| BERTScore | 生成摘要与人工参考摘要的上下文化词向量相似度 | Precision、Recall、F1 | 已实现、已有实验结果 |
| AlignScore | 生成摘要中的陈述与会议完整原文的事实一致性 | 官方模型对齐分数 | 已实现，单样本服务器评分通过 |
| LLM-as-a-Judge | 完整原文、参考摘要及两份匿名候选摘要 | Coverage、Factuality（各 1–5），双顺序一致胜负、平局、分歧 | 已实现 LangGraph 及 DeepSeek API 接口，待实际评分验证 |

离线评估入口为 `python -m meeting_evaluation.quality`，安装与使用指令见 [Meeting Evaluation README](meeting_evaluation/README.md#离线质量评估rougebertscoreqaevalalignscore)。

LLM 裁判独立入口为 `python -m llm_judge`，复用前述评估的配对数据，见 [LLM Judge README](llm_judge/README.md)。QAEval 的单样本结果保留为探索性评估，原因是实际案例中出现错误问题、答案词面匹配及拒答置信度造成的评分误差。

### 参考资料与实现约定

- **ROUGE**：Lin (2004), *ROUGE: A Package for Automatic Evaluation of Summaries*。[论文](https://aclanthology.org/W04-1013/)。沿用项目现有小写 ASCII 字母数字分词、无词干化、整篇摘要 ROUGE-L 定义，保证历史实验的可比性。
- **BERTScore**：Zhang et al. (2020), *BERTScore: Evaluating Text Generation with BERT*。[论文](https://arxiv.org/abs/1904.09675)。沿用已有 `allenai/longformer-base-4096`、第 12 层、`idf=False`、`rescale_with_baseline=False`，完整评估参考摘要和生成摘要。
- **QAEval**：Deutsch, Bedrax-Weiss and Roth (2021), *Towards Question-Answering as an Automatic Metric for Evaluating the Content Quality of a Summary*, TACL 9, pp. 774–789。[论文](https://aclanthology.org/2021.tacl-1.47/) · [官方实现](https://github.com/danieldeutsch/qaeval) · [SacreROUGE 使用说明](https://github.com/danieldeutsch/sacrerouge/blob/master/doc/metrics/qaeval.md)。采用参考摘要中的 QA 对，使用同一批问题评估配对生成结果。官方实现依赖旧版 AllenNLP/Transformers，应在独立评分环境中验证兼容性。
- **AlignScore**：Zha et al. (2023), *AlignScore: Evaluating Factual Consistency with a Unified Alignment Function*。[论文](https://aclanthology.org/2023.acl-long.634/) · [官方实现](https://github.com/yuh-zha/AlignScore) · [模型权重](https://huggingface.co/yzha/AlignScore)。使用完整会议原文作为 context，最终生成摘要作为 claim，采用官方 `nli_sp` 长文本分块评分方式。正式实验前确定并记录模型版本、权重与参数。
- **LLM-as-a-Judge**：Zheng et al. (2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*。[论文](https://arxiv.org/abs/2306.05685)。以不同于生成模型的独立 DeepSeek 裁判读取原文、参考摘要和两个匿名候选，分别评价信息覆盖和事实一致性，并交换候选位置复评。保留双轮分值、理由和分歧，结合已有人类评估验证其可靠性。

## 三、实验报告约定

- 对工作流与单 Agent 使用相同会议、人工参考摘要和评估配置，按样本配对报告各项均值与差异。
- 使用已保存的最终摘要补算新指标，避免重新生成引入随机性。质量评估计算开销与摘要生成开销分别统计。
- 单独报告四项自动指标，保留其各自的量纲与含义，不设未经验证的加权总分。AlignScore 衡量源文本支持程度，LLM 裁判提供信息覆盖与事实一致性的详细估计。QAEval 结果作为探索性记录保留。
- 保留既有长距离证据同窗覆盖率、可控挑战集目标信息核对、人工评估、逻辑 token 和运行时间等研究指标。
- 对包含人工插入决策的挑战集，原始数据集参考摘要不覆盖新插入内容。基于参考摘要的指标只能用于探索性比较，目标决策、属性和指代的准确性应结合预设答案核对。
- 记录每项指标的有效配对样本数、模型/软件版本及失败原因。新增指标尚无实验结果，待实际计算后写入对应实验报告。
