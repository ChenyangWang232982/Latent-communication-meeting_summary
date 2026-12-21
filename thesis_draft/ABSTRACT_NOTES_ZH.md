# 摘要初稿：依据和使用说明

英文初稿：[abstract.tex](abstract.tex)。内容供作者修改与确认；没有写入学校模板。

## 结构和实验来源

1. 问题与方法：会议中相关信息可能跨发言分布；描述已有工作流中的选择、语义补充、KV复用、局部报告与最终汇总。
2. AMI真实样本比较：99个共同完成样本；ROUGE-L F1 0.1128/0.1120/0.1092、BERTScore F1 0.8313/0.8321/0.8263，顺序为semantic/baseline/direct。semantic与baseline的配对区间包含0；semantic的时间及逻辑token高于direct。依据：[AMI100结果](../EXPERIMENT_3_AMI100_FINAL_RESULTS_ZH.md)。
3. 修订挑战：20条，semantic证据同窗19/20、等量随机2/20。这个指标不等于摘要事实准确率。[挑战报告](../EXPERIMENT_3_CHALLENGE20_ANALYSIS_ZH.md)。
4. 双称谓挑战：20条，AI辅助非盲核对的完整属性聚合semantic 7/20、direct 4/20；配对差异未达统计显著，且没有独立人工标注。[挑战分析](../EXPERIMENT_4_ATTRIBUTE_CHALLENGES_ANALYSIS_ZH.md)。
5. ROUGE/BERTScore是参考摘要相似度，不直接衡量事实准确性；逻辑token不是FLOPs或账单。实验1的KV/text对照为旧版工作流，不能把它的53.10%直接当作当前语义补充系统的相同节省率。

## 文献记录

以下由 Consensus 检索获得，并核对 ACL Anthology 的作者、年份、标题、出处及摘要。它们是引言与相关工作候选文献；本摘要正文没有直接引用外部文献，也不把它们当作自己实验结果的依据。

| BibTeX key | 论文与用途 | 核验与限制 |
|---|---|---|
| `rennard2023meetingSurvey` | Rennard et al. (2023), *Abstractive Meeting Summarization: A Survey*；会议摘要挑战、数据和评价背景。 | [ACL记录](https://aclanthology.org/2023.tacl-1.49/)；[Consensus](https://consensus.app/papers/details/w:2051e8e4-15cf-4ebf-b43d-2d5b89468bbf/?utm_source=unknown)。已核对元数据及摘要，后续具体论断仍需核查论文相关段落。 |
| `zhong2021qmsum` | Zhong et al. (2021), *QMSum*；长会议、查询式摘要和数据集背景。 | [ACL记录](https://aclanthology.org/2021.naacl-main.472/)；[Consensus](https://consensus.app/papers/details/w:5c22ed8a-c3a0-42c5-8a5b-b31109c6cf2d/?utm_source=unknown)。原论文为查询式任务，不能直接把本项目表述为同一任务。 |

BibTeX条目保存在[references.bib](references.bib)，后续引用时将需要的条目合并到学校模板的 `references.bib`，检查是否已有重复键。

## 使用 LaTeX 模板

1. 先自行备份 `D:/Thesis/template/tau-latex-thesis-template/frontmatter/abstract.tex`。它目前是模板说明文字。
2. 用文本编辑器打开该文件，将说明文字替换成修改后的英文摘要正文。不要在里面再加 `\\chapter`、`\\section` 或 `\\begin{abstract}`：模板的 front matter 已负责摘要页面。
3. 在 PowerShell 中进入模板目录，运行 `latexmk -lualatex main.tex`，查看生成的 `main.pdf` 的摘要是否在一页内。用户曾成功编译；本次没有修改或编译学校模板。
4. 当前摘要是初稿；论文正文、最终结果核验和导师意见确定后再复查。模板说国际学生不需要芬兰语摘要；仍应按学校和项目适用的最新要求确认。
