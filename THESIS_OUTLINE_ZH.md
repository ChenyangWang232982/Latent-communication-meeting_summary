# 硕士论文结构与 LaTeX 入门

论文题目：Design and Evaluation of a Semantic-Assisted Latent Communication Workflow for Long-Form Meeting Summarization

协作方式：先按论文顺序用中文解释每小节要回答的问题，由作者用英语撰写，再检查英语表达、技术事实与引用。以下为可调整的写作提纲，不是论文正文。

## 前置部分

- 封面与论文信息：作者、院系、项目、导师、日期及关键词。
- Abstract：研究背景、问题、方法、主要结果和局限。建议最后完成。
- AI 使用声明：根据学校及课程的现行要求，如实描述使用情况。
- 目录、图表目录及缩略语：由模板生成或维护。

## 1 Introduction — 引言

1.1 Background and motivation：长会议记录的整理需求和多轮讨论带来的困难。

1.2 Problem statement：长上下文中的信息筛选、跨发言关联和事实保留。

1.3 Research aim and questions：介绍研究目标与待最终确认的研究问题。

1.4 Contributions：说明工作流设计、实验比较与受控挑战分析；只写有结果支持的贡献。

1.5 Thesis structure：简述各章安排。

## 2 Background and Related Work — 背景与相关工作

2.1 Meeting summarization and its challenges。

2.2 Large language models and long-context processing。

2.3 KV cache, reuse, and latent communication：明确本研究的机制和已使用术语。

2.4 Semantic retrieval and evidence selection。

2.5 Evaluation of meeting summaries：ROUGE、BERTScore、事实性和任务定向评估。

2.6 Research gap and positioning：根据核验后的文献说明研究定位。

## 3 Methods — 方法

3.1 Overall workflow。

3.2 Source prefill and initial evidence selection：注意力选择、语义路由和相邻发言扩展。

3.3 Post-selection semantic supplementation：从已选证据中寻找补充上下文及其边界。

3.4 Window-based specialists and KV reuse。

3.5 Final summary synthesis：全局选中 KV 和按顺序排列的局部文本报告。

3.6 Implementation and reproducibility：模型、参数与记录；按实际运行版本区分不同实验。

## 4 Experiments and Results — 实验与结果

4.1 Datasets and preprocessing：各数据集、样本选择、长度分组与失败情况。

4.2 Compared systems and experimental settings：KV 与文本、语义补充与原工作流、单模型、随机补充等；注明具体实验组。

4.3 Evaluation metrics：ROUGE、BERTScore、逻辑 token、时间、显存、证据同窗覆盖和目标属性聚合。

4.4 Latent communication versus text handoff：实验1的质量与效率。

4.5 Semantic supplementation and single-model comparison：AMI配对结果及代价。

4.6 Controlled challenges：修订类、互补属性及双称谓挑战的目标、结果和失败案例。

4.7 Summary of findings：对应研究问题，明确置信区间、样本规模及未显著结果。

## 5 Discussion — 讨论

5.1 Interpretation of research questions。

5.2 Evidence organization versus final-summary correctness。

5.3 Quality and efficiency trade-offs。

5.4 Practical implications for meeting summarization。

## 6 Limitations — 局限性

参考摘要相似度不是事实准确率；挑战集为人工构造；目标属性分数为AI辅助、非盲核对；样本量与硬件/运行设置限制泛化；系统可能遗漏、误绑定或错误地将互补信息视作修订。

## 7 Conclusions — 结论

回答研究问题、概括有证据支持的发现，并提出未来工作。摘要在正文稳定后完成。

## References 与 Appendices

参考文献由 `references.bib` 管理。附录可包含额外实验表、指标定义、提示词和挑战集示例；不包含私密数据或凭据。

## 模板文件与编译

模板目录：`D:/Thesis/template/tau-latex-thesis-template`。

`main.tex` 为入口；`mainmatter/index.tex` 决定章节顺序；`mainmatter/introduction.tex` 等分别保存各章；`metadata.tex` 保存论文元数据；`references.bib` 管理文献；`frontmatter/abstract.tex` 保存摘要。模板中现有内容为示例，编辑前应留意备份。

在 PowerShell 进入模板目录后，运行：

```powershell
cd D:\Thesis\template\tau-latex-thesis-template
latexmk -lualatex main.tex
```

该模板指定 LuaLaTeX。编译后查看 `main.pdf`。章节使用 `\chapter{...}`，小节使用 `\section{...}`，空行分隔段落；`%` 开始注释。先在 `.bib` 文件中添加真实文献，再用模板中的 `\cite{引用键}` 引用。

## 资料和边界

实验数字来自项目中保存的实验报告；不同实验的运行版本、样本及对照不能混用。不得把逻辑 token 直接称为实际费用或 FLOPs，也不能以证据同窗覆盖代替最终摘要准确率。学术引用须检索并核对原文，不能编造。

本提纲仅保存在项目工作区，尚未修改学校模板或填写论文正文。
