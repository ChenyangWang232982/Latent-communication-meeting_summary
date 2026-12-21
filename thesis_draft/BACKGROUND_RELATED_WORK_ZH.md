# 背景与相关研究

## 1. 潜在通信及其实际应用

多阶段语言模型工作流需要在不同阶段之间传递信息。通常，前一阶段将结果写成文本，后一阶段将其作为输入。潜在通信提供了另一种传递方式：接收阶段直接使用模型内部生成的表示，例如隐藏状态或键值缓存（key–value cache，简称 KV cache）。Liu 的综述将这类方法按传递什么、发送方与接收方如何对齐，以及接收方如何使用表示进行分类。本文关注其中的源上下文复用，即让后续阶段直接访问由原始输入计算出的部分 KV 状态。 [Liu, *Beyond Tokens*](https://arxiv.org/html/2606.05711v3)

采用内部状态传递，可能减少将信息写成文本以及再次读取文本的开销。不过，实际收益取决于原文有多长、多少阶段需要复用、接收方实际读取多少状态，以及缓存管理和传递需要多少资源。Liu 在第 7.5 和 7.7 节指出，不同研究使用的模型、硬件、上下文长度与计时范围存在差异，实际部署中还要考虑传递和重新计算各自的代价。Tao 等人的 LatentCommBench 预印本在共享输入和私有证据传递两种设置中比较了七种方法，观察到各潜在方法在其基准上的平均分均未超过单模型或文本基线。基于这些结果，本研究将两类参照纳入会议摘要评估，考察证据传递形式与完整工作流分别带来的质量和资源变化。 [Liu, *Beyond Tokens*, §7.5、§7.7](https://arxiv.org/html/2606.05711v3)、[Tao 等，LatentCommBench](https://arxiv.org/abs/2612.03355)

## 2. 为什么选择长会议摘要

长会议包含多个参与者和话题。同一事项可能在一个时段被提出，经过若干段讨论后才补充条件、改派负责人或最终确认。会议摘要因此既要选取关键内容，也要把相距较远的发言放回同一事项的演变过程中。Zhong 等人的 QMSum 将证据定位和摘要生成拆为两个阶段。Zhang 等人在长对话摘要研究中进一步比较了长上下文模型、检索后摘要和层次编码，并指出对话中相关信息往往依赖上下文且分布稀疏。 [Zhong 等，QMSum](https://aclanthology.org/2021.naacl-main.472/)、[Zhang 等，长对话摘要研究](https://aclanthology.org/2021.findings-emnlp.377/)

长会议摘要与潜在通信的结合点在于**同一份原文需要供多个阶段使用**。局部阶段读取原文证据，梳理某段讨论的背景、决定、后续任务和未解决问题。汇总阶段读取这些局部报告，也可能需要回到原始发言，判断某个条件何时提出、后来是否仍有效。由此可以让这些阶段复用同一次全文预填充生成的状态。自然语言对照使用相同选中位置对应的原文，便于比较用两种方式提供证据时，工作流的质量和开销。

## 3. 为什么采用 CacheBack 的思路

语言模型在预填充（prefill）时计算输入位置在各注意力层中的键和值。生成阶段可以读取缓存中的这些状态。Rossi 等人提出的 CacheBack 在此基础上使用接收方需求进行筛选：先用描述接收方任务的查询取得注意力信号，再据此选择发送端缓存中的位置。论文在 FanOutQA 的 Qwen3 设置中报告，相对文本通信，答案准确率提高了 14.7 个百分点，中位任务完成时间约为原来的三分之一。这些结果来自跨来源问答，为在会议摘要中检验同类传递方式提供了依据。 [Rossi 等，CacheBack，arXiv 预印本](https://arxiv.org/html/2609.32046v1)

本文采用这一思路有三个原因。第一，局部分析和最终汇总使用兼容的同一模型，具备直接复用源 KV 的条件。第二，每个阶段需要的证据范围不同，可以先依据摘要任务所需信息筛选原文，再按时间组织局部输入。第三，这种做法无需为缓存传递额外训练模型。在实现上，本文把选择单位组织为连续发言块，结合任务探针的注意力信号及可选的初始语义排序，再把已选证据交给后续的窗口处理。会话文本、发言块边界和选中位置仍可用于检查工作流的输入。

## 4. 设计中出现的跨窗口证据问题

将已选证据按时间切分后，两条相关发言即使都被全局筛选保留，也可能被分到不同的局部窗口。例如，前段发言提出由甲负责测试，后段在另一轮讨论中改为由乙负责。如果两个窗口分别处理这两条发言，其中一个局部报告可能只记录最初的分工，另一个报告则缺少理解改派所需的背景。这个问题也出现在不同发言逐步描述同一对象的不同属性，或参与者使用不同称谓指代同一对象时。

本文因此区分两个步骤：**证据是否进入全局选集，以及相关证据是否同时出现在同一个局部输入中**。全局选集决定了后续有哪些证据可用，窗口分配决定了每个 specialist 实际能同时看到哪些发言。模型在收到证据之后能否使用它，又是单独的问题。例如，Liu 等人在多文档问答和合成检索任务中发现，即使相关内容已经提供给模型，其输入位置也会影响表现。本文的机制直接干预窗口中的证据分配，并分别评估窗口覆盖和最终摘要。 [Liu 等，*Lost in the Middle*](https://aclanthology.org/2024.tacl-1.9/)

## 5. 如何处理：基于语义的证据补充

本文在全局筛选后增加一轮检索。系统用局部窗口内的发言块作为检索依据，从全局已选且位于窗口之外的证据中寻找语义相关的候选。句子向量使系统能够通过余弦相似度比较措辞不同的内容。Sentence-BERT 是这类表示的代表性研究。本文将相似度与发言块的信息权重结合，在补充预算内选择候选，并降低已入选补充块之间的内容重复。所选候选以对应的 KV 状态提供给局部阶段，保留其在源记录中的时间顺序。 [Reimers 与 Gurevych，Sentence-BERT](https://aclanthology.org/D19-1410/)

补充改变的是局部阶段能够同时看到哪些证据。相似度为寻找相关发言提供信号，提议有没有获采纳、负责人是否真的变更、两种称谓是否指同一对象，仍要由模型结合证据内容判断。候选来自全局已选池，因此该机制影响的是已选证据在窗口之间的分配。实验以**证据同窗覆盖率**记录目标发言是否同时进入至少一个局部窗口，并以独立的摘要指标和挑战任务考察这些信息是否反映在最终输出中。

## 6. 整体工作流

工作流首先对会议全文进行一次预填充，根据摘要任务选择要保留的源发言块，再将这些发言块分配到按时间排列的局部窗口。语义补充把少量远距离相关证据加入各窗口。局部 specialist 根据分配到的源 KV 生成可读的文本报告。最终汇总阶段结合按时间排列的报告和**全局选中的源 KV**，生成完整会议摘要。工作流中两种传递形式分别承担不同任务：KV 提供源发言上下文，文本报告提供局部阶段对这些发言的归纳。

这一设计形成三个递进的比较。首先，在相同选中证据下，观察 KV 与文本作为证据传递方式时的质量和资源消耗。其次，考察有无语义补充，以及语义补充与等预算随机补充的差异。最后，把完整工作流与直接读取会议全文的单模型比较，量化整个设计带来的质量与效率权衡。

## 相关研究

**潜在表示与源缓存复用。** Zou 等人的 LatentMAS 在内部表示空间中生成推理中间状态并跨角色传递，展示了潜在通信在推理基准上的应用。Rossi 等人的 CacheBack 进一步研究接收方需要哪些状态，并以任务查询削减要传递的缓存。本文借鉴后者的接收需求导向选择，在长会议摘要中复用由原文产生的 KV，并保留局部分析的文本输出。 [Zou 等，LatentMAS](https://proceedings.mlr.press/v306/zou26k.html)、[Rossi 等，CacheBack](https://arxiv.org/html/2609.32046v1)

**证据定位与多阶段会议摘要。** QMSum 的定位后摘要基线先选取回答查询所需的原文片段，再生成摘要。Summⁿ 把长输入分段，逐层压缩各段的粗摘要并生成最终结果。Tan 等人的 Reconstruct Before Summarize 则在摘要前重构和压缩会议转录。本文也将局部处理与最终生成分开，区别在于局部阶段使用按窗口分配的源证据，而汇总阶段同时接收局部报告与全局已选源上下文。 [QMSum](https://aclanthology.org/2021.naacl-main.472/)、[Summⁿ](https://aclanthology.org/2022.acl-long.112/)、[Reconstruct Before Summarize](https://aclanthology.org/2023.emnlp-main.812/)

**从定位单条证据到检查证据能否共同使用。** ExplainMeetSum 为 QMSum 增加了支持参考摘要的证据句标注，说明摘要与源证据的对应关系可以单独检查。本文的挑战实验关注另一项可观察条件：对于需要关联的多条发言，是否存在一个局部输入包含全部目标证据。这个指标可以检验语义补充是否改善了证据分配。最终摘要的属性合并和决策正确性则依赖生成阶段对这些证据的使用。 [ExplainMeetSum](https://aclanthology.org/2023.acl-long.731/)

## 引用记录

以下按本草稿中首次出现的顺序排列。合入学校模板时，统一使用全文首次引用顺序编号。

| 拟用引用键 | 来源 | 支撑内容 |
|---|---|---|
| `liu2026beyondtokens` | [Liu，arXiv:2606.05711v3](https://arxiv.org/abs/2606.05711) | 潜在通信分类、可比性及部署条件 |
| `tao2026latentcommbench` | [Tao 等，arXiv:2612.03355v1](https://arxiv.org/abs/2612.03355) | 共享输入与私有证据传递的基准比较 |
| `zhong2021qmsum` | [Zhong 等，NAACL 2021](https://aclanthology.org/2021.naacl-main.472/) | 查询式会议摘要、先定位后总结 |
| `zhang2021longdialogue` | [Zhang 等，Findings of EMNLP 2021](https://aclanthology.org/2021.findings-emnlp.377/) | 相关信息散布、检索及长对话处理 |
| `rossi2026cacheback` | [Rossi 等，arXiv:2609.32046v1](https://arxiv.org/abs/2609.32046) | 按接收方需求筛选 KV、FanOutQA 比较 |
| `liu2024lostmiddle` | [Liu 等，TACL 2024](https://aclanthology.org/2024.tacl-1.9/) | 长输入中已提供证据的使用受位置影响 |
| `reimers2019sentencebert` | [Reimers 与 Gurevych，EMNLP-IJCNLP 2019](https://aclanthology.org/D19-1410/) | 向量表示及相似度比较 |
| `zou2026latentmas` | [Zou 等，ICML 2026](https://proceedings.mlr.press/v306/zou26k.html) | 跨角色传递模型生成的潜在状态 |
| `zhang2022summn` | [Zhang 等，ACL 2022](https://aclanthology.org/2022.acl-long.112/) | 分段摘要与层次汇总 |
| `tan2023reconstruct` | [Tan 等，EMNLP 2023](https://aclanthology.org/2023.emnlp-main.812/) | 摘要前的转录重构与压缩 |
| `kim2023explainmeetsum` | [Kim 等，ACL 2023](https://aclanthology.org/2023.acl-long.731/) | 摘要与源证据的映射 |

Consensus 复核检索找到了 QMSum 和 ExplainMeetSum，DOI 分别为 `10.18653/v1/2021.naacl-main.472` 和 `10.18653/v1/2023.acl-long.731`。引文元数据采用 ACL Anthology 的正式记录。 [View these results in Consensus](https://consensus.app/quick/?q=ExplainMeetSum+Kim+Cho+Na+evidence+sentences+meetings+QMSum+Multi-DYLE&utm_source=unknown)

潜在通信检索返回了 CacheBack、Beyond Tokens 和 LatentCommBench。正文依据 arXiv 原文确定实验范围和结论。 [View these results in Consensus](https://consensus.app/quick/?q=Receiver-Conditioned+Latent+Communication+gives+94%25+CacheBack+Maximillian+Rossi+2609.32046+FanOutQA%3B+Beyond+Tokens+A+Unified+Framework+Yingzhuo+Liu+2606.05711&utm_source=unknown)

综合检索进一步核对了潜在通信的适用条件、CacheBack 的问答基准、会议证据定位和多阶段汇总之间的关系。检索结果作为文献线索，正文对具体论点以相应的原始论文为准。 [View this in Consensus](https://consensus.app/search/for-a-masters-thesis-background-and-related-work-i/EOfxCAtVSbSsd5dX56wF8A/)
