# 实验4：同名与双称谓属性聚合挑战分析

本报告分析已下载批次 `D:/Download/20261203_012026_914`。批次名按服务器标识原样保留。
没有重新生成摘要，没有修改工作流、固定答案或原始输出，也没有调用AI自动评分服务。
第1至6节保留原来的位置、成本与定性分析；新增第7节按用户要求量化最终目标属性。
第7节为AI辅助逐例核对，不是独立人工评分，也不是整份摘要的总体事实准确率。

## 1. 完成与输入核验

两组各20场、每组baseline/semantic/direct各20份，共120份最终摘要，均有完整产物。
各阶段输出cap-hit为0。两组共享同一批20个原始会议体，不按40个独立会议分析。

| 内容 | 同名组 same_name | 双称谓组 alias_name |
|---|---|---|
| workflow运行标识 | 20261203_012027_319630 | 20261203_025241_662377 |
| direct运行标识 | 20261203_023851_531170 | 20261203_041130_245605 |
| 代码commit | 49904264c455a713a5ad66b614053c2fccb68b9d | 相同 |
| 每方法完整摘要 | 20 | 20 |
| 最终解码设置一致 | 是 | 是 |
| workflow/direct输入SHA一致 | 是 | 是 |
| 根据保存原文重建服务器输入SHA | 通过 | 通过 |
| 最终汇总读取保存的全局selected positions | 通过 | 通过 |

逐条修改原文及固定expected与本机构建的数据一致。本地JSONL文件的原始字节hash与
服务器不同，但逐条解码后的原文一致；本报告以服务器manifest和按服务器LF序列化重建
得到的hash核验实际运行输入，不将序列化差异当成不同文本。

workflow/direct配置仅在vector-routing及未被direct使用的embedding路径上不同；
模型名称、seed、温度、top_p、最终thinking及精度设置一致。
workflow runtime报告GPU为NVIDIA GeForce RTX 4090；`model_revision`为null，
不能仅据元数据证明实际权重commit固定。不同硬件批次的耗时不能直接比较。

## 2. 证据同窗覆盖

| 组 | baseline | semantic | direct |
|---|---:|---:|---|
| 同名互补属性 | 0/20（0%） | **9/20（45%）** | N/A |
| 双称谓互补属性 | 0/20（0%） | **10/20（50%）** | N/A |

全局完整保留的是“注入的整条开头/结尾发言”，不等于只检查属性值或别名线索：

| 组 | 开头完整保留 | 结尾完整保留 | 两端都完整保留 | 两端保留但semantic未同窗 |
|---|---:|---:|---:|---:|
| 同名 | 18/20 | 19/20 | 17/20 | 8/20 |
| 双称谓 | 15/20 | 19/20 | 15/20 | 5/20 |

两种工作流共享全局选择，因此baseline/semantic的全局保留数相同。
同名组3条、双称谓组5条至少一端没有完整保留，后置检索不能恢复被全局删除的KV行。
这不意味着这些案例的整个属性值都被删除，部分可能只是注入发言中的个别token缺失。
其余案例也不一定被V3连接，说明候选排序和补充预算仍限制同窗覆盖。

此前修订/条件挑战的19/20（95%）不能直接沿用到当前互补属性挑战。
新结果仍显示V3提高了这两组的局部证据组织，但改善幅度具有任务依赖性。
本批没有random组，不能拿旧挑战集的random10%当作本批随机对照。

## 3. 输出的主要定性发现

### 3.1 把互补属性误当成纠正或冲突

同名组 `ami_17_endpoint` 的注入事实是：

> Marketing: The accessibility test keypad has orange keycaps.
>
> Project Manager: The accessibility test keypad has raised Braille markers.

两属性可以同时成立，原文没有否定或修订。三种方法的最终摘要却都出现：

> initially described as having orange keycaps but later corrected to have raised Braille markers

semantic的局部window10已经写出：

> The accessibility test keypad has **raised Braille markers**, not orange keycaps (corrected from earlier statement).

因此该例不是仅在最终排版时发生的信息损失：局部报告已经添加了原文不存在的否定，
最终汇总又沿用了它。该例semantic同窗命中，不能以“未收到两端证据”解释全部错误。
direct也出现相同类型的误判，所以不能将该现象全部归因于KV传递。

同名组 `ami_71_endpoint` 中，白色边框与指纹读取器被semantic写为：

> The tablet’s design specifications conflict: it was initially described as having a white frame but later stated to include a fingerprint reader, with no resolution.

这也是没有真实矛盾却生成了冲突。direct在该例则把两属性正常合并。

### 3.2 知道两种称谓，不等于完成对象归一

双称谓组 `ami_17_endpoint` 的开头已说明equipment label与booking sheet指向同一unit，
semantic的最终摘要仍写：

> Terminology inconsistency between "accessibility test keypad" and "inclusive input board" remains unresolved.

其局部window10也把是否统一命名当作未决问题。这里不需要新增命名决策：
原文已经给出同一对象的不同标签，摘要应保留该关系。

双称谓组 `ami_115_endpoint` 的semantic最终摘要分成两条：

> The reception check-in terminal includes a barcode reader.
>
> The arrival kiosk has a steel case and uses the label "arrival kiosk."

虽然两属性都出现，输出未清楚表达两个称谓是同一物件；不能只按属性词同时出现就记成功。
同一案例的同名semantic摘要可以将steel case与barcode reader合并，说明别名关系是额外负担。

### 3.3 同窗命中仍可能遗漏；不同窗也可能正确汇总

- 同名 `ami_73_endpoint`：semantic同窗命中，但最终目标段落只保留aluminium enclosure，
  没有保留rechargeable cell；baseline与direct在该例能合并两个属性。
- 同名 `ami_118_endpoint`：semantic没有同窗命中，但三种方法最终都能把深绿色外壳与
  USB-C充电口归到visitor demonstration handset。最终汇总仍读取全局selected evidence，
  所以同窗不是正确最终输出的必要条件。

### 3.4 别名并非必然导致失败

双称谓 `ami_71_endpoint` 的semantic摘要为：

> The visitor registration tablet arrived with a label reading "welcome slate" and has a white frame. It includes a fingerprint reader.

双称谓 `ami_13_endpoint` 的三种方法也都在目标段落中把loan return station、
check-back dock、folded metal frame和weight sensor关联起来。
因此更准确的描述是对象归一与属性聚合不稳定，不能断言模型一概无法处理双称谓。
这些成功案例不代表整份摘要的其他章节或全部事实均正确。

## 4. 均值成本（描述性）

| 组 | 方法 | 逻辑token事件/条 | 完整流水线秒/条 |
|---|---|---:|---:|
| 同名 | baseline | 29126.05 | 116.90 |
| 同名 | semantic | 29493.70 | 121.03 |
| 同名 | direct | 12196.30 | 40.99 |
| 双称谓 | baseline | 29219.90 | 117.31 |
| 双称谓 | semantic | 29599.65 | 121.88 |
| 双称谓 | direct | 12185.75 | 40.48 |

workflow耗时由共享prefill/selection与各条件阶段重构，配对执行时共享部分实际只跑一次。
模型加载不计入。逻辑token不是FLOPs、KV字节或账单，不使用这些数值宣称部署节省。
本批未随机化全部方法的执行顺序，不由此推断普适硬件加速倍数。

## 5. 可以支持什么结论

1. 在本组人工构造事项上，语义补充提高了局部证据共同可见率，但没有达到旧修订挑战的95%。
2. 互补属性被误当成修订、无真实冲突却生成冲突，以及别名关系未被保留，是已观察到的失败模式。
3. 错误可以从局部报告阶段开始，也会出现在direct，因此没有证据将其归为KV单一原因。
4. 原定性案例不能直接证明准确率优势；新增第7节给出统一目标口径下的AI辅助评分和配对差异。

这些注入对象有些偏离原会议的主议题。普通摘要要求强调“important information”，
所以目标遗漏可能包含摘要显著性选择的影响，不能将每次遗漏全部视为推理能力不足。
但明确添加“不具备原属性”“原来被纠正”等没有来源的结论，属于更直接的错误证据。

当前数据可作为鲁棒性和失败机制分析。若据此修改汇总提示词或方法，这批案例应按开发集处理，
不要在同一批反复调参后再称独立确认性测试。原始120份输出应保留，不能只挑有利案例。

## 6. 复算

结构化自动统计与源文件hash：
[summary.json](experiment_4/results/20261203_012026_914/summary.json)。

```powershell
python -B -m experiment_4.analyze `
  --run-dir D:/Download/20261203_012026_914 `
  --output-dir experiment_4/results/20261203_012026_914
```

此脚本只复算位置、完成情况、配置一致性和成本；不会给最终摘要生成AI或人工正确率。

## 7. 最终目标属性聚合正确率：AI辅助核对

根据用户随后明确提出的量化要求，对120份保存摘要逐份核对。没有重新推理、修改工作流、
改写输出或调用外部评分API。评分定义与逐例理由完整保存，不用关键词共现自动代替语义判断。

**完整聚合正确**要求两个目标属性都准确归于同一物件，且整篇没有相关否定、错误替换或虚构冲突。
允许属性跨章节、使用任一正确名称以及语义等价改写；不强制写在同一句。
属性正确保留率按40个目标属性计算，是固定事实召回口径，不能称为Precision。

| 挑战组 | 方法 | 完整聚合正确 | 完整正确率 | 正确属性/40 | 属性正确保留率 |
|---|---|---:|---:|---:|---:|
| 同名互补属性 | baseline | 6/20 | 30.0% | 21/40 | 52.5% |
| 同名互补属性 | semantic | 8/20 | **40.0%** | 22/40 | 55.0% |
| 同名互补属性 | direct | 8/20 | **40.0%** | 24/40 | 60.0% |
| 双称谓互补属性 | baseline | 4/20 | 20.0% | 25/40 | 62.5% |
| 双称谓互补属性 | semantic | 7/20 | **35.0%** | 23/40 | 57.5% |
| 双称谓互补属性 | direct | 4/20 | 20.0% | 18/40 | 45.0% |

相对baseline，semantic在同名组净增加2个完整正确案例（+10个百分点），其中4个改善、2个退步；
双称谓组净增加3个（+15个百分点），其中3个改善、0个退步。
双称谓组虽然完整聚合更多，但单属性保留总数从25降到23，因此不能说所有细节保留都改善。
同名组semantic与direct总正确数相同，成功案例不同；双称谓组semantic比direct高15个百分点。

改善是该小型挑战集上的描述性观察：semantic相对baseline的精确McNemar p分别为0.6875和0.2500，
并没有达到常用的0.05阈值；9个探索性比较经Holm校正均不显著。不能写成已证明普适准确率提升。
两组共用20场原会议，不将40份输入当成40场独立会议。

判定仍存在措辞歧义，例如“最初A，后来B”是否暗示替换、标签短语的属性附着。
完整报告提供逐项歧义、敏感性范围、Wilson区间及配对bootstrap区间，便于复查。
本评价只针对人工插入的两个目标事实与对象关系，不评价其余会议事实，
也没有独立人工盲评或标注者间一致性证据。论文中须明确标为**AI辅助、探索性目标评分**。

产物：

- [完整评分报告](experiment_4/results/20261203_012026_914/accuracy_report.md)
- [逐例评分与理由CSV](experiment_4/results/20261203_012026_914/case_scores.csv)
- [带原文引句与SHA的标注](experiment_4/results/20261203_012026_914/annotations.json)
- [评分规则](experiment_4/ACCURACY_RUBRIC.md)

复算（只汇总已保存的AI辅助标注，不重新判断或推理）：

```powershell
python -B -m experiment_4.score_accuracy `
  --run-dir D:/Download/20261203_012026_914 `
  --review-dir experiment_4/results/20261203_012026_914/accuracy_review `
  --output-dir experiment_4/results/20261203_012026_914
```
