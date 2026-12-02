# 实验4执行记录

## 任务包

- 阶段：S3实验设计与准备，不撰写论文章节。
- 用户目标：同名互补属性20条；自然双称谓互补属性20条。
- 输入：原AMI冻结输入或实验1保存原文；现有首尾挑战构造器与推理入口。
- 允许修改：experiment_4/；本机构建的input/ami_attribute_challenges_20_v1。
- 不修改：学校模板、现有摘要提示词、模型实现、过去实验结果及评分。
- 交付：定义、配对构造脚本、两套本地数据、串行服务器脚本、协议与测试。
- 拒绝条件：把互补属性误写成修订；首尾以外改动原文；两组来源不同；答案进入推理；
  把输入覆盖当作最终对象整合正确率。

## 两阶段检查

1. 需求检查：每组20条、配对对象和属性相同、别名仅在第二组引入、方向10/10。
2. 质量检查：首尾互补而非冲突，原文不变，答案独立；实体归一不靠关键词共现凑分。

## Capability-use audit

- 使用技能：using-research-writing、paper-orchestration、experiment-results-planning、verification。
- 已读取：现有create构造器、experiment_3准备与运行代码、direct入口、挑战报告与测试。
- 本机数据来源：D:/Download/experiment_1_auto1024_cap100_seed12/ami/20261119_083659_646986。
- 未使用：学校LaTeX模板（本任务不写论文）；外部文献（本任务不提出文献论点）；
  AI评估服务与GPU推理（仅在服务器执行后续实验）。
- 已运行：`python -X utf8 -B -m unittest discover -s experiment_4/tests`，4项通过；
  `python -X utf8 -B -m experiment_4.prepare --source-run <下载AMI实验目录> --output-dir input/ami_attribute_challenges_20_v1`，已生成。
- 兼容性验证：旧挑战构造与报告测试3项通过；`bash -n experiment_4/run.sh`通过。
- 数据复核：same_name20、alias_name20；两组原文hash逐项相同；20个不同来源；
  与旧20条挑战来源的交集为0。CLI `--help`正常。
- 剩余工作：服务器推理；最终属性整合观察。本记录不声称实验已跑完或方法已提升。
