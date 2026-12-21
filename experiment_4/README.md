# 实验4：互补属性聚合与对象双称谓

两组各20条，基于同一批20场原始AMI会议构造。总共40份修改后的会议，
不是40场独立会议。每场只新增一条开头发言和一条结尾发言，中间原文保持不变。

| 组 | 开头 | 结尾 | 要观察的能力 |
|---|---|---|---|
| `same_name` | 对象A的特质1 | 同一称谓对象A的特质2 | 是否保留两种互补特质并归于同一对象 |
| `alias_name` | 用标签、借用记录等自然线索关联对象的两种称谓，再用其中一种描述特质1 | 用另一称谓描述特质2 | 在第一组基础上，是否能处理跨距离的别名指代 |

两组的原会议、目标对象、属性槽位和值完全配对；第二组新增称谓关系线索并改用另一称谓。
没有属性修订、属性冲突或负责人交接，结尾不能覆盖开头。
别名组10条正式名在前、别名在后，另外10条相反。

例如：

```text
same_name opening:
Marketing: The visitor demonstration handset has a dark green shell.

same_name closing:
Project Manager: The visitor demonstration handset uses a USB-C charging port.

alias_name opening:
Marketing: The equipment label says 'visitor demonstration handset'; the booking sheet
lists that unit as 'guest controller'. The visitor demonstration handset has a dark green shell.

alias_name closing:
Project Manager: The guest controller uses a USB-C charging port.
```

预期是同一个物件具有深绿色外壳及USB-C充电口；第二组允许最终摘要选择任一称谓，
不要求机械地重复两个名字。全部20个对象及属性定义见
[components/cases.py](components/cases.py)。

## 准备数据

服务器项目根目录执行；不需要加载模型或CUDA：

```bash
python -m experiment_4.prepare \
  --input input/experiment_1_unfiltered_cap100/ami.jsonl \
  --output-dir input/ami_attribute_challenges_20_v1
```

默认跳过前26场，避免与先前6个pilot来源及20条首尾修订挑战重复；
然后固定取20场，不按生成效果重新挑样本。两组使用相同来源。
这些原会议可能已用于实验1，不声称是完全未见数据或官方保留测试集。
输入需至少46条。若输出已存在，使用新版本目录，不覆盖已冻结数据。

也支持直接复用实验1保存的原文：

```bash
python -m experiment_4.prepare \
  --source-run test_result/experiment_1_auto1024_cap100_seed12/ami/20261119_083659_646986 \
  --output-dir input/ami_attribute_challenges_20_v1
```

本机已用对应下载目录创建了 `input/ami_attribute_challenges_20_v1`。
该输入目录由git忽略；服务器可用上述命令重建，无需把原始AMI数据提交进仓库。

输出：

```text
ami_attribute_challenges_20_v1/
  manifest.json                 # 两组配对关系、原文hash、来源信息
  same_name/
    meetings.jsonl              # 仅id/transcript，模型读取它
    answer_key.json             # 独立答案、对象/别名、两项属性及原文字符坐标
    ANSWER_KEY.md               # 人可读的固定预期
    manifest.json
    00000_ami_..._endpoint.txt   # 单场修改原文，沿用已有endpoint ID规范
  alias_name/
    ...
```

两个组内可出现相同sample ID；用 `(suite, sample_id)` 定位输出，
用 `pair_id` 跨组配对。不要把相同ID当作40条独立样本。

## 运行实验

先结束其他GPU任务，激活原实验环境，再执行：

```bash
MODEL=Qwen/Qwen3-8B \
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B \
bash experiment_4/run.sh \
  input/ami_attribute_challenges_20_v1 \
  test_result/experiment_4_attributes
```

如需严格使用原实验的固定模型快照，可先解析一次本地路径，再传给所有阶段：

```bash
MODEL=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja']))")
export MODEL
bash experiment_4/run.sh
```

脚本串行执行：

```text
same_name: baseline20 + semantic20 → direct20 → 覆盖报告
alias_name: baseline20 + semantic20 → direct20 → 覆盖报告
```

共120份最终摘要，不新增random组。所有方法使用现有普通摘要要求，
不会告诉模型目标对象、答案或要求它特别合并某两个属性。
源上下文窗口、语义选择、局部报告及最终thinking设置沿用现有代码。
GPU只在服务器运行。失败时脚本停止，不同时启动另一份；本脚本没有逐样本续跑功能。

结果位于 `test_result/experiment_4_attributes/<timestamp_pid>/<suite>/`，
包括 `workflow/`、`direct/`、`report/coverage.txt` 与逐例最终摘要。
旧report入口仍会导出空白 `target_review.csv`；它只是可选附件，不代表已完成人工评价。

## 解释边界

同窗覆盖率只能说明输入证据是否一起交给specialist。最终输出是否同时保留两个属性、
以及是否正确归到同一个对象，是另外两个问题。不能用95%覆盖率代替属性聚合正确率。
direct读取全文，局部同窗覆盖记为N/A；其最终属性保留仍可以与两种工作流比较。
生成工作流不加入关键词凑分、自动判分或额外审核agent。

更完整的比较口径见 [PROTOCOL.md](PROTOCOL.md)。

已运行批次 `20261203_012026_914` 的核验与定性观察见
[结果分析](../EXPERIMENT_4_ATTRIBUTE_CHALLENGES_ANALYSIS_ZH.md)。
复算该批统计可用 `python -m experiment_4.analyze --run-dir <下载目录> --output-dir <统计目录>`，
不会重新加载模型或推理。

用户随后要求量化最终属性正确率，因此另做AI辅助逐例核对，程序仅汇总标注。
规则见[ACCURACY_RUBRIC.md](ACCURACY_RUBRIC.md)，结果见
[accuracy_report.md](results/20261203_012026_914/accuracy_report.md)。
它不是人工盲评或整份会议摘要的总体事实准确率。

```powershell
python -B -m experiment_4.score_accuracy `
  --run-dir D:/Download/20261203_012026_914 `
  --review-dir experiment_4/results/20261203_012026_914/accuracy_review `
  --output-dir experiment_4/results/20261203_012026_914
```

## 验证

```bash
python -B -m unittest discover -s experiment_4/tests
```

执行与验证记录见 [plan/progress.md](plan/progress.md)。
