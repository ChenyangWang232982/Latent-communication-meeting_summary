# DeepSeek LangGraph meeting-summary judge

独立的离线结果评估入口，读取 `meeting_evaluation.quality` 生成的 `pairs.json`，通过 DeepSeek API 对两个匿名候选摘要作成对盲评。评分时完整会议原文和参考摘要均发送至配置的 API 服务。无需启动或重新生成 Qwen 工作流。

```mermaid
flowchart LR
  A[配对原文与摘要] --> B[LangGraph: 正序盲评]
  B --> C[保存第一轮 JSON]
  C --> D[LangGraph: 反序盲评]
  D --> E[保存第二轮 JSON]
  E --> F[LangGraph: 映射原条件并汇总]
  F --> G[单样本及总体评分]
```

## 配置

项目根目录的 `.env` 填写以下配置。已有 API Key 可以继续使用，凭据文件由 Git 忽略。

```dotenv
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-pro
DEEPSEEK_THINKING=enabled
DEEPSEEK_REASONING_EFFORT=high
DEEPSEEK_MAX_TOKENS=16384
```

默认采用 Pro 裁判模型。官方 API 的 Flash 模型名称为 `deepseek-flash`。可通过 `.env` 切换，正式比较须固定模型及评分提示词。[DeepSeek API 文档](https://api-docs.deepseek.com/) · [Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode/)

在 Python 3.10+ 的主环境安装评分依赖即可，QAEval 的 Python 3.8 环境无需使用。

```bash
python -m pip install -r llm_judge/requirements.txt
```

## 使用已有 AMI 样本

在项目根目录执行，先跑一组，共两次独立 API 调用。

```bash
python -m llm_judge \
  --eval-dir test_result/quality_ami6_narrative \
  --conditions narrative_knowledge_final direct_narrative \
  --num-samples 1
```

如果原来已经通过 `meeting_evaluation.quality prepare-experiments` 准备 100 样本，可以直接指定该评估目录。例如：

```bash
python -m llm_judge \
  --eval-dir test_result/quality_ami100 \
  --conditions semantic direct_text \
  --num-samples 0
```

默认报告目录为 `EVAL_DIR/llm_judge`。另外使用 `--output-dir` 创建独立的裁判实验。原命令再次运行可从已有轮次续跑；改变输入、模型、提示词或计划样本数需使用新的输出目录以保持实验一致性。

```bash
cat test_result/quality_ami6_narrative/llm_judge/summary.txt
```

## 指标

| 维度 | 评分 | 重点 |
|---|---|---|
| Coverage | 1–5 | 主要决策、重要属性、条件、负责人和后续任务的保留 |
| Factuality | 1–5 | 事实、归属、时序、变化及最终状态的正确性 |

每轮分别输出 A 和 B 的两个独立分值及评分理由，第二轮交换输入位置。程序映射回原实验条件后取两轮评分平均，并分别报告每个维度的双轮一致胜负、平局及分歧。两轮判定不一致记为 disputed，保留原始结果。无加权综合分数。若 ROUGE、BERTScore、AlignScore 已保存，报告按同一组完成样本重算这些指标的均值。

- `judgments/00000.json` 等保存每轮分值、理由、匿名映射、API 返回模型、计费 token 和耗时。每轮成功即保存，第二轮失败后可复用第一轮。
- `manifest.json` 和 `rubric.txt` 保存所选条件、输入文件摘要、裁判配置及完整评分标准。
- `summary.txt`、`summary.json`、`per_sample.csv` 汇总已完成配对结果。
- API 或结构化响应失败后停止，重跑原指令续接。未完成配对不计入质量均值。API usage 汇总限于已完成配对。

这项评分遵循固定 rubric 和双顺序比较思想。论文中应描述为独立的 LLM-based evaluation，与既有人类标注、挑战集和自动相似度指标共同报告。参考 [Zheng et al., 2023](https://arxiv.org/abs/2306.05685) 及 [MESA, 2025](https://aclanthology.org/2025.coling-industry.48/)。

## 八类错误评估（MESA-inspired）

复用已有摘要。每对执行一次 DeepSeek 盲评，按样本交替安排 A/B 位置。每次调用同时评估遗漏、重复、逻辑不连贯、指代错误、幻觉、语言问题、结构问题和无关内容。各类错误按 0–5 评估影响，**越低越好**。JSON 保存评分及具体理由。该模式采用 MESA 的错误分类和严重度刻度。[MESA, 2025](https://aclanthology.org/2025.coling-industry.48/)

```bash
python -m llm_judge \
  --eval-dir test_result/quality_ami10_narrative \
  --conditions narrative_knowledge_final direct_narrative \
  --num-samples 10 \
  --rubric mesa

cat test_result/quality_ami10_narrative/llm_judge_mesa_single/summary.txt
```

输出位于 `llm_judge_mesa_single/`，可用原指令续跑。按类别报告平均严重度及单轮胜负和平局。历史双轮输出保存在 `llm_judge_mesa/`，正式汇总时分别报告两种协议。
