# Meeting Evaluation

This package evaluates the receiver-conditioned KV workflow on speaker-labelled
meeting benchmarks. Reports contain metrics only; they do not copy source
transcripts or generated summaries.

```text
MeetingBank JSONL -> full-source KV prefill -> shared global evidence selection
                 -> independent selected-context window specialists -> synthesis -> metrics
```

Prepare benchmark JSONL files with `data_preprocess/README.md` first.

`--variants chunk_kv` or `--variants chunk_text` also works for a single-method
quality or communication report. Reports include only the methods actually run;
both methods remain the default for comparison.

Run the evaluation:

```bash
python -m meeting_evaluation.test \
  --benchmark meetingbank \
  --input input/meetingbank_speaker_test.jsonl \
  --output-dir test_result \
  --num-samples 25 \
  --model Qwen/Qwen3-4B \
  --receiver-kv-role-budget-ratio 0.25 \
  --receiver-kv-span-tokens 32 \
  --receiver-kv-query-batch-tokens 8 \
  --device cuda
```

The report compares two workflows under the same source selection, local windows,
stage instructions and decoding defaults. The independent local reports may differ:

| Variant | Receiver input |
|---|---|
| `chunk_kv` | Current selected window KV; final all selected KV + ordered reports |
| `chunk_text` | Same selected window as verbatim text; final all selected text + ordered reports |

Reports are written to `test_result/YYYYMMDD_HHMM/meetingbank_receiver_kv.txt`
and `.json`. They include ROUGE-L, a lexical source-support proxy, cache and
runtime measurements, and logical model-token events. KV positions, KV bytes,
and token counts are intentionally reported separately.

Run the available benchmark command:

```bash
python -m meeting_evaluation.run_all --num-samples 25
```

## 离线质量评估：ROUGE、BERTScore、QAEval、AlignScore

`meeting_evaluation.quality` 读取已经生成的摘要，以相同会议 ID、原文与参考摘要构建配对数据。每项指标可独立执行，结果自动写入同一评估目录。新评分无需加载 Qwen 或重新生成摘要。

### 1. 准备现有 pilot 结果并计算 ROUGE、BERTScore

下面以 AMI sample ID 6 已保存的两个 narrative replay 为例。若之后重新运行，修改两个 timestamp 路径即可。

```bash
cd /root/autodl-tmp/Latent-communication-meeting_summary

EVAL_DIR=test_result/quality_ami6_narrative

python -m meeting_evaluation.quality prepare-replay \
  --run narrative_knowledge_final test_result/incremental_replay/20261224_015823_890798 \
  --run direct_narrative test_result/incremental_replay/20261224_010315_565940 \
  --output-dir "$EVAL_DIR"

python -m meeting_evaluation.quality score --eval-dir "$EVAL_DIR" --metric rouge
python -m meeting_evaluation.quality score --eval-dir "$EVAL_DIR" --metric bertscore --device cuda
```

若评估已完成的 100 个 AMI 原始实验，使用 `prepare-experiments` 指定 experiment_3 和 experiment_2 的生成目录。

```bash
python -m meeting_evaluation.quality prepare-experiments \
  --workflow-run "$WORKFLOW_RUN" --direct-run "$DIRECT_RUN" \
  --output-dir test_result/quality_ami100
```

### 2. QAEval 官方实现

官方 QAEval 0.1.0 使用 PyTorch 1.6、AllenNLP 1.1、spaCy 2.2 和 Transformers 3.0。为适配这些依赖，使用独立 Python 3.8 环境及 CPU 评分，避免改变 Qwen 的运行环境。以下为 Linux x86_64 的安装指令，首次安装时需验证具体服务器环境的兼容性。

```bash
conda create -n meeting-qaeval python=3.8 pip -y
conda run -n meeting-qaeval python -m pip install 'pip<24.1' 'setuptools<70' wheel 'numpy==1.23.5' 'protobuf<4'
conda run --no-capture-output -n meeting-qaeval python -m pip install \
  --index-url https://pypi.org/simple \
  'https://download.pytorch.org/whl/cpu/torch-1.6.0%2Bcpu-cp38-cp38-linux_x86_64.whl'
conda run -n meeting-qaeval python -m pip install --only-binary=:all: \
  --index-url https://pypi.org/simple \
  'spacy==2.2.4' 'thinc==7.4.0' 'murmurhash==1.0.9' \
  'cymem==2.0.7' 'preshed==3.0.8' 'blis==0.4.1' 'srsly==1.0.5'
conda run -n meeting-qaeval python -m pip install qaeval==0.1.0
conda run -n meeting-qaeval python -m pip install --no-deps --no-build-isolation https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-2.2.5/en_core_web_sm-2.2.5.tar.gz
conda run -n meeting-qaeval python -c "import qaeval, spacy; print(spacy.__version__); print(spacy.load('en_core_web_sm')('A meeting example.'))"

# 官方 QG 和 QA 模型，共约 2.75 GB。路径与官方 SacreROUGE 下载器一致。
mkdir -p models/qaeval/generation models/qaeval/answering
curl -fL --retry 3 -o models/qaeval/generation/model.tar.gz \
  https://cogcomp.seas.upenn.edu/models/qaeval-experiments/model.tar.gz
curl -fL --retry 3 -o models/qaeval/answering/qa-model.zip \
  https://cogcomp.seas.upenn.edu/models/qaeval-experiments/qa-model.zip
python -m zipfile -e models/qaeval/answering/qa-model.zip models/qaeval/answering/model

# The QG archive refers to the legacy name bart-large. Download the corresponding
# official backbone with the main (modern) Hugging Face environment before scoring.
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='facebook/bart-large',
    revision='cb48c1365bd826bd521f650dc2e0940aee54720c',
    allow_patterns=['config.json', 'pytorch_model.bin', 'vocab.json', 'merges.txt', 'tokenizer_config.json'],
    local_dir='models/qaeval/bart-large',
)
PY

conda run --no-capture-output -n meeting-qaeval python -m meeting_evaluation.quality score \
  --eval-dir "$EVAL_DIR" --metric qaeval --device cpu
```

若 spaCy 已经安装成功，但 QAEval 安装因 `transformers==3.0.2` 要求的 `tokenizers==0.8.1.rc1` 无法从 PyPI 获取而失败，可使用同一发行系列的稳定版 `tokenizers==0.8.1`，其余核心模型软件版本仍沿用官方配置。该兼容方案与原始软件环境有版本差异，需通过实际评分验证，并在报告中记录。

```bash
conda run -n meeting-qaeval python -m pip install \
  --index-url https://pypi.org/simple \
  'tokenizers==0.8.1' 'filelock==3.0.12' 'sentencepiece==0.1.99' \
  'sacremoses==0.0.53' 'regex==2023.10.3' packaging \
  'overrides==3.1.0' 'nltk==3.8.1' 'tensorboardX==2.6.2.2' \
  'protobuf==3.20.3' 'boto3==1.34.162' 'h5py==3.10.0' \
  'scikit-learn==1.3.2' 'scipy==1.10.1' 'pytest==7.4.4' \
  'jsonpickle==2.2.0' 'jsonnet==0.22.0' 'click==7.1.2' 'edlib==1.3.9.post1'
conda run -n meeting-qaeval python -m pip install --no-deps \
  'transformers==3.0.2' 'allennlp==1.1.0' 'qaeval==0.1.0'
conda run -n meeting-qaeval python -c "import torch, tokenizers, transformers, qaeval, spacy; print(torch.__version__, tokenizers.__version__, transformers.__version__, spacy.__version__); print(spacy.load('en_core_web_sm')('A meeting example.'))"
```

评分使用官方预训练模型与 noun phrase answer selection。每个会议的候选摘要共享同一个参考摘要，在同一次 `score_batch` 内计算；每个问题、参考答案、模型回答随 `qaeval.json` 保存供核对。报告官方 EM/F1（0–1）。参考：[QAEval 官方实现](https://github.com/danieldeutsch/qaeval)、[官方模型下载器](https://github.com/danieldeutsch/sacrerouge/blob/master/sacrerouge/metrics/qaeval.py)。

### 3. AlignScore 官方实现

使用官方 `roberta-large` checkpoint、`nli_sp` 评分模式（按源文块和摘要句计算）。官方包要求 PyTorch 1.x，也在独立环境中安装。以下 PyTorch 1.13.1 CUDA 11.7 对应的安装路径供当前 Linux GPU 服务器使用。

```bash
conda create -n meeting-alignscore python=3.10 pip -y
conda run -n meeting-alignscore python -m pip install 'setuptools==69.5.1'
conda run -n meeting-alignscore python -m pip install 'torch==1.13.1+cu117' --extra-index-url https://download.pytorch.org/whl/cu117
conda run -n meeting-alignscore python -m pip install \
  'numpy==1.24.4' 'transformers==4.30.2' 'datasets==2.14.7' 'pyarrow==14.0.2' \
  'pytorch-lightning==1.9.5' 'torchmetrics==0.11.4' 'spacy==3.7.5' 'nltk==3.8.1' \
  'alignscore @ git+https://github.com/yuh-zha/AlignScore.git@a0936d5afee642a46b22f6c02a163478447aa493'
conda run -n meeting-alignscore python -m spacy download en_core_web_sm
conda run -n meeting-alignscore python -m nltk.downloader punkt

mkdir -p models/alignscore
curl -fL --retry 3 -o models/alignscore/AlignScore-large.ckpt \
  https://huggingface.co/yzha/AlignScore/resolve/main/AlignScore-large.ckpt

conda run --no-capture-output -n meeting-alignscore python -m meeting_evaluation.quality score \
  --eval-dir "$EVAL_DIR" --metric alignscore --device cuda:0 \
  --alignscore-model roberta-large --alignscore-checkpoint models/alignscore/AlignScore-large.ckpt
```

完整原文作为 context，最终摘要作为 claim，交给官方模型进行分块评分。官方实现的编码器可能截断单个过长的块-句输入；因此 AlignScore 仍是事实一致性的估计。参考：[AlignScore 官方实现](https://github.com/yuh-zha/AlignScore)。

### 4. 查看四项指标

```bash
python -m meeting_evaluation.quality report --eval-dir "$EVAL_DIR"
cat "$EVAL_DIR/summary.txt"
```

评估目录含 `pairs.json`、四个各自的评分 JSON、`summary.json`、`summary.txt` 和 `per_sample.csv`。所有指标使用同一批配对记录；若某项尚未完成，报告会显示待计算的指标。四项质量指标独立汇报，无加权总分。已有的实验 1–4 结果保持其历史评估口径。
