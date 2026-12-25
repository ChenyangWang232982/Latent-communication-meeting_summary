# 会议摘要离线评分

[English](README.md)

先从[论文回放](../experiment_3/README.zh-CN.md)取得两组摘要，用下方的命令按会议 ID、原文和参考摘要创建配对数据。每个评分步骤独立执行，使用同一份配对。ROUGE 和 BERTScore 衡量与人工参考的相似度，AlignScore 估计与原文的一致性，QAEval 检查参考摘要生成的问题在候选摘要中是否可回答。

BERTScore 使用 Longformer-base-4096 第 12 层。AlignScore 和 QAEval 使用下方各自的独立环境与官方权重。最终均值见 `summary.txt`，逐样本分数在 `per_sample.csv`，各项评分的原始结果分开保存。失败和缺失样本列在配对记录中。

## 命令示例

### 配对并计算 ROUGE 与 BERTScore

将 `RUN_DIR` 指向 Narrative 回放的时间戳目录，每组配对使用一个新的 `EVAL_DIR`。

```bash
EVAL_DIR=test_result/quality_ami_narrative
python -m meeting_evaluation.quality prepare-replay \
  --run narrative_status "$RUN_DIR" \
  --run direct_narrative "$RUN_DIR" \
  --output-dir "$EVAL_DIR"

python -m meeting_evaluation.quality score --eval-dir "$EVAL_DIR" --metric rouge
python -m meeting_evaluation.quality score --eval-dir "$EVAL_DIR" \
  --metric bertscore --device cuda \
  --bertscore-model allenai/longformer-base-4096 --bertscore-layers 12
```

### AlignScore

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

### QAEval

以下是 Linux x86-64 的 CPU 安装方式，使用独立的 Python 3.8 环境。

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

# 下载官方 QG 和 QA 权重。
mkdir -p models/qaeval/generation models/qaeval/answering
curl -fL --retry 3 -o models/qaeval/generation/model.tar.gz \
  https://cogcomp.seas.upenn.edu/models/qaeval-experiments/model.tar.gz
curl -fL --retry 3 -o models/qaeval/answering/qa-model.zip \
  https://cogcomp.seas.upenn.edu/models/qaeval-experiments/qa-model.zip
python -m zipfile -e models/qaeval/answering/qa-model.zip models/qaeval/answering/model

# QG 使用旧模型名 bart-large。评分前请在主环境下载对应模型。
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

如果旧版 Transformers 无法获取其预发行版 Tokenizers 依赖，可在基础环境和 spaCy 安装完成后使用以下兼容配置。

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

```bash
python -m meeting_evaluation.quality report --eval-dir "$EVAL_DIR"
```
