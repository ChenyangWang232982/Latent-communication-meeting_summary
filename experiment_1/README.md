# Experiment 1: selected-context window specialists

实验1只比较当前工作流的 `chunk_kv` 和 `chunk_text`，不运行旧版直接摘要或额外 review。
每个样本全文 prefill 和注意力／向量路由只做一次，两条路径共用同一组选中坐标。

| Variant | Local specialist input | Final synthesis input |
|---|---|---|
| `chunk_kv` | Current selected window's KV + instructions | All selected KV + ordered reports |
| `chunk_text` | Same selected window as verbatim text + same instructions | All selected text + ordered reports |

Both paths use identical selected-context windows, stage seeds and decoding
settings. Each independently generates local reports. Only final synthesis enables
thinking by default; use `--no-summary-thinking` to disable it for both. This is a
workflow comparison: contextualized full-source KV and re-encoded selected text
have different positional histories and available prior context, so it is not a
pure representation-only causal intervention.

## Run / 运行

```bash
conda activate latent-agents
python -m experiment_1 \
  --input input/experiment_1_unfiltered_cap100/meetingbank.jsonl \
  --benchmark meetingbank \
  --output-dir test_result/experiment_1_chunk_3_seed12 \
  --num-samples 3 \
  --model Qwen/Qwen3-8B \
  --device cuda \
  --role-budget-ratio 0.25 \
  --speaker-neighbor-blocks 1 \
  --vector-routing \
  --specialist-overlap 0.125 \
  --summary-thinking \
  --seed 12 \
  --summary-seed 42
```

在已预处理文件中按顺序取前3个样本，每个样本运行两条路径，共3组配对结果。
`--benchmark` 只标识当前输入数据集，不会自动读取其他数据集。
`--num-samples 25` runs the first 25 records; `0` runs all. Input is speaker-labelled
JSONL with unique `id`, `transcript`/`context`, and nonempty human `summary`/`answer`.
Preprocessing now retains all transcript lengths; reports stratify by raw model-token
count, not word count. Rebuild old length-filtered exports in a new directory.

Defaults: local temperature 0.3, top_p 0.9, generated-only repetition penalty 1.1;
final temperature 0.3, top_p 0.9, repetition penalty 1.0; top_k disabled. Local seed
is `seed + 1 + 3 * part_index + role_index`; whole-meeting Context uses `seed`
and final seed is `summary_seed`. Model precision is the normal
loaded precision unless the explicit optional `--fp32-lm-head` control is supplied.
No output-token or item cap is imposed; context exhaustion is an error.

Windows cover only selected source evidence; discarded turns are not restored.
The target count is `max(1, floor(n/1024 + 0.5))` from raw full-transcript tokens,
with round-half-up. Complete selected speaker blocks are balanced into that many
windows (capped by available blocks). One-eighth backward overlap adds context
without extra windows; oversized turns stay intact. Each window runs three
specialists for Decisions, Actions and Open Issues. A separate Context specialist
reads the global selected evidence once. Each window specialist is told its window
number and total in meeting order. No additional current-part original text or
global context is sent to local specialists. Weights are shared; execution is sequential.

## Outputs / 输出

Under `test_result/experiment_1_chunk_3_seed12/<timestamp>/`:

```text
manifest.json                         settings, input/code hashes, selected IDs, versions
runtime.json                          hardware and model revision
progress.json                         completed/failed counts
samples/00000.json                    source, reference, both results and measurements
summaries/00000/chunk_kv.md            final KV summary (no thinking text)
summaries/00000/chunk_text.md          final text-control summary
summaries/00000/*.specialists.json     synthesis KV positions, local window coordinates, reports, stage costs
summaries/00000/*_notes.md             concatenated local reports for inspection
summaries/00000/*.thinking.md          final reasoning, separate from scored answers
live/00000/*.partial.txt               live generation text
live/00000/*.status.json               per-stage progress and completion
summary.txt / summary.json            aggregated scores, tokens, time, memory and paired intervals
overview.txt / .json / .csv           overall and all five transcript-length groups
length_groups/<group>/summary.*       full metrics for one length group (including empty/failed groups)
tokens.json / per_sample.csv          sample-level accounting and scores
repetition.json                       exact duplicate bullet diagnostics
human_review.csv                      optional blank manual annotation sheet
```

The global context stage is `global_context_specialist`. Local stages are `chunk_specialist_000_decisions`,
`chunk_specialist_000_actions` and `chunk_specialist_000_open_issues`, etc.; text stages add `text_`. Final stages
are `chunk_summary` and `text_chunk_summary`. Partial text can include thinking;
only the final answer is quality-scored. Old per-token logits/cache-condition
diagnostics have been retired with the direct-summary workflow.

## Resume / 断点续跑

Repeat the same command with `--resume <existing_timestamp_directory>`. Completed
sample pairs are reused; failed or missing pairs are retried. Inputs, code,
configuration, dependencies and runtime identity must match to combine timings.
If either variant fails, the pair is excluded from paired means and retried on
resume. Outputs/checkpoints are saved after each completed pair. Increase sample
count in a new run. Historical old-workflow results cannot be resumed here.

## Metrics / 指标

- ROUGE-1/2/L F1, ROUGE-L precision/recall and output/reference word ratio are
  reference overlap measures (unstemmed ASCII tokens; not factual accuracy).
- Optional BERTScore P/R/F1 compares the final summaries with human references;
  no LLM judge is used. The lexical source-support proxy is not factual accuracy.
- Logical decoder tokens include source prefill/probes once per standalone path,
  all specialist prompts, all local outputs, final
  prompt and output including thinking/delimiters/EOS. Reused KV rows do not count
  as newly encoded prompt tokens. Separate embedding encoder tokens are reported.
- Time includes shared prefill/selection plus measured variant wall time, excluding
  model load, scoring and file output. Both variants run in a fixed KV-then-text
  order. Paired-run sums are not actual total shared GPU work.
- CUDA peaks are PyTorch allocated bytes within each variant, including resident
  model, embedding model and full source KV; they exclude allocator reserve and
  non-PyTorch memory. Shared prefill/selection peak is also recorded separately.
- Logical payload sums stage KV tensor bytes or window/final evidence UTF-8 bytes
  and local-report UTF-8 bytes. These are different representations,
  not measured network traffic or billing. Token savings are not FLOP savings.
- Paired KV-minus-text score intervals use 2,000 fixed-seed bootstrap resamples;
  no interval for one sample. Multiple records from one meeting are dependent.
- Duplicate diagnostics count exact repeated bullets, not semantic duplication.

## Offline BERTScore / 离线补评

This reuses saved summaries, token counts and timing; generation is not rerun:

```bash
pip install -r experiment_1/requirements-quality.txt
RUN_DIR=$(find test_result/experiment_1_chunk_3_seed12 -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)
python -m experiment_1.rescore \
  --run-dir "$RUN_DIR" \
  --bertscore-model allenai/longformer-base-4096 \
  --bertscore-layers 12 \
  --device cuda
```

The encoder scores summary/reference, not the entire transcript. Overlong inputs
raise rather than silently truncating; use the same encoder for all comparisons.
Do not mix BERTScore values from different encoder settings.

Component responsibilities: `config` (shared CLI + fingerprints), `runner` (paired
execution), `resources` (wall/CUDA measurements), `storage` (atomic checkpoints),
`generation_trace`/`progress` (live status), `scoring`/`reporting` (metrics),
`semantic_quality` (offline BERTScore), `token_accounting` (logical events).

```bash
python -m unittest discover -s experiment_1/tests
```

See [retired experiment notes](HISTORY.md) for the removed direct-summary method.

## Four-domain capped run / 每个数据集最多100条

Prepare all eligible records up to100 per domain using the commands in
[data preparation](../data_preprocess/README.md). Exports below100 are valid and
are not duplicated to reach a target. Run each export separately with
`--num-samples 100`; its actual size appears in `manifest.json` (`sampling`) and
the planned/completed counts. Use separate output folders for each benchmark.
The four-domain Bash loop is included in that guide. No length bounds are applied
by default. Each dataset still has a cap of100; no length-stratified resampling occurs.

## Length groups and overview / 长度分组与总览

The five disjoint groups are `[0,4000)`, `[4000,8000)`, `[8000,12000)`,
`[12000,16000)` and `[16000,+inf)`, based on the generation model's raw transcript
tokenizer, including speaker labels and timestamps, excluding chat templates.
`overview.*` compares every group and the overall sample. Each group also gets
the full quality/token/time/memory/paired reports in `length_groups/<group>/`.
Planned/completed/failed counts include context-limit and inference failures;
means use completed pairs only, and empty groups remain N/A. Unknown lengths in
legacy saved results are explicitly labelled `unknown`, never estimated from words.
Offline BERTScore/rescore regenerates the same grouped reports from saved lengths.

Per-sample CSV adds `transcript_tokens`, `length_group`, `target_specialist_parts`
and `actual_specialist_windows`. The old `--specialist-parts` argument is removed.
No preprocessing length ceiling does not remove the model's context limit: full
prefill and final synthesis must still fit, and overlength runs are recorded as
failures without silent truncation. Start a new run; do not resume the earlier
fixed-eight-window or 4k–8k filtered experiment.
