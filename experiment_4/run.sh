#!/usr/bin/env bash
# Sequential runs; use an activated Python environment from the repository root.
set -euo pipefail
DATASET_ROOT=${1:-input/ami_attribute_challenges_20_v1}
OUTPUT_ROOT=${2:-test_result/experiment_4_attributes}
MODEL=${MODEL:-Qwen/Qwen3-8B}
DEVICE=${DEVICE:-cuda}
EMBEDDING_MODEL=${EMBEDDING_MODEL:-Qwen/Qwen3-Embedding-0.6B}
RUN_ROOT="$OUTPUT_ROOT/$(date +%Y%m%d_%H%M%S)_$$"
for suite in same_name alias_name; do
  if [[ ! -f "$DATASET_ROOT/$suite/manifest.json" ]]; then
    printf 'Missing prepared dataset: %s\n' "$DATASET_ROOT/$suite" >&2
    exit 1
  fi
done
mkdir -p "$RUN_ROOT"
COMMON=(--model "$MODEL" --device "$DEVICE" --seed 12 --summary-seed 42
        --summary-temperature 0.3 --summary-top-p 0.9 --summary-thinking)
for suite in same_name alias_name; do
  DATASET="$DATASET_ROOT/$suite"
  ROOT="$RUN_ROOT/$suite"
  printf '\n[attribute challenge] %s: baseline + semantic, then direct\n' "$suite"
  python -u -m experiment_3 \
    --input "$DATASET/meetings.jsonl" --benchmark ami --num-samples 0 \
    --output-dir "$ROOT/workflow" --conditions baseline semantic \
    --role-budget-ratio 0.25 --speaker-neighbor-blocks 1 --vector-routing \
    --embedding-model "$EMBEDDING_MODEL" --supplement-blocks 2 \
    --exclude-neighbor-blocks 1 "${COMMON[@]}"
  python -u -m experiment_2.challenge_samples.run \
    --dataset "$DATASET" --condition direct_text \
    --output-dir "$ROOT/direct" "${COMMON[@]}"
  WORKFLOW_RUN=$(find "$ROOT/workflow" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)
  DIRECT_RUN=$(find "$ROOT/direct" -mindepth 2 -maxdepth 2 -type d -name direct_text | sort | tail -n 1)
  python -m experiment_3.challenge_report \
    --dataset "$DATASET" --workflow-run "$WORKFLOW_RUN" \
    --direct-run "$DIRECT_RUN" --output-dir "$ROOT/report"
  cat "$ROOT/report/coverage.txt"
done
printf '\nFinished both suites: %s\n' "$RUN_ROOT"
printf 'Coverage is input organization only. Final attribute retention/entity integration are not automatically graded.\n'
