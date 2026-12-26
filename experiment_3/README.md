# Experiment 3 · Narrative meeting summarization

[简体中文](README.zh-CN.md)

The final thesis comparison evaluates `narrative_status` against `direct_narrative` on AMI meetings.

| Condition | Inputs and generation |
|---|---|
| `narrative_status` | Saved global evidence and supplemented windows. One specialist per window, followed by chronological report synthesis with the selected source KV. The prompts distinguish proposals, confirmations, changes and open decisions. |
| `direct_narrative` | The same full transcript and model settings, with one narrative generation stage. |

Set `SOURCE_RUN` to an Experiment 3 timestamp directory containing `manifest.json` and per-meeting semantic artifacts such as `source.json`, `selection.json` and `semantic.specialists.json`. The [AMI100 guide](AMI100.md) shows how to generate these artifacts. Start with three meetings:

```bash
SOURCE_RUN=/path/to/saved/ami/workflow/run

python -m experiment_3.incremental_replay \
  --source-run "$SOURCE_RUN" \
  --output-dir test_result/narrative_ami \
  --modes narrative_status direct_narrative \
  --num-samples 3 --device cuda
```

Set `--num-samples 0` for all meetings or repeat `--sample-id` to select specific IDs. Each generated pair has a summary file and stage details under its numbered sample directory. Failed cases record a `failure.json`. Replay time excludes the original selection and semantic retrieval.

Prepare paired evaluations using the [offline metrics guide](../meeting_evaluation/README.md). Use [the LLM judge](../llm_judge/README.md) to score key decisions and actions. The [AMI100 queue](TASK_QUEUE.md) separately supports the original window and length-matched random supplementation controls.

## KV versus text handoff

Run the same replay with `--modes narrative_status narrative_status_text`. Both conditions regenerate their specialists and final summaries with the same model, saved windows, source coordinates, and decoding settings. The text condition reconstructs verbatim excerpts and encodes them at each stage. The specialist prompt refers to the supplied representation. Run order alternates across meetings.

The replay reports total logical decoder tokens, elapsed seconds including the KV arm's full-source prefill, and peak CUDA allocated memory in MiB on GPU. These measurements exclude model loading and the original evidence selection and retrieval. The text arm incurs no full-source KV allocation. Score both conditions with `prepare-replay --run narrative_status "$RUN_DIR" --run narrative_status_text "$RUN_DIR"` and a fresh evaluation directory.
