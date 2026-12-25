# Evidence-Guided Meeting Synthesis via Semantic-Assisted KV Communication

[简体中文](README.zh-CN.md)

This workflow summarizes long, speaker-labelled meeting transcripts. It selects evidence from a full-transcript KV cache, distributes that evidence across chronological windows, and supplements each window with related distant speaker blocks. Local specialists write short reports. The synthesis model reads those reports in window order alongside the selected source KV.

## Quick start

Run from the repository root in an environment with PyTorch and Transformers. Create the project environment with `conda env create -f requirements.yml` if needed.

```bash
conda activate latent-agents
python -m pip install -r requirements.txt
python -m vector.download

python -m receiver_kv_workflow.run \
  --transcript input/meeting1.txt \
  --output output/meeting1.txt \
  --device cuda \
  --vector-routing
```

Use a UTF-8 transcript with speaker labels such as `Alice: We agreed to ship on Friday.` The model produces a text summary and stage-level artifacts. See the [CLI guide](receiver_kv_workflow/README.md) for flags and outputs.

## Reproduce the AMI evaluation

| Step | Guide |
|---|---|
| Prepare speaker-labelled AMI meetings from QMSum Product | [AMI data preparation](data_preprocess/README.md) |
| Run window-ordered narrative synthesis and the full-transcript baseline | [Final Narrative replay](experiment_3/README.md) |
| Score paired summaries with ROUGE, BERTScore or AlignScore | [Offline evaluation](meeting_evaluation/README.md) |
| Evaluate decision and action coverage and final decision state | [Blinded LLM evaluation](llm_judge/README.md) |

The final thesis comparison uses `narrative_status` and `direct_narrative`. The replay inherits the recorded source selection, semantic windows and model settings. The standalone CLI starts from a transcript and performs selection itself.

Earlier AMI experiments compare [KV and text handoffs](experiment_1/README.md), a [full-transcript baseline](experiment_2/README.md), and [semantic and length-matched random supplementation](experiment_3/AMI100.md). The [WebSocket service](meeting_stream/README.md) provides an optional streaming interface.
