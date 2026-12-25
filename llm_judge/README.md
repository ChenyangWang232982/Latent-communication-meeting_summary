# Blinded LLM evaluation

[简体中文](README.zh-CN.md)

The judge reads saved paired summaries and sends the source transcript, reference and anonymous candidate texts to the configured DeepSeek endpoint. This does not start the summary generator.

Install dependencies and use the repository-root `.env` to configure the client.

```bash
python -m pip install -r llm_judge/requirements.txt
```

```dotenv
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-pro
DEEPSEEK_THINKING=enabled
DEEPSEEK_REASONING_EFFORT=high
DEEPSEEK_MAX_TOKENS=16384
```

Use the same model, prompt and settings throughout a comparison. With the paired directory from [offline evaluation](../meeting_evaluation/README.md), run:

```bash
python -m llm_judge \
  --eval-dir "$EVAL_DIR" \
  --conditions narrative_status direct_narrative \
  --num-samples 10 --rubric mesa
```

Use `--num-samples 0` to review all pairs in that input and `--output-dir` to identify a new comparison. Rerunning the same command with the same configuration resumes saved judgments.

The single-round `mesa` checklist builds one source-derived list for both candidates and alternates A/B positions across meetings. **Decision and action coverage** counts complete items. **Final decision state accuracy** counts correct states and includes omissions among applicable items. Both metrics are meeting-level rates. The `standard` rubric instead rates coverage and factuality on a 1–5 scale with both presentation orders.

Read `summary.txt`, `per_sample.csv` and `judgments/` for averages, per-meeting values and reasons. Scores are estimates from an automated judge.
