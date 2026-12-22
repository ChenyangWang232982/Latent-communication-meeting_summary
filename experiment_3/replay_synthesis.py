"""Replay a saved meeting's final synthesis using only its specialist reports."""
import argparse
import json
import time
from dataclasses import fields
from datetime import datetime
from pathlib import Path

from chunk_specialist_workflow.components.thinking import split_thinking
from receiver_kv_workflow.cache import generate
from receiver_kv_workflow.engine import ReceiverKVConfig, ReceiverKVRunner
from receiver_kv_workflow.prompts import SYSTEM, SUMMARY_REQUEST


def reports_request(reports):
    return (
        SUMMARY_REQUEST.replace("in the transcript's language", "in the reports' language")
        + '\nUse the following local reports as the only available meeting evidence. '
        'They are unverified notes and may contain errors, overlaps or omissions. '
        'Compare reports about the same issue before writing the final summary. '
        'Distinguish proposals, tentative decisions, confirmed decisions and unresolved issues. '
        'Retain the latest supported status and its conditions without inventing missing details. '
        'Reports follow primary-window order; supplementary blocks may refer to other times. '
        'Use explicit chronology and block provenance when available; repetition and report order '
        'alone do not establish agreement. Preserve uncertainty when the reports cannot resolve a conflict. '
        'Return only Key Context, Decisions, Action Items and Open Issues.\n'
        'BEGIN LOCAL REPORTS\n' + json.dumps(reports, ensure_ascii=False) + '\nEND LOCAL REPORTS'
    )


def run(case, condition, model, device):
    case = case.resolve()
    detail = json.loads((case / f'{condition}.specialists.json').read_text(encoding='utf-8'))
    manifest = json.loads((case.parent / 'manifest.json').read_text(encoding='utf-8'))
    saved = manifest['config']
    settings = {f.name: saved[f.name] for f in fields(ReceiverKVConfig) if f.name in saved}
    settings.update(device=device, vector_routing=False)
    if model:
        settings['model'] = model
    config = ReceiverKVConfig(**settings)
    runner = ReceiverKVRunner(config, progress=lambda message: print(message, flush=True))
    stage = detail['stages']['chunk_summary']
    request = reports_request(detail['reports'])
    prompt = runner.tokenizer.apply_chat_template(
        [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': request}],
        tokenize=False, add_generation_prompt=True, enable_thinking=stage['thinking_enabled'])
    ids = runner.tokenizer.encode(prompt, add_special_tokens=False)
    output = case / 'reports_only_replay' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    generated_ids = []
    runner.torch.manual_seed(stage['seed'])
    runner._sync()
    started = time.perf_counter()
    def snapshot(event):
        (output / 'partial.txt').write_text(event['text'], encoding='utf-8')
        print(f"Final synthesis: {event['tokens']} tokens", flush=True)
    answer, generated, cap_hit, counts = generate(
        runner.model, runner.tokenizer, None, runner._tensor(ids),
        absolute_start=0, context_limit=runner.context_limit,
        temperature=stage['temperature'], top_p=stage['top_p'],
        top_k=config.top_k, repetition_penalty=stage['repetition_penalty'],
        on_snapshot=snapshot,
        on_token=lambda logits, token, step: generated_ids.append(token))
    runner._sync()
    elapsed = time.perf_counter() - started
    if stage['thinking_enabled'] and not cap_hit:
        answer, reasoning, counts = split_thinking(runner.tokenizer, generated_ids, counts['terminal_tokens'])
        (output / 'thinking.txt').write_text(reasoning, encoding='utf-8')
    if not cap_hit:
        (output / 'summary.txt').write_text(answer + '\n', encoding='utf-8')
    source = json.loads((case / 'source.json').read_text(encoding='utf-8'))
    metrics = dict(sample_id=source['id'], condition=condition, model=config.model,
        model_revision=getattr(runner.model.config, '_commit_hash', None),
        saved_model=saved.get('model'), prompt_tokens=len(ids), source_kv_positions=0,
        output_tokens=generated, output_cap_hit=cap_hit, generation_counts=counts,
        seconds=elapsed, original_final_stage=stage)
    if source.get('reference') and not cap_hit:
        from meeting_evaluation.metrics import reference_metrics
        original = (case / f'{condition}.summary.txt').read_text(encoding='utf-8')
        metrics['reference_metrics'] = {
            'original': reference_metrics(original, source['reference']),
            'reports_only': reference_metrics(answer, source['reference'])}
    (output / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Replay output:', output, flush=True)
    if cap_hit:
        raise RuntimeError('Model context exhausted before EOS; inspect partial.txt')
    print(answer)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--condition', default='semantic')
    parser.add_argument('--model', help='Override the saved model path if it is unavailable')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    run(args.case, args.condition, args.model, args.device)
