"""Replay consolidation and final synthesis from frozen V3 semantic reports."""
import argparse
import json
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from statistics import mean

from chunk_specialist_workflow.components.generation import run_specialists
from experiment_1.components.storage import atomic_json
from meeting_evaluation.metrics import reference_metrics
from receiver_kv_workflow.cache import forward_tokens
from receiver_kv_workflow.engine import ReceiverKVConfig, ReceiverKVRunner
from receiver_kv_workflow.prompts import prompt_parts
from .components.compression import render
from .random_control import read, replay_model_snapshot


def replay(runner, case, dest, modes, threshold):
    source = read(case / 'source.json')
    saved = read(case / 'semantic.specialists.json')
    selection = read(case / 'selection.json')
    transcript = source['transcript']
    prefix, _, protected = prompt_parts(runner.tokenizer, transcript)
    selected = selection['selected_positions']
    if len(prefix) != selection['source_positions'] or selected != saved['synthesis_selected_positions']:
        raise ValueError('Saved source or selection mismatch')
    cache = forward_tokens(runner.model, runner._tensor(prefix), None, 0, logits_to_keep=1).past_key_values
    reports = saved['reports']
    results = {}
    for mode in modes:
        start = time.perf_counter()
        structured_mode = mode in ('roles_dedup', 'roles_reorg')
        role_mode = mode in ('roles', 'roles_review') or structured_mode
        if mode == 'original' or role_mode:
            payload, stats = json.dumps(reports, ensure_ascii=False), {}
        else:
            payload, stats = render(reports, runner.semantic_router if mode == 'topics' else None, threshold)
        stats['preparation_seconds'] = time.perf_counter() - start
        (dest / f'{mode}.reports.txt').write_text(payload, encoding='utf-8')
        runner.progress(f"{source['id']} / {mode}")
        def snapshot(event):
            name = f'{mode}.{event["stage"]}.partial.txt' if role_mode else f'{mode}.partial.txt'
            (dest / name).write_text(event['text'], encoding='utf-8')

        answer, detail = run_specialists(runner, transcript, prefix, protected, selected, cache, [],
            transcript_tokens=saved['transcript_tokens'], semantic_context=True,
            replay_payload=payload if not role_mode else None, grouped=mode == 'topics',
            replay_reports=reports if role_mode else None, review_open_issues=mode == 'roles_review',
            dedup_threshold=threshold if structured_mode else None, reorganize_topics=mode == 'roles_reorg',
            on_generation=snapshot)
        (dest / f'{mode}.summary.txt').write_text(answer, encoding='utf-8')
        if role_mode:
            atomic_json(dest / f'{mode}.organized.json', detail['consolidation']['organized'])
            for role, integrated in detail['consolidation']['integrated'].items():
                (dest / f'{mode}.{role}.txt').write_text(integrated, encoding='utf-8')
            atomic_json(dest / f'{mode}.thinking.json', detail['thinking_outputs'])
            if mode == 'roles_review':
                review = detail['consolidation']['issue_review']
                atomic_json(dest / f'{mode}.issue_review.json', review)
                stats['issue_review_counts'] = review['counts']
                stats['issue_review_valid'] = (review['parse_error'] is None
                                                and all(v['valid'] for v in review['verdicts']))
            if structured_mode:
                operation = 'reorganization' if mode == 'roles_reorg' else 'deduplication'
                audit = detail['consolidation'][operation]
                atomic_json(dest / f'{mode}.{operation}.json', audit)
                stats.update(dedup_counts=audit['counts'], dedup_before=audit['before_count'],
                    dedup_after=audit['after_count'], dedup_valid=audit['parse_error'] is None and
                    all(edit['valid'] for edit in audit['edits']),
                    embedding_input_tokens=audit['embedding']['embedding_input_tokens'],
                    embedding_seconds=audit['embedding']['seconds'])
        stage = detail['stages']['chunk_summary']
        stats.update(stage)
        stats.update(
            final_answer_tokens=(len(runner.tokenizer.encode(answer, add_special_tokens=False))
                                 if structured_mode else stage['generation_counts']['answer_tokens']),
            final_stage_generated_answer_tokens=stage['generation_counts']['answer_tokens'],
            total_answer_tokens=sum(s['generation_counts']['answer_tokens'] for s in detail['stages'].values()),
            total_prompt_tokens=sum(s['prompt_tokens'] for s in detail['stages'].values()),
            total_output_tokens=sum(s['output_tokens'] for s in detail['stages'].values()),
            total_kv_position_events=sum(s['source_kv_positions'] for s in detail['stages'].values()),
            total_replay_seconds=stats['preparation_seconds'] + detail['pipeline_seconds'],
            stages=detail['stages'])
        if source.get('reference'):
            stats.update(reference_metrics(answer, source['reference']))
        results[mode] = stats
        atomic_json(dest / 'metrics.json', results)
    return results


def run(args):
    root = args.source_run.resolve()
    manifest = read(root / 'manifest.json')
    ids = manifest['sample_ids']
    cases = [(i, s) for i, s in enumerate(ids) if args.sample_id is None or str(s) == args.sample_id]
    if not cases:
        raise ValueError('No matching sample ID')
    cases = cases[:args.num_samples or None]
    runtime = read(root / 'runtime.json') if (root / 'runtime.json').exists() else {}
    config = ReceiverKVConfig(**manifest['config'])
    model, identity = replay_model_snapshot(config.model, runtime.get('model_revision'))
    config = replace(config, model=model, device=args.device,
                     vector_routing=any(mode in ('topics', 'roles_dedup', 'roles_reorg') for mode in args.modes),
                     embedding_model=args.embedding_model or config.embedding_model)
    runner = ReceiverKVRunner(config, progress=lambda s: print(s, flush=True))
    out = args.output_dir / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('Output:', out, flush=True)
    atomic_json(out / 'manifest.json', dict(source_run=str(root), cases=cases, model=identity,
        embedding_model=config.embedding_model, modes=args.modes, threshold=args.threshold))
    pairs = []
    for index, sample_id in cases:
        dest = out / f'{index:05d}'
        dest.mkdir()
        try:
            with runner.torch.inference_mode():
                pairs.append(replay(runner, root / dest.name, dest, args.modes, args.threshold))
        except Exception as exc:
            atomic_json(dest / 'failure.json', dict(error=str(exc)))
            print(f'{sample_id}: {exc}', flush=True)
    lines = [f'Completed: {len(pairs)}/{len(cases)}. Saved specialists reused. ROUGE measures reference similarity.',
             'prompt_tokens, source_kv_positions, output_tokens and seconds refer to final synthesis. '
             'Total columns include all replay generation stages; shared source prefill is excluded. '
             'For roles_dedup and roles_reorg, final_answer_tokens counts rendered summary tokens and '
             'output_tokens counts the generated structured answer plus reasoning.']
    if pairs:
        keys = ['prompt_tokens', 'source_kv_positions', 'output_tokens', 'final_answer_tokens', 'final_stage_generated_answer_tokens',
                'total_answer_tokens', 'preparation_seconds', 'seconds',
                'total_prompt_tokens', 'total_output_tokens', 'total_kv_position_events', 'total_replay_seconds']
        if all('rouge_l_f1' in p[args.modes[0]] for p in pairs):
            keys.extend(['rouge_1_f1', 'rouge_2_f1', 'rouge_l_f1'])
        lines.append('mode | ' + ' | '.join(keys))
        for mode in args.modes:
            lines.append(mode + ' | ' + ' | '.join(f'{mean(p[mode][k] for p in pairs):.4f}' for k in keys))
    print('\n'.join(lines))
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if not pairs:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('test_result/compression_replay'))
    parser.add_argument('--sample-id')
    parser.add_argument('--num-samples', type=int, default=3, help='0 for all')
    parser.add_argument('--modes', nargs='+', choices=['original', 'compact', 'topics', 'roles', 'roles_review', 'roles_dedup', 'roles_reorg'],
                        default=['original', 'compact', 'topics'])
    parser.add_argument('--threshold', type=float, default=0.75)
    parser.add_argument('--embedding-model')
    parser.add_argument('--device', default='cuda')
    run(parser.parse_args())
