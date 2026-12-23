"""Replay only final synthesis from frozen V3 semantic reports and source positions."""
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
        if mode == 'original':
            payload, stats = json.dumps(reports, ensure_ascii=False), {}
        else:
            payload, stats = render(reports, runner.semantic_router if mode == 'topics' else None, threshold)
        stats['preparation_seconds'] = time.perf_counter() - start
        (dest / f'{mode}.reports.txt').write_text(payload, encoding='utf-8')
        runner.progress(f"{source['id']} / {mode}")
        answer, detail = run_specialists(runner, transcript, prefix, protected, selected, cache, [],
            transcript_tokens=saved['transcript_tokens'], semantic_context=True,
            replay_payload=payload, grouped=mode == 'topics',
            on_generation=lambda event: (dest / f'{mode}.partial.txt').write_text(event['text'], encoding='utf-8'))
        (dest / f'{mode}.summary.txt').write_text(answer, encoding='utf-8')
        stage = detail['stages']['chunk_summary']
        stats.update(stage)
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
    config = replace(config, model=model, device=args.device, vector_routing='topics' in args.modes,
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
    lines = [f'Completed: {len(pairs)}/{len(cases)}. Final stage only. ROUGE measures reference similarity.']
    if pairs:
        keys = ['prompt_tokens', 'source_kv_positions', 'output_tokens', 'preparation_seconds', 'seconds']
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
    parser.add_argument('--modes', nargs='+', choices=['original', 'compact', 'topics'],
                        default=['original', 'compact', 'topics'])
    parser.add_argument('--threshold', type=float, default=0.75)
    parser.add_argument('--embedding-model')
    parser.add_argument('--device', default='cuda')
    run(parser.parse_args())
