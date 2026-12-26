"""Compare saved V3 selections using the thesis narrative summaries."""
import argparse
import gc
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from statistics import mean

from chunk_specialist_workflow.components.generation import run_specialists
from experiment_1.components.resources import ResourceRecorder
from experiment_1.components.storage import atomic_json
from experiment_2.components.generation import DirectSummaryRunner
from experiment_2.components.config import VARIANT as DIRECT_VARIANT
from meeting_evaluation.metrics import reference_metrics
from meeting_evaluation.records import MeetingRecord, DEFAULT_MEETING_QUESTION
from receiver_kv_workflow.cache import forward_tokens
from receiver_kv_workflow.engine import ReceiverKVConfig
from receiver_kv_workflow.prompts import prompt_parts
from .random_control import read, replay_model_snapshot


STATUS_MODE = 'narrative_status'
TEXT_MODE = 'narrative_status_text'
DIRECT_MODE = 'direct_narrative'


def replay(runner, case, dest, modes, *, reverse_windows=False):
    source = read(case / 'source.json')
    saved = read(case / 'semantic.specialists.json')
    selection = read(case / 'selection.json')
    transcript = source['transcript']
    prefix, _, protected = prompt_parts(runner.tokenizer, transcript)
    selected = selection['selected_positions']
    windows, reports = saved['windows'], saved['reports']
    if len(prefix) != selection['source_positions'] or selected != saved['synthesis_selected_positions']:
        raise ValueError('Saved source or selection mismatch')
    retained = set(selected)
    if [r['window'] for r in reports] != list(range(len(windows))) or any(
            not set(window['positions']).issubset(retained) for window in windows):
        raise ValueError('Saved report/window mapping or selection mismatch')
    results = {}
    resources = ResourceRecorder(runner)
    window_modes = [mode for mode in modes if mode != DIRECT_MODE]
    if reverse_windows:
        window_modes.reverse()
    order = [mode for mode in modes if mode == DIRECT_MODE] + window_modes
    for mode in order:
        runner.progress(f'{source["id"]} / {mode}')

        def live(event):
            (dest / f'{mode}.{event["stage"]}.partial.txt').write_text(event['text'], encoding='utf-8')

        if runner.device.type == 'cuda':
            runner.torch.cuda.empty_cache()
        resources(mode, 'start')
        source_prefill_tokens = 0
        prefill_seconds = 0.0
        if mode == DIRECT_MODE:
            record = MeetingRecord(source['id'], transcript, DEFAULT_MEETING_QUESTION, source.get('reference', ''))
            result = runner.run_direct(record, narrative_summary=True,
                on_generation=lambda event: live(dict(event, stage='direct_summary')))
            answer = result['answers'][DIRECT_VARIANT]
            measurement = result['variants'][DIRECT_VARIANT]
            accounting = measurement['token_accounting']
            detail = dict(stages={'direct_summary': dict(
                prompt_tokens=accounting['receiver_prompt_tokens'],
                output_tokens=accounting['receiver_output_tokens'], source_kv_positions=0)},
                pipeline_seconds=measurement['pipeline_seconds_excluding_model_load'],
                thinking=result['thinking'], direct_measurement=measurement)
        else:
            communication = 'text' if mode == TEXT_MODE else 'kv'
            cache = None
            if communication == 'kv':
                runner._sync()
                start = time.perf_counter()
                cache = forward_tokens(runner.model, runner._tensor(prefix), None, 0, logits_to_keep=1).past_key_values
                runner._sync()
                prefill_seconds = time.perf_counter() - start
                source_prefill_tokens = len(prefix)
            answer, detail = run_specialists(runner, transcript, prefix, protected, selected, cache, [],
                transcript_tokens=saved['transcript_tokens'], semantic_context=True, windows=windows,
                communication=communication, narrative_summary=True, decision_status_guidance=True,
                on_generation=live)
            del cache
        resources(mode, 'finish')
        detail['resources'] = resources.values[mode]
        (dest / f'{mode}.summary.txt').write_text(answer + '\n', encoding='utf-8')
        atomic_json(dest / f'{mode}.detail.json', detail)
        stages = list(detail['stages'].values())
        peak_bytes = resources.values[mode]['cuda_peak_allocated_bytes']
        stats = dict(stages=len(stages), shared_prefill_seconds=prefill_seconds,
            source_prefill_tokens=source_prefill_tokens,
            prompt_tokens=sum(s['prompt_tokens'] for s in stages),
            output_tokens=sum(s['output_tokens'] for s in stages),
            kv_position_events=sum(s['source_kv_positions'] for s in stages),
            final_answer_tokens=len(runner.tokenizer.encode(answer, add_special_tokens=False)),
            replay_seconds=detail['pipeline_seconds'],
            total_input_tokens=source_prefill_tokens + sum(s['prompt_tokens'] for s in stages),
            total_tokens=source_prefill_tokens + sum(s['prompt_tokens'] + s['output_tokens'] for s in stages),
            cuda_peak_mib=peak_bytes / 2**20 if peak_bytes is not None else None,
            seconds_with_prefill=detail['pipeline_seconds'] + prefill_seconds)
        if source.get('reference'):
            stats.update(reference_metrics(answer, source['reference']))
        results[mode] = stats
        atomic_json(dest / 'metrics.json', results)
    return results


def run(args):
    root = args.source_run.resolve()
    manifest = read(root / 'manifest.json')
    cases = [(i, s) for i, s in enumerate(manifest['sample_ids'])
             if not args.sample_id or str(s) in args.sample_id]
    cases = cases[args.skip_samples:]
    if not cases:
        raise ValueError('No matching samples after applying --sample-id and --skip-samples')
    cases = cases[:args.num_samples or None]
    runtime = read(root / 'runtime.json') if (root / 'runtime.json').exists() else {}
    config = ReceiverKVConfig(**manifest['config'])
    model, identity = replay_model_snapshot(config.model, runtime.get('model_revision'))
    config = replace(config, model=model, device=args.device, vector_routing=False)
    runner = DirectSummaryRunner(config, progress=lambda s: print(s, flush=True))
    out = args.output_dir / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    atomic_json(out / 'manifest.json', dict(source_run=str(root), cases=cases, model=identity,
        modes=args.modes, device=str(runner.device),
        window_execution_order='alternates_by_sample',
        note='Window summarization reuses saved source selection and semantic windows. '
             'The text condition re-encodes excerpts at the same selected positions. '
             'Direct narrative uses the full transcript.'))
    print('Output:', out, flush=True)
    completed = []
    for ordinal, (index, sample_id) in enumerate(cases):
        dest = out / f'{index:05d}'
        dest.mkdir()
        try:
            with runner.torch.inference_mode():
                completed.append(replay(runner, root / dest.name, dest, args.modes,
                                        reverse_windows=bool(ordinal % 2)))
        except Exception as exc:
            atomic_json(dest / 'failure.json', dict(error_type=type(exc).__name__, error=str(exc)))
            print(f'{sample_id}: {exc}', flush=True)
        finally:
            gc.collect()
            if runner.device.type == 'cuda':
                runner.torch.cuda.empty_cache()
    lines = [f'Completed: {len(completed)}/{len(cases)}. Workflow modes reuse saved source selection.',
             'Total_input_tokens and seconds_with_prefill include source prefill once. Prompt_tokens and '
             'replay_seconds exclude separate source prefill; direct narrative counts full source in its '
             'single prompt. Text-window replay encodes its selected excerpts within each prompt. '
             'Timing and CUDA allocated peaks exclude model loading and saved selection. '
             'ROUGE measures reference similarity.']
    if completed:
        keys = ['stages', 'prompt_tokens', 'output_tokens', 'kv_position_events',
                'final_answer_tokens', 'replay_seconds', 'total_input_tokens', 'total_tokens',
                'seconds_with_prefill', 'cuda_peak_mib']
        if all('rouge_l_f1' in pair[args.modes[0]] for pair in completed):
            keys.extend(['rouge_1_f1', 'rouge_2_f1', 'rouge_l_f1'])
        lines.append('mode | ' + ' | '.join(keys))
        for mode in args.modes:
            values = [[pair[mode].get(key) for pair in completed] for key in keys]
            lines.append(mode + ' | ' + ' | '.join(
                f'{mean(column):.4f}' if all(value is not None for value in column) else 'N/A'
                for column in values))
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    if not completed:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('test_result/incremental_replay'))
    parser.add_argument('--sample-id', action='append', help='Repeat to select multiple sample IDs')
    parser.add_argument('--skip-samples', type=int, default=0, help='Skip this many matching records before taking --num-samples')
    parser.add_argument('--num-samples', type=int, default=1, help='0 means all')
    parser.add_argument('--modes', nargs='+', choices=(STATUS_MODE, TEXT_MODE, DIRECT_MODE),
                        default=[STATUS_MODE])
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.skip_samples < 0 or args.num_samples < 0:
        parser.error('Sample counts must be non-negative')
    if len(set(args.modes)) != len(args.modes):
        parser.error('Each mode can be selected once')
    run(args)
