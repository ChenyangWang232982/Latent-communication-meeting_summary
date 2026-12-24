"""Compare saved V3 selections using original, incremental and narrative summaries."""
import argparse
import gc
import json
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from statistics import mean

from chunk_specialist_workflow.components.generation import run_specialists
from chunk_specialist_workflow.components.final_evidence import evidence_line
from chunk_specialist_workflow.components.incremental import render_state
from experiment_1.components.storage import atomic_json
from experiment_2.components.generation import DirectSummaryRunner
from experiment_2.components.config import VARIANT as DIRECT_VARIANT
from meeting_evaluation.metrics import reference_metrics
from meeting_evaluation.records import MeetingRecord, DEFAULT_MEETING_QUESTION
from receiver_kv_workflow.cache import forward_tokens
from receiver_kv_workflow.engine import ReceiverKVConfig
from receiver_kv_workflow.prompts import prompt_parts
from receiver_kv_workflow.speaker_blocks import speaker_units
from .random_control import read, replay_model_snapshot


NARRATIVE_MODES = ('narrative', 'narrative_evidence', 'narrative_status')
DECISION_TABLE_MODE = 'narrative_decision_table'
EXCERPT_MODE = 'narrative_manual_evidence'
REPORTS_ONLY_MODE = 'narrative_reports_only'
TOPIC_MODE = 'narrative_topics'
SAVED_MODES = (DECISION_TABLE_MODE, EXCERPT_MODE, REPORTS_ONLY_MODE, TOPIC_MODE)
STATUS_REPLAY_MODES = ('narrative_status', *SAVED_MODES, 'direct_narrative')


def replay(runner, case, dest, modes, state_target_tokens=800, batch_size=3, evidence_budget=1200,
           *, status_case=None, excerpt_blocks=(), topic_threshold=0.65):
    source = read(case / 'source.json')
    saved = read(case / 'semantic.specialists.json')
    selection = read(case / 'selection.json')
    transcript = source['transcript']
    prefix, _, protected = prompt_parts(runner.tokenizer, transcript)
    selected = selection['selected_positions']
    excerpts = []
    if excerpt_blocks:
        units = {unit['unit']: unit['source'] for unit in selection['routing_audit']['sentence_coverage']}
        for block in sorted(set(excerpt_blocks)):
            text = ' '.join(span['text'] for span in units.get(block, ())).strip()
            if not text:
                raise ValueError(f'No source text for evidence block {block}')
            excerpts.append(dict(block_id=block, text=text))
    windows, reports = saved['windows'], saved['reports']
    if len(prefix) != selection['source_positions'] or selected != saved['synthesis_selected_positions']:
        raise ValueError('Saved source or selection mismatch')
    retained = set(selected)
    if [r['window'] for r in reports] != list(range(len(windows))) or any(
            not set(window['positions']).issubset(retained) for window in windows):
        raise ValueError('Saved report/window mapping or selection mismatch')
    if status_case is not None:
        status = read(status_case / 'narrative_status.detail.json')
        reports = status['reports']
        if (status['synthesis_selected_positions'] != selected or status['windows'] != windows
                or [r['window'] for r in reports] != list(range(len(windows)))):
            raise ValueError('Saved narrative_status reports do not match the source selection and windows')
        previous = (status_case / 'narrative_status.summary.txt').read_text(encoding='utf-8')
        (dest / 'narrative_status.previous.summary.txt').write_text(previous, encoding='utf-8')
    blocks = speaker_units(runner.tokenizer, transcript, prefix, protected) if 'narrative_evidence' in modes else []
    results = {}
    cache, prefill_seconds = None, 0.0
    # Direct generation runs before allocating the shared source cache.
    for mode in sorted(modes, key=lambda mode: mode != 'direct_narrative'):
        runner.progress(f'{source["id"]} / {mode}')
        reports_only = mode == REPORTS_ONLY_MODE
        def live(event):
            (dest / f'{mode}.{event["stage"]}.partial.txt').write_text(event['text'], encoding='utf-8')

        def save_state(snapshot):
            state = snapshot['state']
            item_count = sum(len(items) for items in state.values())
            text_tokens = len(runner.tokenizer.encode(render_state(state), add_special_tokens=False))
            atomic_json(dest / f'window_{snapshot["window"]:03d}.state.json',
                        dict(snapshot, item_count=item_count, text_tokens=text_tokens))
            runner.progress(f'State size: {item_count} items, {text_tokens} rendered tokens')

        if mode == 'direct_narrative':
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
            source_prefill_tokens = 0
        else:
            if cache is None and not reports_only:
                runner._sync()
                start = time.perf_counter()
                cache = forward_tokens(runner.model, runner._tensor(prefix), None, 0, logits_to_keep=1).past_key_values
                runner._sync()
                prefill_seconds = time.perf_counter() - start
            if mode in ('narrative_evidence', TOPIC_MODE) and runner.semantic_router is None:
                from vector.routing import SemanticRouter
                runner.progress('loading embedding model for synthesis')
                runner.semantic_router = SemanticRouter(runner.config.embedding_model, str(runner.device))
            regenerate = status_case is None and mode in (*NARRATIVE_MODES, 'structured')
            answer, detail = run_specialists(runner, transcript, prefix, protected, selected, cache, blocks,
                transcript_tokens=saved['transcript_tokens'], semantic_context=True, windows=windows,
                replay_reports=None if regenerate else reports,
                incremental=mode == 'incremental',
                narrative_summary=mode in (*NARRATIVE_MODES, *SAVED_MODES),
                on_generation=live, on_state=save_state, state_target_tokens=state_target_tokens,
                incremental_batch_size=batch_size,
                final_evidence_budget=evidence_budget if mode == 'narrative_evidence' else None,
                decision_status_guidance=mode in ('narrative_status', *SAVED_MODES),
                topic_threshold=topic_threshold if mode == TOPIC_MODE else None,
                use_decision_table=mode == DECISION_TABLE_MODE,
                source_excerpts=excerpts if mode == EXCERPT_MODE else (), reports_only=reports_only)
            source_prefill_tokens = 0 if reports_only else len(prefix)
            if mode == EXCERPT_MODE:
                excerpt_text = '\n'.join(evidence_line(row) for row in excerpts)
                detail['final_evidence'] = dict(evidence=excerpts, selection='manual_source_blocks',
                    text_tokens=len(runner.tokenizer.encode(excerpt_text, add_special_tokens=False)))
        (dest / f'{mode}.summary.txt').write_text(answer + '\n', encoding='utf-8')
        atomic_json(dest / f'{mode}.detail.json', detail)
        if 'decision_table' in detail:
            (dest / f'{mode}.decisions.md').write_text(detail['decision_table'] + '\n', encoding='utf-8')
        evidence = detail.get('final_evidence', {})
        if evidence:
            atomic_json(dest / f'{mode}.evidence.json', evidence)
        grouping = detail.get('topic_grouping', {})
        if grouping:
            atomic_json(dest / f'{mode}.groups.json', grouping)
        stages = list(detail['stages'].values())
        stage_prefill_seconds = prefill_seconds if source_prefill_tokens else 0
        stats = dict(stages=len(stages), shared_prefill_seconds=stage_prefill_seconds,
            prompt_tokens=sum(s['prompt_tokens'] for s in stages),
            output_tokens=sum(s['output_tokens'] for s in stages),
            kv_position_events=sum(s['source_kv_positions'] for s in stages),
            final_answer_tokens=len(runner.tokenizer.encode(answer, add_special_tokens=False)),
            replay_seconds=detail['pipeline_seconds'],
            total_input_tokens=source_prefill_tokens + sum(s['prompt_tokens'] for s in stages),
            embedding_input_tokens=evidence.get('embedding_input_tokens', 0) + grouping.get('embedding_input_tokens', 0),
            grouping_seconds=grouping.get('seconds', 0.0), topic_groups=grouping.get('groups', 0),
            cross_window_groups=grouping.get('cross_window_groups', 0),
            evidence_text_tokens=evidence.get('text_tokens', 0),
            evidence_blocks=len(evidence.get('evidence', [])),
            evidence_seconds=evidence.get('seconds', 0.0),
            seconds_with_prefill=detail['pipeline_seconds'] + stage_prefill_seconds)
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
    excerpt_blocks = read(args.evidence_blocks) if args.evidence_blocks else {}
    if EXCERPT_MODE in args.modes:
        for _, sid in cases:
            ids = excerpt_blocks.get(str(sid)) if isinstance(excerpt_blocks, dict) else None
            if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
                raise ValueError(f'Expected a nonempty list of source block IDs for sample {sid}')
    status_run = args.status_run.resolve() if args.status_run else None
    if status_run is not None:
        status_manifest = read(status_run / 'manifest.json')
        status_cases = {(index, str(sid)) for index, sid in status_manifest['cases']}
        if (Path(status_manifest['source_run']).resolve() != root
                or 'narrative_status' not in status_manifest['modes']
                or any((index, str(sid)) not in status_cases for index, sid in cases)):
            raise ValueError('--status-run must contain narrative_status for the requested source and samples')
    runtime = read(root / 'runtime.json') if (root / 'runtime.json').exists() else {}
    config = ReceiverKVConfig(**manifest['config'])
    model, identity = replay_model_snapshot(config.model, runtime.get('model_revision'))
    config = replace(config, model=model, device=args.device, vector_routing=False,
                     embedding_model=args.embedding_model)
    runner = DirectSummaryRunner(config, progress=lambda s: print(s, flush=True))
    out = args.output_dir / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    atomic_json(out / 'manifest.json', dict(source_run=str(root), cases=cases, model=identity,
        modes=args.modes, status_run=str(status_run) if status_run else None, manual_evidence_blocks=excerpt_blocks,
        incremental_evidence='saved semantic window positions',
        state_target_tokens=args.state_target_tokens, batch_size=args.batch_size,
        evidence_budget=args.evidence_budget, embedding_model=config.embedding_model, topic_threshold=args.topic_threshold,
        note='Workflow modes reuse the saved source selection and semantic windows. Original and incremental '
             'reuse specialist reports. Structured and narrative regenerate their own specialist reports '
             'and perform one global selected-KV synthesis. Narrative evidence additionally retrieves '
             'selected original speaker excerpts for the final request. Narrative status adds decision-status '
             'instructions to each specialist and to final synthesis. With --status-run, it reuses saved '
             'narrative_status reports. Narrative decision table verifies individual decisions in a '
             'separate generation before synthesis using the same evidence. Narrative manual evidence '
             'adds verbatim source blocks to the narrative_status prompt with the same reports and KV. '
             'Narrative reports only uses the same saved reports without transcript KV at synthesis. '
             'Direct narrative uses the full transcript.'))
    print('Output:', out, flush=True)
    completed = []
    for index, sample_id in cases:
        dest = out / f'{index:05d}'
        dest.mkdir()
        try:
            with runner.torch.inference_mode():
                completed.append(replay(runner, root / dest.name, dest, args.modes,
                                        args.state_target_tokens, args.batch_size, args.evidence_budget,
                                        topic_threshold=args.topic_threshold,
                                        status_case=status_run / dest.name if status_run else None,
                                        excerpt_blocks=excerpt_blocks.get(str(sample_id), ())))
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
             'single prompt. Structured and narrative variants regenerate specialists; original and incremental '
             'reuse them. With --status-run, narrative_status reruns only synthesis and narrative_decision_table '
             'includes both the decision table and synthesis in its totals. '
             'Reports-only replay also excludes the earlier KV workflow and specialists that created its reports. '
             'Saved selection cost is excluded. ROUGE measures reference similarity.']
    if completed:
        keys = ['stages', 'prompt_tokens', 'output_tokens', 'kv_position_events',
                'final_answer_tokens', 'replay_seconds', 'total_input_tokens', 'seconds_with_prefill',
                'embedding_input_tokens', 'evidence_text_tokens', 'evidence_blocks', 'evidence_seconds']
        if TOPIC_MODE in args.modes:
            lines.append('Topic replay reuses saved reports and selected KV. Grouping time is included, '
                         'embedding model loading is excluded.')
            keys.extend(['grouping_seconds', 'topic_groups', 'cross_window_groups'])
        if all('rouge_l_f1' in pair[args.modes[0]] for pair in completed):
            keys.extend(['rouge_1_f1', 'rouge_2_f1', 'rouge_l_f1'])
        lines.append('mode | ' + ' | '.join(keys))
        for mode in args.modes:
            lines.append(mode + ' | ' + ' | '.join(f'{mean(pair[mode][key] for pair in completed):.4f}'
                                                    for key in keys))
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    if not completed:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--status-run', type=Path,
                        help='Reuse saved narrative_status reports from this replay run')
    parser.add_argument('--evidence-blocks', type=Path, help='JSON map from sample ID to original source block IDs')
    parser.add_argument('--output-dir', type=Path, default=Path('test_result/incremental_replay'))
    parser.add_argument('--sample-id', action='append', help='Repeat to select multiple sample IDs')
    parser.add_argument('--skip-samples', type=int, default=0, help='Skip this many matching records before taking --num-samples')
    parser.add_argument('--num-samples', type=int, default=1, help='0 means all')
    parser.add_argument('--modes', nargs='+', choices=('original', 'incremental', 'structured',
                                                     *NARRATIVE_MODES, *SAVED_MODES, 'direct_narrative'),
                        default=['original', 'incremental'])
    parser.add_argument('--state-target-tokens', type=int, default=800,
                        help='Soft prompt target for the rendered incremental state')
    parser.add_argument('--batch-size', type=int, default=3, help='Number of windows per state update')
    parser.add_argument('--evidence-budget', type=int, default=1200,
                        help='Final narrative evidence text token budget')
    parser.add_argument('--topic-threshold', type=float, default=0.65,
                        help='Minimum pairwise cosine similarity for narrative_topics (default 0.65)')
    parser.add_argument('--embedding-model', default='Qwen/Qwen3-Embedding-0.6B')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.skip_samples < 0 or args.num_samples < 0:
        parser.error('Sample counts must be non-negative')
    if args.status_run is not None and (
            any(mode not in STATUS_REPLAY_MODES for mode in args.modes)
            or not any(mode != 'direct_narrative' for mode in args.modes)):
        parser.error('--status-run requires a saved-report synthesis mode')
    if not 0 <= args.topic_threshold <= 1:
        parser.error('--topic-threshold must be in [0, 1]')
    if any(mode in SAVED_MODES for mode in args.modes) and args.status_run is None:
        parser.error('This synthesis mode requires --status-run')
    if (EXCERPT_MODE in args.modes) != (args.evidence_blocks is not None):
        parser.error('Use --evidence-blocks with narrative_manual_evidence')
    run(args)
