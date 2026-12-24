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


SAVED_NARRATIVE = 'narrative_knowledge_final'
DECISION_MODES = ('decision_check', 'decision_check_no_knowledge', 'decision_check_questions')
REGENERATED_NARRATIVES = ('narrative', 'narrative_evidence', 'narrative_knowledge', SAVED_NARRATIVE)


def replay(runner, case, dest, modes, state_target_tokens=800, batch_size=3, evidence_budget=1200,
           *, narrative_case=None):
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
    if narrative_case is not None:
        narrative = read(narrative_case / f'{SAVED_NARRATIVE}.detail.json')
        narrative_reports = narrative['reports']
        knowledge = narrative['global_knowledge']
        if (narrative['synthesis_selected_positions'] != selected
                or narrative['windows'] != windows
                or [r['window'] for r in narrative_reports] != list(range(len(windows)))
                or not isinstance(knowledge, str) or not knowledge.strip()):
            raise ValueError('Saved narrative selection, windows, reports or knowledge mismatch')
        original_answer = (narrative_case / f'{SAVED_NARRATIVE}.summary.txt').read_text(encoding='utf-8')
        (dest / f'{SAVED_NARRATIVE}.saved.summary.txt').write_text(original_answer, encoding='utf-8')
    blocks = speaker_units(runner.tokenizer, transcript, prefix, protected) if 'narrative_evidence' in modes else []
    results = {}
    cache, prefill_seconds = None, 0.0
    # Direct generation runs before allocating the shared source cache.
    for mode in sorted(modes, key=lambda mode: mode != 'direct_narrative'):
        runner.progress(f'{source["id"]} / {mode}')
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
            if cache is None:
                runner._sync()
                start = time.perf_counter()
                cache = forward_tokens(runner.model, runner._tensor(prefix), None, 0, logits_to_keep=1).past_key_values
                runner._sync()
                prefill_seconds = time.perf_counter() - start
            if mode == 'narrative_evidence' and runner.semantic_router is None:
                from vector.routing import SemanticRouter
                runner.progress('loading embedding model for final evidence')
                runner.semantic_router = SemanticRouter(runner.config.embedding_model, str(runner.device))
            check_decisions = mode in DECISION_MODES
            mode_reports = narrative_reports if check_decisions else reports
            answer, detail = run_specialists(runner, transcript, prefix, protected, selected, cache, blocks,
                transcript_tokens=saved['transcript_tokens'], semantic_context=True, windows=windows,
                replay_reports=None if mode in (*REGENERATED_NARRATIVES, 'structured') else mode_reports,
                incremental=mode == 'incremental',
                narrative_summary=mode in (*REGENERATED_NARRATIVES, *DECISION_MODES),
                on_generation=live, on_state=save_state, state_target_tokens=state_target_tokens,
                incremental_batch_size=batch_size,
                final_evidence_budget=evidence_budget if mode == 'narrative_evidence' else None,
                global_knowledge=mode in ('narrative_knowledge', 'narrative_knowledge_final'),
                knowledge_for_specialists=mode != SAVED_NARRATIVE,
                saved_knowledge=knowledge if mode == 'decision_check' else None,
                check_decisions=check_decisions,
                decision_questions=mode == 'decision_check_questions')
            source_prefill_tokens = len(prefix)
        (dest / f'{mode}.summary.txt').write_text(answer + '\n', encoding='utf-8')
        atomic_json(dest / f'{mode}.detail.json', detail)
        evidence = detail.get('final_evidence', {})
        if evidence:
            atomic_json(dest / f'{mode}.evidence.json', evidence)
        if 'global_knowledge' in detail:
            (dest / f'{mode}.knowledge.txt').write_text(detail['global_knowledge'] + '\n', encoding='utf-8')
        if 'decision_questions' in detail:
            questions = detail['decision_questions']
            (dest / f'{mode}.questions.txt').write_text('\n'.join(questions) + ('\n' if questions else ''),
                                                       encoding='utf-8')
            runner.progress(f'{source["id"]}: {len(questions)} decision questions passed to synthesis')
        stages = list(detail['stages'].values())
        stats = dict(stages=len(stages), shared_prefill_seconds=prefill_seconds,
            prompt_tokens=sum(s['prompt_tokens'] for s in stages),
            output_tokens=sum(s['output_tokens'] for s in stages),
            kv_position_events=sum(s['source_kv_positions'] for s in stages),
            final_answer_tokens=len(runner.tokenizer.encode(answer, add_special_tokens=False)),
            replay_seconds=detail['pipeline_seconds'],
            total_input_tokens=source_prefill_tokens + sum(s['prompt_tokens'] for s in stages),
            embedding_input_tokens=evidence.get('embedding_input_tokens', 0),
            evidence_text_tokens=evidence.get('text_tokens', 0),
            evidence_blocks=len(evidence.get('evidence', [])),
            evidence_seconds=evidence.get('seconds', 0.0),
            seconds_with_prefill=detail['pipeline_seconds'] +
                (prefill_seconds if mode != 'direct_narrative' else 0))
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
    narrative_run = args.narrative_run.resolve() if args.narrative_run else None
    if narrative_run is not None:
        narrative_manifest = read(narrative_run / 'manifest.json')
        narrative_cases = {(index, str(sid)) for index, sid in narrative_manifest['cases']}
        if (Path(narrative_manifest['source_run']).resolve() != root
                or any((index, str(sid)) not in narrative_cases for index, sid in cases)):
            raise ValueError('Narrative replay does not match the source run and requested samples')
    runtime = read(root / 'runtime.json') if (root / 'runtime.json').exists() else {}
    config = ReceiverKVConfig(**manifest['config'])
    model, identity = replay_model_snapshot(config.model, runtime.get('model_revision'))
    config = replace(config, model=model, device=args.device, vector_routing=False,
                     embedding_model=args.embedding_model)
    runner = DirectSummaryRunner(config, progress=lambda s: print(s, flush=True))
    out = args.output_dir / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    atomic_json(out / 'manifest.json', dict(source_run=str(root), cases=cases, model=identity,
        modes=args.modes, narrative_run=str(narrative_run) if narrative_run else None,
        incremental_evidence='saved semantic window positions',
        state_target_tokens=args.state_target_tokens, batch_size=args.batch_size,
        evidence_budget=args.evidence_budget, embedding_model=config.embedding_model,
        note='Workflow modes reuse the saved source selection and semantic windows. Original and incremental '
             'reuse specialist reports. Structured and narrative regenerate their own specialist reports '
             'and perform one global selected-KV synthesis. Narrative evidence additionally retrieves '
             'selected original speaker excerpts for the final request. Narrative knowledge adds a '
             'full-source contextual reference shared by specialists and synthesis. Narrative knowledge final '
             'provides it only at synthesis. Decision-check modes reuse the previously generated narrative '
             'reports. Final synthesis receives saved global knowledge, no global notes, or newly generated '
             'decision questions, depending on the mode. '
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
                                        narrative_case=narrative_run / dest.name if narrative_run else None))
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
             'reuse them. Decision-check modes reuse saved narrative reports; the questions mode also '
             'generates a full-source question list and includes its generation in the replay totals. '
             'Saved selection cost is excluded. ROUGE measures reference similarity.']
    if completed:
        keys = ['stages', 'prompt_tokens', 'output_tokens', 'kv_position_events',
                'final_answer_tokens', 'replay_seconds', 'total_input_tokens', 'seconds_with_prefill',
                'embedding_input_tokens', 'evidence_text_tokens', 'evidence_blocks', 'evidence_seconds']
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
    parser.add_argument('--output-dir', type=Path, default=Path('test_result/incremental_replay'))
    parser.add_argument('--sample-id', action='append', help='Repeat to select multiple sample IDs')
    parser.add_argument('--narrative-run', type=Path, help='Saved narrative_knowledge_final replay used by decision-check modes')
    parser.add_argument('--skip-samples', type=int, default=0, help='Skip this many matching records before taking --num-samples')
    parser.add_argument('--num-samples', type=int, default=1, help='0 means all')
    parser.add_argument('--modes', nargs='+', choices=('original', 'incremental', 'structured', 'narrative',
                                                     'narrative_evidence', 'narrative_knowledge', 'narrative_knowledge_final',
                                                     'direct_narrative', *DECISION_MODES),
                        default=['original', 'incremental'])
    parser.add_argument('--state-target-tokens', type=int, default=800,
                        help='Soft prompt target for the rendered incremental state')
    parser.add_argument('--batch-size', type=int, default=3, help='Number of windows per state update')
    parser.add_argument('--evidence-budget', type=int, default=1200,
                        help='Final narrative evidence text token budget')
    parser.add_argument('--embedding-model', default='Qwen/Qwen3-Embedding-0.6B')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.skip_samples < 0 or args.num_samples < 0:
        parser.error('Sample counts must be non-negative')
    if any(mode in DECISION_MODES for mode in args.modes) != (args.narrative_run is not None):
        parser.error('Use --narrative-run with decision-check modes')
    run(args)
