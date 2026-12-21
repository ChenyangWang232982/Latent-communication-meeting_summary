"""Audit saved attribute challenge coverage/costs; no model or factuality grading."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def analyze(root, output):
    root, output = Path(root), Path(output)
    result = dict(run=str(root.resolve()), suites={}, final_attribute_accuracy_computed=False,
                  note='Source coverage and cost audit only. No human or AI accuracy labels. '
                       'Two suites share 20 original meetings; not 40 independent sources.')
    originals = {}
    for suite in ('same_name', 'alias_name'):
        base = root/suite
        workflow = next(base.glob('workflow/*/manifest.json')).parent
        direct = next(base.glob('direct/*/direct_text/manifest.json')).parent
        wm, dm = read(workflow/'manifest.json'), read(direct/'manifest.json')
        if wm['sample_ids'] != dm['sample_ids'] or wm['input_sha256'] != dm['dataset']['meetings_sha256']:
            raise ValueError(f'{suite}: workflow/direct input mismatch')
        dmap = {read(p)['id']: p.parent for p in direct.glob('*/result.json')}
        rows, sources, fingerprints, body_hashes = [], [], {}, []
        for i, sid in enumerate(wm['sample_ids']):
            case = workflow/f'{i:05d}'
            source = read(case/'source.json')
            if source['id'] != sid:
                raise ValueError('Source ID mismatch')
            sources.append(dict(id=sid, transcript=source['transcript']))
            body_hashes.append(hashlib.sha256(source['transcript'].split('\n', 1)[1].rsplit('\n', 1)[0].encode()).hexdigest())
            selection = read(case/'selection.json')['selected_positions']
            coverage = read(case/'target_coverage.json')
            for name in ('baseline', 'semantic', 'direct_text'):
                folder = dmap[sid] if name == 'direct_text' else case
                summary = folder/('summary.txt' if name == 'direct_text' else f'{name}.summary.txt')
                if not summary.exists() or (folder/'failure.json').exists():
                    raise ValueError(f'Incomplete case: {suite}/{sid}/{name}')
                if name == 'direct_text':
                    values = read(folder/'result.json')['variants']['direct_text']
                    costs = dict(logical_total_tokens=sum(values['token_accounting'].values()),
                        standalone_pipeline_seconds=values['pipeline_seconds_excluding_model_load'])
                    cap_hits = int(values['output_cap_hit'])
                    cov = None
                else:
                    detail = read(case/f'{name}.specialists.json')
                    if detail['synthesis_selected_positions'] != selection:
                        raise ValueError('Final synthesis did not use the saved global selection')
                    costs = read(case/f'{name}.metrics.json')
                    cap_hits = sum(int(stage['output_cap_hit']) for stage in detail['stages'].values())
                    cov = coverage[name]
                row = dict(id=sid, condition=name, output_cap_hits=cap_hits,
                    opening_fully_retained=cov['opening']['fully_retained'] if cov else None,
                    closing_fully_retained=cov['closing']['fully_retained'] if cov else None,
                    co_location=cov['both_in_same_local_window'] if cov else None,
                    logical_total_tokens=costs['logical_total_tokens'],
                    pipeline_seconds=costs['standalone_pipeline_seconds'])
                rows.append(row)
                fingerprints[str(summary.relative_to(root))] = hashlib.sha256(summary.read_bytes()).hexdigest()
            for p in (case/'source.json', case/'selection.json', case/'target_coverage.json'):
                fingerprints[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
        raw = ''.join(json.dumps(s, ensure_ascii=False)+'\n' for s in sources).encode()
        if hashlib.sha256(raw).hexdigest() != wm['input_sha256']:
            raise ValueError('Saved source reconstruction differs from run input')
        groups = {}
        for name in ('baseline', 'semantic', 'direct_text'):
            g = [r for r in rows if r['condition'] == name]
            groups[name] = dict(completed=len(g),
                co_location_hits=sum(r['co_location'] for r in g) if name != 'direct_text' else None,
                opening_fully_retained=sum(r['opening_fully_retained'] for r in g) if name != 'direct_text' else None,
                closing_fully_retained=sum(r['closing_fully_retained'] for r in g) if name != 'direct_text' else None,
                both_endpoints_fully_retained=sum(r['opening_fully_retained'] and r['closing_fully_retained'] for r in g) if name != 'direct_text' else None,
                cap_hits=sum(r['output_cap_hits'] for r in g),
                mean_logical_tokens=mean(r['logical_total_tokens'] for r in g),
                mean_pipeline_seconds=mean(r['pipeline_seconds'] for r in g))
        originals[suite] = body_hashes
        result['suites'][suite] = dict(groups=groups, cases=rows,
            sample_ids=wm['sample_ids'], input_sha256=wm['input_sha256'],
            reconstructed_input_hash_verified=True, global_final_positions_verified=True,
            git_commit=wm['git_commit'], config=wm['config'], runtime=read(workflow/'runtime.json'),
            workflow_status=read(workflow/'status.json'), direct_status=read(direct/'status.json'),
            matching_generation_config=all(wm['config'][k] == dm['config'][k] for k in (
                'model','seed','summary_seed','summary_temperature','summary_top_p','summary_thinking',
                'top_k','repetition_penalty','fp32_lm_head')),
            fingerprints=fingerprints)
    if originals['same_name'] != originals['alias_name']:
        raise ValueError('The two suites do not share identical ordered original meeting bodies')
    result['paired_original_bodies_verified'] = True
    output.mkdir(parents=True, exist_ok=True)
    (output/'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for suite, data in result['suites'].items():
        print(suite, json.dumps(data['groups'], ensure_ascii=False))
    print('Saved:', output/'summary.json')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.run_dir, args.output_dir)
