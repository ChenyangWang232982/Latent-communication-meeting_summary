"""Run the DeepSeek pairwise judge on meeting_evaluation.quality pairs.json."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from experiment_1.components.storage import atomic_json
from .workflow import RUBRICS, build_graph


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = 'deepseek-v4-pro'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(value).hexdigest()


def configuration():
    load_dotenv(ROOT / '.env')
    key = os.getenv('DEEPSEEK_API_KEY', '').strip()
    if not key:
        raise ValueError('Set DEEPSEEK_API_KEY in the root .env file')
    settings = dict(base_url=os.getenv('DEEPSEEK_BASE_URL', 'https://api.deepseek.com').rstrip('/'),
        model=os.getenv('DEEPSEEK_MODEL', DEFAULT_MODEL),
        thinking=os.getenv('DEEPSEEK_THINKING', 'enabled'),
        reasoning_effort=os.getenv('DEEPSEEK_REASONING_EFFORT', 'high'),
        max_tokens=int(os.getenv('DEEPSEEK_MAX_TOKENS', '16384')), timeout_seconds=300)
    return key, settings


def report(folder, eval_dir, manifest):
    conditions = manifest['conditions']
    rubric = manifest.get('rubric', 'standard')
    single_round = manifest['protocol'] == 'one-order-checklist-v1'
    _, _, dimensions = RUBRICS[rubric]
    records = []
    for index, sid in enumerate(manifest['sample_ids']):
        path = folder / 'judgments' / f'{index:05d}.json'
        if path.exists():
            saved = read(path)
            if 'result' in saved:
                records.append(saved)
    ids = {row['id'] for row in records}
    rows = [dict(id=row['id'], condition=condition, **row['result']['scores'][condition])
            for row in records for condition in conditions]
    by_id = {(row['id'], row['condition']): row for row in rows}
    fields = list(dimensions)
    # Combine the other three saved metrics over exactly the completed judge pairs.
    for metric, keys in (('rouge', ('rouge_1_f1', 'rouge_2_f1', 'rouge_l_f1')),
                         ('bertscore', ('bertscore_f1',)), ('alignscore', ('alignscore',))):
        path = eval_dir / f'{metric}.json'
        if not path.exists():
            continue
        data = read(path)
        if data['pairs_sha256'] != manifest['pairs_sha256']:
            continue
        scores = {(str(row['id']), row['condition']): row for row in data['rows']}
        if not by_id or not all(key in scores for key in by_id):
            continue
        for key, row in by_id.items():
            row.update({field: scores[key][field] for field in keys})
        fields.extend(keys)
    means = {}
    eligible = {}
    for name in conditions if records else ():
        means[name] = {}
        eligible[name] = {}
        for field in fields:
            values = [row[field] for row in rows if row['condition'] == name and row[field] is not None]
            means[name][field] = mean(values) if values else None
            eligible[name][field] = len(values)
    preference_key = 'verdict' if single_round else 'consensus'
    outcomes = (*conditions, 'tie', 'not_applicable') if single_round else (*conditions, 'tie', 'disputed')
    preferences = {dimension: {name: sum(row['result']['preferences'][dimension][preference_key] == name
                    for row in records) for name in outcomes}
                   for dimension in dimensions}
    rounds = [result for row in records for result in row['rounds'].values()]
    usage = {key: sum((row.get('usage') or {}).get(key, 0) or 0 for row in rounds)
             for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
    result = dict(planned=len(manifest['sample_ids']), completed=len(records), conditions=conditions, rubric=rubric,
                  means=means, eligible_pairs=eligible, preferences=preferences, usage=usage, protocol=manifest['protocol'],
                  returned_models=sorted({row['response_model'] for row in rounds}),
                  pending_ids=[sid for sid in manifest['sample_ids'] if sid not in ids])
    atomic_json(folder / 'summary.json', result)
    with (folder / 'per_sample.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'condition', *fields])
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"Completed judge pairs: {len(records)}/{len(manifest['sample_ids'])}",
             'condition | ' + ' | '.join(fields)]
    for name, scores in means.items():
        lines.append(' | '.join([name, *[f'{scores[field]:.4f}' if scores[field] is not None else 'N/A'
                                        for field in fields]]))
    lines += ['', 'Single-round preferences:' if single_round else
              'Consensus preferences (both presentation orders must agree):']
    lines.extend(f'{dimension}: {json.dumps(counts)}' for dimension, counts in preferences.items())
    scale = ('Checklist rates (0–1, higher is better) are means across eligible meetings. '
             'Coverage counts complete items. State accuracy counts correct states and includes omissions in the denominator.'
             if single_round else 'Coverage and factuality are independent 1–5 scores averaged across two orders.')
    lines += [f'API token usage (completed pairs): {usage}', scale,
              'Missing judgments are excluded.' if single_round else
              'Disputed preferences are reported separately; missing judgments are excluded.',
              'The judge is an automated estimate. Other metrics use the same completed pairs when available.']
    (folder / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return '\n'.join(lines)


def run(args):
    eval_dir = args.eval_dir.resolve()
    pair_file = eval_dir / 'pairs.json'
    data = read(pair_file)
    conditions = args.conditions or data['conditions']
    if len(conditions) != 2 or len(set(conditions)) != 2 or not all(name in data['conditions'] for name in conditions):
        raise ValueError('Select exactly two saved conditions with --conditions')
    if args.num_samples < 0:
        raise ValueError('--num-samples must be non-negative')
    records = data['records'][:args.num_samples or None]
    if not records:
        raise ValueError('No paired records')
    key, settings = configuration()
    rubric = args.rubric
    system, _, _ = RUBRICS[rubric]
    single_round = rubric == 'mesa'
    default_folder = 'llm_judge_decisions' if single_round else 'llm_judge'
    folder = args.output_dir.resolve() if args.output_dir else eval_dir / default_folder
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / 'manifest.json'
    manifest = dict(pairs_sha256=digest(pair_file.read_bytes()), conditions=list(conditions),
                    sample_ids=[str(record['id']) for record in records], settings=settings,
                    prompt_sha256=digest(system.encode('utf-8')),
                    protocol='one-order-checklist-v1' if single_round else 'two-order-pairwise-v1')
    if rubric != 'standard':
        manifest['rubric'] = rubric
    if manifest_path.exists():
        if read(manifest_path) != manifest:
            raise ValueError('Input, model, rubric, protocol or selected samples changed; use a new --output-dir')
    else:
        atomic_json(manifest_path, manifest)
        (folder / 'rubric.txt').write_text(system + '\n', encoding='utf-8')
    client = OpenAI(api_key=key, base_url=settings['base_url'], timeout=settings['timeout_seconds'], max_retries=2)
    print(f'Judge: {settings["model"]}; {len(records)} paired meetings; output: {folder}', flush=True)
    failed = False
    for index, record in enumerate(records):
        record = dict(record, id=str(record['id']))
        path = folder / 'judgments' / f'{index:05d}.json'
        saved = read(path) if path.exists() else {}
        if saved and saved['id'] != record['id']:
            raise ValueError(f'Checkpoint ID mismatch: {path}')
        if 'result' in saved:
            print(f'{index+1}/{len(records)} {record["id"]}: reused', flush=True)
            continue
        print(f'{index+1}/{len(records)} {record["id"]}: judging', flush=True)
        try:
            build_graph(client, settings, path, rubric, swapped=bool(index % 2)).invoke(
                dict(record=record, conditions=list(conditions), rounds=saved.get('rounds', {}), result={}))
        except Exception as exc:
            # Keep completed rounds so rerunning does not pay for them again.
            failure = dict(id=record['id'], error_type=type(exc).__name__, status_code=getattr(exc, 'status_code', None))
            if isinstance(exc, ValidationError):
                failure['validation_errors'] = exc.errors(include_input=False, include_context=False, include_url=False)
            elif isinstance(exc, ValueError):
                failure['reason'] = str(exc)
            atomic_json(folder / 'last_failure.json', failure)
            print(f'Judge failed: {failure}. Rerun the same command to resume.', flush=True)
            if isinstance(exc, ValueError):
                print('Check response length or JSON schema; the failed round was not scored.', flush=True)
            failed = True
            break
    if not failed:
        (folder / 'last_failure.json').unlink(missing_ok=True)
    print(report(folder, eval_dir, manifest))
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-dir', type=Path, required=True, help='Directory containing pairs.json')
    parser.add_argument('--conditions', nargs=2, help='Required if pairs.json contains more than two variants')
    parser.add_argument('--num-samples', type=int, default=1, help='First N paired records; 0 means all')
    parser.add_argument('--rubric', choices=RUBRICS, default='standard', help='Use mesa for decision/action coverage and decision-state accuracy')
    parser.add_argument('--output-dir', type=Path, help='Defaults to EVAL_DIR/llm_judge or EVAL_DIR/llm_judge_decisions')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
