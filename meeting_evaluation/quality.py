"""Evaluate saved meeting summaries with ROUGE, BERTScore, QAEval and AlignScore."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from itertools import groupby
from pathlib import Path
from statistics import mean

from experiment_1.components.storage import atomic_json


METRICS = {
    'rouge': ('rouge_1_f1', 'rouge_2_f1', 'rouge_l_f1', 'rouge_l_precision', 'rouge_l_recall'),
    'bertscore': ('bertscore_precision', 'bertscore_recall', 'bertscore_f1'),
    'qaeval': ('qaeval_em', 'qaeval_f1'),
    'alignscore': ('alignscore',),
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def replay_entries(run, mode):
    manifest = read(run / 'manifest.json')
    source_run = Path(manifest['source_run'])
    entries = {}
    for index, sid in manifest['cases']:
        case = run / f'{index:05d}'
        answer = case / f'{mode}.summary.txt'
        detail = case / f'{mode}.detail.json'
        if not answer.exists() or not detail.exists() or (case / 'failure.json').exists():
            continue
        if any(stage.get('output_cap_hit') for stage in read(detail)['stages'].values()):
            continue
        source = read(source_run / case.name / 'source.json')
        if str(source['id']) != str(sid):
            raise ValueError(f'Source ID mismatch in {case}')
        entries[str(sid)] = dict(source=source['transcript'], reference=source['reference'],
                                 answer=answer.read_text(encoding='utf-8').strip())
    return entries, [str(sid) for _, sid in manifest['cases']]


def prepare_replay(specs, output):
    groups, planned, provenance = {}, {}, {}
    for mode, directory in specs:
        if mode in groups:
            raise ValueError(f'Duplicate condition: {mode}')
        run = Path(directory).resolve()
        groups[mode], planned[mode] = replay_entries(run, mode)
        provenance[mode] = str(run)
    return prepare(groups, planned, provenance, output)


def prepare_experiments(workflow_run, direct_run, output):
    from experiment_2.rescore import load_samples
    from experiment_3.components.evaluation import CONDITIONS, comparable_settings, direct_entry, workflow_samples

    wm, workflow, _, _, _ = workflow_samples(workflow_run)
    dm, direct, _, _ = load_samples(direct_run)
    comparable_settings(wm, dm)
    groups = {name: {str(sid): dict(source=item['source'], reference=item['reference'],
                                    answer=item['conditions'][name]['answer'])
                     for sid, item in workflow.items()}
              for name in wm.get('conditions', CONDITIONS)}
    planned = {name: [str(sid) for sid in wm['sample_ids']] for name in groups}
    provenance = {name: str(workflow_run.resolve()) for name in groups}
    groups['direct_text'] = {str(item['id']): dict(source=item['source'], reference=item['reference'],
                                                   answer=direct_entry(item)['answer']) for item in direct}
    planned['direct_text'] = [str(sid) for sid in dm['sample_ids']]
    provenance['direct_text'] = str(direct_run.resolve())
    return prepare(groups, planned, provenance, output)


def prepare(groups, planned, provenance, output):
    names = list(groups)
    if len(names) < 2:
        raise ValueError('Provide at least two conditions for paired evaluation')
    pairs = []
    for sid, first in groups[names[0]].items():
        if not all(sid in groups[name] for name in names):
            continue
        entries = [groups[name][sid] for name in names]
        if any(item['source'] != first['source'] or item['reference'] != first['reference'] for item in entries):
            raise ValueError(f'Source/reference mismatch: {sid}')
        if not first['source'].strip() or not first['reference'].strip() or any(not item['answer'].strip() for item in entries):
            continue
        pairs.append(dict(id=sid, source=first['source'], reference=first['reference'],
                          answers={name: item['answer'] for name, item in zip(names, entries)}))
    if not pairs:
        raise ValueError('No matching completed records with a source and reference')
    included = {pair['id'] for pair in pairs}
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'pairs.json', dict(conditions=names, records=pairs, provenance=provenance,
        planned=planned, excluded={name: [sid for sid in planned[name] if sid not in included] for name in names}))
    print(f'Prepared {len(pairs)} paired meetings in {output}')
    return output


def score_rouge(pairs):
    from meeting_evaluation.metrics import reference_metrics

    return [reference_metrics(answer, record['reference']) for record, _, answer in pairs], {
        'tokenization': 'lowercase ASCII alphanumeric, no stemming; whole-summary ROUGE-L'}


def score_bertscore(pairs, device, model, layers):
    from experiment_1.components.semantic_quality import add_bertscore

    samples = [dict(id=f'{record["id"]}/{name}', reference=record['reference'],
                    result=dict(answers=dict(summary=answer)), quality=dict(summary={}))
               for record, name, answer in pairs]
    metadata = add_bertscore(samples, model, layers, device, variants=('summary',))
    return [sample['quality']['summary'] for sample in samples], metadata


def score_qaeval(pairs, device, model_dir):
    from unittest.mock import patch
    from qaeval import QAEval
    from qaeval.generation.model import _QuestionGenerationModel

    model_dir = model_dir.resolve()
    generation = model_dir / 'generation' / 'model.tar.gz'
    answering = model_dir / 'answering' / 'model'
    if not generation.is_file() or not answering.is_dir():
        raise ValueError(f'QAEval model files missing under {model_dir}. See meeting_evaluation/README.md.')
    cuda_device = -1 if device == 'cpu' else int(device.partition(':')[2] or 0)
    # The official QG archive contains the legacy identifier "bart-large".
    # Transformers 3.0.2 recognizes a local directory with that name.
    previous_directory = Path.cwd()
    original_load = _QuestionGenerationModel.load_state_dict
    restored_bias = False

    def load_qg_state(model, state_dict, *args, **kwargs):
        nonlocal restored_bias
        # Older QG archives omit this non-trainable, zero-initialized BART buffer.
        # Restore only this field and keep the original strict checkpoint loading.
        if 'bart.final_logits_bias' not in state_dict:
            state_dict['bart.final_logits_bias'] = model.bart.final_logits_bias.new_zeros(
                model.bart.final_logits_bias.shape)
            restored_bias = True
        return original_load(model, state_dict, *args, **kwargs)

    try:
        if (model_dir / 'bart-large').is_dir():
            os.chdir(model_dir)
        with patch.object(_QuestionGenerationModel, 'load_state_dict', load_qg_state):
            scorer = QAEval(generation_model_path=str(generation), answering_model_dir=str(answering),
                            cuda_device=cuda_device, use_lerc=False)
    finally:
        os.chdir(previous_directory)
    # One batch for each meeting shares the reference across all conditions.
    rows = []
    for _, meeting in groupby(pairs, key=lambda pair: pair[0]['id']):
        meeting = list(meeting)
        record = meeting[0][0]
        answers = [answer for _, _, answer in meeting]
        outcomes = scorer.score_batch(answers, [[record['reference']]] * len(answers), return_qa_pairs=True)
        for scores, qa_pairs in outcomes:
            result = scores['qa-eval']
            if not any(qa_pairs):
                raise ValueError(f'No QAEval questions generated for {record["id"]}')
            rows.append(dict(qaeval_em=float(result['em']), qaeval_f1=float(result['f1']), qa_pairs=qa_pairs))
        print(f'QAEval {record["id"]}: {len(answers)} summaries scored', flush=True)
    return rows, dict(device=device, qaeval=importlib.metadata.version('qaeval'),
                      transformers=importlib.metadata.version('transformers'),
                      tokenizers=importlib.metadata.version('tokenizers'),
                      allennlp=importlib.metadata.version('allennlp'),
                      spacy=importlib.metadata.version('spacy'),
                      generation_model=str(generation.resolve()), answering_model=str(answering.resolve()),
                      restored_zero_final_logits_bias=restored_bias,
                      use_lerc=False, answer_selection='np-chunks',
                      note='Official QAEval implementation; EM/F1 in [0,1].')


def score_alignscore(pairs, device, model, checkpoint, batch_size):
    if checkpoint is None or not checkpoint.is_file():
        raise ValueError('Provide the official AlignScore checkpoint with --alignscore-checkpoint')
    from alignscore import AlignScore

    scorer = AlignScore(model=model, batch_size=batch_size, device=device,
                        ckpt_path=str(checkpoint), evaluation_mode='nli_sp')
    rows = []
    for record, name, answer in pairs:
        value = scorer.score(contexts=[record['source']], claims=[answer])[0]
        rows.append(dict(alignscore=float(value)))
        print(f'AlignScore {record["id"]}/{name}: {value:.4f}', flush=True)
    with checkpoint.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return rows, dict(model=model, checkpoint=str(checkpoint.resolve()), checkpoint_sha256=digest.hexdigest(),
                      version=importlib.metadata.version('alignscore'), device=device,
                      evaluation_mode='nli_sp', batch_size=batch_size,
                      note='Complete transcript supplied to official chunk/sentence scoring. Package may truncate individual model inputs.')


def score(args):
    folder = args.eval_dir
    path = folder / 'pairs.json'
    data = read(path)
    pairs = [(record, name, record['answers'][name]) for record in data['records'] for name in data['conditions']]
    if args.metric == 'rouge':
        rows, metadata = score_rouge(pairs)
    elif args.metric == 'bertscore':
        rows, metadata = score_bertscore(pairs, args.device, args.bertscore_model, args.bertscore_layers)
    elif args.metric == 'qaeval':
        rows, metadata = score_qaeval(pairs, args.device, args.qaeval_model_dir)
    else:
        rows, metadata = score_alignscore(pairs, args.device, args.alignscore_model,
                                         args.alignscore_checkpoint, args.alignscore_batch_size)
    if len(rows) != len(pairs):
        raise ValueError(f'{args.metric}: incomplete metric output')
    for row in rows:
        for key in METRICS[args.metric]:
            value = row[key]
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{args.metric}: invalid {key} value: {value}')
    atomic_json(folder / f'{args.metric}.json', dict(pairs_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        metadata=metadata, rows=[dict(id=record['id'], condition=name, **row)
                                 for (record, name, _), row in zip(pairs, rows)]))
    report(folder)


def report(folder):
    path = folder / 'pairs.json'
    data = read(path)
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    names = data['conditions']
    rows = {(record['id'], name): dict(id=record['id'], condition=name)
            for record in data['records'] for name in names}
    fields, available = [], []
    metadata = {}
    for metric, keys in METRICS.items():
        result_path = folder / f'{metric}.json'
        if not result_path.exists():
            continue
        result = read(result_path)
        incoming = {(r['id'], r['condition']): r for r in result['rows']}
        if result['pairs_sha256'] != fingerprint or incoming.keys() != rows.keys():
            raise ValueError(f'{metric}: result does not match the paired input')
        for key, row in rows.items():
            row.update({field: incoming[key][field] for field in keys})
        fields.extend(keys)
        available.append(metric)
        metadata[metric] = result['metadata']
    count = len(data['records'])
    means = {name: {field: mean(row[field] for row in rows.values() if row['condition'] == name)
                    for field in fields} for name in names}
    lines = [f'Paired records: {count}', 'Completed metrics: ' + ', '.join(available),
             'Pending metrics: ' + ', '.join(metric for metric in METRICS if metric not in available),
             'condition | ' + ' | '.join(fields)]
    for name in names:
        lines.append(' | '.join([name, *[f'{means[name][field]:.4f}' for field in fields]]))
    lines.extend(['', 'Excluded records: ' + json.dumps(data['excluded']),
                  'All metrics use the same paired records. Scores are separate; no composite score.',
                  'ROUGE/BERTScore/QAEval use references; AlignScore uses the source transcript.',
                  'No summary generation. AlignScore is a factual-consistency estimate, not human factual accuracy.'])
    with (folder / 'per_sample.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'condition', *fields])
        writer.writeheader()
        writer.writerows(rows.values())
    atomic_json(folder / 'summary.json', dict(paired_records=count, completed_metrics=available,
        excluded=data['excluded'], means=means, metadata=metadata, pairs_sha256=fingerprint))
    (folder / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    replay = commands.add_parser('prepare-replay')
    replay.add_argument('--run', nargs=2, action='append', required=True, metavar=('MODE', 'RUN_DIR'))
    replay.add_argument('--output-dir', type=Path, required=True)
    experiments = commands.add_parser('prepare-experiments')
    experiments.add_argument('--workflow-run', type=Path, required=True)
    experiments.add_argument('--direct-run', type=Path, required=True)
    experiments.add_argument('--output-dir', type=Path, required=True)
    scoring = commands.add_parser('score')
    scoring.add_argument('--eval-dir', type=Path, required=True)
    scoring.add_argument('--metric', choices=METRICS, required=True)
    scoring.add_argument('--device', default='cpu')
    scoring.add_argument('--bertscore-model', default='allenai/longformer-base-4096')
    scoring.add_argument('--bertscore-layers', type=int, default=12)
    scoring.add_argument('--qaeval-model-dir', type=Path, default=Path('models/qaeval'))
    scoring.add_argument('--alignscore-model', default='roberta-large')
    scoring.add_argument('--alignscore-checkpoint', type=Path)
    scoring.add_argument('--alignscore-batch-size', type=int, default=8)
    reporting = commands.add_parser('report')
    reporting.add_argument('--eval-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare-replay':
        prepare_replay(args.run, args.output_dir)
    elif args.command == 'prepare-experiments':
        prepare_experiments(args.workflow_run, args.direct_run, args.output_dir)
    elif args.command == 'score':
        score(args)
    else:
        report(args.eval_dir)


if __name__ == '__main__':
    main()
