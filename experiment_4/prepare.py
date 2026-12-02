"""Prepare two paired 20-meeting attribute challenges without modifying source meetings."""
import argparse
import json
from pathlib import Path

from experiment_1.components.config import sha256
from experiment_1.components.storage import atomic_json
from experiment_2.challenge_samples.prepare import create
from .components.cases import definitions


def prepare(output_dir, *, input_path=None, source_run=None, skip=26):
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Output already exists: {output_dir}; use a new version directory')
    # Validate source count and topic collisions for both suites before writing either one.
    if input_path is not None:
        from meeting_evaluation.records import load_records
        sources = [r.context for r in load_records('jsonl', Path(input_path))[skip:skip+20]]
    else:
        source_run = Path(source_run)
        manifest = json.loads((source_run/'manifest.json').read_text(encoding='utf-8'))
        sources = [json.loads((source_run/'samples'/f'{i:05d}.json').read_text(encoding='utf-8'))['source']
                   for i in range(skip, min(skip+20, len(manifest['sample_ids'])))]
    if len(sources) != 20:
        raise ValueError(f'20 source meetings are required after skipping {skip}')
    for additions in (definitions(False), definitions(True)):
        for source, addition in zip(sources, additions):
            if any(anchor.casefold() in source.casefold() for anchor in addition['anchors']):
                raise ValueError(f'Target collides with original meeting: {addition["scope"]}')

    suites = {}
    for name, aliases in (('same_name', False), ('alias_name', True)):
        additions = definitions(aliases)
        folder = create(output_dir/name, input_path=input_path, source_run=source_run,
                        additions=additions, skip=skip, version=f'ami_attribute_{name}_v1')
        keys = json.loads((folder/'answer_key.json').read_text(encoding='utf-8'))
        for (sid, key), addition in zip(keys.items(), additions):
            key['pair_id'] = f'ami_{key["source_id"]}_attribute'
            key['entity'] = addition['entity']
            key['facts'] = []
            for fact in addition['facts']:
                start = key[fact['turn']]['character_range'][0]
                start += key[fact['turn']]['text'].index(fact['clause'])
                key['facts'].append(dict(fact, character_range=[start, start+len(fact['clause'])]))
            key['alias_cue'] = addition['alias_cue']
        atomic_json(folder/'answer_key.json', keys)
        manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        manifest.update(suite=name, paired_suites=True,
                        answer_key_sha256=sha256((folder/'answer_key.json').read_bytes()),
                        target='Retain both complementary properties and bind them to one object; no revision is implied.')
        atomic_json(folder/'manifest.json', manifest)
        suites[name] = dict(path=name, sample_ids=list(keys),
            source_ids=[k['source_id'] for k in keys.values()],
            original_source_sha256=[k['original_source_sha256'] for k in keys.values()],
            manifest_sha256=sha256((folder/'manifest.json').read_bytes()))
    assert suites['same_name']['original_source_sha256'] == suites['alias_name']['original_source_sha256']
    atomic_json(output_dir/'manifest.json', dict(version='paired_attribute_challenges_v1',
        records_per_suite=20, modified_transcripts=40, unique_source_meetings=20,
        skip=skip, suites=suites,
        note='Same 20 source meetings and property pairs in both suites. Not 40 independent meetings. '
             'The alias suite adds a natural naming cue and changes attribute referents only. '
             'Original meeting bodies remain unchanged. Answer keys never enter inference.'))
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--input', type=Path, help='Original normalized AMI JSONL')
    source.add_argument('--source-run', type=Path, help='Existing Experiment 1 AMI run with samples/')
    parser.add_argument('--output-dir', type=Path, default=Path('input/ami_attribute_challenges_20_v1'))
    parser.add_argument('--skip', type=int, default=26, help='Avoid the previous six pilot and twenty endpoint sources')
    args = parser.parse_args()
    if args.skip < 0:
        parser.error('--skip must be non-negative')
    print('Prepared:', prepare(args.output_dir, input_path=args.input, source_run=args.source_run, skip=args.skip))


if __name__ == '__main__':
    main()
