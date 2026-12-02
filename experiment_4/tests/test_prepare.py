import json
import tempfile
import unittest
from pathlib import Path

from experiment_1.components.config import sha256
from experiment_4.components.cases import OBJECTS, definitions
from experiment_4.prepare import prepare


class AttributeChallengesTest(unittest.TestCase):
    def sources(self, root, count=46):
        rows = [dict(id=str(i), transcript=f'Project Manager: Original meeting {i}.\nMarketing: Done.',
                     summary='Original human reference.') for i in range(count)]
        path = root/'ami.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
        return path, rows

    def test_paired_sources_facts_and_coordinates_without_answer_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, original = self.sources(root)
            folder = prepare(root/'new', input_path=source)
            suites = []
            for name in ('same_name', 'alias_name'):
                dataset = folder/name
                rows = [json.loads(s) for s in (dataset/'meetings.jsonl').read_text(encoding='utf-8').splitlines()]
                keys = json.loads((dataset/'answer_key.json').read_text(encoding='utf-8'))
                manifest = json.loads((dataset/'manifest.json').read_text(encoding='utf-8'))
                self.assertEqual(len(rows), 20)
                self.assertEqual(len({r['id'] for r in rows}), 20)
                self.assertEqual(manifest['answer_key_sha256'], sha256((dataset/'answer_key.json').read_bytes()))
                self.assertEqual(manifest['meetings_sha256'], sha256((dataset/'meetings.jsonl').read_bytes()))
                for i, row in enumerate(rows):
                    key = keys[row['id']]
                    self.assertEqual(set(row), {'id', 'transcript'})
                    self.assertEqual(key['source_id'], str(i+26))
                    self.assertEqual(row['transcript'], key['opening']['text']+'\n'+original[i+26]['transcript']+'\n'+key['closing']['text'])
                    self.assertNotIn(key['expected'], row['transcript'])
                    self.assertEqual(len(key['facts']), 2)
                    self.assertNotEqual(key['facts'][0]['slot'], key['facts'][1]['slot'])
                    for fact in key['facts']:
                        a, b = fact['character_range']
                        self.assertEqual(row['transcript'][a:b], fact['clause'])
                    if name == 'same_name':
                        self.assertFalse(key['alias_cue'])
                        self.assertTrue(all(f['surface'] == key['entity']['canonical'] for f in key['facts']))
                    else:
                        self.assertNotEqual(key['facts'][0]['surface'], key['facts'][1]['surface'])
                        self.assertIn(key['alias_cue'], key['opening']['text'])
                suites.append(keys)
            for a, b in zip(suites[0].values(), suites[1].values()):
                self.assertEqual(a['pair_id'], b['pair_id'])
                self.assertEqual(a['original_source_sha256'], b['original_source_sha256'])
                self.assertEqual([(f['slot'], f['value']) for f in a['facts']],
                                 [(f['slot'], f['value']) for f in b['facts']])
            with self.assertRaises(FileExistsError):
                prepare(folder, input_path=source)

    def test_alias_direction_is_counterbalanced(self):
        cases = definitions(True)
        self.assertEqual(len(OBJECTS), 20)
        self.assertEqual(sum(c['facts'][0]['surface'] == c['entity']['canonical'] for c in cases), 10)
        self.assertEqual(len({c['entity']['canonical'] for c in cases}), 20)
        self.assertEqual(len({c['entity']['aliases'][0] for c in cases}), 20)

    def test_short_source_or_collision_leaves_no_partial_dataset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, rows = self.sources(root, 45)
            with self.assertRaisesRegex(ValueError, '20 source meetings'):
                prepare(root/'short', input_path=source)
            self.assertFalse((root/'short').exists())
            source, rows = self.sources(root)
            rows[26]['transcript'] += '\nMarketing: The guest controller is already discussed.'
            source.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'collides'):
                prepare(root/'collision', input_path=source)
            self.assertFalse((root/'collision').exists())

    def test_existing_experiment_samples_are_valid_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = root/'old'; (old/'samples').mkdir(parents=True)
            ids = [str(i) for i in range(20)]
            (old/'manifest.json').write_text(json.dumps(dict(sample_ids=ids)), encoding='utf-8')
            for i, sid in enumerate(ids):
                (old/'samples'/f'{i:05d}.json').write_text(json.dumps(
                    dict(id=sid, source=f'Project Manager: Original {i}.', reference='Old reference')), encoding='utf-8')
            out = prepare(root/'new', source_run=old, skip=0)
            self.assertEqual(json.loads((out/'manifest.json').read_text())['unique_source_meetings'], 20)


if __name__ == '__main__':
    unittest.main()
