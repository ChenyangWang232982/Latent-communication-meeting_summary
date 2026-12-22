import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from receiver_kv_workflow.engine import ReceiverKVConfig
from experiment_2.components.config import DirectConfig
from experiment_3.evaluate import evaluate
from experiment_3.prepare_comparison import prepare


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


class EvaluationTest(unittest.TestCase):
    def fixture(self, root):
        workflow, direct = root / 'workflow', root / 'direct'
        save(workflow / 'manifest.json', dict(sample_ids=['a', 'b', 'bad', 'missing'],
                                             config=asdict(ReceiverKVConfig(device='cpu'))))
        save(direct / 'manifest.json', dict(sample_ids=['a', 'b', 'bad'], config=asdict(DirectConfig(device='cpu'))))
        for i, sid in enumerate(('a', 'b')):
            source, reference = 'Alice: The plan was approved.', 'The plan was approved.'
            save(workflow / f'{i:05d}' / 'source.json', dict(id=sid, transcript=source, reference=reference))
            for condition in ('baseline', 'semantic'):
                (workflow / f'{i:05d}' / f'{condition}.summary.txt').write_text(reference, encoding='utf-8')
                save(workflow / f'{i:05d}' / f'{condition}.specialists.json', dict(transcript_tokens=100,
                    stages=dict(local=dict(output_cap_hit=False), final=dict(output_cap_hit=False))))
                save(workflow / f'{i:05d}' / f'{condition}.metrics.json', dict(logical_total_tokens=25,
                    standalone_pipeline_seconds=3, logical_input_tokens=17, logical_output_tokens=8,
                    total_embedding_input_tokens=100, local_kv_position_events=80, final_kv_positions=70))
            save(direct / 'samples' / f'{i:05d}.json', dict(id=sid, status='completed', source=source,
                reference=reference, result=dict(answers=dict(direct_text=reference), variants=dict(direct_text=dict(
                    output_cap_hit=False, pipeline_seconds_excluding_model_load=1,
                    token_accounting=dict(source_prefill_tokens=0, selection_probe_tokens=0,
                        specialist_prompt_tokens=0, specialist_handoff_tokens=0,
                        receiver_prompt_tokens=5, receiver_output_tokens=3))))))
        save(workflow / '00002' / 'failure.json', dict(error='context limit'))
        save(direct / 'samples' / '00002.json', dict(id='bad', status='failed', error='context limit'))
        return workflow, direct

    def test_saved_pairs_reuse_metrics_and_one_shared_bertscore_call(self):
        with tempfile.TemporaryDirectory() as temp:
            workflow, direct = self.fixture(Path(temp))
            def fake(samples, model, layers, device, *, variants):
                self.assertEqual(len(samples), 6)
                self.assertEqual(variants, ('summary',))
                for s in samples:
                    s['quality']['summary'].update(bertscore_precision=.8, bertscore_recall=.9, bertscore_f1=.85)
                return dict(model=model, layers=layers)
            with patch('experiment_3.evaluate.add_bertscore', side_effect=fake) as scorer:
                folder = evaluate(workflow, direct, bertscore_model='mock', device='cpu')
                self.assertEqual(scorer.call_count, 1)
            report = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(report['paired_samples'], 2)
            self.assertEqual(report['workflow_failed_ids'], ['bad'])
            self.assertEqual(report['workflow_missing_ids'], ['missing'])
            self.assertEqual(report['means']['semantic']['total_tokens'], 25)
            self.assertEqual(report['means']['direct_text']['total_tokens'], 8)
            self.assertIsNone(report['means']['semantic']['cuda_peak_mib'])
            comparison = report['comparisons']['semantic']['overall']['metrics']
            self.assertEqual(comparison['rouge_l_f1']['difference_workflow_minus_direct'], 0)
            self.assertAlmostEqual(comparison['bertscore_f1']['workflow'], .85)
            self.assertTrue((folder / 'per_sample.csv').exists())

    def test_reference_and_source_mismatch_are_not_silently_paired(self):
        with tempfile.TemporaryDirectory() as temp:
            workflow, direct = self.fixture(Path(temp))
            path = workflow / '00000' / 'source.json'
            original = json.loads(path.read_text())
            save(path, dict(original, transcript='Different source'))
            with self.assertRaisesRegex(ValueError, 'Source/reference mismatch'):
                evaluate(workflow, direct)
            save(path, dict(original, reference=''))
            with self.assertRaisesRegex(ValueError, 'no reference summary'):
                evaluate(workflow, direct)

    def test_prepare_preserves_original_references_and_skips_development_records(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'all.jsonl'
            source.write_text(''.join(json.dumps(dict(id=str(i), transcript=f'Alice: Record {i}.',
                summary=f'Reference {i}.'))+'\n' for i in range(8)), encoding='utf-8')
            output = prepare(source, root / 'input' / 'frozen.jsonl')
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([r['id'] for r in rows], ['3', '4', '5'])
            self.assertEqual(rows[0]['summary'], 'Reference 3.')
            with self.assertRaises(FileExistsError):
                prepare(source, output)

    def test_semantic_only_run_does_not_require_baseline_files(self):
        with tempfile.TemporaryDirectory() as temp:
            workflow, direct = self.fixture(Path(temp))
            path = workflow / 'manifest.json'
            manifest = json.loads(path.read_text())
            manifest['conditions'] = ['semantic']
            save(path, manifest)
            for file in workflow.glob('*/baseline.*'):
                file.unlink()
            output = evaluate(workflow, direct)
            result = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(set(result['means']), {'semantic', 'direct_text'})
            self.assertEqual(result['paired_samples'], 2)

    def test_attention_comparison_without_direct_run(self):
        with tempfile.TemporaryDirectory() as temp:
            workflow, _ = self.fixture(Path(temp))
            path = workflow / 'manifest.json'
            manifest = json.loads(path.read_text())
            manifest['conditions'] = ['semantic', 'attention_window', 'attention_full']
            save(path, manifest)
            for index in range(2):
                case = workflow / f'{index:05d}'
                for condition in manifest['conditions'][1:]:
                    for suffix in ('summary.txt', 'specialists.json', 'metrics.json'):
                        (case / f'{condition}.{suffix}').write_bytes(
                            (case / f'semantic.{suffix}').read_bytes())
            report = json.loads((evaluate(workflow) / 'summary.json').read_text())
            self.assertEqual(report['paired_samples'], 2)
            self.assertEqual(set(report['means']), set(manifest['conditions']))
            self.assertEqual(set(report['ablations']), {
                'attention_window_minus_semantic', 'attention_full_minus_semantic',
                'attention_full_minus_attention_window'})

    def test_generation_settings_must_match(self):
        with tempfile.TemporaryDirectory() as temp:
            workflow, direct = self.fixture(Path(temp))
            path = direct / 'manifest.json'
            manifest = json.loads(path.read_text())
            manifest['config']['summary_seed'] = 99
            save(path, manifest)
            with self.assertRaisesRegex(ValueError, 'settings differ'):
                evaluate(workflow, direct)

    def random_fixture(self, root, workflow):
        from experiment_1.components.config import sha256
        replay = root/'random'
        manifest = json.loads((workflow/'manifest.json').read_text())
        save(replay/'manifest.json', dict(sample_ids=manifest['sample_ids'], conditions=['random'],
            random_seed=7, config=manifest['config'],
            source_manifest_sha256=sha256((workflow/'manifest.json').read_bytes())))
        for i in range(2):
            source = json.loads((workflow/f'{i:05d}/source.json').read_text())
            save(replay/f'{i:05d}/source.json', source)
            (replay/f'{i:05d}/random.summary.txt').write_text(source['reference'])
            save(replay/f'{i:05d}/random.specialists.json', dict(transcript_tokens=100,
                stages=dict(final=dict(output_cap_hit=False))))
            save(replay/f'{i:05d}/random.metrics.json', dict(logical_total_tokens=24,
                logical_input_tokens=17, logical_output_tokens=7, local_kv_position_events=80,
                final_kv_positions=70, replay_prefill_seconds=1, replay_generation_seconds=2))
        return replay

    def test_random_quality_and_token_comparison_without_fabricated_pipeline_time(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            workflow,direct=self.fixture(root)
            replay=self.random_fixture(root,workflow)
            def fake(samples,*args,**kwargs):
                self.assertEqual(len(samples),8)
                for s in samples:
                    s['quality']['summary'].update(bertscore_precision=.8,bertscore_recall=.9,bertscore_f1=.85)
                return dict(model='mock')
            with patch('experiment_3.evaluate.add_bertscore',side_effect=fake) as scorer:
                out=evaluate(workflow,direct,random_runs=[replay],bertscore_model='mock')
                self.assertEqual(scorer.call_count,1)
            report=json.loads((out/'summary.json').read_text())
            self.assertEqual(report['paired_samples'],2)
            self.assertIsNone(report['means']['random_seed_7']['pipeline_seconds'])
            self.assertEqual(report['means']['random_seed_7']['total_tokens'],24)
            self.assertEqual(report['means']['random_seed_7']['bertscore_f1'],.85)
            comp=report['ablations']['semantic_minus_random_seed_7']['overall']['metrics']
            self.assertEqual(comp['total_tokens']['difference_workflow_minus_direct'],1)
            self.assertNotIn('pipeline_seconds',comp)
            self.assertTrue((out/'length_groups.csv').exists())

    def test_random_missing_cases_are_excluded_from_every_reported_condition(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            workflow,direct=self.fixture(root)
            replay=self.random_fixture(root,workflow)
            (replay/'00001/random.summary.txt').unlink()
            out=evaluate(workflow,direct,random_runs=[replay])
            report=json.loads((out/'summary.json').read_text())
            self.assertEqual(report['paired_ids'],['a'])
            self.assertIn('b', report['random_controls']['random_seed_7']['missing_ids'])

    def test_random_replay_must_belong_to_the_compared_workflow(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            workflow,direct=self.fixture(root)
            replay=self.random_fixture(root,workflow)
            path=replay/'manifest.json'; manifest=json.loads(path.read_text())
            save(path,dict(manifest,source_manifest_sha256='wrong'))
            with self.assertRaisesRegex(ValueError,'does not replay'):
                evaluate(workflow,direct,random_runs=[replay])


if __name__ == '__main__':
    unittest.main()
