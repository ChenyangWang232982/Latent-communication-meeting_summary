import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from experiment_3.incremental_replay import STATUS_MODE, TEXT_MODE, replay


class NarrativeReplayTest(unittest.TestCase):
    def test_paired_replay_reuses_positions_and_prefills_only_kv(self):
        windows = [{'positions': [0, 1], 'primary_block_ids': [0], 'supplement_block_ids': []}]
        saved = {
            'source.json': {'id': 'meeting', 'transcript': 'Alice: Agreed.'},
            'semantic.specialists.json': {
                'windows': windows, 'reports': [{'window': 0}],
                'transcript_tokens': 2, 'synthesis_selected_positions': [0, 1],
            },
            'selection.json': {'source_positions': 3, 'selected_positions': [0, 1]},
        }
        source_cache = object()
        runner = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda text, **kwargs: text.split()),
            progress=lambda _: None, _sync=lambda: None, model=object(),
            _tensor=lambda ids: ids, device=SimpleNamespace(type='cpu'),
        )
        detail = {
            'pipeline_seconds': 1.0,
            'stages': {'summary': {'prompt_tokens': 10, 'output_tokens': 4, 'source_kv_positions': 0}},
        }
        target = 'experiment_3.incremental_replay.'
        with TemporaryDirectory() as temp, \
                patch(target + 'read', side_effect=lambda path: saved[path.name]), \
                patch(target + 'prompt_parts', return_value=([1, 2, 3], [], [0])), \
                patch(target + 'forward_tokens', return_value=SimpleNamespace(past_key_values=source_cache)) as prefill, \
                patch(target + 'run_specialists', side_effect=lambda *a, **k: ('Final summary', dict(detail))) as specialists:
            dest = Path(temp)
            scores = replay(runner, dest, dest, [STATUS_MODE, TEXT_MODE], reverse_windows=True)
            self.assertTrue((dest / f'{TEXT_MODE}.summary.txt').is_file())
            self.assertTrue((dest / f'{STATUS_MODE}.summary.txt').is_file())
        prefill.assert_called_once()
        text, kv = specialists.call_args_list
        self.assertIsNone(text.args[5])
        self.assertIs(kv.args[5], source_cache)
        self.assertEqual(text.args[4], kv.args[4])
        self.assertIs(text.kwargs['windows'], kv.kwargs['windows'])
        self.assertEqual(text.kwargs['communication'], 'text')
        self.assertEqual(kv.kwargs['communication'], 'kv')
        self.assertTrue(all(call.kwargs['decision_status_guidance'] for call in (text, kv)))
        self.assertEqual(scores[STATUS_MODE]['total_tokens'], 17)
        self.assertEqual(scores[TEXT_MODE]['total_tokens'], 14)
        self.assertIsNone(scores[TEXT_MODE]['cuda_peak_mib'])
