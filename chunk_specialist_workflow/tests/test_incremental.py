import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from chunk_specialist_workflow.components import generation
from chunk_specialist_workflow.components.incremental import empty_state, parse_state, render_state
from receiver_kv_workflow.engine import ReceiverKVConfig


class IncrementalTest(unittest.TestCase):
    def setUp(self):
        self.runner = SimpleNamespace(model=object(), tokenizer=object(), torch=torch,
            config=ReceiverKVConfig(summary_thinking=False), context_limit=100,
            progress=lambda _: None, _sync=lambda: None, _tensor=lambda ids: ids)
        self.windows = [dict(positions=[0, 1]), dict(positions=[0, 2])]
        self.reports = [dict(window=0, report='Early single curved proposal',
                            primary_block_ids=[0, 1], supplement_block_ids=[]),
                        dict(window=1, report='Later double curved decision',
                            primary_block_ids=[2, 3], supplement_block_ids=[1])]

    def state(self, text, window):
        state = empty_state()
        state['decisions'] = [dict(text=text, windows=[window])]
        return json.dumps(state)

    def test_incremental_replays_each_report_with_previous_state_and_window_kv(self):
        snapshots = []
        responses = [(self.state('Single curved proposed', 0), 5, False, {'answer_tokens': 4}),
                     (self.state('Double curved agreed tentatively', 1), 5, False, {'answer_tokens': 4})]
        with patch.object(generation, 'select_cache', return_value=[]) as select, \
             patch.object(generation, 'suffix', return_value=[9]) as suffix, \
             patch.object(generation, 'generate', side_effect=responses) as decode:
            answer, detail = generation.run_specialists(self.runner, 'source', [0, 1, 2], [0],
                [0, 1, 2], 'cache', [], transcript_tokens=3, semantic_context=True, windows=self.windows,
                replay_reports=self.reports, incremental=True, on_state=snapshots.append,
                incremental_batch_size=1)
        self.assertEqual(decode.call_count, 2)
        self.assertEqual([call.args[1] for call in select.call_args_list], [[0, 1], [0, 2]])
        first, second = [call.args[3] for call in suffix.call_args_list]
        self.assertIn('Early single curved proposal', first)
        self.assertNotIn('Later double curved decision', first)
        self.assertIn('Single curved proposed', second)
        self.assertIn('Later double curved decision', second)
        self.assertLess(second.index('Later double curved decision'), second.index('Single curved proposed'))
        self.assertIn('Preserve valid information', second)
        self.assertIn('Process outdated information', second)
        self.assertIn('Return the complete updated state', second)
        self.assertIn('800 tokens of bullet text', second)
        self.assertIn('genuinely new', second)
        self.assertIn('Double curved agreed tentatively', answer)
        self.assertNotIn('Single curved proposed', answer)
        self.assertEqual(len(detail['state_history']), 2)
        self.assertEqual(snapshots, detail['state_history'])

    def test_batch_merges_kv_positions_and_updates_for_final_partial_batch(self):
        windows = [dict(positions=[0, i+1, 7]) for i in range(5)]
        reports = [dict(window=i, report=f'Local report {i}', primary_block_ids=[i],
                        supplement_block_ids=[7]) for i in range(5)]
        responses = [(self.state('Earlier decision', 2), 5, False, {'answer_tokens': 4}),
                     (self.state('Latest decision', 4), 5, False, {'answer_tokens': 4})]
        with patch.object(generation, 'select_cache', return_value=[]) as select, \
             patch.object(generation, 'suffix', return_value=[9]) as suffix, \
             patch.object(generation, 'generate', side_effect=responses) as decode:
            answer, detail = generation.run_specialists(self.runner, 'source', list(range(8)), [0],
                list(range(8)), 'cache', [], transcript_tokens=8, semantic_context=True, windows=windows,
                replay_reports=reports, incremental=True, incremental_batch_size=3)
        self.assertEqual(decode.call_count, 2)
        self.assertEqual([call.args[1] for call in select.call_args_list],
                         [[0, 1, 2, 3, 7], [0, 4, 5, 7]])
        first, second = [call.args[3] for call in suffix.call_args_list]
        self.assertIn('Local report 2', first)
        self.assertNotIn('Local report 3', first)
        self.assertIn('Local report 3', second)
        self.assertIn('Local report 4', second)
        self.assertIn('Earlier decision', second)
        self.assertIn('Latest decision', answer)
        self.assertEqual([snapshot['windows'] for snapshot in detail['state_history']], [[0, 1, 2], [3, 4]])

    def test_saved_reports_can_replay_original_single_summary(self):
        with patch.object(generation, 'select_cache', return_value=[]) as select, \
             patch.object(generation, 'suffix', return_value=[9]) as suffix, \
             patch.object(generation, 'generate', return_value=('original', 2, False, {})) as decode:
            answer, _ = generation.run_specialists(self.runner, 'source', [0, 1, 2], [0],
                [0, 1, 2], 'cache', [], transcript_tokens=3, semantic_context=True, windows=self.windows,
                replay_reports=self.reports)
        self.assertEqual(answer, 'original')
        decode.assert_called_once()
        select.assert_called_once_with('cache', [0, 1, 2])
        self.assertIn('Early single curved proposal', suffix.call_args.args[3])
        self.assertIn('Later double curved decision', suffix.call_args.args[3])

    def test_state_preserves_valid_provenance_and_deduplicates_verbatim(self):
        state = empty_state()
        state['actions'] = [dict(text='Test strength', windows=[0, 99]),
                            dict(text='Test strength', windows=[1])]
        parsed = parse_state(json.dumps(state), {0, 1})
        self.assertEqual(parsed['actions'], [dict(text='Test strength', windows=[0, 1])])
        self.assertEqual(render_state(parsed).count('Test strength'), 1)


if __name__ == '__main__':
    unittest.main()
