import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from chunk_specialist_workflow.components import generation
from chunk_specialist_workflow.components.incremental import apply_delta, empty_state, parse_state, render_state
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
                replay_reports=self.reports, incremental=True, on_state=snapshots.append)
        self.assertEqual(decode.call_count, 2)
        self.assertEqual([call.args[1] for call in select.call_args_list], [[0, 1], [0, 2]])
        first, second = [call.args[3] for call in suffix.call_args_list]
        self.assertIn('Early single curved proposal', first)
        self.assertNotIn('Later double curved decision', first)
        self.assertIn('Single curved proposed', second)
        self.assertIn('Later double curved decision', second)
        self.assertIn('Double curved agreed tentatively', answer)
        self.assertNotIn('Single curved proposed', answer)
        self.assertEqual(len(detail['state_history']), 2)
        self.assertEqual(snapshots, detail['state_history'])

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

    def test_delta_preserves_unmentioned_facts_and_assigns_stable_ids(self):
        state, next_id, _ = apply_delta(empty_state(), json.dumps(dict(
            add=[dict(section='decisions', text='Conventional batteries selected'),
                 dict(section='decisions', text='Single curved proposed')], update=[], remove=[])), 0, 1)
        updated, next_id, audit = apply_delta(state, json.dumps(dict(add=[],
            update=[dict(id=2, section='decisions', text='Double curved agreed tentatively')],
            remove=[])), 1, next_id)
        self.assertEqual(updated['decisions'][0], state['decisions'][0])
        self.assertEqual(updated['decisions'][1]['id'], 2)
        self.assertEqual(updated['decisions'][1]['windows'], [0, 1])
        self.assertEqual(audit['counts'], {'update': 1})
        self.assertEqual(next_id, 3)

    def test_delta_ignores_conflicts_and_removes_only_explicit_items(self):
        state, next_id, _ = apply_delta(empty_state(), json.dumps(dict(
            add=[dict(section='decisions', text='Material selected'),
                 dict(section='open_issues', text='Material uncertain')], update=[], remove=[])), 0, 1)
        new, _, audit = apply_delta(state, json.dumps(dict(add=[],
            update=[dict(id=1, section='decisions', text='Updated material')],
            remove=[dict(id=1, reason='conflicting operation'),
                    dict(id=2, reason='explicit decision resolves issue')])), 1, next_id)
        self.assertEqual(new['decisions'], state['decisions'])
        self.assertEqual(new['open_issues'], [])
        self.assertEqual(audit['counts'], {'remove': 1})

    def test_delta_replay_retains_prior_information_when_new_report_omits_it(self):
        responses = [
            json.dumps(dict(add=[dict(section='decisions', text='Batteries selected'),
                dict(section='decisions', text='Single curved proposed')], update=[], remove=[])),
            json.dumps(dict(add=[], update=[dict(id=2, section='decisions', text='Double curved agreed')],
                            remove=[]))
        ]
        with patch.object(generation, 'select_cache', return_value=[]) as select, \
             patch.object(generation, 'suffix', return_value=[9]) as suffix, \
             patch.object(generation, 'generate', side_effect=[
                 (response, 5, False, {'answer_tokens': 4}) for response in responses]) as decode:
            answer, detail = generation.run_specialists(self.runner, 'source', [0, 1, 2], [0],
                [0, 1, 2], 'cache', [], transcript_tokens=3, semantic_context=True, windows=self.windows,
                replay_reports=self.reports, incremental=True, delta_updates=True)
        self.assertEqual(decode.call_count, 2)
        self.assertEqual(select.call_count, 2)
        self.assertIn('persistent memory', suffix.call_args.args[3])
        self.assertIn('Double curved agreed', answer)
        self.assertIn('Batteries selected', answer)
        self.assertNotIn('Single curved proposed', answer)
        self.assertEqual(detail['state_history'][1]['changes']['counts'], {'update': 1})


if __name__ == '__main__':
    unittest.main()
