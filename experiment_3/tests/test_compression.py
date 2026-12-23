import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from chunk_specialist_workflow.components import generation
from receiver_kv_workflow.engine import ReceiverKVConfig
from experiment_3.components.compression import render
from chunk_specialist_workflow.components.consolidation import organize_reports
from chunk_specialist_workflow.components.issue_review import apply_review, issue_items
from chunk_specialist_workflow.components.deduplication import apply_edits, candidate_pairs, collect_items
from chunk_specialist_workflow.components.reorganization import apply_reorganization, topic_groups


class CompressionTest(unittest.TestCase):
    reports = [
        dict(window=0, primary_block_ids=[0, 1, 3], supplement_block_ids=[8],
             report='**Decisions:**\n- Proposed under 40\n  - except staff\n- Other topic'),
        dict(window=1, primary_block_ids=[6, 7, 8], supplement_block_ids=[],
             report='Actions:\n- Not approved: over 40'),
    ]

    def test_compact_keeps_reports_and_gaps(self):
        body, stats = render(self.reports)
        self.assertIn('W0 primary=0-1,3 extra=8', body)
        self.assertIn('W1 primary=6-8 extra=none', body)
        for r in self.reports:
            self.assertIn(r['report'], body)
        self.assertEqual(stats['embedding_input_tokens'], 0)

    def test_groups_keep_conflicts_and_nested_notes(self):
        vectors = torch.tensor([[1., 0.], [0., 1.], [1., 0.]])
        body, stats = render(self.reports, SimpleNamespace(encode=lambda _: (vectors, {})))
        self.assertEqual(stats['multi_window_groups'], 1)
        self.assertIn('W0 decisions: - Proposed under 40\n  - except staff\nW1 actions: - Not approved: over 40', body)
        self.assertEqual(body.count('Other topic'), 1)

    def test_replay_skips_specialists_and_uses_global_selection(self):
        runner = SimpleNamespace(config=ReceiverKVConfig(summary_thinking=False),
            tokenizer=None, model=None, torch=torch, progress=lambda _: None, _sync=lambda: None,
            _tensor=lambda x: x, context_limit=10000)
        with patch.object(generation, 'select_cache', return_value=[]) as select, \
             patch.object(generation, 'suffix', return_value=[4]) as suffix, \
             patch.object(generation, 'generate', return_value=('ok', 2, False, {})) as decode:
            generation.run_specialists(runner, 'x', [0, 1, 2], [], [0, 2], 'cache', [],
                transcript_tokens=3, semantic_context=True, replay_payload='test payload', grouped=True)
        select.assert_called_once_with('cache', [0, 2])
        decode.assert_called_once()
        request = suffix.call_args.args[3]
        self.assertIn('test payload', request)
        self.assertNotIn('Reports are ordered by their primary windows', request)

    def test_role_organization_preserves_sections_and_window_order(self):
        organized = organize_reports(list(reversed(self.reports)))
        self.assertEqual(organized['decisions'][0]['window'], 0)
        self.assertIn('  - except staff', organized['decisions'][0]['report'])
        self.assertEqual(organized['actions'][0]['window'], 1)
        self.assertEqual(organized['actions'][0]['supplement_block_ids'], [])
        self.assertEqual(organized['open_issues'], [])
        unsorted = organize_reports([
            dict(window=2, report='## Decisions\n- Late decision'),
            dict(window=0, report='**Decisions:**\n- Early proposal')])
        self.assertEqual([r['window'] for r in unsorted['decisions']], [0, 2])

    def test_role_replay_runs_four_integrators_and_final_merge(self):
        runner = SimpleNamespace(config=ReceiverKVConfig(summary_thinking=False),
            tokenizer=None, model=None, torch=torch, progress=lambda _: None, _sync=lambda: None,
            _tensor=lambda x: x, context_limit=10000)
        with patch.object(generation, 'select_cache', return_value=[]) as select, \
             patch.object(generation, 'suffix', return_value=[4]) as suffix, \
             patch.object(generation, 'generate', return_value=('integrated', 302, False,
                 {'answer_tokens': 301, 'terminal_tokens': 1})) as decode:
            answer, detail = generation.run_specialists(
                runner, 'source', [0, 1, 2], [], [0, 2], 'cache', [],
                transcript_tokens=3, semantic_context=True, replay_reports=self.reports)
        self.assertEqual(decode.call_count, 5)
        self.assertEqual([call.args for call in select.call_args_list], [('cache', [0, 2])] * 5)
        requests = [call.args[3] for call in suffix.call_args_list]
        self.assertIn('Proposed under 40', requests[1])
        self.assertNotIn('Not approved: over 40', requests[1])
        self.assertIn('Not approved: over 40', requests[2])
        self.assertIn('Combine the four integrated sections', requests[-1])
        self.assertIn('300 tokens', requests[1])
        self.assertIn('800 tokens', requests[-1])
        self.assertTrue(detail['stages']['consolidate_decisions']['answer_target_exceeded'])
        self.assertFalse(detail['stages']['chunk_summary']['answer_target_exceeded'])
        self.assertEqual(list(detail['stages']), [
            'consolidate_context', 'consolidate_decisions', 'consolidate_actions',
            'consolidate_open_issues', 'chunk_summary'])

    def test_issue_review_applies_changes_and_keeps_unreviewed_items(self):
        issues = issue_items('**Open Issues**\n- Choice of material\n- Shape and strength\n'
                             '  - Test under load\n- Delivery date')
        self.assertEqual(len(issues), 3)
        body, audit = apply_review(issues, '[{"id":1,"action":"drop","reason":"Decided"},'
            '{"id":2,"action":"replace","text":"Strength under load remains unclear"}]')
        self.assertEqual(body, '- Strength under load remains unclear\n- Delivery date')
        self.assertIs(audit['verdicts'][1]['valid'], True)
        self.assertFalse(audit['verdicts'][2]['valid'])
        fallback, audit = apply_review(issues, 'invalid response')
        self.assertIn('Choice of material', fallback)
        self.assertIn('Test under load', fallback)
        self.assertIsNotNone(audit['parse_error'])

    def test_review_stage_runs_before_final_synthesis(self):
        runner = SimpleNamespace(config=ReceiverKVConfig(summary_thinking=False),
            tokenizer=None, model=None, torch=torch, progress=lambda _: None, _sync=lambda: None,
            _tensor=lambda x: x, context_limit=10000)
        answers = ['context', '- Material chosen', '- Test strength',
                   '- Material choice\n- Strength unresolved',
                   '[{"id":1,"action":"drop"},{"id":2,"action":"keep"}]', 'summary']
        outputs = [(answer, 5, False, {'answer_tokens': 4, 'terminal_tokens': 1})
                   for answer in answers]
        with patch.object(generation, 'select_cache', return_value=[]) as select, \
             patch.object(generation, 'suffix', return_value=[4]) as suffix, \
             patch.object(generation, 'generate', side_effect=outputs):
            _, detail = generation.run_specialists(
                runner, 'source', [0, 1, 2], [], [0, 2], 'cache', [],
                transcript_tokens=3, semantic_context=True, replay_reports=self.reports,
                review_open_issues=True)
        self.assertEqual(select.call_count, 6)
        requests = [call.args[3] for call in suffix.call_args_list]
        self.assertIn('Material chosen', requests[4])
        self.assertIn('Test strength', requests[4])
        self.assertNotIn('Material choice', requests[5])
        self.assertIn('Strength unresolved', requests[5])
        self.assertEqual(detail['consolidation']['issue_review']['counts'], {'drop': 1, 'keep': 1})

    def test_dedup_matches_and_applies_cross_section_edits(self):
        items = collect_items(dict(context='- Rubber casing\n- Test product',
                                   decisions='- Rubber casing selected',
                                   actions='- Test strength',
                                   open_issues='- Strength unresolved'))
        vectors = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.], [0., 1.]])
        pairs, _ = candidate_pairs(items, SimpleNamespace(encode=lambda _: (vectors, {})), .75)
        self.assertIn([1, 3], [pair['ids'] for pair in pairs])
        self.assertNotIn([1, 2], [pair['ids'] for pair in pairs])
        body, audit = apply_edits(items, '[{"action":"merge","ids":[1,3],'
            '"section":"decisions","text":"Rubber casing selected"},'
            '{"action":"drop","ids":[2]}]')
        self.assertEqual(body.count('Rubber casing selected'), 1)
        self.assertIn('Strength unresolved', body)
        self.assertEqual(audit['before_count'], 5)
        self.assertEqual(audit['after_count'], 3)
        self.assertEqual(audit['counts'], {'merge': 1, 'drop': 1})

    def test_dedup_invalid_and_conflicting_edits_preserve_items(self):
        items = collect_items(dict(context='- Material', decisions='- Rubber selected'))
        body, audit = apply_edits(items, '[{"action":"drop","ids":[1]},'
            '{"action":"merge","ids":[1,2],"section":"decisions","text":"Rubber"},'
            '{"action":"move","ids":[2],"section":[]}]')
        self.assertEqual(audit['after_count'], 2)
        self.assertTrue(all(not row['valid'] for row in audit['edits']))
        self.assertIn('Material', body)
        self.assertIn('Rubber selected', body)

    def test_dedup_replaces_final_generation_with_edit_plan(self):
        router = SimpleNamespace(encode=lambda _: (torch.ones(4, 1),
                                                     {'embedding_input_tokens': 10}))
        runner = SimpleNamespace(config=ReceiverKVConfig(summary_thinking=False),
            tokenizer=None, model=None, torch=torch, progress=lambda _: None, _sync=lambda: None,
            _tensor=lambda x: x, context_limit=10000, semantic_router=router)
        answers = ['- Rubber material', '- Rubber selected', '- Test strength',
                   '- Strength unresolved', '[{"action":"drop","ids":[1]}]']
        outputs = [(answer, 5, False, {'answer_tokens': 4, 'terminal_tokens': 1})
                   for answer in answers]
        with patch.object(generation, 'select_cache', return_value=[]) as select, \
             patch.object(generation, 'suffix', return_value=[4]) as suffix, \
             patch.object(generation, 'generate', side_effect=outputs) as decode:
            answer, detail = generation.run_specialists(
                runner, 'source', [0, 1, 2], [], [0, 2], 'cache', [],
                transcript_tokens=3, semantic_context=True, replay_reports=self.reports,
                dedup_threshold=.75)
        self.assertEqual(decode.call_count, 5)
        self.assertEqual(select.call_count, 5)
        self.assertIn('similar_pairs', suffix.call_args.args[3])
        self.assertNotIn('Rubber material', answer)
        self.assertIn('Rubber selected', answer)
        self.assertEqual(detail['consolidation']['deduplication']['after_count'], 3)

    def test_topic_groups_are_disjoint_and_can_preserve_multiple_sections(self):
        items = collect_items(dict(context='- Double curved discussed\n- Budget €12',
            decisions='- Double curved selected', actions='- Test strength',
            open_issues='- Shape and strength unresolved'))
        groups = topic_groups(items, [{'ids': [1, 3]}, {'ids': [3, 5]}, {'ids': [4, 5]}])
        self.assertEqual([[i['id'] for i in g['items']] for g in groups], [[1, 3, 4, 5], [2]])
        body, audit = apply_reorganization(groups, '{"context":["Budget €12"],'
            '"decisions":["Double curved selected"],"actions":["Test strength"],'
            '"open_issues":["Strength unresolved"]}')
        self.assertIn('## Decisions\n- Double curved selected', body)
        self.assertIn('## Open Issues\n- Strength unresolved', body)
        self.assertIn('Budget €12', body)
        self.assertNotIn('Double curved discussed', body)
        self.assertEqual(audit['before_count'], 5)
        self.assertEqual(audit['after_count'], 4)

    def test_reorganization_rejects_old_group_schema_and_renders_once(self):
        groups = topic_groups(collect_items(dict(context='- Budget', decisions='- Rubber selected')), [])
        body, audit = apply_reorganization(groups,
            '[{"id":1,"items":[{"section":"context","text":"Budget"},'
            '{"section":"decisions","text":"Rubber selected"}]}]')
        self.assertIn('Budget', body)
        self.assertEqual(body.count('Rubber selected'), 1)
        self.assertTrue(all(not row['valid'] for row in audit['edits']))
        self.assertEqual(audit['after_count'], 2)
        body, audit = apply_reorganization(groups, '{"context":["Budget","Budget"],'
            '"decisions":["Rubber selected"],"actions":[],"open_issues":[]}')
        self.assertEqual(body.count('Budget'), 1)
        self.assertEqual(body.count('Rubber selected'), 1)
        self.assertEqual(audit['counts']['exact_duplicates_removed'], 1)
        self.assertFalse(audit['counts']['fallback'])

    def test_reorganization_uses_one_final_agent_call(self):
        router = SimpleNamespace(encode=lambda _: (torch.ones(4, 1),
                                                     {'embedding_input_tokens': 10}))
        runner = SimpleNamespace(config=ReceiverKVConfig(summary_thinking=False),
            tokenizer=None, model=None, torch=torch, progress=lambda _: None, _sync=lambda: None,
            _tensor=lambda x: x, context_limit=10000, semantic_router=router)
        answers = ['- Rubber material', '- Rubber selected', '- Test strength',
                   '- Strength unresolved', '{"context":[],"decisions":["Rubber selected"],'
                   '"actions":["Test strength"],"open_issues":["Strength unresolved"]}']
        outputs = [(answer, 5, False, {'answer_tokens': 4, 'terminal_tokens': 1})
                   for answer in answers]
        with patch.object(generation, 'select_cache', return_value=[]) as select, \
             patch.object(generation, 'suffix', return_value=[4]) as suffix, \
             patch.object(generation, 'generate', side_effect=outputs) as decode:
            answer, detail = generation.run_specialists(
                runner, 'source', [0, 1, 2], [], [0, 2], 'cache', [],
                transcript_tokens=3, semantic_context=True, replay_reports=self.reports,
                dedup_threshold=.75, reorganize_topics=True)
        self.assertEqual(decode.call_count, 5)
        self.assertEqual(select.call_count, 5)
        self.assertIn('BEGIN GROUPS', suffix.call_args.args[3])
        self.assertNotIn('Rubber material', answer)
        self.assertIn('Rubber selected', answer)
        self.assertEqual(detail['consolidation']['reorganization']['after_count'], 3)
