import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from chunk_specialist_workflow.components.windows import selected_windows, target_parts


class ChunkSpecialistTest(unittest.TestCase):
    def test_topic_replay_retains_duplicates_and_window_order(self):
        import torch
        from chunk_specialist_workflow.components.topics import group_reports
        reports = [dict(window=1, report='Battery. Battery. Cost.'),
                   dict(window=0, report='Battery. LCD costs 12.5 euros.', primary_block_ids=[4])]
        def encode(texts):
            self.assertEqual(texts, ['Battery.', 'LCD costs 12.5 euros.', 'Battery.', 'Battery.', 'Cost.'])
            return torch.tensor([[1., 0], [0, 1], [1, 0], [1, 0], [.6, .8]]), dict(embedding_input_tokens=20)
        grouped = group_reports(SimpleNamespace(encode=encode), reports, .65)
        self.assertEqual(grouped['payload']['windows'][0]['primary_block_ids'], [4])
        self.assertEqual(grouped['cross_window_groups'], 2)
        self.assertEqual([[(s['window'], s['sentence']) for s in group]
                          for group in grouped['payload']['topics']],
                         [[(0, 0), (1, 0), (1, 1)], [(0, 1), (1, 2)]])

    def test_narrative_specialists_and_final_use_chronological_prose(self):
        import torch
        from receiver_kv_workflow.engine import ReceiverKVConfig
        from chunk_specialist_workflow.components.generation import run_specialists
        runner = SimpleNamespace(model=object(), tokenizer=object(), torch=torch,
            config=ReceiverKVConfig(summary_thinking=False, narrative_summary=True),
            context_limit=100, progress=lambda _: None, _sync=lambda: None,
            _tensor=lambda ids: torch.tensor([ids]))
        windows = [dict(positions=[0, 1], primary_block_ids=[0], supplement_block_ids=[1]),
                   dict(positions=[0, 2], primary_block_ids=[1], supplement_block_ids=[0])]
        outputs = [(answer, 2, False, dict(answer_tokens=1, terminal_tokens=1)) for answer in
                   ('Early prose summary', 'Later prose summary', 'Final narrative')]
        target = 'chunk_specialist_workflow.components.generation.'
        with patch(target+'suffix', return_value=[9]) as suffix, \
             patch(target+'generate', side_effect=outputs) as generate, \
             patch(target+'select_cache', return_value=[]) as select:
            answer, result = run_specialists(runner, 'source', [0, 1, 2], [0], [0, 1, 2],
                object(), [], transcript_tokens=2048, windows=windows, semantic_context=True)
        requests = [call.args[3] for call in suffix.call_args_list]
        self.assertIn('one concise paragraph', requests[0])
        self.assertIn('interim agreements and revised choices', requests[0])
        self.assertIn('same object and property', requests[0])
        self.assertNotIn('under Context, Decisions, Actions', requests[0])
        self.assertIn('window 1 of 2', requests[0])
        self.assertIn('window 2 of 2', requests[1])
        self.assertIn('chronological order', requests[-1])
        self.assertLess(requests[-1].index('Early prose summary'), requests[-1].index('Later prose summary'))
        handoff = json.dumps(result['reports'], ensure_ascii=False)
        self.assertIn(handoff, requests[-1])
        self.assertEqual(result['text_payload_bytes'], len(handoff.encode('utf-8')))
        self.assertEqual([call.args[1] for call in select.call_args_list], [[0, 1], [0, 2], [0, 1, 2]])
        self.assertEqual(generate.call_count, 3)
        self.assertEqual(answer, 'Final narrative')
        self.assertEqual(result['reports'][0]['supplement_block_ids'], [1])

        with patch(target+'suffix', return_value=[9]) as suffix, \
             patch(target+'generate', side_effect=outputs), \
             patch(target+'select_cache', return_value=[]) as select:
            run_specialists(runner, 'source', [0, 1, 2], [0], [0, 1, 2],
                object(), [], transcript_tokens=2048, windows=windows, semantic_context=True,
                decision_status_guidance=True)
        guided = [call.args[3] for call in suffix.call_args_list]
        self.assertIn('whether each option was confirmed, ruled out', guided[0])
        self.assertIn('Before writing, silently reconcile', guided[-1])
        self.assertNotIn('Before writing, silently reconcile', requests[-1])
        self.assertIn(handoff, guided[-1])
        self.assertEqual([call.args[1] for call in select.call_args_list], [[0, 1], [0, 2], [0, 1, 2]])

        with patch(target+'suffix', return_value=[9]) as suffix, \
             patch(target+'generate', return_value=outputs[-1]), \
             patch(target+'select_cache', return_value=[]) as select:
            _, replay = run_specialists(runner, 'source', [0, 1, 2], [0], [0, 1, 2],
                object(), [], transcript_tokens=2048, windows=windows, semantic_context=True,
                replay_reports=result['reports'], decision_status_guidance=True)
        self.assertEqual(list(replay['stages']), ['chunk_summary'])
        self.assertEqual(replay['reports'], result['reports'])
        select.assert_called_once()
        self.assertEqual(select.call_args.args[1], [0, 1, 2])
        request = suffix.call_args.args[3]
        self.assertIn(handoff, request)
        self.assertIn('each qualifier next to the specific option it modifies', request)

        runner.semantic_router = SimpleNamespace(encode=lambda texts: (torch.ones(2, 1), {}))
        with patch(target+'suffix', return_value=[9]) as suffix, \
             patch(target+'generate', return_value=outputs[-1]) as generate, \
             patch(target+'select_cache', return_value=[]) as select:
            _, grouped = run_specialists(runner, 'source', [0, 1, 2], [0], [0, 1, 2],
                object(), [], transcript_tokens=2048, windows=windows, semantic_context=True,
                replay_reports=result['reports'], decision_status_guidance=True, topic_threshold=.65)
        self.assertEqual(grouped['reports'], result['reports'])
        self.assertEqual(grouped['synthesis_selected_positions'], [0, 1, 2])
        self.assertEqual(select.call_args.args[1], [0, 1, 2])
        generate.assert_called_once()
        payload = json.dumps(grouped['topic_grouping']['payload'], ensure_ascii=False)
        self.assertIn(payload, suffix.call_args.args[3])
        self.assertIn('Before writing, silently reconcile', suffix.call_args.args[3])
        self.assertEqual(grouped['text_payload_bytes'], len(payload.encode('utf-8')))

        with patch(target+'suffix', return_value=[9]) as suffix, \
             patch(target+'generate', return_value=outputs[-1]) as generate, \
             patch(target+'select_cache') as select:
            _, replay = run_specialists(runner, 'source', [0, 1, 2], [0], [0, 1, 2],
                None, [], transcript_tokens=2048, windows=windows, semantic_context=True,
                replay_reports=result['reports'], decision_status_guidance=True, reports_only=True)
        select.assert_not_called()
        self.assertEqual(list(replay['stages']), ['chunk_summary'])
        self.assertEqual(replay['stages']['chunk_summary']['source_kv_positions'], 0)
        self.assertEqual(suffix.call_args.args[1:3], (None, []))
        self.assertIn(handoff, suffix.call_args.args[3])
        self.assertIsNone(generate.call_args.args[2])
        self.assertEqual(generate.call_args.kwargs['absolute_start'], 0)

        table = '| LCD | ruled out | none | window 1 |'
        table_output = (table, 2, False, dict(answer_tokens=1, terminal_tokens=1))
        with patch(target+'suffix', return_value=[9]) as suffix, \
             patch(target+'generate', side_effect=[table_output, outputs[-1]]), \
             patch(target+'select_cache', return_value=[]) as select:
            answer, replay = run_specialists(runner, 'source', [0, 1, 2], [0], [0, 1, 2],
                object(), [], transcript_tokens=2048, windows=windows, semantic_context=True,
                replay_reports=result['reports'], decision_status_guidance=True, use_decision_table=True)
        self.assertEqual(list(replay['stages']), ['decision_table', 'chunk_summary'])
        self.assertEqual(replay['decision_table'], table)
        self.assertEqual(replay['reports'], result['reports'])
        self.assertEqual(answer, 'Final narrative')
        self.assertEqual([call.args[1] for call in select.call_args_list], [[0, 1, 2], [0, 1, 2]])
        table_prompt, summary_prompt = [call.args[3] for call in suffix.call_args_list]
        self.assertIn(handoff, table_prompt)
        self.assertIn(request, summary_prompt)
        self.assertIn(table, summary_prompt)

    def test_text_control_uses_identical_windows_requests_and_decoding_without_source_cache(self):
        import torch
        from receiver_kv_workflow.engine import ReceiverKVConfig
        from chunk_specialist_workflow.components.generation import run_specialists
        runner = SimpleNamespace(model=object(), tokenizer=object(), torch=torch,
            config=ReceiverKVConfig(device='cpu', summary_thinking=False, specialist_overlap=0),
            context_limit=100, progress=lambda _: None, _sync=lambda: None,
            _tensor=lambda ids: torch.tensor([ids]))
        target = 'chunk_specialist_workflow.components.generation.'
        requests, calls, evidence, events = [], [], [], []
        def prompt(tokenizer, transcript, prefix, request, **kwargs):
            requests.append(request)
            return [9]
        def generate(model, tokenizer, cache, ids, **kwargs):
            calls.append((cache, kwargs['absolute_start'], kwargs['temperature'], kwargs['top_p']))
            kwargs['on_progress']({'phase': 'decode', 'tokens': 2, 'finished': True})
            return 'Local notes', 2, False, dict(answer_tokens=1, terminal_tokens=1)
        def excerpts(tokenizer, transcript, positions):
            evidence.append(positions)
            return 'Alice: original selected evidence', 4, 1
        with patch(target+'suffix', side_effect=prompt), patch(target+'generate', side_effect=generate), \
             patch(target+'select_cache', return_value='copied KV') as select, \
             patch(target+'size_bytes', return_value=100), \
             patch(target+'selected_evidence_excerpts', side_effect=excerpts):
            args = (runner, 'source', [0]*7, [0], [0,1,2,5,6], object(), [[1,2], [3,4], [5,6]])
            _, kv = run_specialists(*args, transcript_tokens=2048)
            _, text = run_specialists(*args, transcript_tokens=2048, communication='text', on_progress=events.append)
        self.assertEqual(kv['windows'], text['windows'])
        self.assertEqual(kv['target_specialist_parts'], 2)
        self.assertEqual(kv['actual_specialist_windows'], 2)
        self.assertEqual(requests[:3], requests[3:])
        self.assertEqual(evidence, [[0,1,2], [0,5,6], [0,1,2,5,6]])
        self.assertEqual(kv['synthesis_selected_positions'], [0,1,2,5,6])
        self.assertNotIn('CURRENT MEETING PART', requests[0])
        self.assertIn('window 1 of 2', requests[0])
        self.assertIn('window 2 of 2', requests[1])
        self.assertEqual(select.call_count, 3)
        self.assertEqual(events[-1]['stage'], 'text_chunk_summary')
        self.assertTrue(all(cache is None and start == 0 for cache, start, _, _ in calls[3:]))
        self.assertEqual([c[2:] for c in calls[:3]], [c[2:] for c in calls[3:]])
        self.assertTrue(all(v['source_kv_bytes'] == 0 and v['source_text_bytes'] > 0
                            for v in text['stages'].values()))

    def test_only_selected_rows_covered_and_overlap_advances(self):
        blocks = [list(range(1+i*10, 11+i*10)) for i in range(64)]
        selected = [0]+[p for i, unit in enumerate(blocks) if i != 10 for p in unit]
        windows = list(selected_windows(blocks, selected, [0], parts=8, overlap=.25))
        self.assertEqual(len(windows), 8)
        self.assertEqual({p for window in windows for p in window['positions']}, set(selected))
        for window in windows:
            self.assertEqual(window['positions'], sorted(set(window['positions'])))
            self.assertNotIn(10, window['block_ids'])
        self.assertTrue(set(windows[0]['block_ids']) & set(windows[1]['block_ids']))
        long = list(selected_windows([list(range(1,1001)), [1001]], list(range(1002)), [0], parts=8))
        self.assertEqual(len(long), 2)
        self.assertEqual(len(long[0]['positions']), 1001)

    def test_half_up_count_and_speaker_boundaries_with_unbalanced_lengths(self):
        for tokens, parts in ((0,1), (511,1), (512,1), (1535,1), (1536,2), (2048,2), (2560,3), (16384,16)):
            self.assertEqual(target_parts(tokens), parts)
        blocks = [list(range(1,1001)), [1001], [1002], [1003], [1004], [1005]]
        for overlap in (0, .25):
            windows = list(selected_windows(blocks, list(range(1006)), [0], parts=4, overlap=overlap))
            self.assertEqual(len(windows), 4)
            self.assertEqual({p for window in windows for p in window['positions']}, set(range(1006)))
            for window in windows:
                for index in window['block_ids']:
                    self.assertTrue(set(blocks[index]) <= set(window['positions']))

    def test_default_overlap_uses_one_eighth_of_preceding_base_window(self):
        from argparse import ArgumentParser
        from receiver_kv_workflow.cli import add_workflow_arguments, model_config
        from receiver_kv_workflow.engine import ReceiverKVConfig

        parser = ArgumentParser()
        add_workflow_arguments(parser)
        self.assertEqual(ReceiverKVConfig().specialist_overlap, 0.125)
        self.assertEqual(model_config(parser.parse_args([])).specialist_overlap, 0.125)
        self.assertEqual(model_config(parser.parse_args(['--specialist-overlap', '0.25'])).specialist_overlap, 0.25)
        blocks = [[position] for position in range(1, 33)]
        windows = list(selected_windows(blocks, range(33), [0], parts=2))
        self.assertEqual(windows[1]['block_ids'], list(range(14, 32)))

    def test_independent_writable_caches_and_ordered_synthesis(self):
        import torch
        from transformers.cache_utils import DynamicCache
        from receiver_kv_workflow.cache import pairs
        from receiver_kv_workflow.engine import ReceiverKVConfig
        from chunk_specialist_workflow.components.generation import run_specialists
        source = DynamicCache()
        tensor = torch.arange(7, dtype=torch.float32).reshape(1, 1, 7, 1)
        source.update(tensor.clone(), tensor.clone(), 0)
        runner = SimpleNamespace(model=object(), tokenizer=object(), torch=torch,
            config=ReceiverKVConfig(device='cpu', summary_thinking=False, specialist_overlap=0),
            context_limit=100, progress=lambda _: None, _sync=lambda: None,
            _tensor=lambda ids: torch.tensor([ids]))
        requests, caches = [], []
        def prompt(tokenizer, transcript, prefix, request, **kwargs):
            requests.append(request)
            return [9]
        def generate(model, tokenizer, cache, ids, **kwargs):
            caches.append(pairs(cache)[0][0].flatten().tolist())
            pairs(cache)[0][0].fill_(-1)
            return f'local report {len(caches)}', 2, False, dict(answer_tokens=1, terminal_tokens=1)
        target = 'chunk_specialist_workflow.components.generation.'
        with patch(target+'suffix', side_effect=prompt), patch(target+'generate', side_effect=generate):
            answer, result = run_specialists(runner, 'source', [0]*7, [0], [0,1,2,5,6], source,
                                            [[1,2], [3,4], [5,6]], transcript_tokens=2048)
        self.assertEqual(caches, [[0,1,2], [0,5,6], [0,1,2,5,6]])
        self.assertTrue(torch.equal(pairs(source)[0][0], tensor))
        self.assertEqual(answer, 'local report 3')
        self.assertEqual(len(result['reports']), 2)
        self.assertLess(requests[-1].index('local report 1'), requests[-1].index('local report 2'))
        self.assertEqual(sum(x['output_tokens'] for x in result['stages'].values()), 6)

    def test_thinking_only_at_synthesis_and_reasoning_excluded_from_answer(self):
        import torch
        from receiver_kv_workflow.engine import ReceiverKVConfig
        from chunk_specialist_workflow.components.generation import run_specialists
        pieces = {1: 'Reasoning', 2: '</think>', 3: 'Final answer', 4: '<eos>'}
        tokenizer = SimpleNamespace(encode=lambda text, **kw: [2],
            decode=lambda ids, **kw: ''.join(pieces[i] for i in ids if i not in (2,4)))
        runner = SimpleNamespace(model=object(), tokenizer=tokenizer, torch=torch,
            config=ReceiverKVConfig(device='cpu', summary_thinking=True), context_limit=100,
            progress=lambda _: None, _sync=lambda: None, _tensor=lambda ids: torch.tensor([ids]))
        flags = []
        def prompt(*args, enable_thinking=False):
            flags.append(enable_thinking)
            return [9]
        def generate(*args, **kwargs):
            if kwargs['on_token'] is not None:
                for index, token in enumerate([1,2,3,4]):
                    kwargs['on_token'](None, token, index)
                return 'Reasoning and final answer', 4, False, dict(answer_tokens=3, terminal_tokens=1)
            return 'Local notes', 2, False, dict(answer_tokens=1, terminal_tokens=1)
        target = 'chunk_specialist_workflow.components.generation.'
        with patch(target+'suffix', side_effect=prompt), patch(target+'generate', side_effect=generate), \
             patch(target+'select_cache', return_value=object()), patch(target+'size_bytes', return_value=100):
            answer, result = run_specialists(runner, 'source', [0]*2, [0], [0,1], object(), [[1]])
        self.assertEqual(flags, [False, True])
        self.assertEqual(answer, 'Final answer')
        self.assertEqual(result['thinking_outputs'], {'chunk_summary': 'Reasoning'})
        counts = result['stages']['chunk_summary']['generation_counts']
        self.assertEqual(counts, dict(thinking_tokens=1, delimiter_tokens=1, answer_tokens=1,
                                     terminal_tokens=1, thinking_complete=True))
        self.assertEqual(sum(counts[k] for k in ('thinking_tokens','delimiter_tokens','answer_tokens','terminal_tokens')),
                         result['stages']['chunk_summary']['output_tokens'])


if __name__ == '__main__':
    unittest.main()
