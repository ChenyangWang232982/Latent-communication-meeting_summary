import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from chunk_specialist_workflow.components import generation
from receiver_kv_workflow.engine import ReceiverKVConfig
from experiment_3.components.compression import render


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
