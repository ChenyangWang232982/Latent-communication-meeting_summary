import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from chunk_specialist_workflow.components.final_evidence import retrieve_evidence, summary_queries
from chunk_specialist_workflow.components.generation import run_specialists
from receiver_kv_workflow.engine import ReceiverKVConfig


class FinalEvidenceTest(unittest.TestCase):
    def test_selected_evidence_is_deduplicated_and_chronological(self):
        texts = ['Designer: Single curved proposed.', 'Designer: Unselected detail.',
                 'Manager: Double curved agreed.']
        tokenizer = SimpleNamespace(decode=lambda ids, **_: ' '.join(texts[i] for i in ids),
                                    encode=lambda text, **_: text.split())
        vectors = [torch.tensor([[1., 0.], [1., 0.]]),
                   torch.tensor([[1., 0.], [1., 0.]])]
        router = SimpleNamespace(encode=lambda _: (vectors.pop(0), {'embedding_input_tokens': 10}))
        reports = [dict(window=0, report='The single curved option was discussed.'),
                   dict(window=1, report='The double curved design was agreed.')]
        evidence = retrieve_evidence(tokenizer, router, [0, 1, 2], [[0], [1], [2]],
                                     [0, 2], reports, budget=30)
        self.assertEqual([row['block_id'] for row in evidence['evidence']], [0, 2])
        self.assertLessEqual(evidence['text_tokens'], 30)
        self.assertEqual(evidence['embedding_input_tokens'], 20)
        self.assertNotIn('Unselected detail', str(evidence))
        self.assertEqual(len(summary_queries(reports)), 2)

    def test_narrative_evidence_adds_no_generation_stages(self):
        runner = SimpleNamespace(config=ReceiverKVConfig(summary_thinking=False),
            tokenizer=object(), model=object(), torch=torch, progress=lambda _: None, _sync=lambda: None,
            _tensor=lambda x: x, context_limit=100, semantic_router=object())
        windows = [dict(positions=[0, 1], primary_block_ids=[0], supplement_block_ids=[])]
        evidence = dict(evidence=[dict(block_id=0, text='Manager: Double curved agreed.')], text_tokens=5)
        with patch('chunk_specialist_workflow.components.generation.retrieve_evidence', return_value=evidence), \
             patch('chunk_specialist_workflow.components.generation.select_cache', return_value=[]) as select, \
             patch('chunk_specialist_workflow.components.generation.suffix', return_value=[4]) as suffix, \
             patch('chunk_specialist_workflow.components.generation.generate',
                   return_value=('narrative prose', 2, False, {'answer_tokens': 1})) as decode:
            answer, detail = run_specialists(runner, 'source', [0, 1], [0], [0, 1], object(), [[1]],
                transcript_tokens=2, windows=windows, semantic_context=True, narrative_summary=True,
                final_evidence_budget=30)
        self.assertEqual(decode.call_count, 2)
        self.assertEqual(select.call_count, 2)
        self.assertNotIn('SOURCE EVIDENCE', suffix.call_args_list[0].args[3])
        self.assertIn('Manager: Double curved agreed.', suffix.call_args.args[3])
        self.assertEqual(detail['final_evidence'], evidence)

    def test_primary_window_reservation_prevents_early_matches_consuming_budget(self):
        texts = ['Designer: Early proposal.', 'Designer: Another early proposal.',
                 'Manager: Later decision.']
        tokenizer = SimpleNamespace(decode=lambda ids, **_: ' '.join(texts[i] for i in ids),
                                    encode=lambda text, **_: text.split())
        vectors = [torch.tensor([[1., 0.], [1., 0.], [.7, .7]]),
                   torch.tensor([[1., 0.], [1., 0.]])]
        router = SimpleNamespace(encode=lambda _: (vectors.pop(0), {'embedding_input_tokens': 10}))
        reports = [
            dict(window=0, report='Early proposal.', primary_block_ids=[0, 1]),
            dict(window=1, report='Later decision.', primary_block_ids=[2]),
        ]
        result = retrieve_evidence(tokenizer, router, [0, 1, 2], [[0], [1], [2]],
                                   [0, 1, 2], reports, budget=30)
        self.assertIn(2, [row['block_id'] for row in result['evidence']])
        self.assertEqual(result['primary_windows_covered'], [0, 1])
        self.assertLessEqual(result['text_tokens'], 30)

    def test_matched_followup_can_retrieve_preceding_decision_context(self):
        texts = ['Manager: Double curved agreed.', 'UI: Articulation details.',
                 'Manager: Is articulation a weak point?', 'Unrelated high similarity.']
        tokenizer = SimpleNamespace(decode=lambda ids, **_: ' '.join(texts[i] for i in ids),
                                    encode=lambda text, **_: text.split())
        vectors = [torch.tensor([[.8, .6], [0., 1.], [1., 0.], [.99, .01]]),
                   torch.tensor([[1., 0.]])]
        router = SimpleNamespace(encode=lambda _: (vectors.pop(0), {'embedding_input_tokens': 10}))
        result = retrieve_evidence(tokenizer, router, [0, 1, 2, 3], [[0], [1], [2], [3]],
            [0, 1, 2, 3], [dict(window=0, report='Articulation weakness discussed.', primary_block_ids=[2])],
            budget=40, top_k=1)
        neighbors = [row for row in result['evidence'] if row['phase'] == 'neighbor']
        self.assertEqual([row['block_id'] for row in neighbors], [3])
        # Candidate 3 is within radius, so check the actual preceding decision
        # in a meeting where the unrelated block is farther away.
        vectors = [torch.tensor([[.8, .6], [0., 1.], [1., 0.], [.99, .01]]),
                   torch.tensor([[1., 0.]])]
        result = retrieve_evidence(tokenizer, router, [0, 1, 2, 3], [[0], [1], [2], [], [], [3]],
            [0, 1, 2, 3], [dict(window=0, report='Articulation weakness discussed.', primary_block_ids=[2])],
            budget=40, top_k=1)
        neighbors = [row for row in result['evidence'] if row['phase'] == 'neighbor']
        self.assertEqual([row['block_id'] for row in neighbors], [0])
        self.assertEqual(neighbors[0]['neighbor_of'], 2)
