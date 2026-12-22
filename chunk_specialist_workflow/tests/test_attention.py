import math
import unittest

import torch

from chunk_specialist_workflow.components.attention import evidence_bias
from receiver_kv_workflow.cache import biased_mask


class AttentionTests(unittest.TestCase):
    def test_reverse_match_and_sparse_cache(self):
        window = dict(positions=[0, 1, 4, 5], matches=[dict(anchor_block_id=3, block_id=0)])
        args = window, [[1], [2, 3], [4], [5]], [0], 6
        local, bias = evidence_bias(*args, 'window', 1.25)
        full, expanded = evidence_bias(*args, 'full', 1.25)
        self.assertEqual(list(full), list(range(6)))
        self.assertEqual(bias, [expanded[p] for p in local])
        self.assertEqual(bias[0], 0.)
        self.assertEqual(bias[2], 0.)
        self.assertLess(expanded[2], 0.)
        self.assertAlmostEqual(math.exp(bias[3]-bias[1]), 1.25)
        _, symmetric = evidence_bias(*args, 'window', 1.)
        self.assertEqual(symmetric[1], symmetric[3])

    def test_causal_prompt_and_incremental_decode(self):
        bias = torch.tensor([0., .7, -.2])
        prompt = biased_mask(bias, 3, 3)[0, 0]
        torch.testing.assert_close(prompt[:, :3], bias.expand(3, -1))
        torch.testing.assert_close(prompt[:, 3:], torch.full((3, 3), -torch.inf).triu(1))
        step = biased_mask(bias, 6, 1)[0, 0, 0]
        torch.testing.assert_close(step, torch.cat([bias, torch.zeros(4)]))
