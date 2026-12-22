"""CPU checks for joint masked-block training and acceptance accounting."""
import random
import unittest

import torch
import torch.nn.functional as F

from qwen_adapter.dflash_eval import aggregate
from qwen_adapter.dflash_training import (DFlashAttention, block_labels, sample_anchors,
                                           visibility, weighted_ce)


class DFlashTrainingTests(unittest.TestCase):
    def test_first_and_last_valid_anchors(self):
        ids = torch.arange(36)[None]
        self.assertEqual(block_labels(ids, torch.tensor([4,20])).tolist(),
                         [list(range(5,20)),list(range(21,36))])
        with self.assertRaises(ValueError):
            block_labels(ids,torch.tensor([21]))
        for n in (1, 100, 1024):
            pairs = sample_anchors(7, 7+n, 512, random.Random(42))
            self.assertEqual(sum(c for _, c in pairs), 512)
            self.assertTrue(all(7 <= i < 7+n for i, _ in pairs))
            if n > 512:
                self.assertEqual(len(pairs), 512)

    def test_matches_independent_prefix(self):
        torch.manual_seed(12)
        model = DFlashAttention(16, 4, 2, 4)
        context = torch.randn(1, 24, 16, requires_grad=True)
        anchors = torch.tensor([3,17])
        x = torch.randn(1,32,16,requires_grad=True)
        pos = (anchors[:,None] + torch.arange(16)).flatten()[None]
        fused = model(x,context,anchors,pos,visibility(anchors,24,16))
        for i, a in enumerate(anchors.tolist()):
            column = slice(i * 16, (i + 1) * 16)
            isolated = model(x[:, column], context[:, :a], anchors[i:i+1], pos[:,column], None)
            torch.testing.assert_close(isolated, fused[:,column])
        fused[:, :16].sum().backward()
        self.assertEqual(context.grad[:,3:].abs().max(), 0)
        self.assertEqual(x.grad[:,16:].abs().max(), 0)

    def test_weighted_chunked_gradient(self):
        torch.manual_seed(42)
        head = torch.randn(31, 12)
        labels = torch.randint(0, 31, (3, 15))
        counts = torch.tensor([2,1,3])
        h = torch.randn(3, 15, 12, requires_grad=True)
        result = weighted_ce(h, head, labels, counts, 7, 6, chunk=8)
        logits = h @ head.T
        ce = F.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction='none').view(3,15)
        expected = (ce.repeat_interleave(counts,dim=0) @ torch.softmax(-torch.arange(15)/7,0)).mean()
        torch.testing.assert_close(result[0],expected)
        torch.testing.assert_close(h.grad,torch.autograd.grad(expected,h)[0])
        hit = (logits.argmax(-1)==labels).repeat_interleave(counts,dim=0)
        torch.testing.assert_close(result[1],hit.float().mean())
        torch.testing.assert_close(result[2],hit.long().cumprod(1).sum(1).float().mean())

    def test_strict_counts_exclude_seed_bonus_and_correction(self):
        rounds = [dict(accepted=15,proposed=15,reason='bonus'),
                  dict(accepted=0,proposed=15,reason='target_reject'),
                  dict(accepted=1,proposed=1,reason='terminal')]
        stats = aggregate([dict(rounds=rounds,tokens=list(range(19)),seconds=1.)],19)
        self.assertEqual(stats['avg_accepted_length'],16/3)
        self.assertEqual(stats['avg_committed_length'],6)
        self.assertEqual(stats['first_rejection_histogram'][0],1)
        self.assertEqual(stats['full_block_acceptance_rate'],0.5)
