"""Strict DFlash cascade decisions and causal cache visibility."""
import unittest

import torch

from qwen_adapter.cascade import block_mask, decide, eligible, prefix, screen_step


class CascadeTests(unittest.TestCase):
    def test_group_bridges_are_provisional(self):
        eos = {2}
        first = screen_step([3, 5], [3, 6, 7], 9, eos, True)
        second = screen_step([8, 9], [4, 8, 7], 7, eos, True)
        last = screen_step([10, 11], [10, 11, 12], 6, eos, False)
        self.assertEqual((first.passed, second.passed, last.passed), (1, 0, 2))
        self.assertIsNone(last.bridge)
        group = [3, first.bridge, second.bridge, 10, 11]
        self.assertEqual(group, [3, 6, 4, 10, 11])
        for i in range(len(group)):
            verified = group.copy() + [12]
            verified[i] = 99
            d = decide(group, verified, 9, eos)
            self.assertEqual(d.tokens, group[:i] + [99])
            self.assertEqual(d.advance, 1 + i)
        self.assertEqual(decide(group, group + [12], 9, eos).tokens, group + [12])

    def test_group_full_block_bonus_and_budget(self):
        draft = list(range(10, 25))
        step = screen_step(draft, draft + [91], 48, {2}, True)
        self.assertEqual((step.passed, step.bridge), (15, 91))
        for room in (1, 7, 15, 16):
            step = screen_step(draft, draft + [91], room, {2}, True)
            self.assertEqual(step.passed, min(15, room))
            self.assertIsNone(step.bridge)

    def test_group_terminal_still_requires_target(self):
        for predictions in ([3, 2, 9, 9], [2, 4, 9, 9]):
            step = screen_step([3, 2, 8], predictions, 12, {2}, True)
            self.assertIsNone(step.bridge)
            self.assertEqual(step.proposed, 2)
        # A rejected draft EOS does not block an ordinary Adapter correction.
        step = screen_step([2, 7], [6, 8, 9], 12, {2}, True)
        self.assertEqual((step.passed, step.bridge), (0, 6))
        with self.assertRaises(ValueError):
            screen_step([7], [7], 2, {2}, True)

    def test_rewind_hides_stale_adapter_suffix(self):
        mask = block_mask(torch.arange(7), torch.tensor([[2, 3], [0, 1]]))
        self.assertEqual(mask.shape, (2, 1, 2, 7))
        self.assertEqual(mask.sum(-1).tolist(), [[[3, 4]], [[1, 2]]])
        self.assertFalse(mask[0, :, :, 4:].any())
        self.assertTrue(mask[0, 0, 0, :3].all())
        self.assertFalse(mask[0, 0, 0, 3])

    def test_only_contiguous_matches_reach_target(self):
        self.assertEqual(prefix(torch.tensor([True, False, True])).item(), 1)
        self.assertEqual(prefix(torch.tensor([False, True])).item(), 0)
        self.assertEqual(prefix(torch.ones(15, dtype=torch.bool)).item(), 15)

    def test_first_screen_rejection_uses_target_even_if_it_matches_draft(self):
        d = decide([7, 9, 10], [7], 5, {2})
        self.assertEqual((d.tokens, d.accepted, d.advance, d.reason), ([7], 0, 1, "adapter_stop"))

    def test_target_rejects_inside_screened_prefix(self):
        d = decide([7, 8, 9], [7, 6, 9, 10], 5, {2})
        self.assertEqual((d.tokens, d.accepted, d.advance, d.reason), ([7, 6], 1, 2, "target_reject"))
        d = decide([7, 8, 9], [2, 8], 4, {2})
        self.assertEqual((d.tokens, d.advance), ([2], 1))

    def test_bonus_and_limit(self):
        draft = list(range(10, 25))
        d = decide(draft, draft + [2], 16, {2})
        self.assertEqual((d.tokens, d.advance, d.reason), (draft + [2], 16, "bonus"))
        d = decide(draft, draft[:2] + [99], 2, {2})
        self.assertEqual((d.tokens, d.advance, d.reason), (draft[:2], 3, "terminal"))
        with self.assertRaises(ValueError):
            decide(draft, draft + [5], 2, {2})

    def test_eos_must_be_verified(self):
        draft = [7, 2, 99]
        self.assertEqual(eligible(draft, 9, {2, 3}), 2)
        self.assertEqual(eligible(draft, 1, {2, 3}), 1)
        d = decide(draft, [7, 2, 11], 4, {2})
        self.assertEqual((d.tokens, d.advance, d.reason), ([7, 2], 3, "terminal"))
        d = decide(draft, [7, 8, 11], 4, {2})
        self.assertEqual((d.tokens, d.advance, d.reason), ([7, 8], 2, "target_reject"))
        with self.assertRaises(ValueError):
            decide(draft, [7, 2, 99, 11], 4, {2})

    def test_relative_confidence_keeps_only_tentative_prefix(self):
        from qwen_adapter.cascade import tentative_choices
        logits = torch.tensor([[1.,.8,0.],[1.,.4,0.],[0.,0.,1.]])
        proposed = torch.tensor([1,1])
        pred = tentative_choices(logits,proposed,.7)
        self.assertEqual(pred.tolist(),[1,0,2])
        step = screen_step(proposed.tolist(),pred.tolist(),16,{2},True)
        self.assertEqual((step.passed,step.bridge),(1,0))
        # An 8B rejection can undo even the high-confidence first token.
        self.assertEqual(decide([1,0],[0,0,0],16,{2}).tokens,[0])
        # An 8B rejection at the rewrite position replaces the Adapter token.
        self.assertEqual(decide([1,0],[1,2,0],16,{2}).tokens,[1,2])

    def test_final_relative_threshold_and_rollback(self):
        from qwen_adapter.cascade import tentative_choices
        # Both non-top1 tokens at the beginning and end exceed 0.1 of top1,
        # but the second token fails and cuts off the rest.
        logits = torch.tensor([[0.,-2.3],[0.,-2.31],[0.,-1.],[-1.,0.]])
        ids = torch.tensor([1,1,1])
        packet = tentative_choices(logits,ids,.1,with_top1=True).tolist()
        self.assertEqual(packet,[1,0,1,1,0,0,0])
        d = decide(ids.tolist(),packet[:4],9,{2})
        self.assertEqual((d.accepted,d.tokens,d.advance),(1,[1,0],2))
        # A group with zero retained candidates must still produce one 8B token.
        self.assertEqual(tentative_choices(logits[:1],ids[:0],.1,with_top1=True).tolist(),[0])
