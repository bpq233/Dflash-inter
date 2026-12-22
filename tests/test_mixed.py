import unittest
from unittest.mock import Mock

import torch

from qwen_adapter.mixed import MixedResponses, draft_slots


class TestMixedResponses(unittest.TestCase):
    def test_resume_and_fraction(self):
        for rank in range(4):
            whole = draft_slots(0.3, 42, rank, 0, 10, 4)
            self.assertEqual(len(set(whole)), 12)
            self.assertEqual(sum(i < 20 for i in whole), 6)
            resumed = draft_slots(0.3, 42, rank, 7, 3, 4)
            self.assertEqual([i - 28 for i in whole if i >= 28], resumed)

    def test_trajectories_use_live_adapter_without_overwriting_target(self):
        cfg = dict(data=dict(seed=42, max_seq_length=16,
                             generate_responses=dict(draft_fraction=0.3, draft_batch_size=6,
                                                     max_new_tokens=5)), speculative={})
        samples = [dict(ids=[1, 2], prompt_length=2)]
        adapter = torch.nn.Linear(1, 1, bias=False)
        target, cache = Mock(), Mock()
        target_row = dict(ids=[1, 2, 9], prompt_length=2)
        cache.prepare.return_value = {0: target_row}
        def predict(prompts):
            self.assertFalse(adapter.training)
            self.assertFalse(torch.is_grad_enabled())
            return [[int(adapter.weight.item()), 3] for prompt in prompts]
        target.decode_runner.return_value.generate_draft.side_effect = predict
        mixer = MixedResponses(cfg, samples, target, adapter)
        for step, value in [(0, 4), (5, 6)]:
            with torch.no_grad():
                adapter.weight.fill_(value)
            rows, counts = mixer.prepare(cache, samples, [0] * 20, 0, step, 5)
            self.assertTrue(adapter.training)
            self.assertEqual(sum(r == target_row for r in rows), 14)
            self.assertEqual(sum(r['ids'] == [1, 2, value, 3] for r in rows), 6)
            self.assertEqual(counts["draft_tokens"], 12)
        self.assertEqual(target_row["ids"], [1, 2, 9])
        self.assertEqual(target.decode_runner.call_count, 1)
        cache.store.assert_not_called()
