import contextlib
import tempfile
import unittest
from copy import deepcopy
from random import Random
from unittest.mock import Mock, patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache

from qwen_adapter.config import load_config, require_reference_config
from qwen_adapter.data import collate
from qwen_adapter.decode import DecodeStats, greedy, speculative_decode
from qwen_adapter.evaluate import evaluate
from qwen_adapter.loss import compress, distill, mismatch_weights, objective, simulated_rounds, windows
from qwen_adapter.model import Qwen, causal_mask, make_adapter
from qwen_adapter.offline import features
from train import prune_checkpoints, restore_checkpoint, save_checkpoint


def toy():
    cfg = load_config("configs/adapter_mlp.yaml")
    cfg["model"]["exit_layer"] = 2
    cfg["adapter"]["bottleneck_dim"] = 16
    cfg["training"]["offline_top_k"] = 8
    config = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         eos_token_id=31, pad_token_id=0, bos_token_id=30)
    config._attn_implementation = "sdpa"
    torch.manual_seed(762)
    return cfg, Qwen(Qwen3ForCausalLM(config), 2)


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.cfg, self.model = toy()
        self.device = torch.device("cpu")
        self.rows = [dict(ids=[10, 11, 12, 8, 31], prompt_length=2),
                     dict(ids=[10, 1, 9], prompt_length=2)]

    def test_first_mismatches_per_window(self):
        valid = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)
        matches = torch.tensor([[1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 0, 0]], dtype=torch.bool)
        weights = torch.arange(1, 10).float() / 45
        self.assertIs(mismatch_weights(weights, valid, matches, 0, 5), weights)
        torch.testing.assert_close(mismatch_weights(weights, valid, valid, 3, 5), weights)
        for count, boosted in ((1, [1, 6]), (3, [1, 2, 4, 6, 8])):
            expected = weights.clone()
            expected[boosted] *= 5
            actual = mismatch_weights(weights, valid, matches, count, 5)
            torch.testing.assert_close(actual, expected / expected.sum())

    def test_mismatch_weighting_only_changes_token_losses(self):
        draft = torch.tensor([[[2., 0.], [0., 2.], [2., 0.]]], requires_grad=True)
        target = torch.tensor([[[2., 0.], [2., 0.], [2., 0.]]])
        idx = torch.arange(3).view(1, 3)
        valid = torch.ones_like(idx, dtype=torch.bool)
        cfg = dict(self.cfg["loss"], position_weight_strategy="uniform", hidden_weight=1., acceptance_weight=1.)
        model = Mock(project=lambda x: x)
        _, base = objective(model, draft, target, idx, valid, cfg, 2)
        loss, boosted = objective(model, draft, target, idx, valid, dict(cfg, upweight_first_mismatches=3), 2)
        for field in ("kd_loss", "ce_loss"):
            self.assertGreater(boosted[field], base[field])
        for field in ("acceptance_loss", "hidden_loss", "teacher_forced_accepted_length"):
            torch.testing.assert_close(boosted[field], base[field])
        loss.backward()
        self.assertTrue(torch.isfinite(draft.grad).all())

    def test_rollout_window_sampling_uses_committed_round_starts(self):
        target = [2] * 10
        draft = [2, 2, 1, 1, 2, 2, 2, 2, 2, 1]
        answer = target.copy()
        self.assertEqual(simulated_rounds(draft, target, answer, 3), [(0, 2), (3, 0), (4, 3), (8, 1)])
        answer[5] = 3
        self.assertEqual(simulated_rounds(draft, target, answer, 3), [(0, 2), (3, 0)])

        rows = [dict(ids=[1] + target, prompt_length=1)]
        uniform, _ = windows(rows, 11, 3, 4, Random(0), "cpu")
        selected, _ = windows(rows, 11, 3, 4, Random(0), "cpu",
                              rollout=[[(0, 2), (3, 0), (4, 3), (8, 1)]], rollout_rng=Random(0))
        starts = selected[:, 0].tolist()
        self.assertEqual(starts[:2], uniform[:2, 0].tolist())
        self.assertTrue(set(starts[2:]) <= {0, 3, 4, 8})
        self.assertTrue(set(starts[2:]) & {0, 3, 8})
        self.assertEqual(len(set(starts)), 4)

    def test_adapter_windows_only_read_history_before_each_cut(self):
        self.cfg["adapter"].update(type="transformer", num_layers=2)
        adapter = make_adapter(self.cfg, self.model.target.config, self.device)
        with torch.no_grad():
            for layer in adapter.layers:
                (layer.out if hasattr(layer, "out") else layer.up).weight.normal_(std=.1)
        history = torch.randn(2, 8, 32, requires_grad=True)
        windows_in = torch.randn(4, 3, 32, requires_grad=True)
        cuts = [(0, 0), (0, 3), (0, 4), (1, 5)]
        anchors = torch.tensor([row * 8 + start for row, start in cuts])
        out = adapter(windows_in, teacher_history=history, anchors=anchors)
        for i, (row, cut) in enumerate(cuts):
            seq = torch.cat([history[row, :cut], windows_in[i]])
            torch.testing.assert_close(out[i], adapter(seq[None])[0, cut:])
        out[1, 1].sum().backward()
        self.assertGreater(history.grad[0, :3].abs().sum().item(), 0)
        self.assertFalse(history.grad[0, 3:].any() or history.grad[1].any())
        self.assertFalse(windows_in.grad[1, 2:].any() or windows_in.grad[2:].any())

    def test_original_logit_and_hidden_parity(self):
        ids, mask, pos, _ = collate(self.rows, 0, self.device)
        shallow, final = self.model.teacher(ids, mask, pos)
        causal = causal_mask(mask, ids.shape[1])
        raw = self.model.shallow(ids, causal, pos)
        torch.testing.assert_close(raw, shallow)
        torch.testing.assert_close(self.model.deep(raw, causal, pos), final)
        expected = self.model.target(ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        torch.testing.assert_close(self.model.project(final), expected)

    def test_loss_mask_and_adapter_updates(self):
        ids, mask, pos, loss_mask = collate(self.rows, 0, self.device)
        indices, valid = windows(self.rows, ids.shape[1], 15, 4, Random(3), self.device)
        sampled = indices[valid]
        shifted = torch.zeros_like(loss_mask)
        shifted[:, :-1] = loss_mask[:, 1:]
        self.assertTrue(shifted.flatten()[sampled].all())
        self.assertIn(1, sampled.tolist())
        shallow, final = self.model.teacher(ids, mask, pos)
        for kind, depth in (("mlp", 1), ("attention", 1), ("transformer", 2)):
            cfg = deepcopy(self.cfg)
            cfg["adapter"].update(type=kind, num_layers=depth)
            adapter = make_adapter(cfg, self.model.target.config, self.device)
            adapted = adapter(shallow.float(), mask)
            torch.testing.assert_close(adapted, shallow)
            loss, _ = objective(self.model, adapted, final, indices, valid, cfg["loss"], 4)
            parameter = list(adapter.parameters())[-1]
            before = parameter.detach().clone()
            optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.01)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(float(parameter.grad.abs().sum()), 0)
            optimizer.step()
            self.assertFalse(torch.equal(before, parameter))
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in self.model.target.parameters()))

    def test_offline_supervision(self):
        batch = collate(self.rows, 0, self.device)
        ids, mask, pos, loss_mask = batch
        record = features(self.model, *batch, self.cfg)
        shallow, final = self.model.teacher(ids, mask, pos)
        for key, expected in (("shallow", shallow), ("final", final), ("attention_mask", mask),
                              ("loss_mask", loss_mask), ("position_ids", pos)):
            torch.testing.assert_close(record[key], expected)
        logits = self.model.project(final.flatten(0, 1))
        draft = self.model.project(shallow.flatten(0, 1))
        joint = tuple(record[name].flatten(0, 1) for name in ("top_indices", "top_log_probs", "top1"))
        online = distill(draft, 1, p_logits=logits)
        cached = distill(draft, 1, compressed=joint)
        self.assertTrue(torch.all(cached[0] <= online[0] + 1e-6))
        torch.testing.assert_close(cached[1], online[1])
        torch.testing.assert_close(cached[2], online[2])
        _, buckets, _ = compress(logits, 8, 1.0)
        torch.testing.assert_close(buckets.exp().sum(-1), torch.ones(len(buckets)))

    def test_extended_proposals(self):
        cfg = load_config("configs/transformer_mixed_vllm.yaml")
        require_reference_config(cfg)
        block = cfg["speculative"]["num_speculative_tokens"]
        self.assertEqual(block, 30)
        self.assertEqual(cfg["model"]["exit_layer"], 15)
        stats = DecodeStats(block)
        draft = [2] * block
        self.assertEqual(stats.observe(draft, draft + [5], 31, {31}), (30, draft + [5]))
        self.assertEqual(stats.observe(draft, draft[:-1] + [7, 8], 31, {31}), (29, draft[:-1] + [7]))
        self.assertEqual(stats.observe(draft, draft + [5], 30, {31}), (30, draft))
        self.assertEqual(stats.observe([2, 31], [2, 31, 7], 31, {31}), (2, [2, 31]))
        metrics = stats.metrics()
        self.assertEqual(metrics["first_rejection_histogram"][29], 1)
        self.assertEqual(metrics["acceptance_histogram"][30], 2)
        self.assertEqual(metrics["bonus_tokens"], 1)
        self.assertEqual(metrics["correction_tokens"], 1)
        with self.assertRaises(ValueError):
            stats.merge(DecodeStats(15))

    def test_rejection_and_reward_stats(self):
        stats = DecodeStats(15)
        self.assertEqual(stats.observe([1, 2, 3], [1, 7, 3, 8], 5, {31}), (1, [1, 7]))
        self.assertEqual(stats.observe([1, 2], [1, 2, 5], 5, {31}), (2, [1, 2, 5]))
        self.assertEqual(stats.observe([31], [31, 5], 5, {31}), (1, [31]))
        self.assertEqual(stats.observe([1, 2], [1, 2, 5], 2, {31}), (2, [1, 2]))
        m = stats.metrics()
        self.assertEqual(m["avg_accepted_length"], 1.5)
        self.assertEqual(m["first_rejection_histogram"][1], 1)
        self.assertEqual(m["avg_committed_length"], 2)
        self.assertEqual(m["bonus_tokens"], 1)
        self.assertEqual(m["eos_short_blocks"], 1)
        self.assertEqual(m["limit_short_blocks"], 1)

    def test_checkpoint_resumes_optimizer_scheduler_and_rng(self):
        adapter = make_adapter(self.cfg, self.model.target.config, self.device)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        rng = Random(14)
        adapter(torch.randn(1, 3, 32)).square().sum().backward()
        optimizer.step()
        scheduler.step()
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            path = save_checkpoint("resume-test", 1, adapter, optimizer, scheduler,
                                   self.cfg, rng, self.device, 1, 0, -1)
            next_anchor, next_torch = rng.random(), torch.rand(1)
            replica = make_adapter(self.cfg, self.model.target.config, self.device)
            other_optimizer = torch.optim.AdamW(replica.parameters(), lr=0.01)
            other_scheduler = torch.optim.lr_scheduler.StepLR(other_optimizer, step_size=1, gamma=0.5)
            state = restore_checkpoint(path, replica, other_optimizer, other_scheduler, rng, 0, self.device)
            self.assertEqual(state["step"], 1)
            self.assertEqual(other_scheduler.state_dict(), scheduler.state_dict())
            self.assertEqual(other_optimizer.param_groups[0]["lr"], optimizer.param_groups[0]["lr"])
            self.assertEqual(rng.random(), next_anchor)
            torch.testing.assert_close(torch.rand(1), next_torch)
            for original, restored in zip(adapter.parameters(), replica.parameters()):
                torch.testing.assert_close(original, restored)
                torch.testing.assert_close(optimizer.state[original]["exp_avg"],
                                           other_optimizer.state[restored]["exp_avg"])
            restore_checkpoint(path, replica, other_optimizer, other_scheduler, rng, 1, self.device)
            self.assertEqual(rng.random(), Random(self.cfg["data"]["seed"] + 2).random())
            for original, restored in zip(adapter.parameters(), replica.parameters()):
                torch.testing.assert_close(original, restored)

    def test_checkpoint_retention_preserves_best_and_recent(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for step in range(1, 7):
                (root / f"step-{step:06}").mkdir()
            (root / "best.json").write_text('{"checkpoint": "checkpoints/example/step-000001"}')
            prune_checkpoints(root, 3)
            remaining = {p.name for p in root.iterdir() if p.is_dir()}
            self.assertEqual(remaining, {"step-000001", "step-000004", "step-000005", "step-000006"})

    def test_attention_cache_replays_after_rollback(self):
        for kind in ("attention", "transformer", "cats"):
            cfg = deepcopy(self.cfg)
            cfg["adapter"].update(type=kind, num_layers=1)
            adapter = make_adapter(cfg, self.model.target.config, self.device).eval()
            hidden = torch.randn(2, 5, 32)
            with torch.no_grad():
                for layer in adapter.layers:
                    if hasattr(layer, "out"):
                        layer.out.weight.normal_(std=0.05)
                cache = DynamicCache()
                mask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]], dtype=torch.bool)
                expected = adapter(hidden, mask)
                adapter(hidden[:, :3], mask[:, :3], cache)
                trailing = adapter(hidden[:, 3:], mask, cache)
                torch.testing.assert_close(trailing, expected[:, 3:])
                cache.crop(-2)
                hidden[:, 3:] = torch.randn_like(hidden[:, 3:])
                corrected = adapter(hidden[:, 3:], mask, cache)
                torch.testing.assert_close(corrected, adapter(hidden, mask)[:, 3:])

    def test_cats_trains_its_output_norm_with_the_frozen_head(self):
        self.cfg["adapter"].update(type="cats", heads=4)
        adapter = make_adapter(self.cfg, self.model.target.config, self.device)
        self.assertEqual(sum(p.numel() for p in adapter.parameters()), 4 * 32**2 + 2 * 32)
        ids, mask, positions, _ = collate(self.rows, 0, self.device)
        shallow, final, normalized = self.model.teacher(ids, mask, positions, normalized=True)
        indices, valid = windows(self.rows, ids.shape[1], 15, 4, Random(3), self.device)
        draft_norm, draft_raw = adapter(shallow.float(), mask, position_ids=positions, return_raw=True)
        loss, _ = objective(self.model, draft_raw, final, indices, valid, self.cfg["loss"], 4,
                            normalized=normalized, normalized_draft=draft_norm)
        loss.backward()
        self.assertGreater(adapter.output_norm.weight.grad.norm().item(), 0)
        self.assertIsNone(self.model.target.lm_head.weight.grad)

    def test_cats_ffn_uses_only_distillation_and_cross_entropy(self):
        self.cfg["adapter"].update(type="cats", heads=4, ffn_intermediate_size=16)
        self.cfg["loss"].update(hidden_weight=0.0, acceptance_weight=0.0)
        adapter = make_adapter(self.cfg, self.model.target.config, self.device)
        self.assertEqual(sum(p.numel() for p in adapter.parameters()), 4 * 32**2 + 3 * 32 * 16 + 3 * 32)
        ids, mask, positions, _ = collate(self.rows, 0, self.device)
        shallow, final, normalized = self.model.teacher(ids, mask, positions, normalized=True)
        indices, valid = windows(self.rows, ids.shape[1], 15, 4, Random(3), self.device)
        draft_norm, draft_raw = adapter(shallow.float(), mask, position_ids=positions, return_raw=True)
        torch.testing.assert_close(draft_raw, shallow)
        loss, metrics = objective(self.model, draft_raw, final, indices, valid, self.cfg["loss"], 4,
                                  normalized=normalized, normalized_draft=draft_norm)
        torch.testing.assert_close(loss.detach(), metrics["kd_loss"] + metrics["ce_loss"])
        self.assertEqual(metrics["hidden_loss"].item(), 0)
        self.assertEqual(metrics["acceptance_loss"].item(), 0)
        loss.backward()
        self.assertGreater(adapter.layers[1].down.weight.grad.norm().item(), 0)
        self.assertIsNone(self.model.target.lm_head.weight.grad)

        with torch.no_grad():
            adapter.layers[0].out.weight.normal_(std=0.05)
            adapter.layers[1].down.weight.normal_(std=0.05)
            cache = DynamicCache()
            adapter(shallow[:, :2], mask[:, :2], cache)
            trailing = adapter(shallow[:, 2:], mask, cache)
            torch.testing.assert_close(trailing[mask[:, 2:]], adapter(shallow, mask)[:, 2:][mask[:, 2:]])

    def test_two_layer_cats_uses_half_width_and_separate_attention_caches(self):
        self.cfg["adapter"].update(type="cats", num_layers=2, attention_width=16, heads=2,
                                   ffn_intermediate_size=8)
        adapter = make_adapter(self.cfg, self.model.target.config, self.device).eval()
        self.assertEqual(sum(p.numel() for p in adapter.parameters()), 2 * (4 * 32 * 16 + 3 * 32 * 8 + 2 * 32) + 32)
        mask = torch.ones(2, 5, dtype=torch.bool)
        hidden = torch.randn(2, 5, 32)
        with torch.no_grad():
            for attention, ffn in zip(adapter.layers[::2], adapter.layers[1::2], strict=True):
                attention.out.weight.normal_(std=0.05)
                ffn.down.weight.normal_(std=0.05)
            expected = adapter(hidden, mask)
            cache = DynamicCache()
            adapter(hidden[:, :4], mask[:, :4], cache)
            cache.crop(-2)
            trailing = adapter(hidden[:, 2:], mask, cache)
            self.assertEqual(len(cache.layers), 2)
            for layer in cache.layers:
                self.assertEqual(layer.keys.shape, (2, 2, 5, 8))
            torch.testing.assert_close(trailing, expected[:, 2:])

    def test_standalone_accuracies_use_outputs_separate_from_speculation(self):
        spec = dict(self.cfg["speculative"], max_new_tokens=128, draft_only_max_new_tokens=2048,
                    target_only_max_new_tokens=2048, eval_batch_size=2)
        qwen = Mock()
        draft = qwen.decode_runner.return_value
        draft.generate_draft.return_value = [[1] * 128 + [7], [5]]
        tok = Mock()
        tok.batch_decode.side_effect = lambda outputs, skip_special_tokens: [f"#### {row[-1]}" for row in outputs]
        rows = [dict(index=0, ids=[10], answer="#### 7"), dict(index=1, ids=[11], answer="#### 5")]
        checked = ([[7], [5]], DecodeStats(spec["num_speculative_tokens"]))
        with patch("qwen_adapter.evaluate.speculative_decode", return_value=checked) as speculative:
            result = evaluate(qwen, None, rows, tok, spec, compare_greedy=False, evaluate_draft_only=True,
                              target_reference={0: [1] * 128 + [7], 1: [3]})
        speculative.assert_called_once()
        self.assertEqual(speculative.call_args.args[3]["max_new_tokens"], 128)
        draft.generate_draft.assert_called_once_with([[10], [11]])
        self.assertEqual(qwen.decode_runner.call_args.args[2]["max_new_tokens"], 2048)
        self.assertEqual(result["draft_only_gsm8k_accuracy"], 1.0)
        self.assertEqual(result["draft_only_max_new_tokens"], 2048)
        self.assertEqual(result["target_only_gsm8k_accuracy"], 0.5)
        self.assertEqual(result["target_only_max_new_tokens"], 2048)

    def test_graph_kl_handles_a_fully_accepted_short_final_block(self):
        spec = dict(self.cfg["speculative"], max_new_tokens=2, num_speculative_tokens=3)
        runner = Mock()
        captured = runner.prefill.return_value
        captured.nbytes.return_value = 0
        proposals = torch.tensor([[4, 5, 6]])
        eligible = torch.tensor([[True, True, False]])
        target = torch.tensor([[4, 5, 7, 8]])
        logits = torch.nn.functional.one_hot(target, 32).float()
        captured.replay.side_effect = [
            (proposals, eligible, None, None, logits[:, 0], logits[:, 1], logits[:, 2]),
            (logits, target),
        ]
        output, stats = speculative_decode(self.model, None, [[10]], spec, runner=runner)
        self.assertEqual(output, [[4, 5]])
        self.assertEqual(stats.kl_tokens, 2)
        self.assertEqual(stats.bonuses, 0)
        self.assertEqual(stats.accepted[2], 1)

    def test_shared_cache_and_two_greedy_paths(self):
        spec = dict(self.cfg["speculative"], max_new_tokens=19)
        prompts = [[10, 11, 12], [4], [7, 2]]
        reference, _ = greedy(self.model, prompts, 19)
        self.cfg["adapter"].update(type="transformer", num_layers=2)
        adapter = make_adapter(self.cfg, self.model.target.config, self.device).eval()
        with torch.no_grad():
            torch.nn.init.normal_(adapter.layers[0].out.weight, std=0.01)
        for shared in (True, False):
            tokens, stats = speculative_decode(self.model, adapter, prompts, spec, shared=shared)
            self.assertEqual(tokens, reference)
            self.assertGreater(stats.steps, 0)
        cache = DynamicCache()
        mask = torch.ones(1, 3, dtype=torch.bool)
        ids = torch.tensor([[2, 3, 4]])
        pos = torch.tensor([[0, 1, 2]])
        state = self.model.shallow(ids, causal_mask(mask, 3), pos, cache)
        self.assertEqual(cache.get_seq_length(0), 3)
        self.assertEqual(cache.get_seq_length(2), 0)
        self.model.deep(state, causal_mask(mask, 3), pos, cache)
        self.assertEqual(cache.get_seq_length(2), 3)
        cache.crop(-2)
        self.assertEqual(cache.get_seq_length(0), 1)
        self.assertEqual(cache.get_seq_length(2), 1)


if __name__ == "__main__":
    unittest.main()
