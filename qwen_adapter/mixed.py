"""Sample current Draft trajectories in memory, leaving the frozen Target cache intact."""
import random
from fractions import Fraction

import torch


def draft_slots(fraction, seed, rank, first_step, steps, per_rank):
    """Round cumulative local quotas so restarting does not reset the mixing ratio."""
    ratio = Fraction(str(fraction))
    if not 0 < ratio < 1:
        raise ValueError("draft_fraction must be between 0 and 1")
    slots = []
    for i in range(steps):
        step = first_step + i
        count = int((step + 1) * per_rank * ratio) - int(step * per_rank * ratio)
        rng = random.Random(f"draft/{seed}/{rank}/{step}")
        slots.extend(i * per_rank + j for j in rng.sample(range(per_rank), count))
    return slots


class MixedResponses:
    def __init__(self, cfg, samples, target, adapter):
        settings = cfg["data"]["generate_responses"]
        self.fraction = settings["draft_fraction"]
        self.seed = cfg["data"]["seed"]
        self.batch = settings["draft_batch_size"]
        self.target = target
        self.adapter = adapter
        self.max_prompt = max(sample["prompt_length"] for sample in samples)
        self.maximum = settings["max_new_tokens"]
        if self.batch < 1 or self.max_prompt + self.maximum > cfg["data"]["max_seq_length"]:
            raise ValueError("Draft batch must be positive and prompt + generation must fit the context")
        self.spec = dict(cfg["speculative"], max_new_tokens=self.maximum)
        self.runner = None

    @torch.inference_mode()
    def generate(self, prompts):
        if self.runner is None:
            self.runner = self.target.decode_runner(self.adapter, self.max_prompt, self.spec,
                                                    False, False, draft_only=True)
        was_training = self.adapter.training
        self.adapter.eval()
        try:
            for i in range(0, len(prompts), self.batch):
                chunk = prompts[i:i + self.batch]
                # One graph shape, including the short final group of the epoch.
                padded = chunk + [chunk[-1]] * (self.batch - len(chunk))
                yield from self.runner.generate_draft(padded)[:len(chunk)]
        finally:
            self.adapter.train(was_training)

    def prepare(self, cache, samples, pending, rank, step, steps):
        if len(pending) % steps:
            raise ValueError("Incomplete local optimizer step")
        slots = draft_slots(self.fraction, self.seed, rank, step, steps, len(pending) // steps)
        chosen = set(slots)
        selected = [idx for i, idx in enumerate(pending) if i not in chosen]
        teacher = cache.prepare(samples, selected, None)
        # Padding at the end of an epoch can repeat a prompt. Track each occurrence.
        rows = [None if i in chosen else teacher[idx] for i, idx in enumerate(pending)]
        prompts = [samples[pending[i]]["ids"] for i in slots]
        tokens = capped = 0
        for i, prompt, answer in zip(slots, prompts, self.generate(prompts), strict=True):
            if not 0 < len(answer) <= self.maximum:
                raise ValueError("Invalid Draft continuation length")
            rows[i] = dict(ids=prompt + answer, prompt_length=len(prompt))
            tokens += len(answer)
            capped += int(len(answer) == self.maximum)
        return rows, dict(draft_samples=len(slots), target_samples=len(selected),
                          draft_tokens=tokens, draft_at_limit=capped)
