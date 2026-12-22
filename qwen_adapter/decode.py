import time
from dataclasses import dataclass, field

import torch
from transformers.cache_utils import DynamicCache

from qwen_adapter.model import causal_mask


@dataclass
class DecodeStats:
    block: int
    accepted: list = field(init=False)
    rejected: list = field(init=False)
    possible: list = field(init=False)
    matches: list = field(init=False)
    prefix: list = field(init=False)
    steps: int = 0
    corrections: int = 0
    bonuses: int = 0
    committed: int = 0
    eos_short: int = 0
    limit_short: int = 0
    kv_bytes: int = 0
    draft_seconds: float = 0.0
    verify_seconds: float = 0.0
    seconds: float = 0.0
    kl_sum: float = 0.0
    kl_tokens: int = 0

    def __post_init__(self):
        self.accepted = [0] * (self.block + 1)
        self.rejected = [0] * self.block
        self.possible = [0] * self.block
        self.matches = [0] * self.block
        self.prefix = [0] * self.block

    def observe(self, proposed, target, remaining, eos):
        accepted = 0
        first_rejected = None
        for index, (draft, expected) in enumerate(zip(proposed, target)):
            self.possible[index] += 1
            self.matches[index] += draft == expected
            if first_rejected is None:
                if draft == expected:
                    accepted += 1
                    self.prefix[index] += 1
                else:
                    first_rejected = index
                    self.rejected[index] += 1
        commit = proposed[:accepted]
        if len(proposed) < self.block:
            self.eos_short += bool(proposed and proposed[-1] in eos and len(proposed) < remaining)
            self.limit_short += len(proposed) == remaining
        if len(commit) < remaining and (not commit or commit[-1] not in eos):
            commit.append(target[accepted])
            self.corrections += first_rejected is not None
            self.bonuses += first_rejected is None
        self.steps += 1
        self.accepted[accepted] += 1
        self.committed += len(commit)
        return accepted, commit

    def merge(self, other):
        if self.block != other.block:
            raise ValueError("Cannot merge speculative statistics from different proposal lengths")
        for key, value in vars(other).items():
            if key == "block":
                continue
            previous = getattr(self, key)
            if isinstance(value, list):
                value = [x + y for x, y in zip(previous, value)]
            elif key == "kv_bytes":
                value = max(previous, value)
            else:
                value += previous
            setattr(self, key, value)

    def metrics(self):
        def div(a, b):
            return a / b if b else 0.0
        accepted = sum(i * count for i, count in enumerate(self.accepted))
        return dict(num_speculative_tokens=self.block, avg_accepted_length=div(accepted, self.steps),
                    avg_committed_length=div(self.committed, self.steps),
                    acceptance_rate=div(accepted, sum(self.possible)),
                    first_token_acceptance_rate=div(self.prefix[0], self.steps),
                    full_block_acceptance_rate=div(self.accepted[-1], self.possible[-1]),
                    top1_agreement=div(sum(self.matches), sum(self.possible)),
                    kl_target_to_draft=div(self.kl_sum, self.kl_tokens) if self.kl_tokens else None,
                    per_position_match_rate=[div(a, b) for a, b in zip(self.matches, self.possible)],
                    per_position_prefix_rate=[div(a, b) for a, b in zip(self.prefix, self.possible)],
                    position_proposal_counts=self.possible, first_rejection_histogram=self.rejected,
                    acceptance_histogram=self.accepted, speculative_rounds=self.steps,
                    accepted_tokens=accepted, proposed_tokens=sum(self.possible),
                    committed_tokens=self.committed, correction_tokens=self.corrections,
                    bonus_tokens=self.bonuses, eos_short_blocks=self.eos_short,
                    limit_short_blocks=self.limit_short, kv_peak_bytes=self.kv_bytes,
                    draft_seconds=self.draft_seconds, target_verification_seconds=self.verify_seconds,
                    decode_seconds=self.seconds, tokens_per_second=div(self.committed, self.seconds))


def left_pad(prompts, pad, device):
    width = max(len(row) for row in prompts)
    ids = torch.tensor([[pad] * (width - len(row)) + row for row in prompts], device=device)
    mask = torch.tensor([[False] * (width - len(row)) + [True] * len(row) for row in prompts],
                        device=device)
    return ids, mask


def positions(valid, count):
    return (valid.long().cumsum(1)[:, -count:] - 1).clamp_min_(0)


def cache_size(caches):
    # A cropped view can still own the full pre-crop allocation.
    seen = {}
    for cache in caches:
        if cache is None:
            continue
        for layer in cache.layers:
            for tensor in (layer.keys, layer.values):
                if tensor is not None:
                    storage = tensor.untyped_storage()
                    seen[storage.data_ptr()] = storage.nbytes()
    return sum(seen.values())


class DeviceTimes:
    def __init__(self, device):
        self.device = device
        self.cuda = device.type == "cuda"
        self.events = {"draft": [], "verify": []}

    def mark(self):
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter()

    def record(self, key, first, last):
        self.events[key].append((first, last))

    def seconds(self, key):
        if self.cuda:
            return sum(a.elapsed_time(b) for a, b in self.events[key]) / 1000
        return sum(b - a for a, b in self.events[key])


@torch.inference_mode()
def speculative_decode(qwen, adapter, prompts, spec, *, shared=True, measure_kl=True, runner=None):
    device = qwen.target.device
    dtype = qwen.target.dtype
    generation = qwen.target.generation_config
    eos = generation.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    pad = generation.pad_token_id
    block, maximum = spec["num_speculative_tokens"], spec["max_new_tokens"]
    project_draft = qwen.project_normalized if adapter is not None and adapter.kind == "cats" else qwen.project
    ids, prompt_valid = left_pad(prompts, pad, device)
    valid, pending = prompt_valid[:, :-1], ids[:, -1:]
    if runner is None and hasattr(qwen, "decode_runner"):
        runner = qwen.decode_runner(adapter, ids.shape[1], spec, shared, measure_kl)
    shallow_cache = DynamicCache() if runner is None else None
    target_cache = shallow_cache if shared else DynamicCache() if runner is None else None
    adapter_cache = DynamicCache() if runner is None and adapter is not None and adapter.kind != "mlp" else None
    generated = [[] for _ in prompts]
    stats = DecodeStats(block)
    timers = DeviceTimes(device)
    start = time.perf_counter()
    remaining = [maximum] * len(prompts)

    if runner is not None:
        captured = runner.prefill(prompts)
    elif valid.shape[1]:
        prefix = ids[:, :-1]
        pos = positions(valid, prefix.shape[1])
        mask = causal_mask(valid, prefix.shape[1])
        raw = qwen.shallow(prefix, mask, pos, shallow_cache)
        if adapter_cache is not None:
            adapter(raw.float(), valid, adapter_cache)
        if shared:
            qwen.deep(raw, mask, pos, target_cache)
        else:
            qwen.target.model(prefix, attention_mask={"full_attention": mask}, position_ids=pos,
                              past_key_values=target_cache, use_cache=True)

    kl_total = torch.zeros((), device=device)
    kl_count = torch.zeros((), device=device, dtype=torch.long)
    eos_ids = torch.tensor(sorted(eos), device=device)
    while any(remaining):
        room = torch.tensor(remaining, device=device)
        active = room > 0
        draft_start = timers.mark()
        length = min(block, max(remaining))
        if runner is not None:
            captured.start_round(pending, room)
            proposed, eligible, verify_inputs, slots, *distributions = captured.replay(captured.draft_graph)
            draft_end = timers.mark()
            target_logits, target_ids = captured.replay(captured.verify_graph, verify_inputs, slots)
            proposed, eligible = proposed[:, :length], eligible[:, :length]
            target_logits, target_ids = target_logits[:, :length + 1], target_ids[:, :length + 1]
            distributions = distributions[:length]
            used_kv = captured.nbytes()
        else:
            draft_valid = active
            source = pending
            proposals, states, distributions, candidate_masks = [], [], [], []
            new_masks = [active[:, None]]
            for index in range(length):
                context = torch.cat((valid, *new_masks), dim=1)
                raw = qwen.shallow(source, causal_mask(context, 1), positions(context, 1), shallow_cache)
                if shared:
                    states.append(raw)
                projected = raw if adapter is None else adapter(raw.float(), context, adapter_cache).to(dtype)
                logits = project_draft(projected)[:, -1, :]
                source = logits.argmax(-1, keepdim=True)
                proposals.append(source)
                if measure_kl:
                    distributions.append(logits)
                draft_valid = draft_valid & (room > index)
                candidate_masks.append(draft_valid)
                new_masks.append(draft_valid[:, None])
                draft_valid = draft_valid & ~torch.isin(source[:, 0], eos_ids)
            context = torch.cat((valid, *new_masks), dim=1)
            # Consume the last proposal for its KV and bonus logits.
            tail = qwen.shallow(source, causal_mask(context, 1), positions(context, 1), shallow_cache)
            if adapter_cache is not None:
                adapter(tail.float(), context, adapter_cache)
            draft_end = timers.mark()
            proposed = torch.cat(proposals, dim=1)
            target_pos = positions(context, length + 1)
            target_mask = causal_mask(context, length + 1)
            if shared:
                deep = qwen.deep(torch.cat((*states, tail), dim=1), target_mask, target_pos, target_cache)
                target_logits = qwen.project(deep)
            else:
                target_logits = qwen.target(
                    torch.cat((pending, proposed), dim=1), attention_mask={"full_attention": target_mask},
                    position_ids=target_pos, past_key_values=target_cache, use_cache=True,
                ).logits
            target_ids = target_logits.argmax(-1)
            eligible = torch.stack(candidate_masks, dim=1)
            used_kv = cache_size((shallow_cache, None if shared else target_cache, adapter_cache))
        timers.record("draft", draft_start, draft_end)
        timers.record("verify", draft_end, timers.mark())
        stats.kv_bytes = max(stats.kv_bytes, used_kv)
        rows = torch.cat((eligible.long().sum(1, keepdim=True), proposed, target_ids), dim=1).tolist()
        cache_additions, next_input = [], []
        for i, row in enumerate(rows):
            if remaining[i]:
                count = row[0]
                draft, target = row[1:1 + count], row[1 + length:]
                accepted, commit = stats.observe(draft, target, remaining[i], eos)
                generated[i].extend(commit)
                remaining[i] = 0 if commit[-1] in eos else remaining[i] - len(commit)
                # Keep the previous pending token and every accepted proposal. A new
                # correction or bonus becomes the pending input for the next round.
                cache_additions.append(1 + accepted)
                next_input.append(commit[-1])
            else:
                cache_additions.append(0)
                next_input.append(pad)
        keep = max(cache_additions)
        if measure_kl:
            # Include same-context comparisons through the first reject only.
            agreed = target_ids[:, :-1].eq(proposed) & eligible
            same_context = torch.cat((active[:, None], agreed[:, :-1].cumprod(dim=1).bool()), dim=1)
            for index, draft_logits in enumerate(distributions[:keep]):
                p = target_logits[:, index, :].float().log_softmax(-1)
                q = draft_logits.float().log_softmax(-1)
                include = eligible[:, index] & same_context[:, index]
                kl_total += ((p.exp() * (p - q)).sum(-1) * include).sum()
                kl_count += include.sum()
        additions = torch.tensor(cache_additions, device=device)
        if runner is not None:
            captured.advance(additions)
        else:
            new_valid = torch.arange(keep, device=device) < additions[:, None]
            valid = torch.cat((valid, new_valid), dim=1)
            shallow_cache.crop(keep - length - 1)
            if not shared:
                target_cache.crop(keep - length - 1)
            if adapter_cache is not None:
                adapter_cache.crop(keep - length - 1)
        pending = torch.tensor(next_input, device=device)[:, None]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    stats.seconds = time.perf_counter() - start
    stats.draft_seconds = timers.seconds("draft")
    stats.verify_seconds = timers.seconds("verify")
    stats.kl_sum, stats.kl_tokens = kl_total.item(), kl_count.item()
    return generated, stats


@torch.inference_mode()
def greedy(qwen, prompts, maximum):
    from transformers import GenerationConfig

    cfg = qwen.target.generation_config
    device = qwen.target.device
    ids, valid = left_pad(prompts, cfg.pad_token_id, device)
    options = GenerationConfig(
        max_new_tokens=maximum, do_sample=False, pad_token_id=cfg.pad_token_id,
        eos_token_id=cfg.eos_token_id, use_cache=True,
    )
    start = time.perf_counter()
    output = qwen.target.generate(ids, attention_mask=valid.long(), generation_config=options)
    suffix = output[:, ids.shape[1]:].tolist()
    elapsed = time.perf_counter() - start
    eos = set(cfg.eos_token_id if isinstance(cfg.eos_token_id, list) else [cfg.eos_token_id])
    return [row[:next((i + 1 for i, token in enumerate(row) if token in eos), len(row))]
            for row in suffix], elapsed
