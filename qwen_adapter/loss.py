import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def windows(rows, width, block, anchors, rng, device, *, rollout=None, rollout_rng=None):
    indices, valid = [], []
    for i, row in enumerate(rows):
        # Position j predicts token j+1. Include the last prompt token.
        start, last = row["prompt_length"] - 1, len(row["ids"]) - 2
        count = min(anchors, last - start + 1)
        selected = rng.sample(range(start, last + 1), count)
        if rollout is not None and count > 1:
            kept = selected[:(count + 1) // 2]
            rounds = {start + offset: accepted for offset, accepted in rollout[i] if start + offset not in kept}
            hard = [position for position, accepted in rounds.items() if accepted <= 2]
            if hard:
                position = rollout_rng.choice(hard)
                kept.append(position)
                del rounds[position]
            kept += rollout_rng.sample(list(rounds), min(len(rounds), count - len(kept)))
            kept += [position for position in selected if position not in kept][:count - len(kept)]
            selected = kept
        for anchor in selected:
            indices.append([i * width + min(anchor + j, last) for j in range(block)])
            valid.append([anchor + j <= last for j in range(block)])
    return torch.tensor(indices, device=device), torch.tensor(valid, device=device)


def simulated_rounds(draft, target, answer, block):
    # Only the common Target prefix can be reconstructed from its cached answer.
    limit = next((i for i, (a, t) in enumerate(zip(answer, target, strict=True)) if a != t), len(answer))
    rounds = []
    start = 0
    while start < limit:
        attempts = min(block, len(answer) - start)
        end = min(start + attempts, limit)
        accepted = 0
        while start + accepted < end and draft[start + accepted] == target[start + accepted]:
            accepted += 1
        if accepted == end - start and end < start + attempts:
            break
        rounds.append((start, accepted))
        start += accepted + 1
    return rounds


@torch.no_grad()
def rollout_windows(model, rows, projected, normalized, dtype, block, logit_chunk, *, draft_normalized=False):
    """Find verification-round starts using the current Draft and cached Target prefixes."""
    counts = [len(row["ids"]) - row["prompt_length"] for row in rows]
    width = projected.shape[1]
    positions = [i * width + j for i, row in enumerate(rows)
                 for j in range(row["prompt_length"] - 1, len(row["ids"]) - 1)]
    indices = torch.tensor(positions, device=projected.device)
    draft_states = projected.detach().flatten(0, 1).index_select(0, indices)
    target_states = normalized.flatten(0, 1).index_select(0, indices)
    pairs = []
    project_draft = model.project_normalized if draft_normalized else model.project
    for draft, target in zip(draft_states.split(logit_chunk), target_states.split(logit_chunk), strict=True):
        draft_ids = project_draft(draft.to(dtype)).argmax(-1)
        target_ids = model.project_normalized(target).argmax(-1)
        pairs.append(torch.stack((draft_ids, target_ids), dim=1))
    choices = torch.cat(pairs).tolist()
    rounds = []
    offset = 0
    for row, count in zip(rows, counts, strict=True):
        draft_ids, target_ids = zip(*choices[offset:offset + count])
        rounds.append(simulated_rounds(draft_ids, target_ids, row["ids"][row["prompt_length"]:], block))
        offset += count
    return rounds


def compress(logits, top_k, temperature):
    raw = logits.float() / temperature
    if not 1 <= top_k < raw.shape[-1]:
        raise ValueError("offline_top_k must be smaller than vocabulary")
    values, indices = raw.topk(top_k, dim=-1)
    partition = raw.logsumexp(-1, keepdim=True)
    top = values - partition
    rest = raw.scatter(-1, indices, -torch.inf).logsumexp(-1, keepdim=True) - partition
    return indices.to(torch.int32), torch.cat((top, rest), dim=-1), logits.argmax(-1).to(torch.int32)


def distill(q_logits, temperature, *, p_logits=None, compressed=None):
    q = q_logits.float().log_softmax(-1)
    if compressed is None:
        with torch.no_grad():
            p_soft = (p_logits.float() / temperature).log_softmax(-1)
            labels = p_logits.argmax(-1)
        soft = q if temperature == 1 else (q_logits.float() / temperature).log_softmax(-1)
    else:
        indices, p_soft, labels = compressed
        indices, labels = indices.long(), labels.long()
        all_soft = q if temperature == 1 else (q_logits.float() / temperature).log_softmax(-1)
        head = all_soft.gather(-1, indices)
        tail = all_soft.scatter(-1, indices, -torch.inf).logsumexp(-1, keepdim=True)
        soft = torch.cat((head, tail), dim=-1)
    kd = (p_soft.exp() * (p_soft - soft)).sum(-1) * temperature ** 2
    ce = -q.gather(-1, labels[:, None]).squeeze(-1)
    matches = q_logits.argmax(-1).eq(labels)
    return kd, ce, matches


def mismatch_weights(weights, valid, matches, count, multiplier):
    """Boost the first N Target disagreements separately in each teacher-forced window."""
    if not isinstance(count, int) or count < 0 or not math.isfinite(multiplier) or multiplier < 1:
        raise ValueError("Expected a nonnegative mismatch count and a finite multiplier >= 1")
    if not count or multiplier == 1:
        return weights
    errors = valid & ~matches
    chosen = errors & (errors.cumsum(dim=1) <= count)
    boosted = weights * torch.where(chosen[valid], multiplier, 1.0)
    return boosted / boosted.sum()


def objective(model, projected, final, indices, valid, config, logit_chunk, *, offline=None, normalized=None,
              normalized_draft=None):
    width = projected.shape[-1]
    active = indices[valid]
    draft = projected.reshape(-1, width)[active]
    target = final.reshape(-1, width)[active]
    project_draft = model.project
    draft_head_input = draft
    if normalized_draft is not None:
        project_draft = model.project_normalized
        draft_head_input = normalized_draft.reshape(-1, width)[active]
    p_cached = None
    if offline is not None:
        p_cached = tuple(tensor.flatten(0, 1)[active] for tensor in offline)
    temperature = config["temperature"]

    normalized_target = normalized.reshape(-1, width)[active] if normalized is not None else None

    def online(draft_chunk, teacher_logits):
        return distill(project_draft(draft_chunk.to(final.dtype)), temperature, p_logits=teacher_logits)

    def cached(draft_chunk, ids, log_probs, labels):
        return distill(project_draft(draft_chunk.to(final.dtype)), temperature,
                       compressed=(ids, log_probs, labels))

    pieces = []
    for start in range(0, len(draft), logit_chunk):
        stop = start + logit_chunk
        if p_cached is None:
            with torch.no_grad():
                if normalized_target is None:
                    teacher_logits = model.project(target[start:stop])
                else:
                    teacher_logits = model.project_normalized(normalized_target[start:stop])
            args = (draft_head_input[start:stop], teacher_logits)
            fn = online
        else:
            args = (draft_head_input[start:stop], *(t[start:stop] for t in p_cached))
            fn = cached
        pieces.append(checkpoint(fn, *args, use_reentrant=False) if projected.requires_grad else fn(*args))
    kd, ce, agreement = (torch.cat(x) for x in zip(*pieces))
    strategy = config["position_weight_strategy"]
    acceptance_weight = config["acceptance_weight"]
    if strategy == "prefix" or acceptance_weight:
        dense_ce = ce.new_zeros(valid.shape).masked_scatter(valid, ce)
        log_prefix = -dense_ce.cumsum(1)
    if strategy == "uniform":
        weights = ce.new_ones(valid.shape)
    elif strategy == "exponential":
        gamma = config["position_decay_gamma"]
        if gamma <= 0:
            raise ValueError("position_decay_gamma must be positive")
        weights = (-torch.arange(valid.shape[1], device=valid.device) / gamma).exp().expand_as(valid)
    elif strategy == "prefix":
        weights = F.pad(log_prefix[:, :-1].detach(), (1, 0)).exp()
    else:
        raise ValueError(f"Unknown position strategy {strategy}")
    weights = weights[valid]
    weights = weights / weights.sum()
    match_windows = torch.zeros_like(valid).masked_scatter(valid, agreement)
    token_weights = mismatch_weights(weights, valid, match_windows, config.get("upweight_first_mismatches", 0),
                                     config.get("mismatch_multiplier", 5.0))
    kd_loss, ce_loss = ((token_weights * v).sum() for v in (kd, ce))
    total = kd_loss * config["kd_weight"] + ce_loss * config["ce_weight"]
    hidden_loss = accept = ce.new_zeros(())
    hidden_weight = config["hidden_weight"]
    if hidden_weight:
        # Normalize the pre-Final-Norm activations before aligning them.
        diff = F.normalize(draft, dim=-1) - F.normalize(target.float(), dim=-1)
        hidden_loss = (weights * diff.square().sum(-1)).sum()
        total = total + hidden_loss * hidden_weight
    if acceptance_weight:
        accept = 1 - (log_prefix.exp() * valid).sum(dim=1).mean() / valid.shape[1]
        total = total + accept * acceptance_weight
    lengths = match_windows.long().cumprod(dim=1).sum(dim=1).float()
    return total, dict(loss=total.detach(), kd_loss=kd_loss.detach(), ce_loss=ce_loss.detach(),
                       hidden_loss=hidden_loss.detach(), acceptance_loss=accept.detach(),
                       kl_target_to_draft=kd.detach().mean() / math.pow(temperature, 2),
                       top1_agreement=agreement.float().mean(), teacher_forced_accepted_length=lengths.mean())
