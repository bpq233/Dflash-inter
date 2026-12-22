"""Differentiable Qwen3 DFlash drafter used for online distillation."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from qwen_adapter import dflash_kernels as kernels



class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps
        self.use_compile = False

    def forward(self, x):
        if self.use_compile and x.is_contiguous():
            y = kernels.compiled(kernels._norm)(x.view(-1, x.shape[-1]), self.weight, self.eps)
            return y.view_as(x)
        return kernels._norm(x, self.weight, self.eps)


class DFlashAttention(nn.Module):
    def __init__(self, width=4096, heads=32, kv_heads=8, head_dim=128):
        super().__init__()
        self.width, self.heads, self.kv_heads, self.head_dim = width, heads, kv_heads, head_dim
        kv_width = kv_heads * head_dim
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, kv_width, bias=False)
        self.v_proj = nn.Linear(width, kv_width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

    @staticmethod
    def _rope(x, positions, theta=1_000_000.0):
        # Qwen3 uses the half-split RoPE layout for its default, unscaled RoPE.
        dim = x.shape[-1]
        inv = theta ** (-torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim)
        phase = positions.float()[..., None] * inv
        cos = torch.cat((phase.cos(), phase.cos()), dim=-1).to(x.dtype).unsqueeze(1)
        sin = torch.cat((phase.sin(), phase.sin()), dim=-1).to(x.dtype).unsqueeze(1)
        left, right = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-right, left), dim=-1) * sin

    def forward(self, x, context, anchors, positions, block_mask):
        batch, query_length, _ = x.shape
        context_length = context.shape[1]
        q = self.q_norm(self.q_proj(x).view(batch, query_length, self.heads, self.head_dim))
        q = self._rope(q.transpose(1, 2), positions)
        ck = self.k_proj(context).view(batch, context_length, self.kv_heads, self.head_dim)
        cv = self.v_proj(context).view(batch, context_length, self.kv_heads, self.head_dim)
        ck = self.k_norm(ck)
        context_positions = torch.arange(context_length, device=x.device)[None, :]
        ck = self._rope(ck.transpose(1, 2), context_positions)
        cv = cv.transpose(1, 2)
        qk = self.k_proj(x).view(batch, query_length, self.kv_heads, self.head_dim)
        qk = self.k_norm(qk)
        qk = self._rope(qk.transpose(1, 2), positions)
        qv = self.v_proj(x).view(batch, query_length, self.kv_heads, self.head_dim).transpose(1, 2)
        key = torch.cat((ck, qk), dim=-2)
        value = torch.cat((cv, qv), dim=-2)
        if isinstance(block_mask, kernels.BlockMask):
            out = kernels.attention(q, key, value, block_mask)
        else:
            key = key.repeat_interleave(self.heads // self.kv_heads, dim=1)
            value = value.repeat_interleave(self.heads // self.kv_heads, dim=1)
            out = F.scaled_dot_product_attention(q, key, value, attn_mask=block_mask)
        return self.o_proj(out.transpose(1, 2).reshape(batch, query_length, self.width))


class DFlashLayer(nn.Module):
    def __init__(self):
        super().__init__()
        width, inner = 4096, 12288
        self.input_layernorm = RMSNorm(width)
        self.self_attn = DFlashAttention()
        self.post_attention_layernorm = RMSNorm(width)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(width, inner, bias=False)
        self.mlp.up_proj = nn.Linear(width, inner, bias=False)
        self.mlp.down_proj = nn.Linear(inner, width, bias=False)

    def forward(self, x, context, anchors, positions, block_mask):
        x = x + self.self_attn(self.input_layernorm(x), context, anchors, positions, block_mask)
        y = self.post_attention_layernorm(x)
        activate = kernels.compiled(kernels._swiglu) if self.input_layernorm.use_compile else kernels._swiglu
        y = activate(self.mlp.gate_proj(y), self.mlp.up_proj(y))
        return x + self.mlp.down_proj(y)


class DFlashDraft(nn.Module):
    def __init__(self, config, device, dtype=torch.bfloat16):
        super().__init__()
        self.width = config["hidden_size"]
        self.eps = config["rms_norm_eps"]
        self.block_size = config["block_size"]
        self.mask_token_id = config["dflash_config"]["mask_token_id"]
        self.target_layer_ids = tuple(config["dflash_config"]["target_layer_ids"])
        self.fc = nn.Linear(self.width * len(self.target_layer_ids), self.width, bias=False)
        self.hidden_norm = RMSNorm(self.width, self.eps)
        self.layers = nn.ModuleList(DFlashLayer() for _ in range(config["num_hidden_layers"]))
        self.norm = RMSNorm(self.width, self.eps)
        self.to(device=device, dtype=dtype)
        self.use_flex = False

    def set_kernels(self, flex, compile_ops):
        self.use_flex = flex
        for module in self.modules():
            if isinstance(module, RMSNorm):
                module.use_compile = compile_ops

    def flex_for(self, anchors):
        # Short responses with coalesced anchors retain exact multiplicities.
        return self.use_flex and anchors.numel() == 64 and self.block_size == 16

    def load_pretrained(self, path):
        tensors = load_file(Path(path) / "model.safetensors", device="cpu")
        own = self.state_dict()
        missing, unexpected = self.load_state_dict(tensors, strict=False)
        if missing or unexpected:
            raise ValueError(f"DFlash checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        return sum(t.numel() for t in own.values())

    def inputs(self, target_features, target_ids, anchors, embed_tokens):
        """One masked block per clean anchor. Context excludes the pending token."""
        if target_ids.size(0) != 1 or not anchors.numel():
            raise ValueError("Expected a single sequence with at least one anchor")
        states = self.hidden_norm(self.fc(target_features))
        query_ids = anchors.new_full((anchors.numel(), self.block_size), self.mask_token_id)
        query_ids[:, 0] = target_ids[0, anchors]
        x = embed_tokens(query_ids.flatten()).unsqueeze(0).to(states.device, states.dtype)
        # Pad K/V for the efficient SDPA backward. All padded keys are masked.
        alignment = kernels.TILE if self.flex_for(anchors) else 8
        return x, F.pad(states, (0, 0, 0, -states.size(1) % alignment))

    def blocks(self, x, states, anchors, start, end):
        width = self.block_size
        query_pos = anchors[:, None] + torch.arange(width, device=anchors.device)
        build = kernels.sparse_mask if self.flex_for(anchors) else visibility
        mask = build(anchors, states.size(1), width)
        for i in range(start, end):
            x = self.layers[i](x, states, anchors, query_pos.reshape(1, -1), mask)
        return x

    def output(self, x):
        return self.norm(x.view(-1, self.block_size, self.width)[:, 1:])

    def forward(self, target_features, target_ids, anchors, embed_tokens):
        x, states = self.inputs(target_features, target_ids, anchors, embed_tokens)
        return self.output(self.blocks(x, states, anchors, 0, len(self.layers)))


def visibility(anchors, context_length, block):
    index = torch.arange(anchors.numel() * block, device=anchors.device) // block
    context = torch.arange(context_length, device=anchors.device) < anchors[index, None]
    return torch.cat((context, index[:, None] == index), 1)[None, None]


def sample_anchors(start, stop, count, rng):
    """Sample without replacement where possible. Coalesce repeated identical blocks."""
    from collections import Counter
    population = range(start, stop)
    if not population or count <= 0:
        raise ValueError("Need a valid response anchor")
    selected = (rng.sample(population, count) if len(population) >= count else
                rng.choices(population, k=count))
    return sorted(Counter(selected).items())


def block_labels(ids, anchors, block=16):
    if not anchors.numel() or (anchors < 0).any() or (anchors + block > ids.size(1)).any():
        raise ValueError("Each anchor must have a complete block")
    return ids[0, anchors[:, None] + torch.arange(1, block, device=ids.device)]


def weighted_ce(hidden, head, labels, counts, gamma, total, chunk=128):
    gradient, metrics = head_gradient(hidden, head, labels, counts, gamma, total, chunk)
    hidden.backward(gradient.to(hidden.device))
    return metrics


def head_gradient(hidden, head, labels, counts, gamma, total, chunk=128):
    """Backpropagate through the frozen vocabulary head in bounded chunks.

    The cached greedy 8B responses are the hard labels. Accumulate the head
    gradient w.r.t. hidden states, then backprop once through the draft.
    """
    labels, counts = labels.to(head.device), counts.to(head.device)
    n = labels.size(1)
    weights = (-torch.arange(n, device=head.device).float() / gamma).softmax(0)
    weights = (counts[:, None].float() * weights / total).flatten()
    flat = hidden.detach().flatten(0, 1).to(head.device)
    gradients, matches, losses = [], [], []
    for z, y, w in zip(flat.split(chunk), labels.flatten().split(chunk), weights.split(chunk), strict=True):
        z = z.requires_grad_(True)
        logits = F.linear(z.to(head.dtype), head)
        loss = (F.cross_entropy(logits.float(), y, reduction="none") * w).sum()
        gradients.append(torch.autograd.grad(loss, z)[0])
        losses.append(loss.detach())
        matches.append(logits.detach().argmax(-1) == y)
    grad = torch.cat(gradients).view_as(hidden)
    hit = torch.cat(matches).view_as(labels)
    prefix = hit.int().cumprod(1).sum(1)
    return grad, torch.stack((sum(losses), (hit.sum(1) * counts).sum() / (n * total),
                        (prefix * counts).sum() / total))


@torch.no_grad()
def extract_prefix_features(qwen, ids, layer_ids):
    """A single unpadded, causal pass through the first 15 frozen blocks."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    assert ids.shape[0] == 1 and qwen.is_prefix and max(layer_ids) < qwen.exit_layer
    width = ids.shape[1]
    pos = torch.arange(width, device=ids.device)
    starts = torch.tensor([0, width], dtype=torch.int32, device=ids.device)

    def attend(_layer, query, key, value):
        return flash_attn_varlen_func(query, key, value, width, starts, width,
                                      cu_seqlens_k=starts, causal=True, fa_version=2)

    features = dict.fromkeys(layer_ids)
    qwen.run_layers(qwen.target.embed_input_ids(ids.flatten()), pos, 0, max(layer_ids) + 1,
                    attend, aux=features)
    return torch.cat([features[i] for i in layer_ids], dim=-1)[None].bfloat16()
