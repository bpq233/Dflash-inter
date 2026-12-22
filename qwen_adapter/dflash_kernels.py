"""Optional training kernels. No changes to model parameters or checkpoint layout."""
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention


TILE = 128


def sparse_mask(anchors, context, block=16):
    """Sorted anchors, context padded on the right to TILE.

    Each query tile sees a common full prefix, a few boundary tiles, and
    exactly one tile of draft keys. Refine those partial tiles token by token.
    Construct only the sparse tile indices, never a dense token mask.
    """
    if context % TILE or TILE % block or anchors.numel() * block % TILE:
        raise ValueError('DFlash sparse mask needs aligned tiles')
    groups = anchors.reshape(-1, TILE // block)
    nctx = context // TILE
    nquery = groups.size(0)
    nkeys = nctx + nquery
    full = (groups[:, 0] // TILE).int()[None, None]
    partial = ((groups[:, -1] + TILE - 1) // TILE).int()[None, None] - full
    cols = torch.arange(nkeys, device=anchors.device, dtype=torch.int32)
    own = nctx + torch.arange(nquery, device=anchors.device, dtype=torch.int32)
    ids = torch.where(cols < partial[..., None], full[..., None] + cols, own[:, None])
    all_ids = cols.expand(1, 1, nquery, -1).contiguous()
    # Pass context as a device tensor so different padded lengths can reuse
    # the same compiled mask function.
    bounds = torch.cat((anchors.new_full((1,), context // block), anchors))

    def visible(b, h, q, k):
        group = q // block
        return (k < bounds[group + 1]) | (k // block == group + bounds[0])

    return BlockMask.from_kv_blocks(partial + 1, ids, full.contiguous(), all_ids,
                                   BLOCK_SIZE=TILE, mask_mod=visible)


def _attend(q, k, v, mask):
    return flex_attention(q, k, v, block_mask=mask, enable_gqa=True)


def _norm(x, weight, eps):
    f = x.float()
    return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight.to(x.dtype)


def _swiglu(gate, up):
    return F.silu(gate) * up


@lru_cache(None)
def compiled(fn):
    return torch.compile(fn, dynamic=True, fullgraph=True)


def attention(q, k, v, mask):
    return compiled(_attend)(q, k, v, mask)


@torch.no_grad()
def fused_head_gradient(hidden, head, labels, counts, gamma, total, chunk):
    """Use the projected logits as scratch for dlogits. The head is frozen."""
    from qwen_adapter.dflash_triton import weighted_rows
    labels, counts = labels.to(head.device), counts.to(head.device)
    n = labels.size(1)
    weights = (-torch.arange(n, device=head.device).float() / gamma).softmax(0)
    weights = (counts[:, None].float() * weights / total).flatten()
    flat = hidden.detach().flatten(0, 1).to(head.device)
    output = torch.empty_like(flat, memory_format=torch.contiguous_format)
    losses = torch.empty_like(weights)
    hits = torch.empty_like(labels, dtype=torch.bool, memory_format=torch.contiguous_format)
    targets = labels.flatten().contiguous()
    with torch.cuda.device(head.device), torch.autocast('cuda', enabled=False):
        for start in range(0, flat.shape[0], chunk):
            rows = slice(start, start + chunk)
            logits = F.linear(flat[rows].to(head.dtype), head)
            weighted_rows(logits, targets[rows], weights[rows], losses[rows], hits.view(-1)[rows])
            output[rows] = logits @ head
            del logits
    prefix = hits.int().cumprod(1).sum(1)
    return output.view_as(hidden), torch.stack((losses.sum(), (hits.sum(1)*counts).sum()/(n*total),
                                                (prefix*counts).sum()/total))
