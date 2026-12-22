"""In-place weighted forward/backward CE for a frozen language modeling head."""
import triton
import triton.language as tl


@triton.jit
def _weighted_rows(X, Y, W, LOSS, HIT, V: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    off = row * V
    y = tl.load(Y + row)
    w = tl.load(W + row)
    valid = (y >= 0) & (y < V)
    target = tl.load(X + off + y, mask=valid, other=float("nan")).to(tl.float32)
    peak = -float("inf")
    denom = 0.0
    best = 0
    # Online log-sum-exp and first argmax, without a full float32 logits copy.
    for start in range(0, V, TILE):
        col = start + tl.arange(0, TILE)
        x = tl.load(X + off + col, mask=col < V, other=-float("inf")).to(tl.float32)
        local, idx = tl.max(x, 0, return_indices=True, return_indices_tie_break_left=True)
        best = tl.where(local > peak, start + idx, best)
        new_peak = tl.maximum(peak, local)
        denom = denom * tl.exp(peak - new_peak) + tl.sum(tl.exp(x - new_peak), 0)
        peak = new_peak
    log_denom = tl.log(denom)
    tl.store(LOSS + row, ((peak - target) + log_denom) * w)
    tl.store(HIT + row, best == y)
    for start in range(0, V, TILE):
        col = start + tl.arange(0, TILE)
        x = tl.load(X + off + col, mask=col < V, other=-float("inf")).to(tl.float32)
        grad = tl.exp((x - peak) - log_denom) - (col == y).to(tl.float32)
        tl.store(X + off + col, w * grad, mask=col < V)


def weighted_rows(logits, labels, weights, losses, hits):
    rows, width = logits.shape
    if not (logits.is_contiguous() and all(
            t.is_contiguous() and t.device == logits.device and t.numel() == rows
            for t in (labels, weights, losses, hits))):
        raise ValueError("Expected contiguous CE inputs on one device")
    _weighted_rows[(rows,)](logits, labels, weights, losses, hits, width, 4096, num_warps=4)
