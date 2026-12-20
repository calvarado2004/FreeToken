"""Row-local Nano reductions with a fixed FP32 reduction tree for decode and verify."""
import torch
import triton
import triton.language as tl


@triton.jit
def _norm(X, W, Out, stride, eps: tl.constexpr, H: tl.constexpr, HEADS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * stride + col, col < H, other=0.).to(tl.float32)
    w = tl.load(W + (row % HEADS) * H + col, col < H, other=0.).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
    tl.store(Out + row * H + col, x * scale * w, col < H)


def nano_rms(x, weight, eps):
    h = x.size(-1)
    assert x.stride(-1) == 1 and weight.is_contiguous() and weight.size(-1) == h
    rows = x.view(-1, h)
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    _norm[(len(rows),)](rows, weight, out, rows.stride(0), eps, h, weight.numel() // h,
                        triton.next_power_of_2(h), num_warps=4)
    return out


@triton.jit
def _weighted_sum(X, W, Out, K: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for i in tl.static_range(K):
        scale = tl.load(W + row * K + i).to(tl.float32)
        x = tl.load(X + (row * K + i) * H + col, col < H, other=0.).to(tl.float32)
        acc += x * scale
    tl.store(Out + row * H + col, acc, col < H)


def nano_weighted_sum(x, weights):
    t, k, h = x.shape
    out = x.new_empty((t, h), dtype=torch.float32)
    _weighted_sum[(t, triton.cdiv(h, 128))](x.contiguous(), weights.contiguous(), out, k, h, 128)
    return out
