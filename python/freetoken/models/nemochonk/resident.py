"""Lossless TP4 resident expert bank for the ThinkStation Nano Preview profile."""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from freetoken.kernel.moe_impl import get_fp4_lut
from freetoken.layers.quantization import QuantKind

from .config import NanoConfig
from .weight import iter_expert_pieces

# Exact per-rank sizes including the 32-byte directory entries for Nano Preview.
_BANK_BYTES = (11319030016, 11318705280, 11320047232, 11318321920)


# A 32-bit descriptor per 64 exponents holds a base byte and a 16-byte
# offset into a per-expert stream. A base of 255 means uncompressed.
def _pack_scales(groups):
    base = groups.min(axis=1)
    normal = groups.max(axis=1) - base <= 3
    base[~normal] = 255
    size = np.where(normal, 1, 4)
    offsets = size.cumsum() - size
    desc = (offsets.astype("u4") << 8) | base.astype("u4")
    data = np.empty((int(size.sum()), 16), dtype="u1")
    delta = (groups[normal] - base[normal, None]).reshape(-1, 4, 16)
    data[offsets[normal]] = (
        delta[:, 0] | (delta[:, 1] << 2) | (delta[:, 2] << 4) | (delta[:, 3] << 6)
    )
    data[(offsets[~normal, None] + np.arange(4)).ravel()] = groups[~normal].reshape(
        -1, 16
    )
    return desc, data


def _pack_shard(parts, rank):
    lo = rank * 1024
    down = parts["down"][0, :, lo // 2 : lo // 2 + 512].numpy()
    # OR the three magnitude bits vertically. Both 0x0 and 0x8 represent zero.
    bits = np.bitwise_or.reduce(down, axis=0)
    live = np.stack([bits & 7, (bits >> 4) & 7], axis=1).ravel() != 0
    n = int(live.sum())
    padded = (n + 63) // 64 * 64
    up = np.zeros((padded, 384), dtype="u1")
    up[:n] = parts["up"][0, lo : lo + 1024].numpy()[live]
    up = up.reshape(-1, 64, 384).transpose(0, 2, 1)
    # Pack consecutive outputs together so adjacent lanes read adjacent bytes.
    a, b = down[::2].T.copy(), down[1::2].T.copy()
    cols = np.empty((1024, 384), dtype="u1")
    cols[::2] = (a & 15) | (b << 4)
    cols[1::2] = (a >> 4) | (b & 240)
    su = np.full((padded, 24), 120, dtype="u1")
    su[:n] = parts["up_scale"][0, lo : lo + 1024].numpy()[live]
    sd = parts["down_scale"][0, :, rank * 32 : rank * 32 + 32].numpy().T
    groups = np.concatenate(
        [su.reshape(-1, 64, 24).transpose(0, 2, 1).reshape(-1, 64), sd.reshape(-1, 64)]
    )
    if groups.min() == 0 or groups.max() == 255:
        raise ValueError("expected finite normal Nano scale factors")
    desc, data = _pack_scales(groups)
    spans = np.zeros(33, dtype="<u4")
    spans[1:] = live.reshape(32, 32).sum(1).cumsum()
    desc_off = (padded + n) * 384
    data_off = desc_off + desc.nbytes
    span_off = data_off + data.nbytes
    payload = (
        up.tobytes()
        + cols[live].tobytes()
        + desc.tobytes()
        + data.tobytes()
        + spans.tobytes()
    )
    size = (len(payload) + 32 + 127) // 128 * 128
    return [
        0,
        n,
        padded,
        len(desc),
        desc_off,
        data_off,
        span_off,
        size,
    ], payload + bytes(size - 32 - len(payload))


def load_resident(config):
    model = config.model_config
    tp = config.tp_info
    if not (
        isinstance(model, NanoConfig)
        and tp.size == 4
        and model.clamp == 16.0
        and config.moe_cache_size == 14336
        and config.dtype == torch.bfloat16
        and config.moe_strategy == "offload"
        and config.max_running_req == 1
        and not config.use_dummy_weight
        and not config.moe_cpu_layers
    ):
        raise ValueError(
            "FREETOKEN_NANO_RESIDENT requires Nano Preview TP4 BF16 with 14336 slots and one request"
        )
    rank = tp.rank
    bank = torch.empty(
        _BANK_BYTES[rank], dtype=torch.uint8, device=torch.device("cuda", rank)
    )
    directory = np.zeros((14336, 8), dtype="<u4")
    end = bank.numel() - directory.nbytes
    offset = 0
    chunk = bytearray()
    count = 0
    for layer, expert, stop, parts in iter_expert_pieces(
        config.model_path, model, QuantKind.MXFP4
    ):
        if (
            (layer, expert) != divmod(count, 512)
            or stop != expert + 1
            or count >= len(directory)
        ):
            raise ValueError("unexpected Nano expert order")
        header, payload = _pack_shard(parts, rank)
        # Use units of 32 bytes in the directory. The bank exceeds 4 GiB.
        header[0] = (offset + len(chunk)) // 32
        directory[count] = header
        chunk.extend(payload)
        count += 1
        if count % 64 == 0:
            if offset + len(chunk) > end:
                raise ValueError("Nano Preview bank exceeds the measured capacity")
            bank[offset : offset + len(chunk)].copy_(
                torch.frombuffer(chunk, dtype=torch.uint8)
            )
            offset += len(chunk)
            chunk = bytearray()
    if count != len(directory) or offset != end:
        raise ValueError(
            f"unexpected Nano Preview bank layout: {count} experts, {offset} bytes on rank {rank}"
        )
    table = bank[end:]
    table.copy_(torch.from_numpy(directory.view("u1").ravel()))
    return [
        ResidentExperts(bank, table.view(torch.int32), i)
        for i in range(model.num_moe_layers)
    ]


@triton.jit
def _lookup(idx, values):
    # One warp per output tile, all lanes participate in every shuffle.
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        constraints="=f,f,r",
        args=[values, idx],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _factors(scales, code, lane):
    base = code & 255
    data = tl.cast(scales + (code >> 8) * 16, tl.pointer_type(tl.uint16))
    word = tl.load(data + tl.where(base == 255, lane, lane & 7)).to(tl.int32)
    shift = (lane >> 3) * 2
    low = tl.where(base == 255, word & 255, base + ((word >> shift) & 3))
    high = tl.where(base == 255, word >> 8, base + ((word >> (shift + 8)) & 3))
    return (low << 23).to(tl.float32, bitcast=True), (high << 23).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _fast_project(
    Blob,
    Directory,
    Ids,
    X,
    Lut,
    Partial,
    Layer: tl.int32,
    Order,
    UP: tl.constexpr,
    EARLY: tl.constexpr,
    PAIR: tl.constexpr = False,
):
    tile = tl.program_id(0)
    r = tl.program_id(1)
    row = r // 8
    split = r % 8
    lane = tl.arange(0, 32)
    values = tl.load(Lut + (lane & 15))
    expert = tl.load(Ids + row).to(tl.int32)
    if PAIR:
        other = tl.load(Order + row + 1).to(tl.int32)
        lo2 = tl.full((32,), 0, tl.float32)
        hi2 = tl.full((32,), 0, tl.float32)
    if Order is not None:
        # Schedule adjacent requests to the same expert consecutively.
        # Restore the original output row before any reduction.
        row = tl.load(Order + row).to(tl.int32)
        r = row * 8 + split
    meta = Directory + (Layer * 512 + expert) * 8
    record = Blob + tl.load(meta).to(tl.int64) * 32
    padded = tl.load(meta + 2)
    descs = tl.cast(record + tl.load(meta + 4), tl.pointer_type(tl.int32))
    scales = record + tl.load(meta + 5)
    lo = tl.full((32,), 0, tl.float32)
    hi = tl.full((32,), 0, tl.float32)
    # Keep the original eight split-K intervals and the scale of every surviving channel.
    if UP:
        if tile * 64 < padded:
            w16 = tl.cast(record + tile * 384 * 64, tl.pointer_type(tl.uint16))
            for j in tl.range(0, 3, loop_unroll_factor=1):
                g = split * 3 + j
                s0, s1 = _factors(scales, tl.load(descs + tile * 24 + g), lane)
                for k in tl.static_range(16):
                    w = tl.load(w16 + (g * 16 + k) * 32 + lane).to(tl.int32)
                    x0 = tl.load(X + (row // 10) * 768 + g * 32 + k * 2).to(tl.float32)
                    x1 = tl.load(X + (row // 10) * 768 + g * 32 + k * 2 + 1).to(
                        tl.float32
                    )
                    w0 = _lookup(w & 15, values) * s0
                    w1 = _lookup((w >> 4) & 15, values) * s0
                    w2up = _lookup((w >> 8) & 15, values) * s1
                    w3 = _lookup(w >> 12, values) * s1
                    lo += w0 * x0
                    lo += w1 * x1
                    hi += w2up * x0
                    hi += w3 * x1
                    if PAIR:
                        a0 = tl.load(X + (other // 10) * 768 + g * 32 + k * 2).to(
                            tl.float32
                        )
                        a1 = tl.load(X + (other // 10) * 768 + g * 32 + k * 2 + 1).to(
                            tl.float32
                        )
                        lo2 += w0 * a0
                        lo2 += w1 * a1
                        hi2 += w2up * a0
                        hi2 += w3 * a1
        dest = r * 1024
    else:
        spans = tl.cast(record + tl.load(meta + 6), tl.pointer_type(tl.int32))
        w2 = record + padded * 384
        for i in tl.range(0, 4, loop_unroll_factor=1):
            g = split * 4 + i
            left = tl.load(spans + g)
            right = tl.load(spans + g + 1)
            s0, s1 = _factors(
                scales, tl.load(descs + (padded // 64) * 24 + g * 12 + tile), lane
            )
            if not EARLY:
                if right - left == 32:
                    for k in tl.static_range(0, 32):
                        j = left + k
                        w = tl.load(w2 + j * 384 + tile * 32 + lane).to(tl.int32)
                        x = tl.load(X + row * 1024 + j).to(tl.float32)
                        w0 = _lookup(w & 15, values) * s0
                        w1 = _lookup(w >> 4, values) * s1
                        lo += w0 * x
                        hi += w1 * x
                        if PAIR:
                            a = tl.load(X + other * 1024 + j).to(tl.float32)
                            lo2 += w0 * a
                            hi2 += w1 * a
                else:
                    for j in tl.range(left, right, loop_unroll_factor=4):
                        w = tl.load(w2 + j * 384 + tile * 32 + lane).to(tl.int32)
                        x = tl.load(X + row * 1024 + j).to(tl.float32)
                        w0 = _lookup(w & 15, values) * s0
                        w1 = _lookup(w >> 4, values) * s1
                        lo += w0 * x
                        hi += w1 * x
                        if PAIR:
                            a = tl.load(X + other * 1024 + j).to(tl.float32)
                            lo2 += w0 * a
                            hi2 += w1 * a
            else:
                # Early layers have many short spans. Pad the last iteration with zero inputs.
                for p in range(left, right, 8):
                    for k in tl.static_range(8):
                        j = tl.minimum(p + k, right - 1)
                        w = tl.load(w2 + j * 384 + tile * 32 + lane).to(tl.int32)
                        x = tl.where(
                            p + k < right,
                            tl.load(X + row * 1024 + j).to(tl.float32),
                            0.0,
                        )
                        w0 = _lookup(w & 15, values) * s0
                        w1 = _lookup(w >> 4, values) * s1
                        lo += w0 * x
                        hi += w1 * x
                        if PAIR:
                            a = tl.where(
                                p + k < right,
                                tl.load(X + other * 1024 + j).to(tl.float32),
                                0.0,
                            )
                            lo2 += w0 * a
                            hi2 += w1 * a
        dest = r * 768
    y = tl.reshape(tl.join(lo, hi), (64,))
    tl.store(Partial + dest + tile * 64 + tl.arange(0, 64), y)
    if PAIR:
        dest2 = (other * 8 + split) * (1024 if UP else 768)
        y2 = tl.reshape(tl.join(lo2, hi2), (64,))
        tl.store(Partial + dest2 + tile * 64 + tl.arange(0, 64), y2)


@triton.jit
def _pair_project(
    Blob,
    Directory,
    Ids,
    X,
    Lut,
    Partial,
    Layer: tl.int32,
    Order,
    UP: tl.constexpr,
    EARLY: tl.constexpr,
):
    row = tl.program_id(1) // 8
    # An even/odd pair can share all scale and weight reads if the router
    # selected the same expert. Keep separate accumulators for each input.
    if tl.load(Ids + row) == tl.load(Ids + (row ^ 1)):
        if (row & 1) == 0:
            _fast_project(
                Blob, Directory, Ids, X, Lut, Partial, Layer, Order, UP, EARLY, True
            )
    else:
        _fast_project(
            Blob, Directory, Ids, X, Lut, Partial, Layer, Order, UP, EARLY, False
        )


@triton.jit
def _activation(P, H, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    base = (idx // 1024) * 8192 + idx % 1024
    v = tl.full((B,), 0, tl.float32)
    for k in tl.static_range(8):
        v += tl.load(P + base + k * 1024)
    h = v.to(tl.bfloat16).to(tl.float32)
    u = (16.0 * libdevice.tanh(h * 0.0625)).to(tl.bfloat16).to(tl.float32)
    z = tl.maximum(u, 0.0)
    tl.store(H + idx, z * z)


@triton.jit
def _collect(P, W, Y, B: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * B + tl.arange(0, B)
    y = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(10):
        r = row * 10 + j
        v = tl.full((B,), 0, tl.float32)
        for k in tl.static_range(8):
            v += tl.load(P + (r * 8 + k) * 768 + col)
        y += v * tl.load(W + r).to(tl.float32)
    tl.store(Y + row * 768 + col, y)


class ResidentExperts:
    def __init__(self, blob, directory, index):
        self.blob, self.directory, self.index = blob, directory, index
        self.lut = get_fp4_lut(blob.device)

    def partial(self, x, ids, up, order=None):
        n = 1024 if up else 768
        out = torch.empty((ids.numel() * 8, n), device=x.device, dtype=torch.float32)
        kernel = _fast_project if order is None else _pair_project
        kernel[(n // 64, ids.numel() * 8)](
            self.blob,
            self.directory,
            ids,
            x,
            self.lut,
            out,
            self.index,
            order,
            UP=up,
            EARLY=self.index < 8,
            num_warps=1,
        )
        return out

    def activate(self, partial):
        h = torch.empty(
            (partial.shape[0] // 8, 1024), device=partial.device, dtype=torch.bfloat16
        )
        _activation[(h.numel() // 128,)](partial, h, B=128, num_warps=1)
        return h

    def collect(self, part, weights):
        out = torch.empty((len(weights), 768), device=part.device, dtype=torch.float32)
        _collect[(24, len(weights))](part, weights.contiguous(), out, B=32, num_warps=1)
        return out

    def routed_forward(self, z, weights, ids, *, reduce):
        if (
            reduce
            or ids.shape != (len(z), 10)
            or weights.shape != ids.shape
            or not 1 <= len(z) <= 128
        ):
            raise ValueError(
                "expected Nano TP4 routing with ten experts and 1-128 tokens"
            )
        flat = ids.flatten().contiguous()
        order = None
        if len(z) >= 64:
            flat, order = flat.sort()
        h = self.activate(self.partial(z.contiguous(), flat, True, order))
        return self.collect(self.partial(h, flat, False, order), weights)
