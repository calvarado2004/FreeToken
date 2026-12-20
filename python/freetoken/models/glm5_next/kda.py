"""GLM-5.3-Flash KDA (Kimi Delta Attention) op.

Per-channel gated delta rule over H=64 heads of D=128, with SEPARATE q/k/v short
convolutions (vs GDN's one fused conv), a low-rank forget gate (``f_a`` ->
``f_b`` -> raw per-channel logits; the bounded safe gate ``lower_bound *
sigmoid(exp(A_log) * (g + dt_bias))`` is computed inside the kernels), a
per-head sigmoid beta (``b_proj``), and a sigmoid-gated output RMSNorm
(``o_norm`` gated by ``g_b(g_a(x))``).

State lives in ``ctx.linear_state_pool`` exactly like GDN: the conv state is the
merged q|k|v stream (width 3*H*D == the pool's ``2*K*dk + V*dv``) and the
recurrent state is one [D, D] matrix per head, stored in the KERNEL's [V, K]
layout (coincides with the pool's [K, V] declaration because D_k == D_v; same
convention as GDN, see layers/linear_attn/gdn.py).

Kernels: ``fused_recurrent_kda`` decodes with in-kernel gate/beta/l2norm and
per-slot state read/write (slot 0 is its NULL sentinel == the pool's padding
slot); ``chunk_kda_with_fused_gate`` prefills from an explicitly gathered
initial state and returns the final state, which this op scatters back (the
kernel CLOBBERS its v buffer -- v here is an ephemeral conv output, so that is
free). Hybrid-radix track snapshots ride the per-chunk h (``return_h``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from freetoken.core import get_global_ctx
from .mlp import GlmRowParallel
from freetoken.kernel.causal_conv1d import causal_conv1d_decode, causal_conv1d_varlen, causal_conv1d_verify
from freetoken.distributed import get_tp_info
from freetoken.layers import BaseOP, GatedRMSNorm, LinearColParallelMerged, LinearReplicated
from freetoken.utils import div_even, nvtx_annotate

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


class KDAVerifyRows(NamedTuple):
    """One KDA layer's inputs over a speculative verify, kept until acceptance is known.

    The verify writes only the anchor row's recurrent state (the anchor is always kept);
    commit replays the accepted draft rows on top of it and rebuilds the conv window from
    the pre-verify ``window`` plus the accepted rows' raw conv inputs.
    """

    layer: "Glm5NextKDA"
    live: torch.Tensor      # [N] int64 live state slot per request
    window: torch.Tensor    # [N, conv_dim, kernel-1] conv state before the verify
    conv_in: torch.Tensor   # [total, conv_dim] raw (pre-conv) inputs
    q: torch.Tensor         # [1, total, H, D] post-conv
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor         # [total, H*D] raw forget-gate logits
    beta: torch.Tensor      # [total, H] raw beta logits


class _DepthwiseConv1d(BaseOP):
    """Merged q|k|v depthwise conv weight ``[3*H*D, 1, K]`` (key ``conv1d.weight``;
    the loader concatenates the checkpoint's q/k/v_conv1d along channels)."""

    def __init__(self, conv_dim: int, kernel: int):
        self.weight = torch.empty(conv_dim, 1, kernel)


class Glm5NextKDA(BaseOP):
    """KDA op; state is held in ``ctx.linear_state_pool`` keyed by the request's
    linear slot (``FLAMetadata.cache_indices``). Parameter names follow the
    checkpoint modulo load-time fusions (see weight.py): ``in_proj`` is q|k|v|b
    concatenated, ``in_proj_fg`` is f_a|g_a, ``conv1d`` is q|k|v conv concatenated.

    Under TP a rank owns whole heads: q|k|v|b, the f_b/g_b up-projections, the conv
    channels, A_log and dt_bias split per head, o_proj is row-parallel. The rank-128
    f_a/g_a bottleneck and the per-head-dim o_norm stay replicated."""

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        args = config.glm5_args
        self.layer_id = layer_id
        self.num_heads = div_even(args.linear_num_heads, get_tp_info().size)  # this rank's heads
        self.head_dim = args.linear_head_dim
        self.proj_size = self.num_heads * self.head_dim  # H * D
        full_p = args.linear_num_heads * self.head_dim
        self.conv_dim = 3 * self.proj_size  # merged q|k|v stream
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.lower_bound = args.linear_lower_bound
        self.scale = self.head_dim**-0.5

        p, h, d = self.proj_size, self.num_heads, self.head_dim
        # q|k|v|b split by head; the f_a|g_a bottleneck is not per-head, so it is a replicated GEMM
        self.in_proj = LinearColParallelMerged(
            args.hidden_size, [full_p, full_p, full_p, args.linear_num_heads], has_bias=False,
            quant_config=config.quant, prefix=f"{prefix}.in_proj",
        )
        self.in_proj_fg = LinearReplicated(
            args.hidden_size, 2 * d, has_bias=False, quant_config=config.quant, prefix=f"{prefix}.in_proj_fg",
        )
        # Low-rank gate up-projections (128 -> 8192): forget gate and output gate.
        self.f_b_proj = LinearColParallelMerged(d, [full_p], has_bias=False, quant_config=config.quant, prefix=f"{prefix}.f_b_proj")
        self.g_b_proj = LinearColParallelMerged(d, [full_p], has_bias=False, quant_config=config.quant, prefix=f"{prefix}.g_b_proj")
        self.conv1d = _DepthwiseConv1d(self.conv_dim, self.conv_kernel_size)
        # Gate params stay fp32 (exp/sigmoid precision; the kernels read fp32).
        # models/weight.py exempts *.A_log / *.dt_bias from the model-dtype downcast.
        self.A_log = torch.empty(h, dtype=torch.float32)
        self.dt_bias = torch.empty(p, dtype=torch.float32)
        self.o_norm = GatedRMSNorm(d, eps=args.norm_eps, activation="sigmoid")
        self.o_proj = GlmRowParallel(full_p, args.hidden_size, has_bias=False, quant_config=config.quant, prefix=f"{prefix}.o_proj")

    def _conv_weight(self) -> torch.Tensor:
        return self.conv1d.weight.squeeze(1)  # [conv_dim, kernel]

    def _write_track_snapshot(self, pool, li, conv_in, h, fla) -> None:
        """Hybrid-radix: snapshot recurrent + conv state at the chunk-aligned track
        boundary into a donatable pool slot (same contract as GDN, see
        layers/linear_attn/gdn.py). h rows are the kernel's per-chunk [V, K] states --
        a direct copy into the pool's [K, V] slots (D_k == D_v)."""
        rec = pool.recurrent_states[li]
        rec.index_copy_(0, fla.track_dst, h[0, fla.track_h_row].to(rec.dtype))
        cv = pool.conv_states[li]
        conv_win = conv_in[fla.track_conv_src].transpose(-1, -2).contiguous()
        cv.index_copy_(0, fla.track_dst, conv_win.to(cv.dtype))

    @nvtx_annotate("KDA")
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        batch = ctx.batch
        pool = ctx.linear_state_pool
        total = hidden_states.shape[0]
        dtype = hidden_states.dtype
        h, d, p = self.num_heads, self.head_dim, self.proj_size

        fla = batch.fla_metadata
        if fla is None:
            from freetoken.attention.linear import build_fla_metadata

            fla = build_fla_metadata(batch, hidden_states.device, pool)
            batch.fla_metadata = fla

        conv_in, b = torch.split(self.in_proj.forward(hidden_states), [self.conv_dim, h], dim=-1)
        f_a, g_a = torch.split(self.in_proj_fg.forward(hidden_states), [d, d], dim=-1)
        g1 = self.f_b_proj.forward(f_a)  # raw forget-gate logits [T, H*D]
        g2 = self.g_b_proj.forward(g_a)  # output-gate logits [T, H*D]
        li = pool.local_index(self.layer_id)

        if batch.is_decode:
            mixed = causal_conv1d_decode(
                conv_in, pool.conv_states[li], self._conv_weight(), fla.cache_indices
            )
            bsz = mixed.shape[0]
            q, k, v = (
                t.reshape(1, bsz, h, d).to(dtype)
                for t in torch.split(mixed, [p, p, p], dim=-1)
            )
            core_out, _ = _fused_recurrent(
                q, k, v,
                g=g1.view(1, bsz, h, d),
                beta=b.view(1, bsz, h),
                state_pool=pool.recurrent_states[li],
                indices=fla.cache_indices,
                cu_seqlens=fla.cu_seqlens,
                a_log=self.A_log,
                dt_bias=self.dt_bias,
                lower_bound=self.lower_bound,
                scale=self.scale,
            )
        elif getattr(batch, "spec_journal", None) is not None:
            core_out = self._verify(conv_in, g1, b, pool, li, fla, batch.spec_journal)
        elif getattr(batch, "phase", None) == "verify":
            core_out = self._verify_dflash(conv_in, g1, b, pool, li, fla, dtype)
        else:
            x = conv_in.transpose(0, 1).contiguous()  # [conv_dim, total]
            mixed = causal_conv1d_varlen(
                x, self._conv_weight(), pool.conv_states[li],
                fla.cu_seqlens, fla.cache_indices, fla.has_initial_state,
            ).transpose(0, 1)
            q, k, v = (
                t.reshape(1, total, h, d).to(dtype)
                for t in torch.split(mixed, [p, p, p], dim=-1)
            )
            # Fresh sequences start from a zeroed slot; then gather every request's
            # initial state (the chunk kernel takes it dense, [N, H, D, D]).
            rec = pool.recurrent_states[li]
            if fla.fresh_state_indices is not None:
                rec.index_fill_(0, fla.fresh_state_indices, 0.0)
            slot_ids = fla.cache_indices.long()
            initial = rec.index_select(0, slot_ids)

            from freetoken.kernel.fla import chunk_kda_with_fused_gate

            track = fla.track_dst is not None
            result = chunk_kda_with_fused_gate(
                q=q, k=k, v=v,  # NOTE: v (ephemeral conv output) is clobbered
                raw_g=g1.view(1, total, h, d),
                beta=b.float().sigmoid().view(1, total, h),
                A_log=self.A_log,
                g_bias=self.dt_bias,
                scale=self.scale,
                initial_state=initial,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=fla.cu_seqlens,
                safe_gate=True,
                lower_bound=self.lower_bound,
                return_h=track,
            )
            if track:
                core_out, final_state, chunk_h = result
                self._write_track_snapshot(pool, li, conv_in, chunk_h, fla)
            else:
                core_out, final_state = result
            rec.index_copy_(0, slot_ids, final_state.to(rec.dtype))

        core_out = core_out.reshape(-1, d)
        out = self.o_norm.forward(core_out, g2.reshape(-1, d)).reshape(total, -1)
        return self.o_proj.forward(out.to(dtype))

    def _verify_dflash(self, conv_in, g1, b, pool, li, fla, dtype) -> torch.Tensor:
        """Speculative verify over equal anchor + drafts spans: every row's output as decode would give it.

        The conv rolls the live window as if every row were accepted and parks each row's window in the
        scratch; the recurrence reads the live state and writes it back after the ANCHOR row only (row 0 is
        always kept; the draft rows' indices are -1), and every row's inputs go to the scratch for
        ``KDAVerifyScratch.commit`` to replay the accepted ones. Fixed shapes, no host sync.
        """
        h, d, p = self.num_heads, self.head_dim, self.proj_size
        total = conv_in.shape[0]
        scratch = fla.verify_scratch
        scratch.layers[li] = self
        bs = fla.cu_seqlens.numel() - 1
        span = total // bs
        x = conv_in.reshape(bs, span, -1).transpose(1, 2)
        mixed = causal_conv1d_verify(x, pool.conv_states[li], self._conv_weight(), fla.cache_indices, scratch.conv_window[li])
        mixed = mixed.transpose(1, 2).reshape(total, -1)
        q, k, v = (t.reshape(1, total, h, d).to(dtype) for t in torch.split(mixed, [p, p, p], dim=-1))
        scratch.stash_rows(li, k[0], v[0], g1, b)
        indices = torch.full((bs, span), -1, dtype=torch.int32, device=conv_in.device)
        indices[:, 0] = fla.cache_indices
        core_out, _ = _fused_recurrent(
            q, k, v,
            g=g1.view(1, total, h, d),
            beta=b.view(1, total, h),
            state_pool=pool.recurrent_states[li],
            indices=indices,
            cu_seqlens=fla.cu_seqlens,
            a_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.lower_bound,
            scale=self.scale,
        )
        return core_out

    def _verify(self, conv_in, g1, b, pool, li, fla, journal) -> torch.Tensor:
        """Speculative verify over equal ``1 + k`` spans per request (CUDA-graph safe).

        Outputs every row exactly as decode would, but leaves the recurrent state at the
        ANCHOR row: the kernel's 2-D state indices write row 0 into the live slot and skip
        the draft rows (-1). The conv runs out of place over ``window | rows`` and writes
        no state; :meth:`commit_verify` sets the window for the accepted prefix.
        """
        h, d, p = self.num_heads, self.head_dim, self.proj_size
        total = conv_in.shape[0]
        live = fla.cache_indices.to(torch.int64)
        n_req = live.numel()
        span = total // n_req
        assert span * n_req == total, "a verify has equal spans of anchor + drafts"
        window = pool.conv_states[li].index_select(0, live)  # [N, C, kernel-1]
        x = torch.cat([window.to(conv_in.dtype), conv_in.view(n_req, span, -1).transpose(1, 2)], dim=-1)
        mixed = torch.nn.functional.conv1d(x, self.conv1d.weight.to(x.dtype), groups=self.conv_dim)
        mixed = (mixed * torch.sigmoid(mixed)).transpose(1, 2).reshape(total, -1)  # silu
        q, k, v = (
            t.reshape(1, total, h, d).contiguous()
            for t in torch.split(mixed, [p, p, p], dim=-1)
        )
        indices = torch.full((n_req, span), -1, dtype=torch.int32, device=conv_in.device)
        indices[:, 0] = fla.cache_indices
        core_out, _ = _fused_recurrent(
            q, k, v,
            g=g1.view(1, total, h, d),
            beta=b.view(1, total, h),
            state_pool=pool.recurrent_states[li],
            indices=indices,
            cu_seqlens=fla.cu_seqlens,
            a_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.lower_bound,
            scale=self.scale,
        )
        journal.kda.append(KDAVerifyRows(self, live, window, conv_in, q, k, v, g1, b))
        return core_out

    def replay(self, k, v, g, beta, state_pool, indices, cu_seqlens) -> None:
        """Advance live states over accepted verify rows (``indices``: read at column 0, write at each
        sequence's last row, -1 elsewhere); the outputs are discarded, so k stands in for q."""
        _fused_recurrent(
            k, k, v, g=g, beta=beta,
            state_pool=state_pool,
            indices=indices,
            cu_seqlens=cu_seqlens,
            a_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.lower_bound,
            scale=self.scale,
        )

    def commit_verify(self, rows: KDAVerifyRows, accepted: list[int], span: int) -> None:
        """Move each request's KDA state from the anchor row to its last accepted row."""
        pool = get_global_ctx().linear_state_pool
        li = pool.local_index(self.layer_id)
        h, d = self.num_heads, self.head_dim
        conv = pool.conv_states[li]
        km1 = conv.shape[-1]
        for i, n in enumerate(accepted):
            base = i * span
            slot = rows.live[i : i + 1]
            seq = torch.cat(
                [rows.window[i], rows.conv_in[base : base + n + 1].transpose(0, 1).to(conv.dtype)],
                dim=-1,
            )
            conv.index_copy_(0, slot, seq[:, -km1:].unsqueeze(0))
            if n == 0:
                continue
            lo, hi = base + 1, base + 1 + n
            # Read the live slot at row 0 and write it back at the last row; -1 skips the rest.
            indices = torch.full((1, n), -1, dtype=torch.int32, device=conv.device)
            indices[0, 0] = slot[0]
            indices[0, n - 1] = slot[0]
            _fused_recurrent(
                rows.q[:, lo:hi], rows.k[:, lo:hi], rows.v[:, lo:hi],
                g=rows.g[lo:hi].reshape(1, n, h, d),
                beta=rows.beta[lo:hi].reshape(1, n, h),
                state_pool=pool.recurrent_states[li],
                indices=indices,
                cu_seqlens=torch.tensor([0, n], dtype=torch.int32, device=conv.device),
                a_log=self.A_log,
                dt_bias=self.dt_bias,
                lower_bound=self.lower_bound,
                scale=self.scale,
            )


def _fused_recurrent(
    q, k, v, g, beta, state_pool, indices, cu_seqlens,
    a_log, dt_bias, lower_bound, scale,
):
    """Decode via the vendored recurrent kernel: gate + beta-sigmoid + q/k l2norm
    in-kernel, state read/written in place at ``indices`` (int32, 1 token/req)."""
    from freetoken.kernel.fla import fused_recurrent_kda

    return fused_recurrent_kda(
        q=q, k=k, v=v, g=g, beta=beta,
        scale=scale,
        initial_state=state_pool,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=indices,
        sigmoid_beta=True,
        a_log=a_log,
        g_bias=dt_bias,
        compute_gate=True,
        lower_bound=lower_bound,
    )


__all__ = ["Glm5NextKDA", "KDAVerifyRows"]
