"""DSV4 MoE: sqrtsoftplus/hash router, shared SwiGLU expert, offloaded MXFP4 routed
experts (GPU slot-cache / cpu / hybrid decode paths)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from freetoken.core import get_global_ctx
from freetoken.distributed import DistributedCommunicator
from freetoken.kernel.triton.dsv4.bf16_linear import bf16_linear_fp32
from freetoken.kernel.triton.dsv4.swiglu import fused_swiglu
from freetoken.layers import BaseOP, LinearColParallelMerged, LinearRowParallel, OffloadMoELayer
from freetoken.mm import MM_PAD_SHIFT_VALUE

from .args import DeepseekV4Args

from .parallel import div_tp, tp_size


class Gate(BaseOP):
    """MoE router: sqrtsoftplus scoring + hash routing (first ``n_hash_layers``).

    A vision checkpoint gives every layer a ``bias_vl`` too: the expert-selection bias for
    image rows, which never touches the routing weights. Hash layers keep routing text rows
    through ``tid2eid`` and pick image rows by ``(scores + bias_vl).topk``, mirroring the
    reference ``Gate.forward``.
    """

    def __init__(self, layer_id: int, args: DeepseekV4Args):
        self.topk = args.n_activated_experts
        self.score_func = args.score_func
        self.route_scale = args.route_scale
        self.hash = layer_id < args.n_hash_layers
        vl = args.vision_n_layers > 0
        self.weight = torch.empty(args.n_routed_experts, args.dim, dtype=torch.bfloat16)
        if self.hash:
            self.tid2eid = torch.empty(args.vocab_size, args.n_activated_experts, dtype=torch.int64)
            # present on hash layers of a vision checkpoint, loaded but never applied
            self.bias = torch.empty(args.n_routed_experts, dtype=torch.float32) if vl else None
        else:
            self.bias = torch.empty(args.n_routed_experts, dtype=torch.float32)
        self.bias_vl = torch.empty(args.n_routed_experts, dtype=torch.float32) if vl else None

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor):
        scores = bf16_linear_fp32(x, self.weight)
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        original_scores = scores
        # image rows are the content pad ids of an expanded image span
        image_mask = input_ids >= MM_PAD_SHIFT_VALUE if self.bias_vl is not None else None
        if self.hash:
            if image_mask is None:
                indices = self.tid2eid[input_ids]
            else:
                indices = self.tid2eid[torch.where(image_mask, 0, input_ids)]
                vl_indices = (scores + self.bias_vl).topk(self.topk, dim=-1)[1]
                indices = torch.where(image_mask.unsqueeze(-1), vl_indices.to(indices.dtype), indices)
        else:
            if image_mask is None:
                scores = scores + self.bias
            else:
                scores = scores + torch.where(image_mask.unsqueeze(-1), self.bias_vl, self.bias)
            indices = scores.topk(self.topk, dim=-1)[1]
        weights = original_scores.gather(1, indices)
        if self.score_func != "softmax":
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights * self.route_scale
        return weights, indices


class Expert(BaseOP):
    """Dense SwiGLU expert (the shared expert; routed experts are offloaded FP4).

    Under TP the intermediate dimension splits: ``w1``/``w3`` are column-parallel and
    ``w2`` is row-parallel, so the output is a partial sum. ``MoE.forward`` owns the
    single all-reduce that completes it together with the routed half.
    """

    def __init__(self, dim: int, inter_dim: int, swiglu_limit: float, *, quant_config=None, prefix: str = ""):
        self.w1 = LinearColParallelMerged(dim, [inter_dim], has_bias=False, quant_config=quant_config, prefix=f"{prefix}.w1")
        self.w2 = LinearRowParallel(inter_dim, dim, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.w2")
        self.w3 = LinearColParallelMerged(dim, [inter_dim], has_bias=False, quant_config=quant_config, prefix=f"{prefix}.w3")
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = fused_swiglu(self.w1.forward(x), self.w3.forward(x), self.swiglu_limit, x.dtype)
        # w2's own forward would all-reduce; MoE.forward reduces shared + routed once
        return self.w2.quant_method.apply(self.w2, h)


class DSV4OffloadMoELayer(OffloadMoELayer):
    """Routed MXFP4 experts on the shared offload cache: the base whole-layer
    streaming prefill (grouped inline-dequant GEMM for dense chunks, GEMV
    below the route crossover) and slot-cache / cpu / hybrid decode paths
    (per-route dequant GEMV)."""

    def __init__(self, layer_id: int, args: DeepseekV4Args, *, strategy: str = "offload", decode_target: str = "gpu", quant_config=None, prefix: str = ""):
        super().__init__(
            layer_id=layer_id,
            num_experts=args.n_routed_experts,
            top_k=args.n_activated_experts,
            hidden_size=args.dim,
            # TP splits the routed intermediate dim (weight.expert_inter_slice): each rank's
            # banks hold 1/tp of every expert, and MoE.forward all-reduces the partial sum.
            intermediate_size=div_tp(args.moe_inter_dim, "moe_inter_dim", multiple_of=32),
            renormalize=True,
            # the clamped SwiGLU the reference runs (up to +-limit, gate to max limit); the
            # GGUF MoE path keys on this name and plain "silu" would drop the clamp
            activation="swiglu_clamp",
            limit=args.swiglu_limit,
            strategy=strategy,
            decode_target=decode_target,
            quant_config=quant_config,
            prefix=prefix,
        )

    def _maybe_all_reduce(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Suppress the base class's per-call collective.

        The routed and the shared expert are both partial sums over the same output
        dim, so DSV4 adds them first and all-reduces ONCE in ``MoE.forward``. Letting
        the base reduce here would cost a second collective per layer and would also
        double-count the shared expert.
        """
        return hidden_states

    def _prefill_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        # Whole-layer streaming moves all num_experts rows per layer; a small
        # chunk touches at most T*top_k of them, so below that crossover the
        # decode-style on-demand slot path strictly moves fewer bytes (and
        # keeps short-prompt slot residency -- hence hybrid decode's GPU/CPU
        # route split -- unchanged). Mixing modes across chunks is safe: the
        # streaming buffers disown their borrowed slots on invalidation.
        cache = self.offload_cache
        assert cache is not None

        # A speculative verify is a decode wearing a prefill's clothes. The scheduler
        # marks the batch "prefill" because the block is an extend over several
        # positions, but it carries block_size rows per request, not a prompt -- and it
        # runs on the critical path of every decode step.
        #
        # The path below fetches EVERY missing expert over PCIe, uncapped, with no CPU
        # overlap. That is the right trade for a prompt, where the fetch amortizes over
        # hundreds of tokens. For a 5-row block it moves up to T*top_k experts per layer
        # with nothing hiding the latency: measured at ~0.4s per block against a 0.06s
        # single-token step, which is the whole reason speculation lost to plain decode
        # here rather than a low acceptance rate.
        #
        # Hybrid decode caps the fetch and overlaps the overflow on the CPU pool, which
        # is what a handful of rows wants.
        if (
            getattr(get_global_ctx().batch, "speculative", False)
            and cache.decode_target == "hybrid"
        ):
            return self._decode_routed(hidden_states, topk_weights, topk_ids)
        # unpinned (LOCKED) layers must take the base materialize path: their copy_missing is the whole-layer pageable branch with position == expert id, which ensure_experts's LRU slot remap would contradict (the GEMM would gather other experts' weights)
        # one threshold for all layers (the smallest pool): with overlap prefill, the layers of a chunk must all stream or all take the slot path
        if (
            hidden_states.shape[0] * self.top_k >= min(self.num_experts, *cache.pool_sizes)
            or cache.is_unpinned_layer(self.layer_id)
        ):
            return super()._prefill_routed(hidden_states, topk_weights, topk_ids)
        cache.ensure_experts(self.layer_id, topk_ids)  # in-place expert-id -> slot
        cache.copy_missing()
        if cache.collect_stats:
            cache.record_decode_stats(self.layer_id)
        return self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            topk_ids,
            views=cache.pool_bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=True,
        )


class MoE(BaseOP):
    """Sparse MoE: hash/score router -> offloaded MXFP4 routed experts + shared expert."""

    def __init__(self, layer_id: int, args: DeepseekV4Args, *, strategy: str = "offload", decode_target: str = "gpu", quant_config=None, prefix: str = ""):
        self.dim = args.dim
        self.gate = Gate(layer_id, args)
        self.shared_experts = Expert(args.dim, args.moe_inter_dim, args.swiglu_limit, quant_config=quant_config, prefix=f"{prefix}.shared_experts")
        self.experts = DSV4OffloadMoELayer(layer_id, args, strategy=strategy, decode_target=decode_target, quant_config=quant_config, prefix=f"{prefix}.experts")
        self._comm = DistributedCommunicator() if tp_size() > 1 else None

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        shape = x.size()
        x = x.view(-1, self.dim)
        weights, indices = self.gate.forward(x, input_ids.flatten())
        # Shared expert enqueued before routed_forward: hybrid decode blocks on the
        # CPU pool inside routed_forward, so this GEMM must already be on the stream
        # to overlap the CPU overflow compute.
        shared = self.shared_experts.forward(x)
        # routed_forward may mutate the ids in place (offload decode slot remap);
        # indices.to(int32) always copies (int64 source), so no clone needed here.
        routed = self.experts.routed_forward(
            x, weights.float().contiguous(), indices.to(torch.int32).contiguous()
        )
        out = routed + shared
        # Both halves are partial sums over the split intermediate dim; one collective
        # completes the layer (see DSV4OffloadMoELayer._maybe_all_reduce).
        if self._comm is not None:
            out = self._comm.all_reduce(out)
        return out.view(shape)
