from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from freetoken.distributed import DistributedCommunicator, get_tp_info
from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add, shared_gate_sigmoid
from freetoken.models.qwen3_5_moe.moe import Qwen3_5MoE
from freetoken.utils import aux_stream, if_runs_in_parallel, maybe_run_parallel

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


class Qwen4ExpMoE(Qwen3_5MoE):
    """Qwen3_5MoE with the shared-expert gate on triton instead of gemv + sigmoid + mul + add.

    Same weights, same state dict. The gate reduction stays ahead of the routed experts, which may write into ``hidden_states`` in place.
    Inside a captured graph the shared expert runs on the aux stream beside the routed experts.
    Under TP both branches return rank partials (the shared down projection and the routed experts
    skip their own all-reduce) and the gated sum is all-reduced once, on the main stream: two
    collectives on two streams could be issued in a different order per rank and hang NCCL.
    """

    def __init__(self, config: ModelConfig, layer_id: int | None = None, *, prefix: str = ""):
        super().__init__(config, layer_id, prefix=prefix)
        self._aux_stream = aux_stream() if torch.cuda.is_available() else None
        self._aux_events = (torch.cuda.Event(), torch.cuda.Event()) if torch.cuda.is_available() else (None, None)
        self._tp_size = get_tp_info().size
        if self._tp_size > 1:
            self.shared_expert.down_proj.reduce_results = False
            self.experts.reduce_results = False
            self._comm = DistributedCommunicator()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        x = hidden_states.view(-1, hidden_dim)

        def shared():
            return self.shared_expert.forward(x), shared_gate_sigmoid(x, self.shared_expert_gate.weight.view(-1))

        def routed():
            # in parallel the experts get their own copy: they may write into their input while the shared branch reads x
            y = x.clone() if if_runs_in_parallel(self._aux_stream) else x
            return self.experts.forward(hidden_states=y, router_logits=self.gate.forward(y))

        (shared_out, gate), routed_out = maybe_run_parallel(shared, routed, *self._aux_events, self._aux_stream)
        # routed + sigmoid(gate) * shared is linear in both partials, so one all-reduce of the sum is exact
        out = shared_gate_mul_add(routed_out, shared_out, gate)
        if self._tp_size > 1:
            out = self._comm.all_reduce(out)
        return out.view(num_tokens, hidden_dim)


__all__ = ["Qwen4ExpMoE"]
