"""Qwen4 under real TP: each sharded block must compute what the TP=1 block computes.

test_tp.py pins how tensors are cut; this runs the cut blocks. Every rank builds the same HF-named
tensors, cuts and fuses them through the production reader (``_tp_slicer`` + ``_DenseReader``) and
runs them on its own GPU with real NCCL collectives: a Gated DeltaNet prefill + decode against the
linear state pool, a QSA attention prefill + decode (dense reference backend, KV head replicated
across rank pairs at TP=4), and the MoE block (shared expert + resident routed experts, one
all-reduce). Rank 0's outputs must match a TP=1 run: a wrong head order, a missed or doubled
all-reduce, or a KV head given to the wrong ranks moves them far outside bf16 round-off.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

REQUIRED_GPUS = 2
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(torch.cuda.device_count() < REQUIRED_GPUS, reason=f"needs {REQUIRED_GPUS} GPUs"),
]

# head counts divisible by 4 so TP=4 runs; Qwen4-35B-A3B's 2 KV heads, so TP=4 replicates them
H, KH, VH, HD = 256, 4, 8, 128
QH, KVH, AHD, IHD = 8, 2, 256, 128
E, TOPK, MI, SI = 4, 2, 256, 256
LM = "model.language_model.layers"
GDN_PREFIX, ATTN_PREFIX, MOE_PREFIX = "model.layers.0.linear_attn", "model.layers.3.self_attn", "model.layers.0.mlp"


def _hf():
    from .common import hf_config

    return hf_config(
        num_layers=4, head_dim=AHD, num_q=QH, num_kv=KVH, index_head_dim=IHD, index_heads=4, hidden=H,
        linear_num_key_heads=KH, linear_num_value_heads=VH, linear_key_head_dim=HD, linear_value_head_dim=HD,
        num_experts=E, num_experts_per_tok=TOPK, moe_intermediate_size=MI, shared_expert_intermediate_size=SI,
    )


def _hf_tensors() -> dict[str, torch.Tensor]:
    """The checkpoint tensors of one GDN, one QSA and one MoE block, identical on every rank."""
    g = torch.Generator().manual_seed(0)

    def w(*shape, scale=0.05):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)

    conv = 2 * KH * HD + VH * HD
    gdn, attn, mlp = f"{LM}.0.linear_attn", f"{LM}.3.self_attn", f"{LM}.0.mlp"
    return {
        f"{gdn}.in_proj_qkv.weight": w(conv, H), f"{gdn}.in_proj_z.weight": w(VH * HD, H),
        f"{gdn}.in_proj_b.weight": w(VH, H), f"{gdn}.in_proj_a.weight": w(VH, H),
        f"{gdn}.conv1d.weight": w(conv, 1, 4, scale=0.3), f"{gdn}.norm.weight": 1 + w(HD),
        f"{gdn}.A_log": torch.rand(VH, generator=g).log(), f"{gdn}.dt_bias": torch.randn(VH, generator=g) * 0.1,
        f"{gdn}.out_proj.weight": w(H, VH * HD),
        f"{attn}.q_proj.weight": w(2 * QH * AHD, H), f"{attn}.k_proj.weight": w(KVH * AHD, H),
        f"{attn}.v_proj.weight": w(KVH * AHD, H), f"{attn}.o_proj.weight": w(H, QH * AHD),
        f"{attn}.q_norm.weight": w(AHD), f"{attn}.k_norm.weight": w(AHD),
        f"{attn}.indexer.index_qk_proj.weight": w(5 * IHD, H),
        f"{attn}.indexer.q_layernorm.weight": w(IHD), f"{attn}.indexer.k_layernorm.weight": w(IHD),
        f"{mlp}.gate.weight": w(E, H, scale=0.5), f"{mlp}.shared_expert_gate.weight": w(1, H),
        f"{mlp}.shared_expert.gate_proj.weight": w(SI, H), f"{mlp}.shared_expert.up_proj.weight": w(SI, H),
        f"{mlp}.shared_expert.down_proj.weight": w(H, SI),
    }


def _experts() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(1)
    gate_up = (torch.randn(E, 2 * MI, H, generator=g) * 0.05).to(torch.bfloat16)
    down = (torch.randn(E, H, MI, generator=g) * 0.05).to(torch.bfloat16)
    return gate_up, down


def _rank_state(hf) -> dict[str, torch.Tensor]:
    """Model-named tensors for this rank, through the production cut + fusion."""
    from freetoken.models.qwen4_exp.weight import _DenseReader, _rename, _tp_slicer
    from freetoken.models.register import get_model_spec

    reader = _DenseReader(None, get_model_spec("Qwen4MoeForConditionalGeneration").packed_modules_mapping)
    cut = _tp_slicer(hf)
    out = {}
    for raw, tensor in _hf_tensors().items():
        name = _rename(raw)
        if cut is not None:
            tensor = cut(name, tensor)
        emitted = reader.add(name, tensor)
        out.update({name: tensor} if emitted is None else dict(emitted))
    assert not reader.pending, reader.missing()
    return out


def _load(op, state: dict[str, torch.Tensor], prefix: str, dev) -> None:
    own = op.state_dict()
    op.load_state_dict({k[len(prefix) + 1:]: v.to(dev, own[k[len(prefix) + 1:]].dtype) for k, v in state.items() if k.startswith(prefix + ".")})


def _run_rank(rank: int, tp: int, init_file: str, out: str) -> None:
    import torch.distributed as dist

    import freetoken.core as core
    from freetoken.core import Batch, Context, Req, SamplingParams
    from freetoken.distributed import ParallelGroup, ParallelState, TorchDistributedImpl, set_parallel_state, set_tp_info
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.layers.linear_attn import GatedDeltaNet
    from freetoken.models.qwen4_exp.attention import Qwen4ExpAttention, TorchDenseQSAReference
    from freetoken.models.qwen4_exp.config import parse_config
    from freetoken.models.qwen4_exp.moe import Qwen4ExpMoE
    from freetoken.utils.torch_utils import torch_dtype

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=tp)
    set_tp_info(rank=rank, size=tp)
    group = ParallelGroup(rank, tp, impl=TorchDistributedImpl())
    set_parallel_state(ParallelState(tp=group))
    dev, dtype = torch.device("cuda", rank), torch.bfloat16
    hf = _hf()
    config = parse_config(hf)
    state = _rank_state(hf)

    with torch.device(dev), torch_dtype(dtype):
        gdn = GatedDeltaNet(H, KH, VH, HD, HD, 4, config.rms_norm_eps, layer_id=0, output_gate="sigmoid")
        attn = Qwen4ExpAttention(config, layer_id=3)
        moe = Qwen4ExpMoE(config, layer_id=0)
    _load(gdn, state, GDN_PREFIX, dev)
    _load(attn, state, ATTN_PREFIX, dev)
    _load(moe, state, MOE_PREFIX, dev)
    gate_up, down = _experts()
    step = MI // tp
    rows = slice(rank * step, (rank + 1) * step)
    moe.experts._expert_banks = {
        "gate_up": torch.cat([gate_up[:, :MI][:, rows], gate_up[:, MI:][:, rows]], dim=1).to(dev),
        "down": down[:, :, rows].contiguous().to(dev),
    }
    moe.experts._expert_alphas = None

    ctx = Context(page_size=64)
    ctx.linear_state_pool = LinearStatePool(config.linear_attention_group(), 8, dtype, dev, tp_size=tp)
    ctx.attn_backend = TorchDenseQSAReference(config, num_slots=8, max_len=64, device=dev, dtype=dtype)
    core._GLOBAL_CTX = ctx

    lengths = [9, 5]
    reqs = [
        Req(input_ids=torch.zeros(n, dtype=torch.int32), table_idx=i + 1, cached_len=0,
            output_len=1, uid=i, sampling_params=SamplingParams(), cache_handle=None)
        for i, n in enumerate(lengths)
    ]
    g = torch.Generator().manual_seed(2)
    x_prefill = (torch.randn(sum(lengths), H, generator=g) * 0.5).to(dtype).to(dev)
    x_decode = (torch.randn(len(lengths), H, generator=g) * 0.5).to(dtype).to(dev)
    positions = torch.cat([torch.arange(n) for n in lengths]).to(dev)
    decode_positions = torch.tensor(lengths, device=dev)
    results = {}

    prefill = Batch(reqs=reqs, phase="prefill")
    prefill.padded_reqs = reqs
    attn_prefill = SimpleNamespace(padded_reqs=[SimpleNamespace(extend_len=n, cached_len=0, table_idx=i + 1) for i, n in enumerate(lengths)],
                                   get_attn_positions=lambda: positions)
    with torch.no_grad(), ctx.forward_batch(prefill):
        results["gdn_prefill"] = gdn.forward(x_prefill)
        results["attn_prefill"] = attn.forward(x_prefill, attn_prefill)
        results["moe_prefill"] = moe.forward(x_prefill.clone())

    decode = Batch(reqs=reqs, phase="decode")
    decode.padded_reqs = reqs
    attn_decode = SimpleNamespace(padded_reqs=[SimpleNamespace(extend_len=1, cached_len=n, table_idx=i + 1) for i, n in enumerate(lengths)],
                                  get_attn_positions=lambda: decode_positions)
    with torch.no_grad(), ctx.forward_batch(decode):
        results["gdn_decode"] = gdn.forward(x_decode)
        results["attn_decode"] = attn.forward(x_decode, attn_decode)
        results["moe_decode"] = moe.forward(x_decode.clone())

    torch.cuda.synchronize()
    if rank == 0:
        torch.save({k: v.float().cpu() for k, v in results.items()}, out)
    dist.barrier()
    dist.destroy_process_group()


def _run(tp: int, tmp: str) -> dict[str, torch.Tensor]:
    import torch.multiprocessing as mp

    out = os.path.join(tmp, f"out-tp{tp}.pt")
    init_file = os.path.join(tmp, f"init-tp{tp}")
    mp.start_processes(_run_rank, args=(tp, init_file, out), nprocs=tp, start_method="spawn", join=True)
    return torch.load(out)


@pytest.mark.parametrize("tp", [t for t in (2, 4) if t <= torch.cuda.device_count()])
def test_sharded_blocks_match_single_rank(tmp_path, tp):
    ref = _run(1, str(tmp_path))
    got = _run(tp, str(tmp_path))
    assert ref.keys() == got.keys()
    for name in ref:
        err = (got[name] - ref[name]).abs().max().item()
        scale = ref[name].abs().max().item() + 1e-8
        assert scale > 1e-3, f"{name}: the TP=1 output is ~0, the comparison would prove nothing"
        assert err / scale < 3e-2, f"TP={tp} {name} diverges from TP=1: max err {err} (scale {scale})"
