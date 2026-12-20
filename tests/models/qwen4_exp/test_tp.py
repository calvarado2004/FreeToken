"""qwen4_exp tensor parallelism: the shard contract and the reader that feeds it.

The reader is the only place the checkpoint is cut, so the ranks' tensors must tile the TP=1
tensors: per part for the fusions (GDN ``in_proj`` = q|k|v|z|b|a and ``conv1d`` = q|k|v, attention
q|k|v, shared-expert gate|up), which are cut BEFORE they are fused. KV heads are replicated when
tp > num_kv (Qwen4 has 2 KV heads for 4 ranks): each rank takes the head its q heads group under.
Norms, the router, the indexer, hyper-connections and the PLE are replicated.

CPU-only: tiny on-disk checkpoints (test_weight's) and the real Qwen4-35B-A3B head geometry on CPU.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import freetoken.distributed.info as info_mod
from freetoken.distributed import DistributedInfo

from .common import install_quant_config, parsed_config
from .test_weight import AHD, HD, I, KH, KVH, QH, VH, _raw_checkpoint, _write_checkpoint


def _set_tp(size: int, rank: int = 0) -> None:
    info_mod._TP_INFO = DistributedInfo(rank, size)


@pytest.fixture(autouse=True)
def _restore_tp():
    previous = info_mod._TP_INFO
    yield
    info_mod._TP_INFO = previous


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    torch.manual_seed(11)
    folder, _ = _write_checkpoint(tmp_path_factory.mktemp("qwen4_tp"), _raw_checkpoint(), None)
    return folder


def _load(folder: str, tp: int, rank: int = 0) -> dict[str, torch.Tensor]:
    from freetoken.models.qwen4_exp.weight import iter_weights

    _set_tp(tp, rank)
    install_quant_config(folder)
    return {
        name: t.clone()
        for name, t in iter_weights(folder, torch.device("cpu"), include_moe_experts=False, include_non_moe=True, include_vision=False)
    }


GDN = "model.layers.0.linear_attn"
ATTN = "model.layers.1.self_attn"
# fused tensors: the TP=1 part sizes in fusion order; each part is cut 1/tp
FUSED = {
    f"{GDN}.in_proj.weight": (KH * HD, KH * HD, VH * HD, VH * HD, VH, VH),
    f"{GDN}.conv1d.weight": (KH * HD, KH * HD, VH * HD),
    "model.layers.0.mlp.shared_expert.gate_up_proj.weight": (I, I),
    "model.layers.1.mlp.shared_expert.gate_up_proj.weight": (I, I),
}
ROW_SPLIT = (f"{GDN}.A_log", f"{GDN}.dt_bias", "model.embed_tokens.weight", "lm_head.weight")
COL_SPLIT = (f"{GDN}.out_proj.weight", f"{ATTN}.o_proj.weight",
             "model.layers.0.mlp.shared_expert.down_proj.weight", "model.layers.1.mlp.shared_expert.down_proj.weight")


@pytest.mark.parametrize("tp", [2])
def test_rank_tensors_tile_the_tp1_tensors(checkpoint, tp):
    full = _load(checkpoint, 1)
    ranks = [_load(checkpoint, tp, r) for r in range(tp)]
    for rank in ranks:
        assert rank.keys() == full.keys()
    for key, ref in full.items():
        got = [rank[key] for rank in ranks]
        if key in FUSED:
            local = [s // tp for s in FUSED[key]]
            per_rank = [torch.split(g, local, dim=0) for g in got]
            rebuilt = torch.cat([torch.cat([parts[i] for parts in per_rank], dim=0) for i in range(len(local))], dim=0)
        elif key == f"{ATTN}.qkv_proj.weight":
            q = 2 * QH * AHD // tp
            kv = max(1, KVH // tp) * AHD
            parts = [torch.split(g, [q, kv, kv], dim=0) for g in got]
            rebuilt = torch.cat([torch.cat([p[i] for p in parts], dim=0) for i in range(3)], dim=0)
        elif key in ROW_SPLIT:
            rebuilt = torch.cat(got, dim=0)
        elif key in COL_SPLIT:
            rebuilt = torch.cat(got, dim=1)
        else:
            for g in got:
                assert torch.equal(g, ref), f"{key} must be replicated"
            continue
        assert torch.equal(rebuilt, ref), f"{key}: the TP={tp} slices do not tile the TP=1 tensor"


@pytest.mark.parametrize("tp", [2])
def test_rank_tensors_fit_the_rank_model(checkpoint, tp):
    from .common import meta_state_dict

    # the tensors TP cuts; test_weight's synthetic checkpoint is not shape-faithful elsewhere (its PLE
    # projections are arbitrary), and replicated tensors keep their TP=1 shape by the tiling test above
    cut = {*FUSED, *ROW_SPLIT, *COL_SPLIT, f"{ATTN}.qkv_proj.weight"}
    for rank in range(tp):
        loaded = _load(checkpoint, tp, rank)
        model = meta_state_dict(checkpoint)
        assert cut <= loaded.keys()
        for key in sorted(cut):
            tensor = loaded[key]
            if key.endswith(("embed_tokens.weight", "lm_head.weight")):
                # the last vocab shard may be short; the vocab-parallel layers mask rows past the vocab
                assert tensor.shape[0] <= model[key].shape[0] and tensor.shape[1:] == model[key].shape[1:], key
                continue
            assert tuple(tensor.shape) == tuple(model[key].shape), f"rank {rank} {key}: {tuple(tensor.shape)} vs model {tuple(model[key].shape)}"


def test_kv_heads_replicate_to_the_ranks_whose_q_heads_use_them():
    """Qwen4: 16 q heads, 2 KV heads, TP=4 -> ranks 0,1 hold KV head 0 and ranks 2,3 KV head 1."""
    from freetoken.models.qwen4_exp.weight import _tp_slicer

    text = SimpleNamespace(linear_num_key_heads=16, linear_key_head_dim=128, linear_num_value_heads=32,
                           linear_value_head_dim=128, num_key_value_heads=2)
    k = torch.arange(2 * 256, dtype=torch.float32).unsqueeze(1).expand(-1, 8).contiguous()
    q = torch.arange(16 * 512, dtype=torch.float32).unsqueeze(1).expand(-1, 8).contiguous()
    for rank in range(4):
        _set_tp(4, rank)
        cut = _tp_slicer(SimpleNamespace(text_config=text))
        assert torch.equal(cut("model.layers.3.self_attn.k_proj.weight", k), k[rank // 2 * 256:(rank // 2 + 1) * 256])
        # q heads 4r..4r+3 (each with its gate rows) group under KV head (4r) // 8 = r // 2
        assert torch.equal(cut("model.layers.3.self_attn.q_proj.weight", q), q[rank * 2048:(rank + 1) * 2048])


def test_quantized_dense_projections_are_refused_under_tp():
    from freetoken.models.qwen4_exp.weight import _tp_slicer

    _set_tp(2, 0)
    text = SimpleNamespace(linear_num_key_heads=2, linear_key_head_dim=32, linear_num_value_heads=4,
                           linear_value_head_dim=32, num_key_value_heads=2)
    cut = _tp_slicer(SimpleNamespace(text_config=text))
    with pytest.raises(NotImplementedError, match="quantize only the routed experts"):
        cut("model.layers.1.self_attn.o_proj.weight", torch.zeros(4, 4, dtype=torch.float8_e4m3fn))
    with pytest.raises(NotImplementedError, match="quantize only the routed experts"):
        cut("model.layers.1.self_attn.o_proj.weight_scale", torch.ones(1, 1))
    norm = torch.ones(8)
    assert cut("model.layers.1.self_attn.q_norm.weight", norm) is norm


def test_vision_tower_loads_head_sharded_under_tp(checkpoint):
    """The tower rides along under TP: its fused qkv is cut q, k and v by head, so the ranks tile it."""
    from freetoken.models.qwen4_exp.weight import iter_vision_weights

    def load(tp: int, rank: int) -> dict[str, torch.Tensor]:
        _set_tp(tp, rank)
        install_quant_config(checkpoint)
        return dict(iter_weights_with_vision(checkpoint)) | {n: t.clone() for n, t in iter_vision_weights(checkpoint, torch.device("cpu"))}

    full = load(1, 0)
    ranks = [load(2, r) for r in range(2)]
    qkv = "visual.blocks.0.attn.qkv.weight"
    parts = [g[qkv].chunk(3, dim=0) for g in ranks]
    assert torch.equal(torch.cat([torch.cat([p[i] for p in parts]) for i in range(3)]), full[qkv])
    assert all(torch.equal(g["visual.merger.norm.weight"], full["visual.merger.norm.weight"]) for g in ranks)


def iter_weights_with_vision(folder: str):
    from freetoken.models.qwen4_exp.weight import iter_weights

    for name, t in iter_weights(folder, torch.device("cpu"), include_moe_experts=False, include_non_moe=True, include_vision=True):
        if name.startswith("visual."):
            yield name, t.clone()


def test_vision_row_parallel_biases_live_on_rank_zero_only():
    """proj / fc2 biases are added before the all-reduce: rank 0 keeps them, the others carry zeros."""
    from freetoken.models.qwen4_exp.weight import _tp_slicer

    text = SimpleNamespace(linear_num_key_heads=2, linear_key_head_dim=32, linear_num_value_heads=4,
                           linear_value_head_dim=32, num_key_value_heads=2)
    bias, col_bias = torch.arange(8.0) + 1, torch.arange(16.0) + 1
    for rank in range(4):
        _set_tp(4, rank)
        cut = _tp_slicer(SimpleNamespace(text_config=text))
        for name in ("visual.blocks.3.attn.proj.bias", "visual.blocks.3.mlp.linear_fc2.bias", "visual.merger.linear_fc2.bias"):
            assert torch.equal(cut(name, bias), bias if rank == 0 else torch.zeros_like(bias)), (rank, name)
        assert torch.equal(cut("visual.blocks.3.mlp.linear_fc1.bias", col_bias), col_bias[rank * 4:(rank + 1) * 4])
        assert torch.equal(cut("visual.blocks.3.attn.proj.weight", torch.eye(8)), torch.eye(8)[:, rank * 2:(rank + 1) * 2])
        # qkv bias: q, k and v each cut by head
        qkv = torch.arange(24.0)
        want = torch.cat([qkv[o + rank * 2:o + (rank + 1) * 2] for o in (0, 8, 16)])
        assert torch.equal(cut("visual.blocks.3.attn.qkv.bias", qkv), want)
        norm = torch.ones(8)
        assert cut("visual.blocks.3.norm1.weight", norm) is norm


def _qwen4_35b(**overrides):
    """The real Qwen4-35B-A3B text geometry (hidden 2048, 16 q / 2 kv heads of 256, GDN 16 k / 32 v heads of 128)."""
    return parsed_config(
        num_layers=4, head_dim=256, num_q=16, num_kv=2, index_head_dim=128, index_heads=4, hidden=2048,
        linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128,
        num_experts=8, moe_intermediate_size=512, shared_expert_intermediate_size=512, hc_lowrank=256,
        **overrides,
    )


def test_real_geometry_shards_at_tp4():
    from freetoken.kvcache.linear_state_pool import _linear_local_dims
    from freetoken.layers.linear_attn import GatedDeltaNet
    from freetoken.models.qwen4_exp.attention import Qwen4ExpAttention
    from freetoken.models.qwen4_exp.moe import Qwen4ExpMoE
    from freetoken.utils.torch_utils import torch_dtype

    _set_tp(4, 1)
    config = _qwen4_35b()
    with torch_dtype(torch.bfloat16):
        gdn = GatedDeltaNet(2048, 16, 32, 128, 128, 4, 1e-6, layer_id=0, output_gate="sigmoid")
        attn = Qwen4ExpAttention(config, layer_id=3)
        moe = Qwen4ExpMoE(config, layer_id=0)

    # GDN: 4 key heads and 8 value heads per rank
    assert (gdn.num_k_heads, gdn.num_v_heads) == (4, 8)
    assert gdn._in_proj_split == [2 * 512 + 1024, 1024, 8, 8]
    assert tuple(gdn.in_proj.weight.shape) == (2 * 512 + 1024 + 1024 + 16, 2048)
    assert tuple(gdn.conv1d.weight.shape) == (2 * 512 + 1024, 1, 4)
    assert gdn.A_log.shape == (8,) and gdn.dt_bias.shape == (8,)
    assert tuple(gdn.out_proj.weight.shape) == (2048, 1024)
    # the state pool sizes the same per-rank conv / recurrent state
    _n, conv_dim, v_heads, k_heads = _linear_local_dims(config.linear_attention_group(), 4)
    assert (conv_dim, v_heads, k_heads) == (gdn.conv_dim, gdn.num_v_heads, gdn.num_k_heads)

    # attention: 4 q heads (with their gates) and one replicated KV head
    assert (attn.num_q, attn.num_kv) == (4, 1)
    assert tuple(attn.qkv_proj.weight.shape) == (4 * 512 + 2 * 256, 2048)
    assert tuple(attn.o_proj.weight.shape) == (2048, 4 * 256)
    assert tuple(attn.indexer.index_qk_proj.weight.shape) == (5 * 128, 2048), "the indexer is replicated"

    # MoE: the shared expert and the routed experts return partials, reduced once by the block
    assert tuple(moe.shared_expert.gate_up_proj.weight.shape) == (2 * 128, 2048)
    assert tuple(moe.shared_expert.down_proj.weight.shape) == (2048, 128)
    assert moe.shared_expert.down_proj.reduce_results is False
    assert moe.experts.reduce_results is False
    assert moe.experts.quant_method.cfg.local_intermediate == 128


def test_fp8_block_expert_kernel_takes_whole_blocks_per_rank():
    from freetoken.layers.quantization.moe.base import MoEConfig
    from freetoken.layers.quantization.moe.fp8_block import TritonFp8BlockMoEKernel

    kernel = TritonFp8BlockMoEKernel()

    def cfg(tp: int) -> MoEConfig:
        return MoEConfig(num_experts=256, hidden=2048, intermediate=512, top_k=8, tp_size=tp, strategy="hybrid", decode_target="cpu")

    assert kernel.unusable_reason(cfg(4)) is None  # Qwen4-35B-A3B: 512 / 4 = one 128-block per rank
    assert "128-wide blocks" in kernel.unusable_reason(cfg(8))
    layout = kernel.layout(cfg(4))
    assert layout["gate_up"].shape == (256, 2048) and layout["down"].shape == (2048, 128)
    assert layout["gate_up_scale"].shape[0] == 2 and layout["down_scale"].shape[0] == 16


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_residual_mix_receives_reduced_moe_under_tp(tp):
    from freetoken.models.qwen4_exp.model import Qwen4ExpDecoderLayer

    partial = (object(), object(), object())
    reduced = object()
    mixer = SimpleNamespace(mix=lambda hidden, pending: (hidden, hidden, None))
    layer = SimpleNamespace(
        _layer_id=0, ple=None, _is_linear=True,
        attn_hyper_connection=mixer, mlp_hyper_connection=mixer,
        linear_attn=SimpleNamespace(forward=lambda x: x),
        mlp=SimpleNamespace(_tp_size=tp, forward=lambda x: reduced, forward_parts=lambda x: partial),
    )
    _, (output, _) = Qwen4ExpDecoderLayer.forward(layer, torch.ones(1, 4), None)
    assert output is (reduced if tp > 1 else partial)
