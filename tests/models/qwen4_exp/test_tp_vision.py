"""Qwen4's vision tower under real TP: the head-sharded tower must encode what the TP=1 tower encodes.

The tower is built from the same TP-aware layers as the text model (qkv by head, fc1 rows, proj /
fc2 columns, all-reduced). Every rank cuts the same HF-named tensors through the production
``_tp_slicer`` and runs the tower on its own GPU with real NCCL. Biases are large and nonzero on
purpose: a row-parallel bias left on every rank is summed tp times by the all-reduce, and a q|k|v
cut that crosses the fused boundaries scrambles heads; both move the output far outside bf16
round-off.
"""

from __future__ import annotations

import os

import pytest
import torch

REQUIRED_GPUS = 2
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(torch.cuda.device_count() < REQUIRED_GPUS, reason=f"needs {REQUIRED_GPUS} GPUs"),
]

HID, HEADS, INTER, DEPTH, OUT, MERGE = 128, 8, 256, 2, 64, 2


def _vc():
    from freetoken.models.qwen3_vl import VisionConfig

    return VisionConfig(
        hidden_size=HID, depth=DEPTH, num_heads=HEADS, intermediate_size=INTER, patch_size=16, temporal_patch_size=2,
        spatial_merge_size=MERGE, num_position_embeddings=16, out_hidden_size=OUT, in_channels=3,
    )


def _hf_tensors() -> dict[str, torch.Tensor]:
    """The tower's checkpoint tensors, ``model.visual.*`` named, identical on every rank."""
    g = torch.Generator().manual_seed(0)

    def w(*shape, scale=0.05):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)

    merged = HID * MERGE**2
    out = {
        "model.visual.patch_embed.proj.weight": w(HID, 3, 2, 16, 16, scale=0.02),
        "model.visual.patch_embed.proj.bias": w(HID),
        "model.visual.pos_embed.weight": w(16, HID),
        "model.visual.merger.norm.weight": 1 + w(HID), "model.visual.merger.norm.bias": w(HID),
        "model.visual.merger.linear_fc1.weight": w(merged, merged), "model.visual.merger.linear_fc1.bias": w(merged, scale=0.5),
        "model.visual.merger.linear_fc2.weight": w(OUT, merged), "model.visual.merger.linear_fc2.bias": w(OUT, scale=0.5),
    }
    for i in range(DEPTH):
        b = f"model.visual.blocks.{i}"
        out.update({
            f"{b}.norm1.weight": 1 + w(HID), f"{b}.norm1.bias": w(HID),
            f"{b}.norm2.weight": 1 + w(HID), f"{b}.norm2.bias": w(HID),
            f"{b}.attn.qkv.weight": w(3 * HID, HID), f"{b}.attn.qkv.bias": w(3 * HID, scale=0.5),
            f"{b}.attn.proj.weight": w(HID, HID), f"{b}.attn.proj.bias": w(HID, scale=0.5),
            f"{b}.mlp.linear_fc1.weight": w(INTER, HID), f"{b}.mlp.linear_fc1.bias": w(INTER, scale=0.5),
            f"{b}.mlp.linear_fc2.weight": w(HID, INTER), f"{b}.mlp.linear_fc2.bias": w(HID, scale=0.5),
        })
    return out


def _run_rank(rank: int, tp: int, init_file: str, out: str) -> None:
    import torch.distributed as dist

    from freetoken.distributed import ParallelGroup, ParallelState, TorchDistributedImpl, set_parallel_state, set_tp_info
    from freetoken.models.qwen3_vl import Qwen3VLVisionModel
    from freetoken.models.qwen4_exp.weight import _rename, _tp_slicer
    from freetoken.utils.torch_utils import torch_dtype

    from .common import hf_config

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=tp)
    set_tp_info(rank=rank, size=tp)
    group = ParallelGroup(rank, tp, impl=TorchDistributedImpl())
    set_parallel_state(ParallelState(tp=group))
    dev = torch.device("cuda", rank)
    cut = _tp_slicer(hf_config(num_layers=4))
    with torch.device(dev), torch_dtype(torch.bfloat16):
        tower = Qwen3VLVisionModel(_vc(), group=group)
    state = {}
    for raw, tensor in _hf_tensors().items():
        name = _rename(raw)
        state[name.removeprefix("visual.")] = tensor if cut is None else cut(name, tensor)
    own = tower.state_dict()
    assert own.keys() == state.keys(), own.keys() ^ state.keys()
    tower.load_state_dict({k: v.to(dev, own[k].dtype) for k, v in state.items()})

    g = torch.Generator().manual_seed(3)
    # two images in one call: attention must stay within each image on every rank
    grids = [[1, 8, 8], [1, 4, 6]]
    rows = sum(t * h * w for t, h, w in grids)
    feature = torch.randn(rows, 3 * 2 * 16 * 16, generator=g).to(torch.bfloat16).to(dev)
    with torch.no_grad():
        emb = torch.cat([tower.forward(feature[:64], [grids[0]]), tower.forward(feature[64:], [grids[1]])])
    torch.cuda.synchronize()
    if rank == 0:
        torch.save(emb.float().cpu(), out)
    dist.barrier()
    dist.destroy_process_group()


def _run(tp: int, tmp: str) -> torch.Tensor:
    import torch.multiprocessing as mp

    out = os.path.join(tmp, f"vision-tp{tp}.pt")
    mp.start_processes(_run_rank, args=(tp, os.path.join(tmp, f"init-vision-tp{tp}"), out), nprocs=tp, start_method="spawn", join=True)
    return torch.load(out)


@pytest.mark.parametrize("tp", [t for t in (2, 4) if t <= torch.cuda.device_count()])
def test_sharded_tower_matches_single_rank(tmp_path, tp):
    ref = _run(1, str(tmp_path))
    got = _run(tp, str(tmp_path))
    assert ref.shape == got.shape == ((64 + 24) // MERGE**2, OUT)
    scale = ref.abs().max().item()
    assert scale > 1e-2, "the TP=1 output is ~0, the comparison would prove nothing"
    err = (got - ref).abs().max().item()
    assert err / scale < 3e-2, f"TP={tp} vision tower diverges from TP=1: max err {err} (scale {scale})"
