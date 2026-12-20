"""Speculative decoding under TP: every rank must commit rank 0's drafts and verify results.

Ranks draft and verify on their own copies of the logits, and a near-tie can break differently per
rank; SpecRunner._from_rank0 sends rank 0's integers through the bf16-only TP all-reduce as exact
7-bit digits. Each rank starts from different ids (the divergence it guards against), including the
-1 pads and the largest vocabulary ids, and must end with rank 0's, bit for bit.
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


def _ids(rank: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(100 + rank)
    t = torch.randint(0, 248320, (6, 4), generator=g)
    t[0, 3] = -1
    t[1, 0] = 248319
    t[2, 2] = (1 << 20) - 1
    t[3, 1] = -(1 << 20)
    return t


def _run_rank(rank: int, tp: int, init_file: str, out: str) -> None:
    import torch.distributed as dist

    from freetoken.distributed import ParallelGroup, ParallelState, TorchDistributedImpl, set_parallel_state, set_tp_info
    from freetoken.spec.runner import SpecRunner

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=tp)
    set_tp_info(rank=rank, size=tp)
    set_parallel_state(ParallelState(tp=ParallelGroup(rank, tp, impl=TorchDistributedImpl())))
    runner = object.__new__(SpecRunner)  # only the agreement path, no engine
    runner._tp_size, runner._comm = tp, None
    dev = torch.device("cuda", rank)
    got = {
        "drafts": runner._from_rank0(_ids(rank).to(dev)).cpu(),
        "emitted": runner._from_rank0(torch.tensor([3, 0, 1, 4, 2, 1], device=dev) + rank).cpu(),
        "int32": runner._from_rank0(_ids(rank).to(dev, torch.int32)).cpu(),
    }
    torch.save(got, out.format(rank=rank))
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("tp", [t for t in (2, 4) if t <= torch.cuda.device_count()])
def test_every_rank_takes_rank0s_tokens(tmp_path, tp):
    import torch.multiprocessing as mp

    out = os.path.join(tmp_path, "rank{rank}.pt")
    mp.start_processes(_run_rank, args=(tp, os.path.join(tmp_path, "init"), out), nprocs=tp, start_method="spawn", join=True)
    want = {"drafts": _ids(0), "emitted": torch.tensor([3, 0, 1, 4, 2, 1]), "int32": _ids(0).to(torch.int32)}
    for rank in range(tp):
        got = torch.load(out.format(rank=rank))
        for name, ref in want.items():
            assert got[name].dtype == ref.dtype, (rank, name)
            assert torch.equal(got[name], ref), f"rank {rank} {name} differs from rank 0's"
