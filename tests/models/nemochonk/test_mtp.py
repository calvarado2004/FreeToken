"""Rollback at every rejection boundary and TP4 greedy verification with real weights."""
import os
import time

import pytest
import torch

from freetoken.models.nemochonk.model import NemoChonkForCausalLM


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_commit_prefix(n):
    model = object.__new__(NemoChonkForCausalLM)
    model._offset = 13
    rows = torch.arange(7 * 3).reshape(7, 3)
    states = torch.arange(4 * 8).reshape(4, 2, 2, 2).float()
    model._history = {"a": ({"k": rows, "v": -rows}, states)}
    model.commit_prefix(9, n)
    conv, state = model._history["a"]
    assert model._offset == 9 + n
    torch.testing.assert_close(conv["k"], rows[n:n + 3])
    torch.testing.assert_close(conv["v"], -rows[n:n + 3])
    torch.testing.assert_close(state, states[n - 1:n])


@torch.inference_mode()
def _run(rank, path):
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig
    from freetoken.engine.engine import Engine
    from freetoken.engine.sample import BatchSamplingArgs
    from freetoken.tokenizer.renderers import select_renderer
    from freetoken.utils.hf import load_tokenizer

    config = EngineConfig(
        path, DistributedInfo(rank, 4), torch.bfloat16, moe_strategy="offload",
        moe_host_pool="numa", expert_load="serial", moe_cache_size=10000,
        max_running_req=1, max_seq_len_override=8192, num_token_override=8192,
        attention_backend="triton", distributed_timeout=600,
        speculative_algorithm="mtp", speculative_num_steps=3,
    )
    tokenizer = load_tokenizer(path)
    renderer = select_renderer(tokenizer)
    engine = Engine(config)
    page = engine.page_table[0]
    page[:8192] = torch.arange(8192, dtype=torch.int32, device=engine.device)
    pool = torch.empty((1, 8192), dtype=torch.int32, device=engine.device)
    spec = engine.spec
    traces = {}
    if os.getenv("NEMOCHONK_TRACE_ROWS"):
        write = engine.model.write

        def trace(streams, update, prefix, role):
            x = write(streams, update, prefix, role)
            if trace.active:
                traces.setdefault((trace.uid, prefix, role), []).append((trace.pos, x.clone()))
            return x

        trace.active = False
        engine.model.write = trace

    def batch_for(req, phase):
        start, end = req.cached_len, req.device_len
        if os.getenv("NEMOCHONK_TRACE_ROWS"):
            trace.uid, trace.pos, trace.active = req.uid, start - req.prompt_len, phase != "prefill"
        batch = Batch(reqs=[req], phase=phase, rows_per_req=4 if phase == "verify" else None)
        batch.padded_reqs = batch.reqs
        batch.input_ids = pool[0, start:end].clone()
        batch.positions = torch.arange(start, end, dtype=torch.int32, device=engine.device)
        batch.out_loc = page[start:end]
        engine.attn_backend.prepare_metadata(batch)
        return batch

    def generate(prompt, uid, use_mtp, budget):
        ids = renderer.render_ids([{"role": "user", "content": prompt}], [], {"reasoning_effort": "low"})
        tensor = torch.tensor(ids, dtype=torch.int32)
        pool[0, :len(ids)] = tensor.to(engine.device)
        for start, end in ((0, 8), (8, len(ids))):
            req = Req(tensor[:end], 0, start, budget, uid, SamplingParams(), None)
            batch = batch_for(req, "prefill")
            if use_mtp:
                batch.features = spec.feature_sink(batch)
            first = engine.forward_logits(batch).argmax(-1)
            req.complete_one()
            if use_mtp:
                spec.on_prefill(batch, first)
        result = [first.item()]
        pool[0, req.cached_len] = first[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        counts = [0] * 4
        while len(result) < budget and result[-1] != tokenizer.eos_token_id:
            if use_mtp:
                req.widen_pending(3)
                spec.propose_into([req], pool)
                batch = batch_for(req, "verify")
                step = spec.verify_step(batch, BatchSamplingArgs(None))
                step.copy_done_event.synchronize()
                accepted = int(step.emitted_cpu[0])
                counts[accepted] += 1
                tokens = step.next_tokens_cpu[0, :accepted + 1].tolist()
            else:
                tokens = [engine.forward_logits(batch_for(req, "decode")).argmax().item()]
            for token in tokens:
                result.append(token)
                if token == tokenizer.eos_token_id or len(result) == budget:
                    break
            req.commit_pending(len(tokens))
            pool[0, req.cached_len] = result[-1]
        elapsed = time.perf_counter() - t0
        if rank == 0:
            print(f"NANO_MTP uid={uid} mtp={use_mtp} tokens={len(result)} "
                  f"tps={(len(result)-1)/elapsed:.3f} histogram={counts}", flush=True)
        if use_mtp:
            spec.release(req)
        return result

    try:
        for i, (prompt, budget) in enumerate((
            ("What is two plus two?", 96),
            ("List the integers from 1 through 200 separated by commas.", 128),
        )):
            base = generate(prompt, i * 2, False, budget)
            mtp = generate(prompt, i * 2 + 1, True, budget)
            matched = next((j for j, (x, y) in enumerate(zip(base, mtp)) if x != y), min(len(base), len(mtp)))
            if rank == 0:
                print(f"NANO_MTP matched greedy prefix {matched}/{len(base)}", flush=True)
                if traces:
                    first = []
                    for (uid, prefix, role), history in traces.items():
                        if uid != i * 2:
                            continue
                        ref = torch.cat([x for _, x in history])
                        other = torch.empty_like(ref)
                        for pos, x in traces[uid + 1, prefix, role]:
                            if pos >= len(ref):
                                break
                            dest = other[pos:pos + len(x)]
                            dest.copy_(x[:len(dest)])
                        diff = (ref[:matched] - other[:matched]).abs().flatten(1).amax(-1)
                        nz = (diff > 0).nonzero()
                        if len(nz):
                            first.append((int(nz[0, 0]), prefix, role, diff[nz[0, 0]].item(), diff.max().item()))
                    print(f"NANO_MTP first changed residuals {sorted(first, key=lambda row: row[0])[:6]}")
            traces.clear()
            assert base == mtp
    finally:
        engine.shutdown()


@pytest.mark.skipif(not os.getenv("NEMOCHONK_MTP_CHECKPOINT"), reason="requires Nano checkpoint and four GPUs")
def test_mtp_tp4():
    torch.multiprocessing.spawn(_run, args=(os.environ["NEMOCHONK_MTP_CHECKPOINT"],), nprocs=4)
