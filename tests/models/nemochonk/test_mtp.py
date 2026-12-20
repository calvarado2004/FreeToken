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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU BF16 matmul")
def test_tiled_selector_retains_old_keys_and_masks_future():
    from freetoken.models.nemochonk.model import sparse_indices

    keys = torch.zeros((9001, 128), dtype=torch.bfloat16, device="cuda")
    keys[0, 0] = 80
    keys[-17:, 0] = torch.arange(1, 18, device="cuda")
    q = torch.ones(17, 4, 128, dtype=keys.dtype, device="cuda")
    weights = torch.ones(17, 4, dtype=keys.dtype, device="cuda")
    positions = sparse_indices(q, keys, weights, 8984, 2)
    assert positions.sort(dim=1).values.tolist() == [[0, 8984 + i] for i in range(17)]


@torch.inference_mode()
def _run(rank, path):
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig
    from freetoken.engine.engine import Engine
    from freetoken.engine.sample import BatchSamplingArgs
    from freetoken.tokenizer.renderers import select_renderer
    from freetoken.utils.hf import load_tokenizer

    long = bool(os.getenv("NEMOCHONK_LONG"))
    usable = int(os.getenv("NEMOCHONK_USABLE", "262144"))
    slots = usable + 3 if long else 8192
    pages = ((slots + 31) // 32) * 32
    config = EngineConfig(
        path, DistributedInfo(rank, 4), torch.bfloat16, moe_strategy="offload",
        moe_host_pool="numa", expert_load="serial",
        moe_cache_size=int(os.getenv("NEMOCHONK_EXPERT_SLOTS", "13500")) if long else 10000,
        max_running_req=1, max_seq_len_override=slots, num_token_override=pages,
        attention_backend="triton", distributed_timeout=600,
        speculative_algorithm="mtp", speculative_num_steps=3,
    )
    tokenizer = load_tokenizer(path)
    renderer = select_renderer(tokenizer)
    engine = Engine(config)
    page = engine.page_table[0]
    page[:slots] = torch.arange(slots, dtype=torch.int32, device=engine.device)
    pool = torch.zeros((1, slots), dtype=torch.int32, device=engine.device)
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

    def exercise_long():
        # Allocate and touch the entire history. This checks addressing and memory at
        # the limit with synthetic KV, without claiming a full-length quality test.
        assert engine.max_seq_len == config.advertised_context == usable
        draft = spec.proposer.draft
        cache = engine.kv_cache
        for i, (keys, values, index) in enumerate(cache.layers):
            assert len(keys) == (pages + 1 if i % 4 == rank else 8195)
            keys.zero_()
            values.zero_()
            index.normal_()
        for t in draft._draft_kv[:2]:
            t.zero_()
        draft._indices[0].normal_()
        for end in (8191, 8192, usable - 129, usable - 1):
            start = end - 128
            req = Req(torch.zeros(end, dtype=torch.int32), 0, start, 129, 99, SamplingParams(), None)
            engine.model._uid = req.uid
            engine.model._history.clear()
            engine.model._offset = start
            spec.proposer.uid = req.uid
            spec.proposer.start = start - 1
            spec.proposer.tail = torch.zeros(1, 3072, dtype=torch.bfloat16, device=engine.device)
            batch = batch_for(req, "prefill")
            batch.features = spec.feature_sink(batch)
            logits = engine.forward_logits(batch)
            assert torch.isfinite(logits).all()
            first = logits.argmax(-1)
            req.complete_one()
            spec.on_prefill(batch, first)
            pool[0, end] = first[0]
            if end == usable - 129:
                # Measure the cost of scanning the full index without interpreting
                # the acceptance rate on synthetic history as model quality.
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(16):
                    req.widen_pending(3)
                    spec.propose_into([req], pool)
                    step = spec.verify_step(batch_for(req, "verify"), BatchSamplingArgs(None))
                    step.copy_done_event.synchronize()
                    n = int(step.emitted_cpu[0]) + 1
                    req.commit_pending(n)
                    pool[0, req.cached_len] = step.next_tokens_gpu[0, n - 1]
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                if rank == 0:
                    print(f"NANO_LIMIT synthetic steps=16 start={end} ms_per_step={elapsed * 1000 / 16:.2f}")
                spec.release(req)
                continue
            req.widen_pending(3)
            spec.propose_into([req], pool)
            batch = batch_for(req, "verify")
            batch.features = spec.feature_sink(batch)
            logits = engine.forward_logits(batch)
            assert logits.shape == (4, 262144) and torch.isfinite(logits).all()
            assert engine.model._offset == end + 4
            spec.release(req)
            torch.cuda.synchronize()
            print(f"NANO_LIMIT rank={rank} end={end+4} free_MiB={torch.cuda.mem_get_info()[0]//2**20} "
                  f"peak_reserved_MiB={torch.cuda.max_memory_reserved()//2**20}", flush=True)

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
        if long:
            exercise_long()
    finally:
        engine.shutdown()


@pytest.mark.skipif(not os.getenv("NEMOCHONK_MTP_CHECKPOINT"), reason="requires Nano checkpoint and four GPUs")
def test_mtp_tp4():
    torch.multiprocessing.spawn(_run, args=(os.environ["NEMOCHONK_MTP_CHECKPOINT"],), nprocs=4)
