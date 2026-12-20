from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from freetoken.core import Batch


@dataclass
class SchedulerStatusReporter:
    log: Callable[[str], None]
    clock: Callable[[], float] = time.perf_counter
    decode_log_interval: int = 40
    # --moe-collect-stats: one more line per decode log line (the stats since the previous one), or None to skip
    moe_stats: Callable[[], str | None] | None = None
    _last_decode_time: float = field(init=False)
    _decode_forward_count: int = field(default=0, init=False)
    _decode_generated_tokens: int = field(default=0, init=False)
    # Speculative accounting. Acceptance rate is the one number that says whether
    # speculation is paying for itself; tokens/s alone cannot distinguish a good
    # drafter from a cheap one that is always rejected.
    _spec_accepted: int = field(default=0, init=False)
    _spec_drafted: int = field(default=0, init=False)
    # speculative steps since the last decode log: requests stepped and tokens they committed
    _spec_req_steps: int = field(default=0, init=False)
    _spec_tokens: int = field(default=0, init=False)
    # the same since the last take_spec_counts(), which the decode log leaves alone
    _spec_counts: tuple[int, int] = field(default=(0, 0), init=False)
    _spec_blocks: int = field(default=0, init=False)
    # accepted drafts by position in the block: index i counts blocks that kept draft i
    _spec_accepted_per_pos: list = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._last_decode_time = self.clock()
        self.decode_log_interval = max(1, self.decode_log_interval)

    @property
    def spec_totals(self) -> tuple[int, int, int, list[int]]:
        """Cumulative (accepted drafts, verified drafts, blocks, accepted per position)."""
        return self._spec_accepted, self._spec_drafted, self._spec_blocks, list(self._spec_accepted_per_pos)

    def report_batch(
        self,
        batch: Batch,
        *,
        running_reqs: int,
        queue_reqs: int,
        kv_used_pages: int,
        kv_total_pages: int,
        page_size: int,
        mamba_slots: tuple[int, int] | None = None,
        swa_tokens: tuple[int, int] | None = None,
        generated: int | None = None,
        prefill_s: float = 0.0,
    ) -> None:
        """``generated``: tokens a decode step committed; None means one per request."""
        # A speculative step rides the PREFILL path but IS a decode step: reporting
        # it as a prefill would hide the tokens it produced and make decode
        # throughput read as zero while generation is clearly happening.
        if batch.is_prefill and not getattr(batch, "speculative", False):
            self._report_prefill(
                batch,
                running_reqs=running_reqs,
                queue_reqs=queue_reqs,
                kv_used_pages=kv_used_pages,
                kv_total_pages=kv_total_pages,
                mamba_slots=mamba_slots,
                swa_tokens=swa_tokens,
                prefill_s=prefill_s,
            )
        else:
            self._report_decode(
                batch,
                running_reqs=running_reqs,
                queue_reqs=queue_reqs,
                kv_used_pages=kv_used_pages,
                kv_total_pages=kv_total_pages,
                page_size=page_size,
                mamba_slots=mamba_slots,
                swa_tokens=swa_tokens,
                generated=generated,
            )

    def take_spec_counts(self) -> tuple[int, int]:
        """Requests stepped and tokens they committed over the speculative decode steps since the last call."""
        counts, self._spec_counts = self._spec_counts, (0, 0)
        return counts

    def _report_prefill(
        self,
        batch: Batch,
        *,
        running_reqs: int,
        queue_reqs: int,
        kv_used_pages: int,
        kv_total_pages: int,
        mamba_slots: tuple[int, int] | None = None,
        swa_tokens: tuple[int, int] | None = None,
        prefill_s: float,
    ) -> None:
        # Read the schedule-time snapshot: by report time the forward's complete_one() has
        # advanced each req's cached_len to device_len, so reading the reqs here would log
        # decode-state values (#new-token == #reqs, #cached-token == full prompt).
        new_tokens = batch.log_new_tokens
        cached_tokens = batch.log_cached_tokens
        input_throughput = new_tokens / prefill_s if prefill_s > 0 else 0.0
        self.log(
            f"Prefill batch, "
            f"#new-seq: {len(batch.reqs)}, "
            f"#new-token: {new_tokens}, "
            f"#cached-token: {cached_tokens}, "
            f"token usage: {_usage_ratio(kv_used_pages, kv_total_pages):.2f}, "
            f"{_swa_msg(swa_tokens)}"
            f"{_mamba_msg(mamba_slots)}"
            f"#running-req: {running_reqs}, "
            f"#queue-req: {queue_reqs}, "
            f"input throughput (token/s): {input_throughput:.2f}"
        )

    def _report_decode(
        self,
        batch: Batch,
        *,
        running_reqs: int,
        queue_reqs: int,
        kv_used_pages: int,
        kv_total_pages: int,
        page_size: int,
        mamba_slots: tuple[int, int] | None = None,
        swa_tokens: tuple[int, int] | None = None,
        generated: int | None = None,
    ) -> None:
        self._decode_forward_count += 1
        emitted = getattr(batch, "spec_emitted", None)
        if emitted is not None:
            # A speculative step emits a whole accepted block per request, not one
            # token -- counting requests would understate throughput by the very
            # factor speculation is supposed to deliver.
            self._decode_generated_tokens += sum(int(e.numel()) for e in emitted)
            self._spec_accepted += sum(int(e.numel()) - 1 for e in emitted)
            self._spec_drafted += batch.spec_block * len(batch.reqs)
            self._spec_blocks += len(batch.reqs)
            per_pos = self._spec_accepted_per_pos
            if len(per_pos) < batch.spec_block:
                per_pos.extend([0] * (batch.spec_block - len(per_pos)))
            for e in emitted:
                for i in range(int(e.numel()) - 1):
                    per_pos[i] += 1
        else:
            self._decode_generated_tokens += len(batch.reqs) if generated is None else generated
            if generated is not None:
                self._spec_req_steps += len(batch.reqs)
                self._spec_tokens += generated
                steps, tokens = self._spec_counts
                self._spec_counts = (steps + len(batch.reqs), tokens + generated)
        if self._decode_forward_count % self.decode_log_interval != 0:
            return

        now = self.clock()
        gap = now - self._last_decode_time
        self._last_decode_time = now
        gen_throughput = self._decode_generated_tokens / gap if gap > 0 else 0.0
        self._decode_generated_tokens = 0
        accept = f"accept len: {self._spec_tokens / self._spec_req_steps:.2f}, " if self._spec_req_steps else ""
        self._spec_req_steps = self._spec_tokens = 0
        self.log(
            f"Decode batch, "
            f"#running-req: {running_reqs}, "
            f"#token: {kv_used_pages * page_size}, "
            f"token usage: {_usage_ratio(kv_used_pages, kv_total_pages):.2f}, "
            f"{_swa_msg(swa_tokens)}"
            f"{_mamba_msg(mamba_slots)}"
            f"gen throughput (token/s): {gen_throughput:.2f}, "
            f"{_spec_msg(self._spec_accepted, self._spec_drafted)}"
            f"{accept}"
            f"#queue-req: {queue_reqs}"
        )
        if self.moe_stats is not None and (line := self.moe_stats()):
            self.log(line)


def _usage_ratio(used: int, total: int) -> float:
    return used / total if total > 0 else 0.0


def _mamba_msg(mamba_slots: tuple[int, int] | None) -> str:
    """GDN-state (mamba) pool occupancy for hybrid models; empty for the rest."""
    if mamba_slots is None:
        return ""
    used, total = mamba_slots
    return f"#mamba-slot: {used}/{total}, mamba usage: {_usage_ratio(used, total):.2f}, "


def _swa_msg(swa_tokens: tuple[int, int] | None) -> str:
    """Window (swa) pool occupancy for SWA models; empty for the rest."""
    if swa_tokens is None:
        return ""
    used, total = swa_tokens
    return f"#swa-token: {used}/{total}, swa usage: {_usage_ratio(used, total):.2f}, "


def _spec_msg(accepted: int, drafted: int) -> str:
    """Speculative acceptance, or nothing at all when not speculating.

    accepted/drafted is what decides whether the drafter earns its cost: a block that
    is usually rejected still pays for the draft pass and the wider verify.
    """
    if drafted <= 0:
        return ""
    return f"spec: {accepted}/{drafted} accepted ({100 * accepted / drafted:.0f}%), "
