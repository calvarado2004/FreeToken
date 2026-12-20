"""Scheduler._commit_appended_block: the reply for a DSV4 dSpark block that is already appended to
the request. Every token gets its own stop check, so an EOS, a stop string or the length limit
inside the block ends the reply at that token, and a stop string completed only by a later token
of the block never ends it early (the merge of prod's dSpark commit with upstream's next_tokens)."""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch

from freetoken.scheduler.scheduler import Scheduler

EOS, ANCHOR = 0, 9
PIECES = {0: "<eos>", 1: "a", 2: "b", 3: " ST", 4: "OP", 5: "c", 9: "<tool>", 100: "P", 101: "Q"}


class _Tok:
    def decode(self, ids):
        return "".join(PIECES[int(i)] for i in ids)


def _scheduler():
    fake = SimpleNamespace(tokenizer=_Tok(), eos_token_ids=frozenset({EOS}), toolcall_anchor_id=ANCHOR)
    fake._match_stop_str = types.MethodType(Scheduler._match_stop_str, fake)
    return fake


def _req(block, *, stop=None, ignore_eos=False, can_decode=True, prompt=(100, 101), max_new=64):
    ids = torch.tensor([*prompt, *block], dtype=torch.int64)
    return SimpleNamespace(
        uid=1, input_ids=ids, max_device_len=len(prompt) + max_new, output_len=max_new,
        can_decode=can_decode, toolcall_anchor_len=None,
        sampling_params=SimpleNamespace(ignore_eos=ignore_eos, stop_strs=stop),
    )


def _commit(req, block):
    return Scheduler._commit_appended_block(_scheduler(), req, torch.tensor(block))


def test_plain_block_is_emitted_whole():
    msg = _commit(_req([1, 2, 5]), [1, 2, 5])
    assert msg.next_tokens == [1, 2, 5] and not msg.finished and msg.finish_reason is None


def test_eos_inside_the_block_ends_the_reply_there():
    msg = _commit(_req([1, EOS, 2, 5]), [1, EOS, 2, 5])
    assert msg.next_tokens == [1, EOS]
    assert msg.finished and msg.finish_reason == "stop" and msg.matched_stop is None


def test_ignore_eos_keeps_going():
    msg = _commit(_req([1, EOS, 2], ignore_eos=True), [1, EOS, 2])
    assert msg.next_tokens == [1, EOS, 2] and not msg.finished


def test_stop_string_completed_inside_the_block_ends_it_at_that_token():
    msg = _commit(_req([1, 3, 4, 5, 2], stop=[" STOP"]), [1, 3, 4, 5, 2])
    assert msg.next_tokens == [1, 3, 4]
    assert msg.finished and msg.finish_reason == "stop" and msg.matched_stop == " STOP"
    assert msg.stop_strs == [" STOP"]


def test_stop_string_is_not_matched_before_the_token_that_completes_it():
    # " ST" alone is no stop; only "OP" completes it, so token 1 must not end the reply
    msg = _commit(_req([3, 1, 2], stop=[" STOP"]), [3, 1, 2])
    assert msg.next_tokens == [3, 1, 2] and not msg.finished


def test_length_limit_ends_at_the_last_token():
    msg = _commit(_req([1, 2, 5], can_decode=False), [1, 2, 5])
    assert msg.next_tokens == [1, 2, 5]
    assert msg.finished and msg.finish_reason == "length"


@pytest.mark.parametrize("pos", [0, 2])
def test_toolcall_anchor_records_the_visible_length(pos):
    block = [1, 2, 5]
    block[pos] = ANCHOR
    req = _req(block)
    _commit(req, block)
    assert req.toolcall_anchor_len == 2 + pos + 1


def test_toolcall_anchor_after_a_stop_is_ignored():
    req = _req([EOS, ANCHOR])
    msg = _commit(req, [EOS, ANCHOR])
    assert msg.next_tokens == [EOS] and req.toolcall_anchor_len is None
