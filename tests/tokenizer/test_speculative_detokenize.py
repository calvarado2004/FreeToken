import pytest

from freetoken.message import DetokenizeMsg
from freetoken.tokenizer.detokenize import DetokenizeManager


class _PieceTokenizer:
    eos_token_id = 0

    _pieces = {
        0: "<eos>",
        1: "pres",
        2: "idencia",
        3: " de",
        4: " López",
        5: " Obrador",
        6: ".",
        7: " STOP",
    }

    def batch_decode(self, rows):
        return ["".join(self._pieces[token] for token in row) for row in rows]


def _manager() -> DetokenizeManager:
    return DetokenizeManager(_PieceTokenizer(), frozenset({0}))


def test_speculative_block_emits_each_token_once():
    manager = _manager()

    chunks = manager.detokenize([DetokenizeMsg(uid=7, next_tokens=[1, 2, 3, 4, 5], finished=False)])

    assert chunks == ["presidencia de López Obrador"]


def test_coalesced_messages_for_one_request_do_not_repeat_prefixes():
    manager = _manager()

    chunks = manager.detokenize(
        [
            DetokenizeMsg(uid=9, next_tokens=[1, 2], finished=False),
            DetokenizeMsg(uid=9, next_tokens=[3, 4, 5], finished=False),
            DetokenizeMsg(uid=9, next_tokens=[0], finished=True),
        ]
    )

    assert chunks == ["presidencia", " de López Obrador", ""]
    assert 9 not in manager.decode_map


def test_finished_block_counts_text_before_eos_once():
    manager = _manager()

    chunks = manager.detokenize(
        [DetokenizeMsg(uid=11, next_tokens=[1, 2, 6, 0], finished=True, finish_reason="stop")]
    )

    assert chunks == ["presidencia."]
    assert 11 not in manager.decode_map


@pytest.mark.parametrize("split", [(5,), (1, 1, 1, 1, 1), (2, 3), (4, 1), (1, 4)])
def test_any_block_split_streams_the_same_text_as_plain_decode(split):
    """A verify step may commit 1..k+1 tokens: the streamed text must not depend on how the
    committed tokens were grouped into messages, or on whether they were coalesced."""
    tokens = [1, 2, 3, 4, 5]
    plain = _manager()
    reference = "".join(plain.detokenize([DetokenizeMsg(uid=1, next_tokens=[t], finished=False)])[0] for t in tokens)

    for coalesced in (False, True):
        manager = _manager()
        msgs, at = [], 0
        for n in split:
            msgs.append(DetokenizeMsg(uid=1, next_tokens=tokens[at:at + n], finished=False))
            at += n
        if coalesced:
            got = "".join(manager.detokenize(msgs))
        else:
            got = "".join(manager.detokenize([m])[0] for m in msgs)
        assert got == reference == "presidencia de López Obrador"


def test_stop_string_inside_a_block_is_trimmed_once():
    manager = _manager()

    chunks = manager.detokenize(
        [
            DetokenizeMsg(uid=5, next_tokens=[1, 2], finished=False, stop_strs=[" STOP"]),
            DetokenizeMsg(uid=5, next_tokens=[3, 7], finished=True, finish_reason="stop",
                          matched_stop=" STOP", stop_strs=[" STOP"]),
        ]
    )

    assert "".join(chunks) == "presidencia de"
    assert 5 not in manager.decode_map
