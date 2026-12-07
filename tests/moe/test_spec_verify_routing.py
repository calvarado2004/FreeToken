"""An MTP verify batch is phase "prefill", but it must never take whole-layer prefill
streaming: that path is not CUDA-graph capturable and the verify graphs are captured."""

from types import SimpleNamespace

import pytest

import freetoken.layers.moe as moe_mod
from freetoken.layers.moe import OffloadMoELayer


def _layer(monkeypatch, *, speculative: bool, decode_target: str):
    layer = object.__new__(OffloadMoELayer)
    layer.offload_cache = SimpleNamespace(decode_target=decode_target, prefill_overlap=True)
    layer._decode_routed = lambda h, w, ids: "decode"
    batch = SimpleNamespace(speculative=speculative, is_prefill=True)
    monkeypatch.setattr(moe_mod, "get_global_ctx", lambda: SimpleNamespace(batch=batch))
    return layer


@pytest.mark.parametrize("decode_target", ["gpu", "cpu", "hybrid"])
def test_a_verify_takes_the_capturable_decode_path_on_every_target(monkeypatch, decode_target):
    layer = _layer(monkeypatch, speculative=True, decode_target=decode_target)
    assert layer._prefill_routed(None, None, None) == "decode"


def test_a_real_prompt_still_streams_whole_layers(monkeypatch):
    layer = _layer(monkeypatch, speculative=False, decode_target="gpu")
    layer._wait_prefill_overlap = lambda cache: (_ for _ in ()).throw(RuntimeError("streamed"))
    with pytest.raises(RuntimeError, match="streamed"):
        layer._prefill_routed(None, None, None)
