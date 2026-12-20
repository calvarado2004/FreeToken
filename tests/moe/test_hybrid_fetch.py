"""Hybrid decode's bandwidth-matched fetch split.

Covers the profile reader of --moe-hybrid-max-fetch auto, which turns the `ft bench bw`
row of each MoE layer kind into a fetch fraction.
"""

import json
import os

import pytest
from freetoken.moe.offload_cache import OffloadMoeCache
from types import SimpleNamespace
from freetoken.engine.engine import Engine

from freetoken.moe.bench_profile import PROFILE_VERSION, default_profile_path, fetch_fraction, layer_kind_key, load_layer_kinds, locked_fetch_fraction


def test_layer_kind_rows_give_fetch_fractions(tmp_path):
    bf16 = layer_kind_key("bf16", {}, 2048, 768, 8, 12)
    gguf = layer_kind_key("gguf", {"gate_up_type": 12, "down_type": 14}, 2048, 768, 8, 12)
    assert gguf == "gguf[down_type=14,gate_up_type=12]:2048x768:top8:t12"
    prof = {
        "version": PROFILE_VERSION,
        "gpu": {"name": "FAKE GPU"},
        "layer_kinds": {
            bf16: {"cpu_moe_gbs": 100.0, "pcie_gather_gbs": 40.0},
            # overlapped (contended) pair wins over the standalone numbers when present
            gguf: {"cpu_moe_gbs": 100.0, "pcie_gather_gbs": 40.0, "cpu_moe_overlap_gbs": 90.0, "pcie_gather_overlap_gbs": 30.0},
        },
    }
    path = tmp_path / "benchbw.json"
    path.write_text(json.dumps(prof))
    rows = load_layer_kinds(path=str(path))
    # standalone fallback: full-contention assumption -> pcie / cpu
    assert fetch_fraction(rows[bf16]) == pytest.approx(0.4)
    # overlapped pair preferred: pcie_ov / (pcie_ov + cpu_ov)
    assert fetch_fraction(rows[gguf]) == pytest.approx(0.25)
    # a locked layer's fetch adds a memcpy at the CPU MoE rate before the gather: p / (2p + c), from the same pair
    assert locked_fetch_fraction(rows[bf16]) == pytest.approx(40 / 180)
    assert locked_fetch_fraction(rows[gguf]) == pytest.approx(30 / 150)
    # another thread count is another kind
    assert layer_kind_key("bf16", {}, 2048, 768, 8, 6) not in rows
    # a profile from different hardware is ignored
    assert load_layer_kinds(gpu_name="OTHER", path=str(path)) is None
    # so is one of another version
    path.write_text(json.dumps({**prof, "version": PROFILE_VERSION - 1}))
    assert load_layer_kinds(path=str(path)) is None


def test_profile_lookup_prefers_the_gpu_uuid_file(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("FREETOKEN_BENCHBW_PATH", raising=False)
    uuid = "GPU-2f3a9b1c-0000-1111-2222-333344445555"

    def write(path, name, row):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"version": PROFILE_VERSION, "gpu": {"name": name}, "layer_kinds": {"k": row}}, f)

    # legacy single file only: used when the name matches, ignored otherwise
    write(default_profile_path(), "FAKE GPU", "legacy")
    assert load_layer_kinds(gpu_name="FAKE GPU", gpu_uuid=uuid) == {"k": "legacy"}
    assert load_layer_kinds(gpu_name="OTHER", gpu_uuid=uuid) is None
    # this card's own file wins over the legacy one
    write(default_profile_path(uuid), "FAKE GPU", "card")
    assert load_layer_kinds(gpu_name="FAKE GPU", gpu_uuid=uuid) == {"k": "card"}


def test_explicit_hybrid_fetch_fraction_overrides_profile_and_fixed_cap():
    engine = Engine.__new__(Engine)
    config = SimpleNamespace(
        moe_hybrid_fetch_fraction=0.24,
        moe_hybrid_max_fetch=1,
    )
    cache = SimpleNamespace(
        num_experts=256,
        hybrid_max_fetch=1,
        hybrid_fetch_fraction=0.0,
    )

    engine._resolve_hybrid_fetch(config, cache)

    assert cache.hybrid_max_fetch == 256
    assert cache.hybrid_fetch_fraction == pytest.approx(0.24)


@pytest.mark.parametrize("fraction", [float("nan"), float("inf"), -0.01, 1.01])
def test_explicit_hybrid_fetch_fraction_rejects_invalid_programmatic_config(fraction):
    engine = Engine.__new__(Engine)
    config = SimpleNamespace(
        moe_hybrid_fetch_fraction=fraction,
        moe_hybrid_max_fetch=-1,
    )
    cache = SimpleNamespace(
        num_experts=256,
        hybrid_max_fetch=-1,
        hybrid_fetch_fraction=0.0,
    )

    with pytest.raises(ValueError, match="finite and in \\[0, 1\\]"):
        engine._resolve_hybrid_fetch(config, cache)


def test_new_prefill_fence_supersedes_old_release_events():
    # A verify-graph capture must not wait on release events the eager warm-up recorded.
    cache = object.__new__(OffloadMoeCache)
    cache.prefill_overlap = True
    cache.prefill_copy_stream = None
    cache.prefill_hit_d2d = False
    cache._prefill_buffer_has_release_event = [True, True]

    cache.begin_prefill()

    assert cache._prefill_buffer_has_release_event == [False, False]
