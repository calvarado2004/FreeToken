"""Qwen4 checkpoints whose routed experts were quantized in-house to FP8 block-128 by
scripts/quantize_qwen4_fp8block.py (llm-compressor, compressed-tensors): the contract between
that script's output and FreeToken's readers.

Three layers:

* synthetic, always run: the script's targets against FreeToken's compressed-tensors matcher;
  a small checkpoint in llm-compressor's layout through the dense pass, the routed-expert reader
  and the MTP-head expert reader.
* ``FREETOKEN_QWEN4_FP8B_MODEL`` (the script's output directory): every expert tensor of the real
  checkpoint has the name, dtype and block-scale shape the readers expect, and everything else
  stayed bf16. Header reads only, plus the MTP-head expert reader.
* ``FREETOKEN_QWEN4_BF16_MODEL`` as well (the checkpoint it was quantized from): sampled experts
  dequantize back to their bf16 originals, i.e. the stored ``weight_scale`` multiplies the FP8
  codes, which is how FreeToken applies it.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.layers.quantization import QuantConfig, QuantKind, get_quant_config
from freetoken.layers.quantization.scheme import fp8_block_size

from .common import LM, install_quant_config
from .test_weight import _load, _raw_checkpoint, _write_checkpoint

ROOT = Path(__file__).resolve().parents[3]
BLOCK = 128


def _quant_script():
    spec = importlib.util.spec_from_file_location("quantize_qwen4_fp8block", ROOT / "scripts" / "quantize_qwen4_fp8block.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # module scope imports only argparse / json / os
    return module


QUANT = _quant_script()

# What llm-compressor writes for QuantizationModifier(scheme="FP8_BLOCK", targets=..., ignore=...):
# 128x128 weight blocks, dynamic per-group-128 activations (FreeToken serves the weights only).
CT_FP8_BLOCK_EXPERTS = {
    "quant_method": "compressed-tensors",
    "format": "float-quantized",
    "quantization_status": "compressed",
    "config_groups": {
        "group_0": {
            "format": "float-quantized",
            "targets": QUANT.EXPERT_TARGETS,
            "weights": {"num_bits": 8, "type": "float", "strategy": "block", "block_structure": [BLOCK, BLOCK],
                        "symmetric": True, "dynamic": False},
            "input_activations": {"num_bits": 8, "type": "float", "strategy": "group", "group_size": BLOCK,
                                  "symmetric": True, "dynamic": True},
        },
    },
    "ignore": QUANT.IGNORE,
}


@pytest.fixture(scope="session", autouse=True)
def _tp_info():
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


# ======================================================================================
# the recipe's targets, as FreeToken reads them
# ======================================================================================

ROUTED = [
    f"{LM}.layers.0.mlp.experts.0.gate_proj",
    f"{LM}.layers.0.mlp.experts.0.up_proj",
    f"{LM}.layers.39.mlp.experts.255.down_proj",
    "mtp.layers.0.mlp.experts.0.gate_proj",
    "mtp.layers.0.mlp.experts.255.down_proj",
]

DENSE = [
    *(f"{LM}.layers.3.self_attn.{p}_proj" for p in "qkvo"),
    f"{LM}.layers.3.self_attn.indexer.index_qk_proj",
    *(f"{LM}.layers.0.linear_attn.{p}" for p in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")),
    *(f"{LM}.layers.0.mlp.shared_expert.{p}_proj" for p in ("gate", "up", "down")),
    f"{LM}.layers.0.mlp.shared_expert_gate",
    f"{LM}.layers.0.mlp.gate",
    f"{LM}.layers.1.ple.key_proj",
    f"{LM}.layers.1.ple.value_proj",
    f"{LM}.embed_tokens",
    "lm_head",
    "model.visual.blocks.0.attn.qkv",
    "model.visual.merger.linear_fc1",
    "mtp.fc",
    "mtp.layers.0.self_attn.q_proj",
    "mtp.layers.0.mlp.shared_expert.gate_proj",
    "mtp.layers.0.mlp.gate",
    # containers and stacked tensors are not per-expert projections
    f"{LM}.layers.0.mlp.experts",
    f"{LM}.layers.0.mlp.experts.gate_up_proj",
    f"{LM}.layers.0.mlp.experts.0",
]


@pytest.fixture(scope="module")
def ct_quant() -> QuantConfig:
    return QuantConfig.from_hf({"quantization_config": CT_FP8_BLOCK_EXPERTS})


@pytest.mark.parametrize("name", ROUTED)
def test_recipe_targets_every_routed_expert_as_fp8_block_128(ct_quant, name):
    scheme = ct_quant.scheme_for_name(name)
    assert scheme is not None and scheme.kind is QuantKind.FP8_BLOCK, name
    assert fp8_block_size(scheme) == BLOCK


@pytest.mark.parametrize("name", DENSE)
def test_recipe_leaves_everything_else_bf16(ct_quant, name):
    assert ct_quant.scheme_for_name(name) is None, name


def test_the_name_qwen4_config_probes_is_a_target(ct_quant):
    """parse_config decides expert_quant (and so the MoE path) from this one name."""
    scheme = ct_quant.scheme_for_name("model.language_model.layers.0.mlp.experts.0.gate_proj")
    assert scheme is not None and scheme.kind is QuantKind.FP8_BLOCK


def test_fp8_block_scales_are_read_from_weight_scale(ct_quant):
    stored = ct_quant.stored_tensors(QuantKind.FP8_BLOCK)
    assert stored["weight"].name == "weight"
    assert stored["weight_scale_inv"].name == "weight_scale"
    assert not stored["weight_scale_inv"].reciprocal


# ======================================================================================
# a synthetic checkpoint in llm-compressor's layout, through the real readers
# ======================================================================================

EH, EI, NE = 256, 256, 3  # expert hidden / intermediate (block multiples; EI / 2 is one block for the TP=2 cut), experts per layer
MOE_LAYERS = (0, 1)


def _fp8_block(out: int, inn: int, scale_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    weight = (torch.randn(out, inn) * 0.5).to(torch.float8_e4m3fn)
    scale = (torch.rand(math.ceil(out / BLOCK), math.ceil(inn / BLOCK)) * 0.01 + 0.001).to(scale_dtype)
    return weight, scale


def _ct_experts(prefix: str, scale_dtype: torch.dtype) -> dict[str, torch.Tensor]:
    raw = {}
    for e in range(NE):
        for proj, out, inn in (("gate_proj", EI, EH), ("up_proj", EI, EH), ("down_proj", EH, EI)):
            w, s = _fp8_block(out, inn, scale_dtype)
            raw[f"{prefix}.{e}.{proj}.weight"] = w
            raw[f"{prefix}.{e}.{proj}.weight_scale"] = s
    return raw


def _ct_checkpoint(folder: Path, scale_dtype: torch.dtype) -> tuple[str, dict[str, torch.Tensor]]:
    raw = {k: v for k, v in _raw_checkpoint().items() if ".mlp.experts." not in k}
    for layer in MOE_LAYERS:
        raw.update(_ct_experts(f"{LM}.layers.{layer}.mlp.experts", scale_dtype))
    raw.update(_ct_experts("mtp.layers.0.mlp.experts", scale_dtype))
    path, tensors = _write_checkpoint(folder, raw, CT_FP8_BLOCK_EXPERTS)
    # llm-compressor writes an index, and ShardReader resolves names through it
    weight_map = {}
    for shard in sorted(folder.glob("*.safetensors")):
        with open(shard, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            weight_map.update({name: shard.name for name in json.loads(fh.read(n)) if name != "__metadata__"})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return path, tensors


@pytest.fixture(scope="module", params=[torch.bfloat16, torch.float32], ids=["bf16_scale", "fp32_scale"])
def ct_checkpoint(request, tmp_path_factory):
    torch.manual_seed(5)
    return _ct_checkpoint(tmp_path_factory.mktemp("qwen4_ct_fp8b"), request.param)


def _expert_config():
    return SimpleNamespace(
        architectures=["Qwen4MoeForConditionalGeneration"], num_moe_layers=len(MOE_LAYERS), num_layers=len(MOE_LAYERS),
        num_experts=NE, hidden_size=EH, moe_intermediate_size=EI,
    )


def test_parse_config_reports_fp8_block_experts(ct_checkpoint):
    from freetoken.models.qwen4_exp.config import parse_config
    from freetoken.utils import cached_load_hf_config

    folder, _ = ct_checkpoint
    assert parse_config(cached_load_hf_config(folder)).expert_quant == str(QuantKind.FP8_BLOCK)


def test_dense_pass_is_all_bf16_and_reads_no_expert(ct_checkpoint):
    folder, _ = ct_checkpoint
    loaded = _load(folder)
    assert loaded, "the dense pass emitted nothing"
    for name, tensor in loaded.items():
        assert ".mlp.experts." not in name and not name.startswith("mtp."), name
        assert tensor.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2), name
        assert not name.endswith(("weight_scale", "weight_scale_inv")), name


def test_routed_expert_reader_returns_every_expert_unchanged(ct_checkpoint):
    from freetoken.models.qwen4_exp import iter_expert_pieces

    folder, raw = ct_checkpoint
    install_quant_config(folder)
    pieces = list(iter_expert_pieces(folder, _expert_config(), QuantKind.FP8_BLOCK, parallel=False))
    assert sorted((layer, e) for layer, e, _hi, _p in pieces) == [(li, e) for li in range(len(MOE_LAYERS)) for e in range(NE)]
    for layer, expert, hi, piece in pieces:
        assert hi == expert + 1
        assert set(piece) == {"gate", "up", "down", "gate_scale", "up_scale", "down_scale"}
        base = f"{LM}.layers.{MOE_LAYERS[layer]}.mlp.experts.{expert}"
        for proj in ("gate", "up", "down"):
            assert torch.equal(piece[proj][0].view(torch.uint8), raw[f"{base}.{proj}_proj.weight"].view(torch.uint8))
            assert torch.equal(piece[f"{proj}_scale"][0], raw[f"{base}.{proj}_proj.weight_scale"])


def test_mtp_expert_reader_takes_llm_compressor_scale_names(ct_checkpoint):
    """The MTP head's experts are named like the backbone's; their scale is the dialect's name."""
    from freetoken.models.qwen4_exp.weight import iter_mtp_expert_pieces

    folder, raw = ct_checkpoint
    install_quant_config(folder)
    pieces = list(iter_mtp_expert_pieces(folder))
    assert sorted(e for _l, e, _h, _p in pieces) == list(range(NE))
    for layer, expert, _hi, piece in pieces:
        assert layer == 0
        base = f"mtp.layers.0.mlp.experts.{expert}"
        for proj in ("gate", "up", "down"):
            assert torch.equal(piece[proj][0].view(torch.uint8), raw[f"{base}.{proj}_proj.weight"].view(torch.uint8))
            assert torch.equal(piece[f"{proj}_scale"][0], raw[f"{base}.{proj}_proj.weight_scale"])


def test_mtp_expert_reader_still_takes_official_fp8_names(tmp_path):
    """Qwen/Qwen4-35B-A3B-FP8 stores ``weight_scale_inv`` under the fp8 dialect: unchanged by the dialect lookup."""
    from freetoken.models.qwen4_exp.weight import iter_mtp_expert_pieces

    torch.manual_seed(6)
    raw = {k: v for k, v in _raw_checkpoint().items() if ".mlp.experts." not in k}
    experts = _ct_experts("mtp.layers.0.mlp.experts", torch.float32)
    raw.update({k.replace(".weight_scale", ".weight_scale_inv"): v for k, v in experts.items()})
    official = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [BLOCK, BLOCK],
                "modules_to_not_convert": ["lm_head"]}
    folder, _ = _write_checkpoint(tmp_path, raw, official)
    install_quant_config(folder)
    assert get_quant_config().stored_tensors(QuantKind.FP8_BLOCK)["weight_scale_inv"].name == "weight_scale_inv"
    pieces = list(iter_mtp_expert_pieces(folder))
    assert len(pieces) == NE and all("gate_scale" in p for *_x, p in pieces)


def test_mtp_expert_reader_refuses_a_scale_the_dialect_does_not_name(tmp_path):
    """A compressed-tensors config with ``weight_scale_inv`` tensors is a broken export: refuse it, never serve unscaled codes."""
    from freetoken.models.qwen4_exp.weight import iter_mtp_expert_pieces

    torch.manual_seed(7)
    raw = {k: v for k, v in _raw_checkpoint().items() if ".mlp.experts." not in k}
    experts = _ct_experts("mtp.layers.0.mlp.experts", torch.bfloat16)
    raw.update({k.replace(".weight_scale", ".weight_scale_inv"): v for k, v in experts.items()})
    folder, _ = _write_checkpoint(tmp_path, raw, CT_FP8_BLOCK_EXPERTS)
    install_quant_config(folder)
    with pytest.raises(ValueError, match="format this reader does not support"):
        list(iter_mtp_expert_pieces(folder))


@pytest.mark.parametrize("reader", ["routed", "mtp"])
def test_tp2_expert_pieces_tile_the_tp1_pieces(ct_checkpoint, reader):
    """Each rank holds whole 128-blocks of the intermediate dim: gate / up and their scales by row, down and its scale by column."""
    import freetoken.distributed.info as info_mod
    from freetoken.distributed import DistributedInfo
    from freetoken.models.qwen4_exp import iter_expert_pieces
    from freetoken.models.qwen4_exp.weight import iter_mtp_expert_pieces

    folder, _ = ct_checkpoint
    install_quant_config(folder)

    def read(tp: int, rank: int) -> dict:
        info_mod._TP_INFO = DistributedInfo(rank, tp)
        if reader == "routed":
            pieces = iter_expert_pieces(folder, _expert_config(), QuantKind.FP8_BLOCK, parallel=False)
        else:
            pieces = iter_mtp_expert_pieces(folder)
        return {(layer, e): p for layer, e, _hi, p in pieces}

    previous = info_mod._TP_INFO
    try:
        full = read(1, 0)
        ranks = [read(2, r) for r in range(2)]
    finally:
        info_mod._TP_INFO = previous
    assert full.keys() == ranks[0].keys() == ranks[1].keys()
    for key, ref in full.items():
        for role, t in ref.items():
            axis = 2 if role.startswith("down") else 1  # pieces carry a leading [1] expert dim
            raw = lambda x: x.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else x  # noqa: E731
            parts = [raw(r[key][role]) for r in ranks]
            assert parts[0].shape[axis] * 2 == t.shape[axis], (key, role)
            assert torch.equal(torch.cat(parts, dim=axis), raw(t)), (key, role)


# ======================================================================================
# the real quantized checkpoint (header reads)
# ======================================================================================

FP8B_MODEL = os.environ.get("FREETOKEN_QWEN4_FP8B_MODEL")
BF16_MODEL = os.environ.get("FREETOKEN_QWEN4_BF16_MODEL")
needs_fp8b = pytest.mark.skipif(not FP8B_MODEL, reason="FREETOKEN_QWEN4_FP8B_MODEL is not set")

_ST_FLOAT_SCALES = {"BF16", "F32"}


def _headers(folder: str) -> dict[str, tuple[str, tuple[int, ...], str]]:
    """name -> (safetensors dtype, shape, shard file) for every tensor, from the shard headers."""
    out = {}
    for shard in sorted(Path(folder).glob("*.safetensors")):
        with open(shard, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            for name, meta in json.loads(fh.read(n)).items():
                if name != "__metadata__":
                    out[name] = (meta["dtype"], tuple(meta["shape"]), str(shard))
    return out


def _text_config(folder: str) -> tuple[dict, dict]:
    """(config.json, its text_config)."""
    with open(Path(folder) / "config.json", encoding="utf-8") as fh:
        cfg = json.load(fh)
    return cfg, cfg.get("text_config", cfg)


@pytest.fixture(scope="module")
def fp8b_headers():
    return _headers(FP8B_MODEL)


def _expert_prefixes(text: dict) -> list[str]:
    prefixes = [f"{LM}.layers.{i}.mlp.experts" for i in range(text["num_hidden_layers"])]
    prefixes += [f"mtp.layers.{i}.mlp.experts" for i in range(text.get("mtp_num_hidden_layers") or 0)]
    return prefixes


@needs_fp8b
def test_real_checkpoint_quant_config_matches_the_recipe():
    cfg, _text = _text_config(FP8B_MODEL)
    q = cfg["quantization_config"]
    assert q["quant_method"] == "compressed-tensors"
    quant = QuantConfig.from_hf(cfg)
    for name in ROUTED[:2] + ["mtp.layers.0.mlp.experts.0.gate_proj"]:
        assert quant.scheme_for_name(name).kind is QuantKind.FP8_BLOCK
    for name in DENSE:
        assert quant.scheme_for_name(name) is None, name


@needs_fp8b
def test_real_checkpoint_config_parses_as_fp8_block_qwen4():
    """llm-compressor re-saves config.json through transformers (layer types become indexed_attention)."""
    from freetoken.models.qwen4_exp.config import parse_config
    from freetoken.utils import cached_load_hf_config

    _cfg, text = _text_config(FP8B_MODEL)
    config = parse_config(cached_load_hf_config(FP8B_MODEL))
    assert config.expert_quant == str(QuantKind.FP8_BLOCK)
    assert config.num_layers == text["num_hidden_layers"]


@needs_fp8b
def test_real_checkpoint_has_every_expert_in_fp8_block_layout(fp8b_headers):
    _cfg, text = _text_config(FP8B_MODEL)
    h, inter, experts = text["hidden_size"], text["moe_intermediate_size"], text["num_experts"]
    shapes = {"gate_proj": (inter, h), "up_proj": (inter, h), "down_proj": (h, inter)}
    missing, wrong = [], []
    for prefix in _expert_prefixes(text):
        for e in range(experts):
            for proj, (rows, cols) in shapes.items():
                w = fp8b_headers.get(f"{prefix}.{e}.{proj}.weight")
                s = fp8b_headers.get(f"{prefix}.{e}.{proj}.weight_scale")
                if w is None or s is None:
                    missing.append(f"{prefix}.{e}.{proj}")
                    continue
                if w[:2] != ("F8_E4M3", (rows, cols)):
                    wrong.append(f"{prefix}.{e}.{proj}.weight {w[:2]}")
                if s[0] not in _ST_FLOAT_SCALES or s[1] != (math.ceil(rows / BLOCK), math.ceil(cols / BLOCK)):
                    wrong.append(f"{prefix}.{e}.{proj}.weight_scale {s[:2]}")
    assert not missing, f"{len(missing)} expert projections missing, e.g. {missing[:4]}"
    assert not wrong, f"{len(wrong)} expert tensors in the wrong layout, e.g. {wrong[:4]}"


@needs_fp8b
def test_real_checkpoint_quantized_nothing_but_the_experts(fp8b_headers):
    fp8_outside = [n for n, (dt, _s, _f) in fp8b_headers.items() if dt.startswith("F8") and ".mlp.experts." not in n]
    assert not fp8_outside, f"FP8 tensors outside the routed experts: {fp8_outside[:4]}"
    stacked = [n for n in fp8b_headers if n.endswith((".experts.gate_up_proj", ".experts.down_proj"))]
    assert not stacked, f"stacked expert tensors left beside the per-expert ones: {stacked[:4]}"
    leftovers = [n for n in fp8b_headers if n.endswith(("weight_zero_point", "weight_g_idx", "weight_packed", "input_scale"))]
    assert not leftovers, f"quantizer tensors FreeToken does not read: {leftovers[:4]}"
    scales_outside = [n for n in fp8b_headers if n.endswith(".weight_scale") and ".mlp.experts." not in n]
    assert not scales_outside, f"weight scales outside the experts: {scales_outside[:4]}"


@needs_fp8b
def test_real_checkpoint_keeps_the_ngram_table_bf16_on_disk(fp8b_headers):
    _cfg, text = _text_config(FP8B_MODEL)
    shards = [n for n in fp8b_headers if ".ple_embedding.ngram_embedding.shard_" in n]
    assert len(shards) == text["split_ngram_parts"]
    assert {fp8b_headers[n][0] for n in shards} == {"BF16"}


@needs_fp8b
def test_real_checkpoint_keeps_the_vision_tower(fp8b_headers):
    cfg, _text = _text_config(FP8B_MODEL)
    if cfg.get("vision_config"):
        visual = [n for n in fp8b_headers if n.startswith("model.visual.")]
        assert visual and {fp8b_headers[n][0] for n in visual} <= {"BF16", "F32"}


@needs_fp8b
def test_real_checkpoint_mtp_experts_read(fp8b_headers):
    from freetoken.models.qwen4_exp.weight import iter_mtp_expert_pieces

    _cfg, text = _text_config(FP8B_MODEL)
    if not text.get("mtp_num_hidden_layers"):
        pytest.skip("no MTP head in this checkpoint")
    install_quant_config(FP8B_MODEL)
    experts = sorted(e for _l, e, _h, _p in iter_mtp_expert_pieces(FP8B_MODEL))
    assert experts == list(range(text["num_experts"]))


# ======================================================================================
# numerics against the bf16 source
# ======================================================================================


def _dequant(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, cols = weight.shape
    full = scale.float().repeat_interleave(BLOCK, 0)[:rows].repeat_interleave(BLOCK, 1)[:, :cols]
    return weight.float() * full


def _bf16_expert(headers, read, prefix: str, expert: int, inter: int) -> dict[str, torch.Tensor]:
    """gate / up / down of one bf16 expert, per-expert or stacked (gate rows first in gate_up)."""
    if f"{prefix}.{expert}.gate_proj.weight" in headers:
        return {p: read(f"{prefix}.{expert}.{p}_proj.weight") for p in ("gate", "up", "down")}
    gate_up, down = read(f"{prefix}.gate_up_proj")[expert], read(f"{prefix}.down_proj")[expert]
    if gate_up.shape[0] != 2 * inter:  # stored [hidden, 2 * inter]
        gate_up, down = gate_up.t(), down.t()
    return {"gate": gate_up[:inter], "up": gate_up[inter:], "down": down}


@pytest.mark.skipif(not (FP8B_MODEL and BF16_MODEL), reason="FREETOKEN_QWEN4_FP8B_MODEL and FREETOKEN_QWEN4_BF16_MODEL are not both set")
def test_sampled_experts_dequantize_to_their_bf16_source(fp8b_headers):
    import safetensors

    src_headers = _headers(BF16_MODEL)

    def reader(headers):
        def read(name):
            with safetensors.safe_open(headers[name][2], framework="pt", device="cpu") as f:
                return f.get_tensor(name)
        return read

    read_q, read_src = reader(fp8b_headers), reader(src_headers)
    _cfg, text = _text_config(FP8B_MODEL)
    rng = random.Random(0)
    prefixes = _expert_prefixes(text)
    for prefix in rng.sample(prefixes, min(4, len(prefixes))):
        for expert in rng.sample(range(text["num_experts"]), min(2, text["num_experts"])):
            src = _bf16_expert(src_headers, read_src, prefix, expert, text["moe_intermediate_size"])
            for proj in ("gate", "up", "down"):
                got = _dequant(read_q(f"{prefix}.{expert}.{proj}_proj.weight"), read_q(f"{prefix}.{expert}.{proj}_proj.weight_scale"))
                ref = src[proj].float()
                assert got.shape == ref.shape, (prefix, expert, proj)
                rel = (got - ref).norm() / ref.norm()
                cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0)
                # e4m3 round-to-nearest within 128x128 blocks: ~2-3% relative error; a reciprocal or
                # transposed scale is off by orders of magnitude
                assert rel < 0.06 and cos > 0.998, f"{prefix}.{expert}.{proj}: rel {rel:.4f} cos {cos:.5f}"
