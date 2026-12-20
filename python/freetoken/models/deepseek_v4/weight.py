"""Weight loading for DeepSeek-V4-Flash (engine path).

  - :func:`iter_weights` streams resident (non-expert) tensors keyed by the model's
    attribute paths (``model.`` + the checkpoint name). ``wo_a`` dequantized to bf16 to match
    the reference bf16 einsum.
  - :func:`iter_expert_pieces` streams the routed MXFP4 experts (e2m1 pairs + e8m0 per-32
    scales, no global) as per-expert pieces for the expert quant method's banks.
"""

from __future__ import annotations

import json
import os
import re

import safetensors
import torch
from tqdm import tqdm

from freetoken.layers.quantization import QuantKind
from freetoken.distributed import get_tp_info
from freetoken.models.loader import drop_page_cache

from .args import DeepseekV4Args, load_args
from .parallel import div_tp, shard, tp_info


class _ShardReader:
    def __init__(self, folder: str, weight_map: dict, device):
        self._folder = folder
        self._weight_map = weight_map
        self._device = str(device)
        self._handles: dict[str, object] = {}

    def has(self, name: str) -> bool:
        return name in self._weight_map

    def get(self, name: str) -> torch.Tensor:
        shard = self._weight_map[name]
        handle = self._handles.get(shard)
        if handle is None:
            handle = safetensors.safe_open(
                os.path.join(self._folder, shard), framework="pt", device=self._device
            ).__enter__()
            self._handles[shard] = handle
        return handle.get_tensor(name)

    def close(self) -> None:
        for shard, handle in self._handles.items():
            try:
                handle.__exit__(None, None, None)
            except Exception:
                pass
            drop_page_cache(os.path.join(self._folder, shard))
        self._handles.clear()


def _weight_map(model_path: str) -> dict:
    with open(os.path.join(model_path, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def _dequant_fp8_block(weight: torch.Tensor, scale: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Dequantize 128x128 block-scaled FP8 (e4m3) to bf16.

    scale is e8m0 exponent codes, ``value = 2^(code-127)`` (Triton FP8 GEMM convention).
    Used for ``wo_a`` to match the reference's bf16 einsum.
    """
    n, k = weight.shape
    codes = scale.view(torch.uint8).to(torch.float32)
    s = torch.exp2(codes - 127.0)
    s = s.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)[:n, :k]
    return (weight.to(torch.float32) * s).to(torch.bfloat16)


def iter_weights(
    model_path: str,
    device,
    *,
    include_moe_experts: bool = True,
    include_non_moe: bool = True,
    include_vision: bool = True,
):
    """Stream resident (non-expert) weights as ``(name, tensor)`` keyed to engine params.

    Routed MXFP4 experts come from the offload cache, so ``include_moe_experts`` must be
    False (DeepSeek-V4 only runs ``--moe-strategy offload``). Tensors yielded in checkpoint
    dtype (fp8 + e8m0 preserved); ``wo_a`` dequantized to bf16 to match the reference einsum.
    ``include_vision`` (the engine's active-encoder set) drops the ``visual.*`` tower
    tensors; the router biases stay in either way, since the gate builds
    them on any vision checkpoint.
    """
    if include_moe_experts:
        raise ValueError(
            "DeepSeek-V4 routed experts are served from the offload cache; "
            "run with --moe-strategy offload (include_moe_experts must be False)."
        )
    if not include_non_moe:
        return

    args = load_args(model_path, max_batch_size=1)
    reader = _ShardReader(model_path, _weight_map(model_path), device)

    def get(name: str) -> torch.Tensor:
        return reader.get(name)

    def linear(src: str, dst: str | None = None, split: int | None = None):
        """Yield one linear's tensors under ``dst`` (default ``src``), sharded for this rank.

        ``split=0`` is column-parallel (output rows), ``split=1`` row-parallel (input
        columns), ``None`` replicates. The 128x128 FP8 scale grid splits on the SAME axis
        as its weight; fp8 linears declare it under the quant method's role name.
        """
        dst = src if dst is None else dst
        w = get(f"{src}.weight")
        yield f"{dst}.weight", w if split is None else shard(w, split)
        if reader.has(f"{src}.scale"):
            s = get(f"{src}.scale")
            yield f"{dst}.weight_scale_inv", s if split is None else shard(s, split)

    try:
        # Vocabulary-parallel: each rank keeps one contiguous block of rows.
        yield "model.embed.weight", shard(get("embed.weight"), 0)
        yield "model.norm.weight", get("norm.weight")
        yield "model.head.weight", shard(get("head.weight"), 0)
        for nm in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
            yield f"model.{nm}", get(nm)

        if include_vision:
            yield from _iter_vision(reader, args)

        for L in range(args.n_layers):
            a = f"layers.{L}.attn"
            m = f"model.{a}"
            # wq_a / wkv / the norms stay replicated: MLA keeps ONE latent KV per token.
            yield from linear(f"{a}.wq_a", f"{m}.wq_a")
            yield f"{m}.q_norm.weight", get(f"{a}.q_norm.weight")
            yield from linear(f"{a}.wq_b", f"{m}.wq_b", split=0)  # column-parallel over heads
            yield from linear(f"{a}.wkv", f"{m}.wkv")
            yield f"{m}.kv_norm.weight", get(f"{a}.kv_norm.weight")
            # wo_a: FP8 in the checkpoint, dequantized to bf16 (reference bf16 einsum).
            # Rows are o_groups blocks of o_lora_rank, so a dim-0 split hands each rank
            # whole groups -- matching the heads its wq_b shard produced.
            yield f"{m}.wo_a", shard(_dequant_fp8_block(
                get(f"{a}.wo_a.weight"), get(f"{a}.wo_a.scale")
            ), 0)
            yield from linear(f"{a}.wo_b", f"{m}.wo_b", split=1)  # row-parallel
            yield f"{m}.attn_sink", shard(get(f"{a}.attn_sink"), 0)

            ratio = args.compress_ratios[L]
            if ratio:
                c = f"{a}.compressor"
                for nm in ("ape", "wkv.weight", "wgate.weight", "norm.weight"):
                    yield f"model.{c}.{nm}", get(f"{c}.{nm}")
                if ratio == 4:
                    idx = f"{a}.indexer"
                    yield from linear(f"{idx}.wq_b", f"model.{idx}.wq_b")
                    yield f"model.{idx}.weights_proj.weight", get(f"{idx}.weights_proj.weight")
                    ic = f"{idx}.compressor"
                    for nm in ("ape", "wkv.weight", "wgate.weight", "norm.weight"):
                        yield f"model.{ic}.{nm}", get(f"{ic}.{nm}")

            yield f"model.layers.{L}.attn_norm.weight", get(f"layers.{L}.attn_norm.weight")
            yield f"model.layers.{L}.ffn_norm.weight", get(f"layers.{L}.ffn_norm.weight")

            g = f"layers.{L}.ffn.gate"
            yield f"model.{g}.weight", get(f"{g}.weight")
            if L < args.n_hash_layers:
                yield f"model.{g}.tid2eid", get(f"{g}.tid2eid")
                if args.vision_n_layers > 0:
                    # a vision checkpoint gives its hash layers a text bias too
                    yield f"model.{g}.bias", get(f"{g}.bias")
            else:
                yield f"model.{g}.bias", get(f"{g}.bias")
            if args.vision_n_layers > 0:
                yield f"model.{g}.bias_vl", get(f"{g}.bias_vl")
            # Shared expert: the intermediate dim splits (w1/w3 column, w2 row); the
            # partial sum is all-reduced together with the routed half in MoE.forward.
            for proj, split in (("w1", 0), ("w2", 1), ("w3", 0)):
                src = f"layers.{L}.ffn.shared_experts.{proj}"
                yield from linear(src, f"model.{src}", split=split)

            for nm in (
                "hc_attn_fn", "hc_ffn_fn", "hc_attn_base",
                "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale",
            ):
                yield f"model.layers.{L}.{nm}", get(f"layers.{L}.{nm}")

        # The drafter lives on the Transformer, so its names carry the same model. prefix.
        for name, tensor in _iter_dspark_weights(args, reader, linear):
            yield f"model.{name}", tensor
    finally:
        reader.close()


def _iter_dspark_weights(args: DeepseekV4Args, reader: "_ShardReader", linear):
    """The ``mtp.*`` drafter, renamed onto the ``drafter.*`` module tree.

    Each draft block shards exactly like a target block, so the same split rules apply.
    The per-block weights live under ``mtp.k``; the shared head pieces (main_proj,
    main_norm, norm, hc_head, markov, confidence) live under ``mtp.0`` only.
    """
    if args.n_draft_layers == 0:
        return
    get = reader.get

    for k in range(args.n_draft_layers):
        src, dst = f"mtp.{k}", f"drafter.layers.{k}"
        a_src, a_dst = f"{src}.attn", f"{dst}.attn"
        # Same split map as a target block: heads column-parallel, groups on wo_a,
        # wo_b row-parallel, shared expert on the intermediate dim.
        for name, tensor in linear(f"{a_src}.wq_a"):
            yield name.replace(a_src, a_dst), tensor
        yield f"{a_dst}.q_norm.weight", get(f"{a_src}.q_norm.weight")
        for name, tensor in linear(f"{a_src}.wq_b", split=0):
            yield name.replace(a_src, a_dst), tensor
        for name, tensor in linear(f"{a_src}.wkv"):
            yield name.replace(a_src, a_dst), tensor
        yield f"{a_dst}.kv_norm.weight", get(f"{a_src}.kv_norm.weight")
        yield f"{a_dst}.wo_a", shard(
            _dequant_fp8_block(get(f"{a_src}.wo_a.weight"), get(f"{a_src}.wo_a.scale")), 0
        )
        for name, tensor in linear(f"{a_src}.wo_b", split=1):
            yield name.replace(a_src, a_dst), tensor
        yield f"{a_dst}.attn_sink", shard(get(f"{a_src}.attn_sink"), 0)

        yield f"{dst}.attn_norm.weight", get(f"{src}.attn_norm.weight")
        yield f"{dst}.ffn_norm.weight", get(f"{src}.ffn_norm.weight")
        yield f"{dst}.ffn.gate.weight", get(f"{src}.ffn.gate.weight")
        yield f"{dst}.ffn.gate.bias", get(f"{src}.ffn.gate.bias")
        for proj, split in (("w1", 0), ("w2", 1), ("w3", 0)):
            for name, tensor in linear(f"{src}.ffn.shared_experts.{proj}", split=split):
                yield name.replace(src, dst), tensor
        for nm in (
            "hc_attn_fn", "hc_ffn_fn", "hc_attn_base",
            "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale",
        ):
            yield f"{dst}.{nm}", get(f"{src}.{nm}")

    # The shared pieces are stored once each, on the layer whose role they serve:
    # the INPUT projection on the first draft layer, and the output norm / hc_head /
    # Markov / confidence heads on the LAST one.
    first, last = "mtp.0", f"mtp.{args.n_draft_layers - 1}"
    for name, tensor in linear(f"{first}.main_proj"):
        yield name.replace(first, "drafter"), tensor
    yield "drafter.main_norm.weight", get(f"{first}.main_norm.weight")
    yield "drafter.norm.weight", get(f"{last}.norm.weight")
    for nm in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
        yield f"drafter.{nm}", get(f"{last}.{nm}")
    # BaseOP loads assert dtype, so cast to the heads' declared dtypes (bf16 Markov
    # tables, fp32 calibrated confidence projection) whatever the checkpoint stores.
    yield "drafter.markov_head.markov_w1", get(f"{last}.markov_head.markov_w1.weight").to(torch.bfloat16)
    yield "drafter.markov_head.markov_w2", get(f"{last}.markov_head.markov_w2.weight").to(torch.bfloat16)
    yield "drafter.confidence_head.proj", get(f"{last}.confidence_head.proj.weight").float()


# --------------------------------------------------------------------------------------
# Vision tower.
# --------------------------------------------------------------------------------------
# The wrapper mounts the tower, the aligner and the sentinels under one ``visual``
# container, so every engine-side name carries the ``visual.`` prefix the shared
# VISION_KEY_PREFIXES filter matches; the checkpoint's unprefixed names
# (``vision.*``, ``aligner.*``, ``image_*``) are renamed here on load.
_VISION_BLOCK_SUFFIXES = (
    "norm1.weight",
    "attn.wqkv.weight",
    "attn.wqkv.bias",
    "attn.wo.weight",
    "attn.wo.bias",
    "norm2.weight",
    "mlp.w1.weight",
    "mlp.w2.weight",
)
_VISION_TAIL = (
    "vision.patch_embed.proj.weight",
    "vision.patch_embed.proj.bias",
    "vision.norm.weight",
    "aligner.w1.weight",
    "aligner.w1.bias",
    "aligner.w2.weight",
    "aligner.w2.bias",
    "image_start",
    "image_end",
    "image_newline",
    "image_pad",
)

# The dSpark drafter's own routed experts. Its layers are appended after the target's,
# so ``mtp.k`` becomes bank layer ``n_layers + k`` and every layer-indexed structure
# (host banks, GPU slot cache) addresses draft and target layers identically.
_MTP_EXPERT_RE = re.compile(
    r"^mtp\.(?P<mtp>\d+)\.ffn\.experts\.(?P<expert>\d+)\."
    r"(?P<proj>w1|w2|w3)\.(?P<kind>weight|scale)$"
)


def _expert_key(name: str, args: DeepseekV4Args):
    """``(bank_layer, expert, proj, kind)`` for a routed-expert tensor, else None.

    Returns None for anything this run does not serve: a target layer past ``n_layers``
    and, when dSpark is off, every ``mtp.*`` expert.
    """
    m = _EXPERT_RE.match(name)
    if m is not None:
        layer = int(m.group("layer"))
        if layer >= args.n_layers:  # a trailing MTP layer in the target namespace
            return None
        return layer, int(m.group("expert")), m.group("proj"), m.group("kind")
    m = _MTP_EXPERT_RE.match(name)
    if m is None:
        return None
    k = int(m.group("mtp"))
    if k >= args.n_draft_layers:  # dSpark off, or a layer beyond n_mtp_layers
        return None
    return args.n_layers + k, int(m.group("expert")), m.group("proj"), m.group("kind")


def _iter_vision(reader, args: DeepseekV4Args):
    if args.vision_n_layers <= 0:
        return
    for L in range(args.vision_n_layers):
        for suffix in _VISION_BLOCK_SUFFIXES:
            yield f"visual.vision.blocks.{L}.{suffix}", reader.get(f"vision.blocks.{L}.{suffix}")
    for name in _VISION_TAIL:
        yield f"visual.{name}", reader.get(name)


def iter_vision_weights(model_path: str, device):
    """The vision tower alone, for the engine's encoder-only load and the FTW converter."""
    args = load_args(model_path, max_batch_size=1)
    reader = _ShardReader(model_path, _weight_map(model_path), device)
    try:
        yield from _iter_vision(reader, args)
    finally:
        reader.close()


# --------------------------------------------------------------------------------------
# Routed MXFP4 expert pieces.
# --------------------------------------------------------------------------------------
_EXPERT_RE = re.compile(
    r"^layers\.(?P<layer>\d+)\.ffn\.experts\.(?P<expert>\d+)\."
    r"(?P<proj>w1|w2|w3)\.(?P<kind>weight|scale)$"
)
_PROJ_ROLE = {"w1": "gate", "w3": "up", "w2": "down"}
_KIND_SUFFIX = {"weight": "", "scale": "_scale"}


def expert_inter_slice(args: DeepseekV4Args) -> tuple[int, int]:
    """This rank's ``(width, offset)`` of ``moe_inter_dim``.

    TP splits the routed experts' intermediate dim, so each rank holds 1/tp of the host
    expert banks instead of a replica. FP4 packs 2 values per byte with one e8m0 scale per
    32, so the slice stays a multiple of 32.
    """
    i_local = div_tp(args.moe_inter_dim, "moe_inter_dim", multiple_of=32)
    return i_local, tp_info()[0] * i_local


def _expert_bank_specs(args: DeepseekV4Args) -> tuple[dict, int, int]:
    """Per-layer routed-expert bank shapes for THIS rank, plus its intermediate slice."""
    E, H = args.n_routed_experts, args.dim
    i_local, i_lo = expert_inter_slice(args)
    e8m0 = torch.float8_e8m0fnu
    specs = {
        "gate_up_packed": ((E, 2 * i_local, H // 2), torch.uint8),
        "gate_up_scale": ((E, 2 * i_local, H // 32), e8m0),
        "down_packed": ((E, H, i_local // 2), torch.uint8),
        "down_scale": ((E, H, i_local // 32), e8m0),
    }
    return specs, i_local, i_lo


def _slice_expert_tensor(proj: str, kind: str, t: torch.Tensor, I: int, i_lo: int) -> torch.Tensor:
    """This rank's part of one expert tensor: rows of w1/w3, columns of w2 (packed axis)."""
    if proj != "w2":
        return t[i_lo:i_lo + I].clone()
    per = 2 if kind == "weight" else 32
    return t[:, i_lo // per:(i_lo + I) // per].clone()


def iter_expert_pieces(model_path: str, config, kind: QuantKind, *, layers=None, parallel: bool | None = False, workers: int = 8, chunk: int = 8 << 20):
    """Routed experts, one piece per expert: ``{gate, up, down}`` e2m1 pairs and their e8m0
    ``_scale`` companions (``w1`` / ``w3`` / ``w2``).

    Bank layers ``n_layers + k`` are the dSpark drafter's experts (``mtp.k``), present only
    when dSpark is enabled; the target's trailing MTP layer is skipped. Under TP each piece
    is this rank's ``moe_inter_dim`` slice (see :func:`expert_inter_slice`).
    """
    if kind is not QuantKind.MXFP4:
        return None
    from freetoken.models.weight import iter_expert_tensors_parallel
    from freetoken.moe.expert_pieces import per_expert_pieces

    args = load_args(model_path, max_batch_size=1)
    L, E = args.n_moe_layers, args.n_routed_experts
    I, i_lo = expert_inter_slice(args)
    keep = None if layers is None else set(layers)

    def key(raw_name: str):
        k = _expert_key(raw_name, args)
        if k is None or (keep is not None and k[0] not in keep):
            return None
        return k

    def locate(raw_name: str):
        k = key(raw_name)
        if k is None:
            return None
        layer, expert, proj, kind_ = k
        return layer, expert, _PROJ_ROLE[proj] + _KIND_SUFFIX[kind_]

    def sliced(tensors):
        for name, t in tensors:
            k = key(name)
            if k is not None and I != args.moe_inter_dim:
                t = _slice_expert_tensor(k[2], k[3], t, I, i_lo)
            yield name, t

    if parallel:
        tensors = iter_expert_tensors_parallel(model_path, lambda n: key(n) is not None, workers=workers, chunk=chunk)
        return per_expert_pieces(sliced(tensors), locate, tensors_per_expert=6)

    def _serial():
        reader = _ShardReader(model_path, _weight_map(model_path), torch.device("cpu"))
        try:
            for li in tqdm(range(L) if keep is None else sorted(keep), desc="Loading DSV4 experts (serial)", disable=not get_tp_info().is_primary()):
                src = f"layers.{li}" if li < args.n_layers else f"mtp.{li - args.n_layers}"
                for e in range(E):
                    base = f"{src}.ffn.experts.{e}"
                    for proj in ("w1", "w3", "w2"):
                        for kind_ in ("weight", "scale"):
                            name = f"{base}.{proj}.{kind_}"
                            yield name, reader.get(name)
        finally:
            reader.close()

    return per_expert_pieces(sliced(_serial()), locate, tensors_per_expert=6)


__all__ = ["iter_weights", "iter_expert_pieces", "iter_vision_weights"]
