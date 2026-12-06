"""Quantize Qwen4-35B-A3B's routed experts (backbone and MTP head) to FP8 block-128.

FP8 e4m3 weights with one scale per 128x128 block: the ``fp8_block`` expert format FreeToken
reads into its GPU expert cache (Ampere dequantizes in-kernel) and runs in its CPU MoE executor.
Everything else stays bf16: attention and its indexer, Gated DeltaNet, the shared expert, the
router, embeddings, lm_head, the vision tower, and the n-gram (PLE) table, which FreeToken
reads from NVMe per request (--ple-backend disk).

Round-to-nearest per block: no calibration data. Adapted from llm-compressor's
examples/mtp/qwen4_moe_mtp.py (PR #3608). Runs in a venv with transformers and llm-compressor
from git; FreeToken's own venv imports only the constants below (tests check that the targets
select exactly the modules FreeToken reads as FP8-block experts).

    python scripts/quantize_qwen4_fp8block.py --model BF16_DIR --out OUT_DIR --offload-folder TMP
    python scripts/quantize_qwen4_fp8block.py --tiny --model BF16_DIR --out OUT_DIR --offload-folder TMP
        (--tiny: a randomly initialised 3-layer model from the real config, for a smoke test)
"""

from __future__ import annotations

import argparse
import json
import os

SCHEME = "FP8_BLOCK"

# Checkpoint module names of the decoder layers (both spellings transformers has used for the
# text tower) and of the MTP head's layers (with or without the mtp_block wrapper).
LAYER_PREFIX = (
    r"^(?:(?:model\.language_model|language_model\.model)\.layers\.\d+"
    r"|mtp\.layers\.\d+(?:\.mtp_block)?)\."
)
# Per-expert routed projections only: not the shared expert, not the router.
EXPERT_TARGETS = ["re:" + LAYER_PREFIX + r"mlp\.experts\.\d+\.(?:gate|up|down)_proj$"]
IGNORE = ["lm_head"]


def _tiny_model_dir(model: str, out: str) -> str:
    """A 3-layer random-init copy of ``model``'s architecture with 4 experts, for smoke tests."""
    import torch
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

    config = AutoConfig.from_pretrained(model, trust_remote_code=True)
    text = config.text_config
    layer_types = list(text.layer_types)
    # keep the real PLE layer id: the MTP head reads the same ple_layer_ids (one-indexed), so moving it
    # to 1 would give the head a PLE block the checkpoint does not have. Two linear-attention layers
    # (the second carries the PLE, as in the release) and one sparse-attention layer
    # (transformers loads the checkpoint's "full_attention" as "indexed_attention").
    sparse = "indexed_attention" if "indexed_attention" in layer_types else "full_attention"
    linear = [i for i, t in enumerate(layer_types) if t == "linear_attention"][:2]
    keep = sorted(linear + [layer_types.index(sparse)])
    text.layer_types = [layer_types[i] for i in keep]
    text.num_hidden_layers = len(keep)
    text.num_experts = 4
    text.num_experts_per_tok = 2
    # hidden_size and moe_intermediate_size stay real, so the expert FP8 block grid is the real one.
    # The n-gram table keeps its 128 shards but ~150x fewer rows (10M-row base -> 64K).
    if getattr(text, "ngram_vocab_size_base", None):
        text.ngram_vocab_size_base = 65536
    if getattr(text, "ple_layer_ids", None):
        ple = [i for i in text.ple_layer_ids if i <= len(keep)]
        if not ple or any(text.layer_types[i - 1] != "linear_attention" for i in ple):
            raise SystemExit(f"the tiny model cannot keep the PLE layers {text.ple_layer_ids} on its linear-attention layers")
        text.ple_layer_ids = ple
    if getattr(text, "mtp_num_hidden_layers", None):
        text.mtp_num_hidden_layers = 1
    if hasattr(config, "vision_config") and config.vision_config is not None:
        config.vision_config.depth = 1
    torch.manual_seed(0)
    tiny = Qwen4MoeForConditionalGeneration(config).to(torch.bfloat16)
    os.makedirs(out, exist_ok=True)
    tiny.save_pretrained(out)
    _copy_side_files(model, out)
    # A model built from a config has no MTP head (llm-compressor attaches it in from_pretrained, from
    # the checkpoint's mtp.* tensors), so give the tiny checkpoint the real head cut to its experts.
    _write_tiny_mtp(model, out, text.num_experts)
    return out


# written by save_pretrained / oneshot; every other non-weight file of the source travels verbatim
_WEIGHT_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json")


def _copy_side_files(source: str, out: str) -> None:
    """The tokenizer, chat template and image / video processor configs, copied as the source ships
    them: loading the processor would need torchvision, and RTN reads no calibration data."""
    import shutil

    for name in os.listdir(source):
        path = os.path.join(source, name)
        if name in _WEIGHT_FILES or name.endswith(".safetensors") or name.startswith(".") or os.path.exists(os.path.join(out, name)):
            continue
        if os.path.isdir(path):
            shutil.copytree(path, os.path.join(out, name))
        else:
            shutil.copy(path, os.path.join(out, name))


def _write_tiny_mtp(model: str, out: str, num_experts: int) -> None:
    """The source checkpoint's ``mtp.*`` tensors, routed experts and router cut to ``num_experts``, as an extra indexed shard of ``out``."""
    import glob

    from safetensors import safe_open
    from safetensors.torch import save_file

    with open(os.path.join(model, "model.safetensors.index.json"), encoding="utf-8") as fh:
        source = json.load(fh)["weight_map"]
    mtp = {}
    for name in sorted(n for n in source if n.startswith("mtp.")):
        with safe_open(os.path.join(model, source[name]), framework="pt") as f:
            t = f.get_tensor(name)
        if ".mlp.experts." in name or name.endswith(".mlp.gate.weight"):
            t = t[:num_experts]
        mtp[name] = t.contiguous()
    if not mtp:
        raise SystemExit(f"{model} has no mtp.* tensors")
    save_file(mtp, os.path.join(out, "model-mtp.safetensors"), metadata={"format": "pt"})

    index_path = os.path.join(out, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as fh:
            index = json.load(fh)
    else:
        # transformers loads a lone model.safetensors and never reads an index beside it: give the
        # backbone a shard name so the index (and with it the MTP shard) is what gets read
        single = os.path.join(out, "model.safetensors")
        if os.path.exists(single):
            os.rename(single, os.path.join(out, "model-backbone.safetensors"))
        index = {"metadata": {}, "weight_map": {}}
        for shard in glob.glob(os.path.join(out, "*.safetensors")):
            if os.path.basename(shard) == "model-mtp.safetensors":
                continue
            with safe_open(shard, framework="pt") as f:
                index["weight_map"].update({k: os.path.basename(shard) for k in f.keys()})
    index["weight_map"].update({k: "model-mtp.safetensors" for k in mtp})
    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local bf16 snapshot directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--offload-folder", required=True)
    ap.add_argument("--tiny", action="store_true", help="quantize a tiny random-init copy instead (smoke test)")
    args = ap.parse_args()

    import torch
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.utils import load_context
    from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

    source = args.model
    if args.tiny:
        source = _tiny_model_dir(args.model, os.path.join(args.offload_folder, "tiny-bf16"))

    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
    with load_context(Qwen4MoeForConditionalGeneration, load_mtp=True):
        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            source,
            dtype=torch.bfloat16,
            device_map="auto_offload",
            offload_folder=args.offload_folder,
            use_kernels=False,
        )
    if not hasattr(model, "mtp"):
        raise SystemExit("this transformers build loads no MTP head for Qwen4 MoE; install transformers from git")

    recipe = QuantizationModifier(scheme=SCHEME, targets=EXPERT_TARGETS, ignore=IGNORE)
    oneshot(model=model, processor=tokenizer, recipe=recipe, output_dir=args.out)
    _copy_side_files(source, args.out)

    with open(os.path.join(args.out, "config.json"), encoding="utf-8") as fh:
        q = json.load(fh).get("quantization_config") or {}
    print("saved", args.out, "quant_method", q.get("quant_method"), "groups", len(q.get("config_groups") or {}), flush=True)


if __name__ == "__main__":
    main()
