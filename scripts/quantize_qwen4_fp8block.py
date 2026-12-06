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
        (--tiny: a randomly initialised 2-layer model from the real config, for a smoke test)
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
    """A 2-layer random-init copy of ``model``'s architecture with 4 experts, for smoke tests."""
    import torch
    from llmcompressor.utils import load_context
    from transformers import AutoConfig, AutoProcessor, Qwen4MoeForConditionalGeneration

    config = AutoConfig.from_pretrained(model, trust_remote_code=True)
    text = config.text_config
    layer_types = list(text.layer_types)
    # keep one linear-attention layer that carries the PLE and one sparse-attention layer
    # (transformers loads the checkpoint's "full_attention" as "indexed_attention")
    sparse = "indexed_attention" if "indexed_attention" in layer_types else "full_attention"
    keep = [layer_types.index("linear_attention"), layer_types.index(sparse)]
    text.layer_types = [layer_types[i] for i in sorted(keep)]
    text.num_hidden_layers = 2
    text.num_experts = 4
    text.num_experts_per_tok = 2
    # hidden_size and moe_intermediate_size stay real, so the expert FP8 block grid is the real one.
    # The n-gram table keeps its 128 shards but ~150x fewer rows (10M-row base -> 64K).
    if getattr(text, "ngram_vocab_size_base", None):
        text.ngram_vocab_size_base = 65536
    if getattr(text, "ple_layer_ids", None):
        text.ple_layer_ids = [1 + text.layer_types.index("linear_attention")]  # one-indexed
    if getattr(text, "mtp_num_hidden_layers", None):
        text.mtp_num_hidden_layers = 1
    if hasattr(config, "vision_config") and config.vision_config is not None:
        config.vision_config.depth = 1
    torch.manual_seed(0)
    with load_context(Qwen4MoeForConditionalGeneration, load_mtp=True):  # build the MTP head too
        tiny = Qwen4MoeForConditionalGeneration(config).to(torch.bfloat16)
    if not hasattr(tiny, "mtp"):
        raise SystemExit("the tiny model was built without its MTP head")
    os.makedirs(out, exist_ok=True)
    tiny.save_pretrained(out)
    AutoProcessor.from_pretrained(model, trust_remote_code=True).save_pretrained(out)
    return out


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
    from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

    source = args.model
    if args.tiny:
        source = _tiny_model_dir(args.model, os.path.join(args.offload_folder, "tiny-bf16"))

    processor = AutoProcessor.from_pretrained(source, trust_remote_code=True)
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
    oneshot(model=model, processor=processor, recipe=recipe, output_dir=args.out)

    with open(os.path.join(args.out, "config.json"), encoding="utf-8") as fh:
        q = json.load(fh).get("quantization_config") or {}
    print("saved", args.out, "quant_method", q.get("quant_method"), "groups", len(q.get("config_groups") or {}), flush=True)


if __name__ == "__main__":
    main()
