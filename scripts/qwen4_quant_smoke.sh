#!/usr/bin/env bash
# End-to-end check of the Qwen4 FP8-block pipeline in minutes, before the hour-long real run:
#   1. quantize a tiny random-init copy of the model (3 layers, 4 experts, real hidden and expert
#      sizes, MTP head, 128-shard n-gram table) with scripts/quantize_qwen4_fp8block.py --tiny,
#      in the llm-compressor venv;
#   2. run FreeToken's checkpoint contract tests on the output against its bf16 source, in
#      FreeToken's venv (tests/models/qwen4_exp/test_fp8_block_experts.py).
# Reads the bf16 snapshot's config, tokenizer and MTP head only.
#
#   scripts/qwen4_quant_smoke.sh BF16_SNAPSHOT_DIR [WORK_DIR]
set -euo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
BF16="${1:?usage: $0 BF16_SNAPSHOT_DIR [WORK_DIR]}"
WORK="${2:-$(mktemp -d -t qwen4-quant-smoke.XXXXXX)}"
QUANT_PY="${QUANT_PY:-python3}"  # a venv with transformers and llm-compressor from git
FT_PY="${FT_PY:-$ROOT/.venv/bin/python}"

[ -f "$BF16/config.json" ] || { echo "no config.json in $BF16" >&2; exit 1; }
command -v "$QUANT_PY" >/dev/null || { echo "no python at $QUANT_PY (set QUANT_PY to a venv with llm-compressor)" >&2; exit 1; }
[ -x "$FT_PY" ] || { echo "no FreeToken python at $FT_PY (set FT_PY)" >&2; exit 1; }

echo "== quantizing a tiny copy into $WORK"
rm -rf "$WORK/tiny-fp8b" "$WORK/tiny-bf16"
"$QUANT_PY" "$ROOT/scripts/quantize_qwen4_fp8block.py" --tiny \
    --model "$BF16" --out "$WORK/tiny-fp8b" --offload-folder "$WORK"

echo "== FreeToken checkpoint contract on the tiny output"
cd "$ROOT"
FREETOKEN_QWEN4_FP8B_MODEL="$WORK/tiny-fp8b" FREETOKEN_QWEN4_BF16_MODEL="$WORK/tiny-bf16" \
    "$FT_PY" -m pytest -q -rs tests/models/qwen4_exp/test_fp8_block_experts.py
