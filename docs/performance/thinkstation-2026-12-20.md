# FreeToken on the Lenovo ThinkStation

December 20, 2026 • [Fork main at 63a6827](https://github.com/calvarado2004/FreeToken/commit/63a6827b80ccd3c0ed3a7888c47a69b481882748)

## Serving profiles

One checkout and virtual environment serve one model at a time. All three systemd profiles point to the same installation. GPUs 0 and 1 use NUMA node 0. GPUs 2 and 3 use node 1. The four RTX A4000s each report 16,376 MiB total to NVIDIA's management interface. Driver reservations reduce the CUDA allocation budget to about 15,995 MiB.

| Model | MTP steps | Context budget | Expert slots | Warm MiB per GPU | Share of NVIDIA total | Median counting tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 35B A3B FP8B | 3 | 614,400 | 6,310 | 15,471 | 94.5% | 193.66 |
| NemoChonk Nano 95B A7B | 3 | 262,144 | 13,500 | 15,533 | 94.9% | 85.24 |
| GLM 5.3 Flash NVFP4 | 4 | 131,072 | 2,137 | 15,461 | 94.4% | 37.81 |

The count test uses four 256-token generations at temperature zero and low reasoning effort, asking for the integers 1 through 200. Rates use the time from the first to the last streamed content or reasoning delta and exclude prompt processing. The token limit cuts off the list. Tokenizers, thinking time and draft acceptance vary by model. These rates describe predictable generation. Qwen's two prose workloads generated 108.57 and 125.67 tokens/s. Nano generated 79.64 tokens/s on the short irrigation guide, including reasoning.

Qwen and GLM live speeds were measured on the integrated runtime before the final regression fixes. Nano's live speed is from the final deployment. The final GLM precision change is scoped to unquantized row projections. Context budgets for Qwen and GLM are configuration values. Only Nano was tested close to its limit.

## Nano results

| Same live prompt | Before draft graphs (tokens/s) | After draft graphs (tokens/s) | Generated text |
|---|---:|---:|---|
| Count, four-run median | 73.58 | 85.24 | Identical |
| Binary search with tests, 549 tokens | 69.08 | 80.01 | Identical |
| Irrigation guide, 1,162 tokens | 67.21 | 79.64 | Identical |

The ThinkStation profile enables draft graphs with `FREETOKEN_NANO_DRAFT_GRAPHS=1`. The three prompts also ran as 192-token engine tests with draft graphs off, on, on and off. Each comparison preserved all 192 outputs and every proposal. Counting checked 216 proposals, binary search 237 and irrigation 300. The separate compact vocabulary exchange trial gave inconsistent gains. The deployed profile keeps rank-ordered FP32 logits and uses CUDA graphs on each side of variable-length draft attention.

Nine target verification graphs raised the 128-token engine benchmark from 17.00–18.19 to 60.20–61.23 tokens/s with the same logits in the comparison. Reusing GPU expert slots reduced transfers per rank on two 1,024-token prompts from 89.25 GiB to 5.67 and 8.50 GiB. Both tests preserved prefill logits and generated tokens. These are separate experiments and their gains should not be added together.

Qwen activates roughly 3B parameters per token and Nano roughly 7B. In one matched prompt before the new draft graphs, Qwen and Nano each generated about two tokens per speculative step. Qwen took 18.56 ms per step and Nano 40.07 ms. Nano's 768-token budget on that prompt was consumed by reasoning. The per-step comparison measures generation work only.

## Context and memory

The final four-GPU synthetic cache test reached position 262,147 including speculative lookahead. At least 357 MiB remained free. The two live prompts use generated field logs with distinct records near 5%, 50% and 95% of the input. This checks retrieval and ordering on a specific task.

| Actual input tokens | Output tokens | Time to first token | Total time | Exact codes in order |
|---:|---:|---:|---:|---:|
| 16,474 | 63 | 36.94 s | 37.66 s | 3/3 |
| 261,106 | 64 | 660.82 s | 661.73 s | 3/3 |

Both responses were exactly `MARBLE-7182, HARBOR-5831, SUNSET-4726`. The larger prompt used 99.6% of the advertised context. This is a retrieval check on a repetitive field log, so broader long-context reasoning remains unmeasured.

After the long request, each GPU used 15,655 MiB (95.6% of the NVIDIA total), leaving 340–342 MiB free after driver reservations.

The switcher reported seven Nano processes and about 53.5 GiB of RAM during prefill. The corrected placement log counts shared expert banks once, totaling 44.62 GiB across both sockets. Other process memory contributes to the gauge.

## Test coverage and limits

- The first broad CUDA run had 923 passes, 45 failures and 48 skips. All 45 failing cases subsequently passed in targeted reruns. Those included 36 FP8 attention cases, five GLM cases and four Qwen sharding cases. The reruns covered all 62 GLM tests and 81 FP8 checks, including a new signed-zero test.
- Two skipped cases passed separately using Nano's real checkpoint and a vocabulary-only GGUF made from Qwen's tokenizer. The remaining 46 require the separate Qwen3.8 Flash Next NVFP4 fixture. The installed Qwen4 FP8B model passed all 57 checks in its checkpoint test file, including sampled comparisons with BF16 originals.
- Final pre-service checks on the ThinkStation passed 124 tests and skipped 16 with GPUs hidden. The standalone switcher passed 329 tests. Counts overlap across test suites.
- Qwen passed two chart questions, tool calling and arithmetic. GLM passed tool calling, arithmetic and a shorter retrieval check. Nano is a single-stream text profile. Its draft and target graphs are released before communicator shutdown.
- The original GLM median was 24.55 tokens/s. Draft graphs alone gave 25.02. The final service benchmark reached 37.81 with the combined changes, including per-GPU v6 bandwidth profiles and additional resident experts.
