# Qwen4-35B-A3B q4_lite on one V100: the batched prompt path

Measured on 2026-12-07 on the fork's own rig: one Tesla V100-PCIE-16GB (sm_70), Ryzen 5 3600
(6C/12T, AVX-2), 94 GiB RAM, NVIDIA driver 560.76, CUDA 12.6, the `q4_lite` release build at
`v0.1.45.15` plus this change. Unsloth UD-Q4_K_S (`qwen4-35b-a3b-trunk40.gguf` + `pack-trunk40`),
98,304-token context, int8 KV, the engram table in RAM, `--short-read 0`, thinking off, temperature 0.

## What was wrong

The prompt path sizes its expert scratch, its quantized activation rows and its SwiGLU output by
the **compiled FF width**, but every one of those places used Flash-Next's hard-coded 640 (gate/up
1,280). At the `q4_lite` shape (`n_ff` 512, gate/up 1,024) the FP16 fallback and the MMQ path
wrote and read overlapping rows, so the prompt pass returned non-finite logits and the engine had
to read prompts through the decode windows (`--short-read 32768`/`98304`).

A second defect sat next to it. When no layer took MMQ, the FP16 fallback's GU buffer was sized
for T rows, but the fallback places a layer's rows at expert-prefix offsets over T*K routed pairs.
Writes past row T landed in the neighbouring Hh/Dm buffers. GU now holds T*K rows in that case.

The fix derives the width from `kCompiledGeometry.n_ff` in `src/prefill/prefill.cpp` and passes it
to `swiglu_interleaved` / `swiglu_split` / `swiglu_pair` / `fp16_expert`. The default Flash-Next
build keeps 640/1,280, so its arithmetic and buffers are unchanged. The numbers below are from
the corrected allocation; the first generated token changed on several rows, which is why the
old rows are not quoted.

## Prompt reads (engine's own protocol, exact token ids)

`bench/run_v100_prefill.py` with the engine's `--serve` protocol, one cold uncached request per row,
`--max-new 8`, conversation reuse structurally off. Prompt throughput is the engine's `DONE`
`prompt_ms`. This table is the reference profile (`--prefill 2048`, no `STRATA_SELECT_SIMT`); the
final profile follows it.

| prompt tokens | prompt ms | prompt tok/s |
| ---: | ---: | ---: |
| 2,048 | 1,327.2 | 1,543.1 |
| 4,096 | 2,522.1 | 1,624.0 |
| 8,192 | 4,936.8 | 1,659.4 |
| 16,384 | 9,782.3 | 1,674.9 |
| 32,768 | 19,510.3 | 1,679.5 |
| 65,536 | 39,429.7 | 1,662.1 |

For comparison, the same card and model through the decode windows measured 167.9 tok/s at 3.2K
and 222.8 tok/s at 12.7K in `docs/QWEN4_35B_A3B_V100.md`. A same-prompt A/B on this build: a
4,951-token prompt read in 57,707.5 ms through the decode windows (85.8 tok/s) and in 3,533 ms
through the batched path (1,401.8 tok/s). Before the fix the batched path produced non-finite
logits.

## Final profile: `--prefill 8192` + `STRATA_SELECT_SIMT=1`

A chunk reads every non-resident expert once, so its size divides the bytes a token streams. The
tiled FP32 block scorer (`STRATA_SELECT_SIMT=1`, already in the daily Flash-Next profile) removes
most of the default warp scorer's long-context cost. The GPU was cooled to 60 C or below before
each run; a V100 that reaches its 83 C limit downclocks to 480-1245 MHz and can halve a row.

| prompt tokens | prompt ms | prompt tok/s |
| ---: | ---: | ---: |
| 2,048 | 1,332.9 | 1,536.5 |
| 8,192 | 2,787.7 | 2,938.6 |
| 32,768 | 10,695.0 | 3,063.9 |
| 65,536 | 21,460.2 | 3,053.8 |

At 65,536 tokens the 2,048-token chunk read in 41,271.7 ms (1,587.9 tok/s); the 8,192 chunk
without the tiled scorer read 23,070.0 ms (2,840.7 tok/s), and with it 21,460.2 ms (3,053.8).
The 8,192 chunk borrows 1,659 cache slots against 723 at 2,048 (the engine prints the plan).
A 3,711-slot expert cache read 2,848.6 tok/s at 64K, i.e. no prefill gain over 3,020 slots.

## HTTP chat requests (template included)

`bench/run_v100_bench.py` against a live server started from `docs/qwen4-35b-a3b-v100.json`
(`--short-read 0`), 64 generated tokens a row, one run a row.

| prompt tokens | prompt ms | prompt tok/s | decode tok/s |
| ---: | ---: | ---: | ---: |
| 4,146 | 1,871.9 | 2,214.9 | 79.6 |
| 8,789 | 3,694.3 | 2,379.1 | 77.3 |
| 29,497 | 10,038.7 | 2,938.3 | 73.7 |
| 65,534 | 22,687.2 | 2,888.6 | 60.2 |

The rows ran 64K first on the coolest card, then 32K, 8K and 4K. The 64K decode is lower because
its 22.7 s prompt heats the card before the reply; decode is the token path and this change does
not touch it.

## Where a chunk's time goes

`STRATA_PREFILL_TIMING=1` on the 2,047-token chunk: GPU timeline 1,233 ms, 7,943 expert blobs
streamed (13.96 GiB over PCIe, 11.3 GB/s against a 13.1 GB/s measured link). Of the GPU time:
gemm gate/up 17.5%, dequant 17.1%, wait copy 14.9%, gemm down 10.9%, hyper-connection read 10.1%,
QSA attention 7.3%, host grouping 4.3%, GDN recurrence 3.7%, the rest split across the remaining
phases. The path streams every non-resident expert once per chunk, so a larger `--prefill` chunk
or a larger expert cache (fewer misses) is the remaining lever; `STRATA_MMQ_KQ=1` measured
1,672 tok/s at 32K, within noise of the FP16 path's 1,703.

## Limits

- One rig, one model, one quant, single runs. These are not medians and not quality claims.
- The prompts are synthetic repeated text; the engine's own tokenizer and exact token counts are
  recorded in the result JSON.
- The batched prompt path and the decode-window path sum in different orders, so a reply can differ
  in its last bits from a `--short-read` run.
- The 64K direct row is the largest the assignment asks for; the profile's context ceiling is
  98,304 tokens.
