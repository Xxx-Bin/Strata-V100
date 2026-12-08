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
`prompt_ms`. One engine start per sweep.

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

A chunk reads every non-resident expert once, so its size divides the bytes a token streams. The
same 32,768-token prompt, same engine, only `--prefill` changed:

| `--prefill` | prompt ms | prompt tok/s | experts streamed |
| ---: | ---: | ---: | ---: |
| 2,048 | 19,510.3 | 1,679.5 | 127,584 |
| 4,096 | 13,832.8 | 2,368.9 | 66,200 |
| 8,192 | 11,398.1 | 2,874.9 | 35,516 |

At 65,536 tokens the same settings read in 39,429.7 / 43,683.1 / 39,218.8 ms
(1,662.1 / 1,500.3 / 1,671.0 tok/s) and streamed 255,168 / 132,400 / 71,032 experts. The 4,096
chunk is the slow row there; the per-chunk rate falls with context, so the chunk-size choice is
a throughput/latency-versus-context trade, not a free win. The larger chunk also borrows more
cache slots from the expert cache (the engine prints the plan: 723 slots at 2,048, 1,055 at
4,096, 1,535 at 8,192 on this rig).

## HTTP chat requests (template included)

`bench/run_v100_bench.py` against a live server started from `docs/qwen4-35b-a3b-v100.json`
(`--short-read 0`), 64 generated tokens a row, one run a row.

| prompt tokens | prompt ms | prompt tok/s | decode tok/s |
| ---: | ---: | ---: | ---: |
| 4,144 | 2,825.3 | 1,466.7 | 60.6 |
| 8,786 | 5,763.6 | 1,524.4 | 78.0 |
| 29,500 | 17,922.3 | 1,646.0 | 78.8 |
| 65,538 | 52,292.6 | 1,253.3 | 72.1 |

The 64K row ran last on a warm card; the direct 64K row on a fresh engine reads at 1,662 tok/s.
Decode is the token path and this change does not touch it; the numbers are shown for context.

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
