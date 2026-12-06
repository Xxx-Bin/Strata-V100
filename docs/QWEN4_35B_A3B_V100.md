# Qwen4-35B-A3B on a Tesla V100 (q4_lite, GGUF)

Qwen4-35B-A3B is the first published model at the shape the engine calls `q4_lite`: hidden 2048, 40 layers
in ten groups of three Gated DeltaNet layers and one Qwen Sparse Attention layer, 256 routed experts with 8
active plus one shared, expert width 512, four hyper-connection streams with rank 256, and a 20B n-gram
("engram") table read as the per-layer embedding. The engine has the shape
(`include/strata/core/geometries/q4_lite.hpp`); the published Unsloth GGUF needs one conversion first.

This page is the recipe that ran on one Tesla V100-PCIE-16GB at PCIe 3.0 x4, and what it measured. It is a
speed and correctness smoke check, not a quality benchmark.

## Build

```sh
cmake -S . -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
      -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j 8
```

`-DSTRATA_GEOMETRY=q4_lite` selects the shape (cmake/strata_geometry.cmake); without it the build is
Flash-Next's and is unchanged.

## Prepare the GGUF

```sh
# 1. the 40-block trunk view (drops blk.40 and the engram table; splits the merged tensors)
python tools/qwen4_split_gguf.py \
    --gguf Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
    --out  qwen4-35b-a3b-trunk40.gguf

# 2. the native pack (dense weights, tokenizer, expert table; the expert bytes stay in the GGUF)
python tools/iq_pack.py --gguf qwen4-35b-a3b-trunk40.gguf --out pack-trunk40 --compat-bf16

# 3. the expert ranking (40 layers x 256 experts)
python tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out expert-profile.bin

# 4. optional, after representative traffic: rank the experts the runs really used. Add
#    `--dump-routing routes.bin` to the engine, send a few real requests, then:
python tools/make_profile.py --no-base --n-layer 40 --n-expert 256 routes.bin --out expert-profile.bin
```

`--ple-gguf` points at shard 2 (the file that holds `per_layer_token_embd.weight`), and
`--native-dense-gguf` names the trunk view.

The optional MTP sidecar (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`) converts with
`python tools/mtp_qwen4_rt.py --gguf ... --out mtp/rt --expert-q2-0` (it fits the V100 fork's drafter
loader; the 8-bit dense tensors and Q2_0 experts are 1.3 GiB). On this card it measured slower than no
drafting (see Limits), so it is not in the profile below.

## Run

Start the server with `docs/qwen4-35b-a3b-v100.json` (paths and the API key are the only edits needed):

```sh
python -m serve.server --engine strata --config docs/qwen4-35b-a3b-v100.json --port 8092
```

The profile reads prompts through the decode windows (`--short-read 32768`); see Limits for why. The
chat template and the tokenizer are the pack's (`qwen4` pre-tokenizer, 248,320-token vocabulary).

## Measured

One Tesla V100-PCIE-16GB at PCIe 3.0 x4, Unsloth UD-Q4_K_S, 32K context, int8 KV, the engram table
locked in RAM, `--short-read 32768`, thinking off, temperature 0. Single runs, not medians.

| Test | Result |
| --- | ---: |
| chat, 128-token replies (three prompts, medians of two interleaved rounds) | 66.2 / 73.5 / 73.7 tok/s decode; 68.1 on a 1.3K-token agent turn |
| 3,201-token prompt | 167.9 tok/s read (19.1 s), 34.4 tok/s on its 24-token reply |
| 12,655-token prompt | 222.8 tok/s read (57.5 s) |
| expert cache, 3.2K read | 72.4 % hits (5,352 / 7,397) |
| expert cache, first short window | 67.1 % hits (613 / 914) |
| MTP Q2_0 drafter on vs off | 45.5 vs 58.5 tok/s (the drafter's 1.36 GiB cuts the cache from 6,590 to 5,831 slots) |

The capacity is real: 6,590 of the 10,240 (layer, expert) pairs fit the card (11.58 GiB). The profile in this
run is a uniform ranking; `--expert-profile-save` lets the engine learn the ranking from real traffic.

### Decode tuning (interleaved A/B, two rounds, medians)

The four numbers are the three short chats and the 1.3K-token agent turn, in tok/s.

| Knob | Base | With | Verdict |
| --- | --- | --- | --- |
| `STRATA_HC_V100=1` (the fork's one-launch V100 hyper-connection read, now at rank 256) | 61.2 / 68.0 / 69.2 / 64.0 | 66.2 / 73.5 / 73.7 / 68.1 | kept: +5-8% on all four |
| `STRATA_VERIFY_ECAP=16` (on top of HC) | 66.2 / 73.5 / 73.7 / 68.1 | 64.1 / 73.4 / 73.6 / 68.5 | not kept: -3% on the first request, neutral after, and it changes the output |
| `STRATA_POOL_DEP=1` (on top of HC) | 66.2 / 73.5 / 73.7 / 68.1 | 66.5 / 73.7 / 73.0 / 68.4 | not kept: within the run-to-run noise |
| expert profile: uniform vs traced from `--dump-routing` | first request 56.7 decode / 120.4 read | first request 66.7 / 156.2; later turns +3-7 % | kept: a low-diversity workload's traces place the hot experts before the first turn |

`STRATA_HC_V100=1` is in the shipped config.

## Limits

**The batched prompt path is not correct at this shape yet.** Reading a prompt through it (the default,
or `--short-read 0`) produces non-finite logits from the first window; the decode-window path is correct
and is what the numbers above use. This is a forward-pass bug in the prompt QSA/GDN/MoE kernels at the
q4_lite geometry, not a settings problem; it is not fixed by `--kv fp16`, `--prefill 64`,
`STRATA_SM70_PERF=0`, `STRATA_PREFILL_CPU_SHARE=0`, or a serial GDN recurrence. Prompt reads therefore
cost what the decode windows cost: about 170-220 tok/s on this card, against a batched read that would be
several times faster once the path is fixed.

- **MTP is off in the profile.** The Q2_0 drafter loads and drafts, but its VRAM takes 759 expert slots
  from the cache and the net decode is slower (45.5 against 58.5 tok/s). A larger card or a pruned drafter
  could change that; it was not measured here.
- **Vision is not enabled.** `mmproj-F16.gguf` is downloaded, but the fork's 0.1.45 `strata-vision` reader
  has not been validated with Qwen4's `qwen3vl_merger` projector. Text only.
- The link is PCIe 3.0 x4 (2.9 GB/s measured); the expert streaming share and the prefill rates are for
  that link. A x16 slot will read prompts faster.
- The model's own sampling defaults are in the config (temperature 1.0, top_p 0.95, top_k 20); the
  reasoning level is `low` there and can be changed per request (`off`, `low`, `high`, `xhigh`).

## What changed

- `include/strata/core/geometries/q4_lite.hpp` + `cmake/strata_geometry.cmake`: the shape is a build
  selection, as upstream does it; the default remains Flash-Next, byte for byte.
- The kernels and prefill host that restated Flash-Next's dimensions now read `kCompiledGeometry`
  (`n_embd`, `n_ff`, `hc_lr`, `ssm_v_heads`, `n_expert`, `n_expert_used`, `n_layers`); the top-k is no
  longer 10 in the prompt router/combine, and the prefill ring/layout checks use the compiled shape.
- `include/strata/kernels/ngram.hpp` + `src/kernels/ngram.cpp`: the PLE head width follows the shape
  (128 for q4_lite) and the hash constants (`layer_multipliers`, `head_vocab_sizes`, `head_offsets`) are
  read from the model file instead of Flash-Next's baked-in table.
- `include/strata/core/family_layout.hpp`: Qwen4's in-file MTP block is accepted for `qwen4exp`, and the
  trunk view and the published 41-block file both load.
- `tools/qwen4_split_gguf.py`, `tools/mtp_qwen4_rt.py`, `tools/make_profile.py --n-layer`,
  `tools/strata_tokenizer.py` (`qwen4` pre-tokenizer), `serve/frontend.py` (`{% generation %}` tags), and
  `tools/test_qwen4_split_gguf.py` (passes: the merged tensors become the canonical pairs, byte for byte).
