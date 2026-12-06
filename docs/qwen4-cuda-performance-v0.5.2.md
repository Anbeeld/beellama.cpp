# Qwen 4 CUDA performance in BeeLlama.cpp v0.5.2

The final 128k matrix completed all 22 cases. Standard-cache prefill finished 5.13–6.86% behind upstream, just outside the 5% target. KVarN prefill finished 22.42–33.53% behind the comparable standard caches, outside the 15% limit. KVarN generation was faster in two of six comparisons. At 64k, tensor KVarN4 recovered its generation performance, but layer KVarN4 remained slower than layer Q4_0.

## Method

- Windows x64, AMD Ryzen 9 9950X, and two RTX 3090 GPUs with 24 GiB each. Both GPUs used driver 616.56 and a `1,1` split. The server used 16 threads for both generation and batching.
- The model was Qwen4-35B-A3B UD-IQ4_XS GGUF. The two shards were `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (20,516,282,464 bytes) and `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` (11,520,258,240 bytes). The `per_layer_token_embd.weight` tensor was placed on the CPU. Other eligible layers were offloaded to the GPUs.
- The final BeeLlama server was built from `d9e8d4894b4853012d06e61a24dd51612d89378b`, with Clang 22.1.8, the Zen 4 CPU backend, and an SM86 NVCC 13.3 CUDA backend. The [local packaging command](build.md) was added in `0cdb1f2947d68eac2b8421dcbbc18ab712c81985`, which leaves the engine code unchanged. The upstream control was llama.cpp `b12980` at `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`, using its stock Windows CUDA package. Both final hosts reported AVX-512, VBMI, VNNI, BF16, and OpenMP. Each package used its own CUDA runtime and libraries.
- The prompt tokens came from the first 2,000,000 characters of WikiText-2 raw v1 training text (`wiki.train.raw`), read as UTF-8 with universal newline handling. Tokenization used `add_special=true` and the default `parse_special=true`. The final run used the first 131,072 tokens and a 131,328-token context. The SHA-256 of the UTF-8 prompt token array serialized with Python's default `json.dumps` separators was `f5635ff10c2a06502b74c5963ec1e4b8bf5441e7db7722165daaec1f361a2d45`. The 64k checks used the first 65,536 tokens and a 65,792-token context. Each case used a fresh server and a separate untimed 2,048-token prompt with 16 generated tokens. The measured request evaluated the entire prompt uncached and returned 128 tokens. All final cells ran once, serially, without profiling flags.
- The final configuration used matching K and V target cache types, Flash Attention, one slot, unified KV, disabled fitting and lazy loading, no prompt reuse, and zero cache RAM. Target batch and microbatch sizes were 2,048 and 512. Embedded MTP used at most two draft tokens, an ubatch of 128, Q5_0 draft K/V, and host-side draft sampling on both engines. Server checkpoint defaults applied for each engine. The request used seed 42, temperature 1.0, top-k 20, top-p 0.95, min-p 0, repeat penalty 1.0, presence penalty 0, and ignored EOS.

The common server settings can be reproduced with the following arguments. Set the model path to the first GGUF shard, use `layer` or `tensor` for `<split>`, and set `<kv>` to the tested cache type. The measured `/completion` request takes the token array directly with `cache_prompt: false`, `return_tokens: true`, and `n_predict: 128`.

```text
-m <model> -dev CUDA0,CUDA1 -sm <split> -ts 1,1 -ngl all
-ot ^per_layer_token_embd[.]weight$=CPU --lazy-mode off -lv 5 -fit off -fa on
-c 131328 -np 1 --kv-unified -t 16 -tb 16 -ctk <kv> -ctv <kv>
--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 128
--spec-draft-ngl all --spec-draft-type-k q5_0 --spec-draft-type-v q5_0
--no-spec-draft-backend-sampling -cram 0 --no-cache-prompt --log-colors off
```

## Final 128k matrix

PP is server prompt processing and TG is server generation. Both are in tokens/s. Each throughput cell shows **PP / TG**. Each delta is `100 × (BeeLlama / control − 1)`. The control is upstream for standard caches and BeeLlama's same-width standard cache for KVarN. Upstream has no KVarN result.

| Target KV | Bee layer | Upstream layer | Layer delta PP / TG | Bee tensor | Upstream tensor | Tensor delta PP / TG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 3485.19 / 54.61 | 3679.76 / 59.86 | −5.29% / −8.77% | 2148.17 / 50.69 | 2283.83 / 53.00 | −5.94% / −4.35% |
| Q8_0 | 3486.36 / 58.84 | 3676.03 / 52.45 | −5.16% / +12.18% | 2130.39 / 55.71 | 2275.99 / 58.29 | −6.40% / −4.42% |
| Q5_0 | 3467.31 / 53.82 | 3663.12 / 55.03 | −5.35% / −2.20% | 2119.29 / 53.72 | 2275.30 / 55.28 | −6.86% / −2.82% |
| Q4_0 | 3476.21 / 58.97 | 3664.02 / 53.37 | −5.13% / +10.50% | 2126.87 / 51.14 | 2268.47 / 53.53 | −6.24% / −4.46% |
| KVarN8 | 2317.21 / 55.71 | Unavailable | −33.53% / −5.32% | 1615.11 / 57.84 | Unavailable | −24.19% / +3.83% |
| KVarN5 | 2345.31 / 58.19 | Unavailable | −32.36% / +8.12% | 1644.06 / 49.26 | Unavailable | −22.42% / −8.30% |
| KVarN4 | 2352.51 / 57.66 | Unavailable | −32.33% / −2.22% | 1635.13 / 48.91 | Unavailable | −23.12% / −4.38% |

Every standard tensor TG result was within 5% of stock. With layer split, Q5_0 was within 5%, BF16 was slower by 8.77%, and Q8_0 and Q4_0 were faster by more than 5%. The two faster cases exceed a symmetric ±5% parity band. The single seeded run per cell also produced different MTP acceptance counts across formats and engines. The measured TG includes that difference.

| Target KV | Bee tensor PP as % of layer | Bee tensor TG as % of layer |
| --- | ---: | ---: |
| BF16 | 61.6% | 92.8% |
| Q8_0 | 61.1% | 94.7% |
| Q5_0 | 61.1% | 99.8% |
| Q4_0 | 61.2% | 86.7% |
| KVarN8 | 69.7% | 103.8% |
| KVarN5 | 70.1% | 84.7% |
| KVarN4 | 69.5% | 84.8% |

Tensor split retained about 8–9 percentage points more layer PP for KVarN than for the comparable standard caches. KVarN4 TG scaling was close to Q4_0. KVarN5 differed from Q5_0 by about 15 percentage points, and tensor KVarN8 generated faster than layer KVarN8. Split scaling was format-dependent.

Compared with the original 128k BeeLlama three-run means at `63c561405`, standard PP rose 11.65–11.92% in layer split and 8.96–9.81% in tensor split. KVarN PP rose 48.40–48.61% in layer split and 18.28–18.70% in tensor split. KVarN tensor TG rose 43.79–78.97%. These are historical comparisons across different builds and sessions. The original BeeLlama host used MSVC, and the final one used Clang.

The CUDA KVarN prefill path can use sparse F16 attention when the active window fits the default 65,536-row chunk and satisfies the sparse kernel's input constraints. Beyond that window it dequantizes each chunk, computes dense partial attention, and merges the partials. That path is a plausible contributor to the remaining 128k PP gap. The final runs did not isolate its cost. [KVarN window code](../ggml/src/ggml-cuda/fattn-mma-kvarn-case.cuh)

## Targeted 64k results

The later 64k runs cover the primary formats only. BF16 and Q4_0 below use fresh stock spot checks as controls. The KVarN4 rows use the same-package Q4_0 controls from the matched Clang replay, including the earlier tensor Q4_0 sample at 2163.79 PP / 55.59 TG. The later tensor Q4_0 control came from the final local package in a separate run.

| Bee target KV | Split | Original Bee PP / TG, three-run mean | Later Bee PP / TG | Control PP / TG | Later delta PP / TG |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | Layer | 3164.43 / 71.55 | 3648.53 / 71.37 | 3785.18 / 76.54 | −3.61% / −6.76% |
| BF16 | Tensor | 2001.05 / 60.10 | 2256.40 / 61.20 | 2314.29 / 57.31 | −2.50% / +6.79% |
| Q4_0 | Layer | 3163.98 / 81.73 | 3585.35 / 80.18 | 3837.75 / 78.57 | −6.58% / +2.04% |
| Q4_0 | Tensor | 1997.30 / 56.02 | 2251.03 / 57.73 | 2307.44 / 54.60 | −2.44% / +5.74% |
| KVarN4 | Layer | 2067.38 / 76.16 | 3101.55 / 73.54 | 3585.35 / 80.18 | −13.49% / −8.27% |
| KVarN4 | Tensor | 1588.67 / 36.82 | 1919.50 / 57.70 | 2163.79 / 55.59 | −11.29% / +3.80% |

Both matched KVarN4 PP gaps were within 15%. In that cohort, tensor split retained 61.9% of layer PP and 78.5% of layer TG for KVarN4, versus 60.4% and 69.3% for Q4_0. The original BF16 stock prefill means were 3864.91 layer and 2395.14 tensor, which put the later Bee results 5.60% and 5.79% behind. The spot comparisons do not establish 5% parity across sessions.

## Changes and checks

| Commit | Change and targeted evidence |
| --- | --- |
| `e435172c6` | Parallelized large tiled CUDA top-k without changing the original packed-key tie order. Across 560 launches, tiled kernel time fell from 1.558 s to 0.165 s. The 64k BF16 layer replay improved PP by 4.97% with all 128 output tokens and the full next-token probability row unchanged. |
| `fd3f0c3c8` | Selected narrower Ampere tiles for sparse Q4_K and IQ4_XS expert occupancy. In the matched profile, the affected kernels moved from J128 to J16. The exact BF16 layer replay gained another 8.61% PP over the top-k-only runtime, with identical continuation and next-token probabilities. |
| `11c5aeb5c` | Batched contiguous tensor-split checkpoint shard reads and checked serialized byte order. Nine KVarN4 checkpoint writes took 420 ms with the final pitch-safe path compared with 3,505 ms in the earlier reference. Those two runs used different prefill builds. Checkpoint boundaries and sizes and all 128 generated tokens matched. |
| `1060b8a72` | Reused a maximum-width Qwen KVarN prefill allocation plan, checking backing capacity and live graph structure before binding. In the 64k layer diagnostic without MTP, repeated target replans fell from 128 to 1 and PP rose 39.26%. The separate KVarN4 precision check reproduced the full next-token probability row. |
| `976498ffd` | Retained adjacent tensor-split Meta decode projections with the original split boundaries and a bounded host arena. In the isolated 64k tensor KVarN4 replay, TG rose from 36.88 to 58.97 tok/s and median verification fell from 36.37 ms to 19.55 ms. All 128 tokens and draft acceptance matched. The over-budget regression exercised fallback and reuse on a fresh allocation. |
| `d9e8d4894` | Applied the existing 16 MiB executable stack reserve to the Windows Clang driver targeting the Microsoft ABI. The initial PE stack commit remained 4 KiB. A relink with the larger reserve recovered the earlier Qwen 4 tensor KVarN4 warmup failure. |
| `0cdb1f294` | Added the local Clang host and NVCC CUDA packaging path and a Zen 4 option for timing comparisons. Windows release and preview workflows already use a Clang host with an NVCC CUDA backend. |

An early Haswell-only upstream control did not close the standard prefill gap, which ruled out AVX-512 selection alone as its main cause. A later BeeLlama Clang host and Zen 4 package trial improved standalone 64k Q4_0 tensor PP by 3.30% and TG by 4.27% over its MSVC package, with identical output and the same CUDA plugin. The compiler, CPU backend, and OpenMP runtime changed together in that trial.

The final Meta projection change preserved all 248,320 next-token probabilities at output positions 0 and 10 in a matched 64k KVarN4 tensor replay. KL divergence and total variation were both zero at both positions, and all 11 generated IDs in that comparison matched. Separate BF16 and KVarN4 checks also matched their baseline next-token rows and independent self checks. These are targeted precision checks. They do not cover corpus-wide KLD or all 128k formats.

An experimental Meta prefill refactor was excluded. Its exact 64k Q4_0 tensor replay produced 2247.14 PP versus 2251.03 PP for the matched unmodified package, with all 128 tokens identical.
