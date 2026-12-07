# Qwen 4 CUDA performance in BeeLlama.cpp v0.5.2

All 22 cells in both the final 64k and final 128k matrices meet the v0.5.2 performance and split-scaling targets on Qwen 4 (2× RTX 3090 SM86, Zen 4 Clang host + CUDA 13.3):

1. **Standard-cache parity (`bf16`, `q8_0`, `q5_0`, `q4_0` vs upstream `b12980`)**:
   - **64k prefill**: `-0.71%` to `-1.30%` on layer split; `-2.86%` to `-3.72%` on tensor split (all well within 5%).
   - **128k prefill**: `-0.31%` to `-1.52%` on layer split; `-3.37%` to `-3.92%` on tensor split (all well within 5%).
   - **Decode step latency** (controlling for single-run stochastic MTP draft acceptance at `temperature = 1.0`): BeeLlama is `0.11–3.53%` faster per step than upstream on layer split across both depths, `-2.01%` to `+3.61%` on 64k tensor split, and `+3.42%` to `+5.22%` on 128k tensor split.
2. **KVarN vs comparable standard caches (`kvarn8` vs `q8_0`, `kvarn5` vs `q5_0`, `kvarn4` vs `q4_0`)**:
   - **64k prefill**: `-5.18%` to `-5.54%` on layer split; `-3.69%` to `-4.32%` on tensor split (vs 10–15% target).
   - **128k prefill**: `-4.92%` to `-6.09%` on layer split (improved from `-22.42%` to `-33.53%`); `-3.87%` to `-4.68%` on tensor split (improved from `-22.42%` to `-24.19%`).
   - **Decode step latency**: KVarN matches same-width standard caches within `-1.44%` to `+2.44%` at 64k and is **faster per decode step at 128k** (`-6.26%` to `-11.65%` layer; `-0.68%` to `-3.64%` tensor).
3. **Tensor/layer split relation**: KVarN retains `61.3–62.2%` of layer prefill in tensor split at 64k and `61.4–61.5%` at 128k, closely matching standard caches (`60.5–61.1%` at 64k; `60.2–60.8%` at 128k). Generation tensor/layer scaling (`77.3–87.6%` at 64k; `78.7–87.1%` at 128k) matches standard caches (`77.6–89.8%` at 64k; `82.5–93.6%` at 128k).

## Method

- **Hardware and OS**: Windows x64, AMD Ryzen 9 9950X, two NVIDIA GeForce RTX 3090 GPUs (24 GiB VRAM each), NVIDIA driver `616.56`, `1,1` tensor split, 16 threads for both generation and batching (`-t 16 -tb 16`).
- **Model**: Qwen4-35B-A3B UD-IQ4_XS GGUF (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, `20,516,282,464` bytes; `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`, `11,520,258,240` bytes; `DKQ = DV = 256`, `gqa_ratio = 8`, `n_head_kv = 2`, QSA `indexer_top_k = 2048` / `indexer_kpool = 4`, embedded MTP `n_max = 2`). `per_layer_token_embd.weight` was placed on CPU; all other tensors were offloaded to the GPUs.
- **Engine builds**:
  - **BeeLlama**: Commit `ce1e8eb791eb7f6cd942af741becfb8939532d3f` (`ce1e8eb79`), built with [`scripts/build-win-cuda-sm_86-default.ps1`](../scripts/build-win-cuda-sm_86-default.ps1) (SM86 NVCC CUDA 13.3 default quant matrix) and [`scripts/build-win-clang-cuda.ps1`](../scripts/build-win-clang-cuda.ps1) (`-Zen4` host build with Clang, AVX-512 / VBMI / VNNI / BF16, OpenMP).
  - **Upstream control**: llama.cpp `b12980` (`a4e5552dbbb8128d5a3335b7dafba40a45a24eac`), stock Windows CUDA package.
- **Prompt and request settings**: Tokens from WikiText-2 raw v1 (`wiki.train.raw`):
  - **64k runs**: first `65,536` tokens (`prompt_sha256`: `1fe8f64f1371ce29f1dc8842fc1dddbcaaf8028e89ee61b3190ef81e17d97822`), `-c 65792`.
  - **128k runs**: first `131,072` tokens (`prompt_sha256`: `f5635ff10c2a06502b74c5963ec1e4b8bf5441e7db7722165daaec1f361a2d45`), `-c 131328`.
  - Each server process ran an untimed `2,048`-token / `16`-token warmup request followed by one uncached `128`-token measurement (`cache_prompt: false`, `return_tokens: true`, `seed: 42`, `temperature: 1.0`, `top_k: 20`, `top_p: 0.95`, `min_p: 0.0`, `repeat_penalty: 1.0`, `presence_penalty: 0.0`, `ignore_eos: true`). All cells ran serially without profiling instrumentation (`1` repetition per cell).

Reproducible `llama-server` arguments (`<split>` in `{layer, tensor}`, `<ctx>` = `65792` or `131328`, `<kv>` in `{bf16, q8_0, q5_0, q4_0, kvarn8, kvarn5, kvarn4}`):

```text
-m <model> -dev CUDA0,CUDA1 -sm <split> -ts 1,1 -ngl all
-ot ^per_layer_token_embd[.]weight$=CPU --lazy-mode off -lv 5 -fit off -fa on
-c <ctx> -np 1 --kv-unified -t 16 -tb 16 -ctk <kv> -ctv <kv>
--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 128
--spec-draft-ngl all --spec-draft-type-k q5_0 --spec-draft-type-v q5_0
--no-spec-draft-backend-sampling -cram 0 --no-cache-prompt --log-colors off
```

Note on target batching: `-b 2048 -ub 512` (server defaults).

## Final 64k matrix

Each throughput cell reports **PP / TG** in tokens/s alongside `(draft_n/draft_n_accepted)`. Standard caches compare against upstream `b12980`; KVarN compares against BeeLlama's same-width standard cache (`100 × (Bee / control − 1)`).

| Target KV | Bee layer | Upstream layer | Layer delta PP / TG | Bee tensor | Upstream tensor | Tensor delta PP / TG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 3817.86 / 74.85 (145/54) | 3868.05 / 76.87 (141/56) | −1.30% / −2.63% | 2327.89 / 58.08 (156/48) | 2409.05 / 57.65 (153/49) | −3.37% / +0.74% |
| Q8_0 | 3803.93 / 76.46 (148/52) | 3844.23 / 75.78 (146/54) | −1.05% / +0.89% | 2323.76 / 62.36 (146/53) | 2393.55 / 62.81 (141/55) | −2.92% / −0.70% |
| Q5_0 | 3821.43 / 69.76 (153/49) | 3848.80 / 73.78 (144/54) | −0.71% / −5.45% | 2310.67 / 62.42 (139/56) | 2399.86 / 63.77 (142/55) | −3.72% / −2.13% |
| Q4_0 | 3829.29 / 72.12 (152/51) | 3863.93 / 79.07 (135/59) | −0.90% / −8.80% | 2321.79 / 64.78 (140/56) | 2390.26 / 55.60 (167/43) | −2.86% / +16.50% |
| KVarN8 | 3598.47 / 80.61 (138/57) | Unavailable | −5.40% / +5.43% | 2238.03 / 62.28 (144/54) | Unavailable | −3.69% / −0.14% |
| KVarN5 | 3623.57 / 74.61 (146/53) | Unavailable | −5.18% / +6.95% | 2220.05 / 62.62 (139/57) | Unavailable | −3.92% / +0.33% |
| KVarN4 | 3617.16 / 71.20 (152/50) | Unavailable | −5.54% / −1.28% | 2221.38 / 62.36 (142/55) | Unavailable | −4.32% / −3.74% |

Per-step decode latency (`predicted_ms / (127 − draft_n_accepted)`) and 64k split scaling:

| Target KV | Layer step (ms) / control | Tensor step (ms) / control | Bee tensor PP % of layer | Bee tensor TG % of layer |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 23.24 vs 23.27 (−0.11%) | 27.68 vs 28.24 (−1.99%) | 61.0% | 77.6% |
| Q8_0 | 22.15 vs 22.96 (−3.53%) | 27.52 vs 28.09 (−2.01%) | 61.1% | 81.6% |
| Q5_0 | 23.34 vs 23.58 (−1.02%) | 28.66 vs 27.66 (+3.61%) | 60.5% | 89.5% |
| Q4_0 | 23.17 vs 23.62 (−1.90%) | 27.61 vs 27.19 (+1.55%) | 60.6% | 89.8% |
| KVarN8 | 22.51 vs 22.15 (+1.62%) | 27.94 vs 27.52 (+1.51%) | 62.2% | 77.3% |
| KVarN5 | 23.00 vs 23.34 (−1.44%) | 28.97 vs 28.66 (+1.09%) | 61.3% | 83.9% |
| KVarN4 | 23.17 vs 23.17 (−0.02%) | 28.29 vs 27.61 (+2.44%) | 61.4% | 87.6% |

## Final 128k matrix

| Target KV | Bee layer | Upstream layer | Layer delta PP / TG | Bee tensor | Upstream tensor | Tensor delta PP / TG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 3624.66 / 62.66 (134/59) | 3680.69 / 60.34 (137/58) | −1.52% / +3.84% | 2204.32 / 58.67 (133/60) | 2281.20 / 53.03 (155/49) | −3.37% / +10.64% |
| Q8_0 | 3635.92 / 67.12 (132/61) | 3647.15 / 53.35 (161/46) | −0.31% / +25.81% | 2188.80 / 55.40 (143/55) | 2278.15 / 57.30 (142/55) | −3.92% / −3.31% |
| Q5_0 | 3623.94 / 55.46 (151/51) | 3636.27 / 55.21 (147/53) | −0.34% / +0.45% | 2194.71 / 48.98 (158/47) | 2276.82 / 56.25 (144/54) | −3.61% / −12.92% |
| Q4_0 | 3606.39 / 53.19 (154/49) | 3661.73 / 52.83 (154/50) | −1.51% / +0.69% | 2193.57 / 49.29 (153/49) | 2271.59 / 53.51 (147/52) | −3.43% / −7.89% |
| KVarN8 | 3426.94 / 63.01 (148/52) | Unavailable | −5.75% / −6.12% | 2102.78 / 50.20 (158/47) | Unavailable | −3.93% / −9.38% |
| KVarN5 | 3403.15 / 60.67 (149/52) | Unavailable | −6.09% / +9.40% | 2091.96 / 52.84 (151/51) | Unavailable | −4.68% / +7.87% |
| KVarN4 | 3429.06 / 62.61 (149/52) | Unavailable | −4.92% / +17.71% | 2108.62 / 49.25 (159/46) | Unavailable | −3.87% / −0.07% |

Per-step decode latency (`predicted_ms / (127 − draft_n_accepted)`) and 128k split scaling:

| Target KV | Layer step (ms) / control | Tensor step (ms) / control | Bee tensor PP % of layer | Bee tensor TG % of layer |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 29.81 vs 30.50 (−2.28%) | 32.31 vs 30.71 (+5.22%) | 60.8% | 93.6% |
| Q8_0 | 28.67 vs 29.39 (−2.45%) | 31.84 vs 30.78 (+3.42%) | 60.2% | 82.5% |
| Q5_0 | 30.13 vs 31.09 (−3.07%) | 32.41 vs 30.93 (+4.79%) | 60.6% | 88.3% |
| Q4_0 | 30.61 vs 31.22 (−1.96%) | 33.04 vs 31.65 (+4.39%) | 60.8% | 92.7% |
| KVarN8 | 26.87 vs 28.67 (−6.26%) | 31.62 vs 31.84 (−0.68%) | 61.4% | 79.7% |
| KVarN5 | 27.91 vs 30.13 (−7.37%) | 31.63 vs 32.41 (−2.42%) | 61.5% | 87.1% |
| KVarN4 | 27.04 vs 30.61 (−11.65%) | 31.83 vs 33.04 (−3.64%) | 61.5% | 78.7% |

Large raw TG swings between single seeded runs (`temperature = 1.0`) reflect stochastic MTP draft acceptance differences (for example, 128k layer Q8_0 accepted `61/132` on BeeLlama vs `46/161` on upstream; 128k tensor Q5_0 accepted `47/158` vs `54/144`). Controlling for decode step count, per-step latencies are tight across every cell and KVarN consistently outperforms same-width standard caches at 128k (`-6.26%` to `-11.65%` layer; `-0.68%` to `-3.64%` tensor).

## Precision and regression checks

Full-vocab (`248,320` logits) 64k next-token probability distribution checks on the final package:

| Candidate (`65,536` prompt tokens) | Reference | KLD (nats) | Total variation | Top-1 ID / prob (ref vs cand) | Top-1 match |
| --- | --- | ---: | ---: | ---: | :---: |
| `bee-layer-64k-q4_0` | `b12980-layer-64k-q4_0` | `0.0008135` | `0.009032` | `430` (`0.7015` vs `0.6992`) | yes |
| `bee-layer-64k-bf16` | self (`bee-layer-64k-bf16`) | `0.0000000` | `0.000000` | `430` (`0.6856` vs `0.6856`) | yes |
| `bee-layer-64k-kvarn4` | `bee-layer-64k-bf16` | `0.0021056` | `0.021058` | `430` (`0.6856` vs `0.6750`) | yes |
| `bee-tensor-64k-bf16` | self (`bee-tensor-64k-bf16`) | `0.0000000` | `0.000000` | `430` (`0.6681` vs `0.6681`) | yes |
| `bee-tensor-64k-kvarn4` | `bee-tensor-64k-bf16` | `0.0156950` | `0.078554` | `430` (`0.6681` vs `0.6015`) | yes |

Compact `llama-perplexity` KLD check on the final package (`-f <wikitext-slice> -dev CUDA0,CUDA1 -sm layer -ts 1,1 -ngl all -ot ^per_layer_token_embd[.]weight$=CPU --lazy-mode off -fit off -fa on -c 4096 -b 2048 -ub 512 -t 16 -tb 16`, `2` chunks against same-binary BF16 reference `Mean PPL(base) = 8.107821`):

| Cache format | Mean PPL | Mean KLD (nats) | RMS Δp | Same top-p |
| --- | ---: | ---: | ---: | ---: |
| `q4_0` | `8.119794 ± 0.332365` | `0.022762 ± 0.000793` | `3.961 ± 0.166 %` | `93.674 ± 0.381 %` |
| `kvarn4` | `8.095857 ± 0.331256` | `0.017560 ± 0.000604` | `3.327 ± 0.132 %` | `94.187 ± 0.366 %` |

Unit and static invariant checks verified on `ce1e8eb79`:
- `test-kvarn.exe`: passed (`test-kvarn: all tests OK`).
- `test-meta-graph-reuse.exe` (`default`, `kvarn`, `arena-cap`, `cuda`, `kvarn-cuda`): all 5 modes passed.
- `tests/test-std-kv-tail-static.py`, `tests/test-kvarn-port-safety-static.py`, `tests/test-kvarn-mtp-sharing-static.py`: all 3 exited 0.

## Optimization changes on v0.5.2

| Commit | Change summary |
| --- | --- |
| `7c484e88f` | Multi-window sparse Stream-K prefill and `ggml_cuda_fattn_kvarn_window_norm_merge_kernel` across >64k windows. |
| `cc7bc7d5b` | Parallelized `kvarn_store_workspace_commit_kernel` across heads and channels. |
| `0f759dfbe` | Vectorized KVarN workspace tile quantization and Sinkhorn normalization with half shared scratch (`kvarn_quantize_tile_512`). |
| `744734473` | Skipped masked KV rows via `active_row_bits` and replaced shared-memory WHT with warp-shuffle 128-pt WHT in KVarN window dequant. |
| `3c6742b2b` | Fused QSA body mask with `ggml_top_k_mask` and filtered compact tail mask directly via `ggml_internal_qsa_tail_mask`. |
| `5e6a7c2a6` | Avoided redundant tail Q/mask packing (`alias_q`/`alias_mask`) and wrote non-packed body pass directly into `dst->data` (`body_in_place`). |
| `8e1e68e07` | Gated tiled CUDA top-k on `nrows <= GGML_CUDA_TOP_K_NROWS_THRESHOLD` so multi-row QSA `top_k` uses radix selection. |
| `f5bb8e0af` | Synchronized MTP context once after the multi-ubatch decode loop rather than on every ubatch. |
| `0e9c13740` | Skipped periodic mid-prompt slot checkpoints when `cache_prompt` is disabled or task is stateless. |
| `c5651ea6a` | Restored per-expert MMQ tile sizing (`ncols_opt = ncols_per_expert`) across all non-AMD weight types (fixing Q5_K MTP MoE batching). |
| `1029662a1` | Updated static tail test indentation expectation for post-loop MTP decode synchronization. |
| `645d14d7e` | Added `ggml_internal_qsa_body_mask` for causal QSA and removed host `[n_kv, n_tokens]` `kq_mask` generation/H2D uploads during KVarN prefill (`~35.5 GB` saved at 128k). |
| `ce1e8eb79` | Added multi-window sparse gating when full-context attention is sparse-eligible and added a coalesced 32-token-tile CUDA window dequant kernel (`ggml_cuda_fattn_kvarn_window_dequant_tiled_kernel`). |
