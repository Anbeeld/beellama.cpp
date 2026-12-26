# AGENTS.md

This file gives code assistants local context for BeeLlama.cpp. The local tree is
the source of truth for behavior; use `tmp/upstream-llama.cpp` only as the
architectural reference when rebasing fork features.

## What This Is

BeeLlama.cpp is Anbeeld's llama.cpp fork. The v0.4.0 fork surface is intentionally
small:

- Upstream speculative decoding, including `draft-dflash`, `draft-mtp`,
  EAGLE3, and n-gram modes.
- KVarN KV-cache compression for target contexts and model-backed speculative
  contexts with owned draft K/V caches, selected with
  `kvarn2`, `kvarn3`, `kvarn4`, `kvarn5`, `kvarn6`, or `kvarn8`.
- Standard low-bit KV cache formats `q2_0`, `q2_1`, `q3_0`, `q3_1`,
  `q6_0`, and `q6_1`. Bee's cache-facing `q2_0` uses the internal enum
  `GGML_TYPE_Q2_0S` so it cannot collide with upstream's serialized Q2_0 weight
  format.
- A profit-only adaptive draft-max controller for DFlash1. DFlash2 keeps its fixed trained block limit and selector confidence.
- Reasoning-loop detection and the opted-in realtime
  `/v1/chat/completions/control` endpoint.
- INI presets and KLD measurement support in `llama-perplexity`.

DFlash GGUFs must use upstream's `dflash` architecture, metadata, and tensor
names.

TurboQuant/TCQ, TQ3_1S/TQ4_1S, DDTree, CopySpec, the fork DFlash ring/tape and
reduced-verifier paths, the fringe controller, and their arguments and
environment variables were removed in v0.4.0. Do not reintroduce those systems
as compatibility code. The old cache names redirect to same-width KVarN presets.
Use upstream's `draft-dflash` name for the DFlash speculative type; the bare
`dflash` alias was removed in v0.4.0 and now errors.

## Build

```bash
# Linux CUDA
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON \
  -DGGML_CUDA_FA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Windows MSVC + CUDA
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON ^
  -DGGML_CUDA_FA=ON -DCMAKE_CUDA_ARCHITECTURES=86 ^
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel

# macOS Metal
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The default CUDA FlashAttention build contains 51 standard vector pairs and 15
balanced KVarN fast-decode pairs. The standard quant matrix follows the same
bit-pair rules as KVarN and adds homogeneous F16/F16, BF16/BF16, and FP8/FP8 pairs.
`GGML_CUDA_FA_ALL_QUANTS=ON` expands those to
196 standard pairs and all 36 ordered KVarN bit pairs.
`GGML_CUDA_KVARN=OFF` omits all dedicated CUDA KVarN kernels and templates.
`GGML_CUDA_FA_HALF_QUANTS` no longer exists. Valid KVarN pairs outside the fast
matrix use descriptor-native MMA fallback.

Use `-DCMAKE_CUDA_ARCHITECTURES=86` for RTX 3090 and `89` for RTX 4090 when
the build host cannot detect the target GPU.

On Windows hosts matching CUDA 13.3 and compute capability 8.6, prefer:

```powershell
powershell -File scripts/build-win-cuda-sm_86.ps1 -AllTests
powershell -File scripts/build-win-cuda-sm_86-default.ps1 -AllTests
powershell -File scripts/build-win-vulkan.ps1 -AllTests
```

The first CUDA script compiles the expanded quant matrix; the `-default`
variant compiles the default pair matrix. The Vulkan script requires a Vulkan
SDK. For other hardware or toolkits, adapt the architecture, toolkit, and
build-name parameters instead of reusing the `sm_86` artifact names.

Key binaries are `llama-server`, `llama-cli`, `llama-bench`, and
`llama-perplexity` under the configured build directory's `bin` folder.

## Architecture

### Main Directories

- `ggml/` - tensor library, quantization, and CPU/GPU backends.
- `src/` - model loading, contexts, graphs, and memory.
- `src/models/` - model-specific graph builders.
- `common/` - arguments, sampling, presets, and upstream speculative decoding.
- `tools/server/` - HTTP API, slots, speculative scheduling, and Bee server
  extensions.
- `include/llama.h` - public C API.

### Fork-Specific Files

- `src/llama-kvarn.cpp` / `.h` - KVarN descriptors, presets, and validation.
- `src/llama-kv-cache-kvarn.cpp` / `.h` - KVarN memory and state handling.
- `ggml/src/ggml-cuda/kvarn.cu` / `.cuh` - shared CUDA/HIP KVarN store and
  materialization operations.
- `ggml/src/ggml-cuda/fattn-kvarn-dispatch.cu` and
  `fattn-kvarn-portable.cuh` - optimized CUDA and portable CUDA/HIP direct
  KVarN attention.
- `ggml/src/ggml-vulkan/vulkan-shaders/kvarn_store.comp` and
  `kvarn_materialize.comp`, `kvarn_wht.comp`, and `kvarn_flash_attn.comp` -
  Vulkan KVarN storage, fallback materialization, transforms, and direct
  attention shaders.
- `tools/server/server-adaptive-dm.h` - profit adaptive draft-max controller.
- `tools/server/server-loop-guard.cpp` / `.h` - reasoning loop detection.
- `src/llama-sinq.cpp` / `.h` - offline SINQ-derived column preconditioning.
  Weight encoding and inference use unchanged standard Q3_K/Q4_K paths.
- `src/llama-quant.cpp`, `src/llama-model.cpp`, and `src/llama-graph.cpp` -
  Qwen3.5 eligibility, versioned channel companions, and base-only activation
  scaling with original LoRA inputs. Sidecar GGUFs require BeeLlama despite
  their standard weight type IDs.
### Key Docs

- `docs/beellama-features.md` - fork feature and compatibility matrix.
- `docs/beellama-args.md` - Bee arguments, aliases, and removals.
- `docs/preset.md` - INI preset format.
- `docs/sinq.md` - ordinary SINQ, the single-budget selector, native replay,
  v2 companions and portability. Activation export and AWQ were removed.
  Regenerate legacy AWQ GGUFs with ordinary SINQ.

### Invariants

- KVarN is supported for target caches and owned draft caches used by
  draft-simple, EAGLE3, audited Qwen MTP, DFlash1/DFlash2, and non-MLA DSpark.
  DSV4/MLA DSpark remains unsupported because its latent cache is not dense K/V. Shared
  Gemma 4 MTP continues to use the target cache representation; n-gram modes
  have no draft model cache.
- CUDA DFlash1/DFlash2 non-causal KVarN attention uses direct records only for
  qualified owned dense-K/V layers and supported shapes. Unsupported shapes,
  DSpark, and unqualified backends retain materialized attention.
- CUDA, CPU, Vulkan, and HIP/ROCm consume KVarN records directly in native
  attention paths. Vulkan native attention requires shader Int64 and
  buffer-device-address support. Materialization is an explicit fallback, not
  the normal route for these backends.
- Unsupported KVarN placements fail closed or use the explicit
  bit-width-matched fallback path; they must not silently reinterpret records.
- Custom CUDA helpers are resolved through
  `ggml_backend_cuda_reg_get_proc_address`.
- DFlash scheduling, checkpoints, verification, and multi-GPU behavior belong
  to upstream. Bee extensions must use upstream task, sampler, and checkpoint
  APIs rather than restoring fork-private verifier state.
- Benchmark claims require the exact model files, command, prompt, sampling
  settings, hardware, and commit ID.

## Test and Benchmark

```bash
# Unit and regression tests
ctest --test-dir build --output-on-failure

# KVarN quality at the intended serving cadence
build/bin/llama-perplexity -m model.gguf -f test.txt -c 4096 -b 512 -ub 256

# Decode speed
build/bin/llama-bench -m model.gguf -p 0 -n 64 -t 1

# Upstream DFlash with an owned KVarN draft cache
build/bin/llama-server -m target.gguf \
  --spec-type draft-dflash \
  --spec-draft-model drafter.gguf \
  --spec-draft-n-max 8 \
  --spec-draft-type-k kvarn4 --spec-draft-type-v kvarn2 \
  --flash-attn on --cache-type-k q5_0 --cache-type-v q4_1 \
  --port 8080
```

KLD comparisons use matching `-b` and `-ub` values for the baseline and
candidate. Record both values with every result.

Q_K conditioning regressions live in `tests/test-qk-sinq-numeric.cpp`,
`test-qk-sinq-model.cpp`, `test-qk-sinq-graph.cpp`, and
`test-qk-sinq-backend.cpp`; registration is in `tests/CMakeLists.txt`.
`gguf-py/tests/test_qk_sinq.py` checks standard payload/companion inspection.
`tests/test-perplexity-full.cpp` covers the full-corpus reference and comparison
math used by `tools/perplexity/perplexity.cpp`. `--ppl-full` scores all N-1
corpus targets; matched BF16 self-comparisons measure its compact-reference
floor before candidate KLD is interpreted.

## Git Conventions

- Keep fork-specific changes small and aligned with current upstream
  abstractions.
- Do not treat old benchmark notes as current evidence without rerunning them.
- Do not commit unless the user explicitly asks.
