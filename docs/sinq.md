# SINQ weight preconditioning and offline optimization

SINQ (Sinkhorn Normalized Quantization) reduces differences in weight scale
before low-bit quantization. BeeLlama adapts the normalization procedure from
[Huawei SINQ](https://github.com/huawei-csl/SINQ/tree/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f)
to existing GGML IQ/Q codecs. It is an offline weight-conditioning feature,
not a new weight format, KV-cache compressor, or inference-time calibration step.

Use direct conditioning for a fixed recipe, or the optional offline optimizer to
select ordinary SINQ settings against a local corpus. Compare the result with
matched stock quantization on separate held-out data before deployment.

**Conditioned GGUFs require BeeLlama.** Other engines can recognize the standard
weight type IDs while ignoring their required scale companions, producing wrong
output. Name exports `*.beellama-qk-sinq.gguf`; the suffix warns users but does not
force third-party loaders to reject them. Do not strip the companions or metadata.

## Contents

- [Support and compatibility](#support-and-compatibility)
- [How conditioning works](#how-conditioning-works)
- [Direct quantization](#direct-quantization)
- [Offline optimizer](#offline-optimizer)
- [GGUF runtime contract](#gguf-runtime-contract)
- [Validation and troubleshooting](#validation-and-troubleshooting)

## Support and compatibility

The source must be an original F32, F16 or BF16 Qwen3.5 GGUF (`qwen35`).
Already conditioned sources cannot be copied or requantized through the
quantizer. Quantized sources and Hadamard-transformed sources are not suitable
conditioning inputs. No absorbed or companion-free export is provided.

Conditioning supports the following primary-trunk projection roles, with exact
names `blk.<layer>.<role>.weight`:

| Family | Roles |
| --- | --- |
| Full attention | `attn_q`, `attn_k`, `attn_v`, `attn_output` |
| Linear attention / SSM | `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_out` |
| Feed-forward | `ffn_gate`, `ffn_up`, `ffn_down` |

Embeddings, output heads, norms, convolution/state tensors, vision and auxiliary
MTP projections are outside the conditioning set. They retain the ordinary
quantization allocation; excluding them from conditioning does not mean retaining
all of them as floating-point weights.

Supported destination codecs are `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q4_0`, `Q4_1`,
`Q5_0`, `Q5_1`, `Q6_K`, `Q8_0`,
`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL` and
`IQ4_XS`. Selected matrices must be contiguous, have at least two output rows,
and have input dimensions divisible by both the native codec block size and the
chosen normalization width. Explicit incompatible assignments fail; they do not
silently switch width or codec.

Preset names such as `IQ2_M`, `IQ3_XS` and `IQ3_M` describe mixed native-codec
allocations, not additional tensor codecs. Direct quantization preserves the
ordinary preset allocation and conditions eligible projections using their actual
codec. Retained F32/F16/BF16 tensors remain unconditioned.

SINQ inference uses native quantized matrix kernels on CPU, CUDA, HIP/ROCm,
Vulkan and macOS Metal. It supports single-device inference and layer offload,
including mixed CPU and GPU placement. A companion follows the compute placement
of its base matrix. Tensor placement overrides must agree for both tensors.

In tensor mode, input-channel scales follow the base matrix's exact partition,
and output-channel projections replicate their input scales. Unequal split
ratios use the same codec and head alignment as ordinary weights, including
ranks with no assigned channels. The participating devices must support the
model's ordinary tensor-parallel graph. An example on CUDA is
`--split-mode tensor --device CUDA0,CUDA1 --tensor-split 1,1`, which also works
with owned Qwen3.5 MTP draft contexts. SINQ split modes are `none`, `layer` and
`tensor`.

Tensor mode retains the backend's ordinary numerical policies, not bit-exact
single-device results. The CUDA internal AllReduce defaults to BF16 wire
rounding for F32 tensors. For tight numerical comparisons, set
`GGML_CUDA_AR_BF16_THRESHOLD=0` to retain F32 communication. This is an existing
backend control, not a SINQ requirement; the serving configuration needs no new
SINQ option.

LoRA deltas continue to receive the original, unscaled inputs.

## How conditioning works

For a weight matrix `W` with shape `[N,K]`, SINQ balances row and column
statistics within full-height strips of input columns. Width counts columns,
not codec blocks. Normalization statistics use F16-rounded source values and
FP32 log-space updates; the best intermediate supplies a positive column factor
`t`. Row factors contribute to optimization but are not runtime parameters.

For ordinary SINQ, the effective diagonal is `u = F16(t^strength)`. BeeLlama uses
that exact serialized diagonal when compensating the original source weights:

```text
stored weights = native_quantizer(W / u)
base output = native_matmul(stored weights, u * x)
effective reconstructed weights = native_dequantizer(stored weights) * u
```

Without quantization the diagonal cancels in exact arithmetic. With quantization,
changing the weight distribution changes codec error. The native encoder, block
layout and type IDs remain unchanged. An importance matrix `I` is transformed to
`u*u*I` for encoding; this does not recapture activations through a quantized model.

Normalization widths are 4, 8, 16, 32, 64, 128, 256 or 512; iteration counts are 4, 8 or 16.
Strength is finite in `[0,1]`. Strength zero produces an identity normalization diagonal but remains a
conditioned candidate, distinct from a stock candidate. Optional post-encoding
scale refinement can still change that diagonal when explicitly enabled. Normalizer
worker buffers have an aggregate 128 MiB bound. A strip that cannot fit fails
instead of being resized.

## Direct quantization

No optimizer helper build or Python execution is needed for direct conditioning.
Save this configuration as `direct.json`:

```json
{
  "schema_version": 2,
  "defaults": {"generator": "sinq", "strip_width": 64, "iterations": 16, "strength": 1.0},
  "targets": {"include": "eligible"},
  "overrides": [
    {"selector": {"layer": 0}, "parameters": {"strength": 0.5}}
  ]
}
```

```sh
llama-quantize --pure --sinq-config direct.json source-bf16.gguf model.beellama-qk-sinq.gguf Q4_K
llama-quantize --pure source-bf16.gguf stock.gguf Q4_K
llama-cli -m model.beellama-qk-sinq.gguf --split-mode none -p "Explain quantization."
```

The second command creates a matched stock control. Use the same ordinary codec
allocation and imatrix for both conversions. `--pure` disables conventional
K-quant mixture heuristics, but inspect final types for ordinary shape fallbacks;
a selected SINQ tensor requiring codec fallback fails.

### Quantizer arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `--sinq-config FILE` | Absent/off | Strict v2 direct configuration; ordinary SINQ only |
| `--sinq-diagnostics-json FILE` | Absent | External deterministic per-tensor report, also usable for stock conversion |
| `--pure` | Off | Disable normal K-quant mixture allocation |
| `--imatrix FILE` | Absent | Existing importance-matrix input, transformed for conditioned weights |
| `--include-weights NAME`, `--exclude-weights NAME` | Unused | Existing imatrix inclusion/exclusion controls, not SINQ target selection |
| `--tensor-type NAME=TYPE` | Unused | Existing exact/regex destination codec allocation |
| `--tensor-type-file FILE` | Unused | Existing codec allocation rules read from a file |
| `--output-tensor-type TYPE`, `--token-embedding-type TYPE` | Ordinary allocation | Choose types for these unconditioned tensors |
| `--keep-split` | Off | Keep input sharding, with companions in their base matrix's shard |
| Final `nthreads` positional argument | Quantizer default | Quantization thread count |

Both `--sinq-config=FILE` and space-separated values are accepted, likewise for
diagnostics. `llama-quantize --help` lists the full stock quantizer interface.
No SINQ-specific inference switch or environment variable is required: the
loader detects the GGUF metadata.

The config path must be nonempty and actual quantization is required, not COPY.
Diagnostics are incompatible with COPY and `--dry-run`. Their path cannot alias
the input, output or configuration. Report-write failure fails quantization even
if the GGUF was already written; use a separate writable destination and inspect
the exit status before treating the output as complete.

### Direct JSON schema

Only `schema_version`, `defaults`, `targets`, optional `overrides` and optional
`encoding` are accepted at the root. `schema_version`, `defaults` and `targets` are required.
Unknown/duplicate keys and nonfinite numbers fail.

| Object | Fields and rules |
| --- | --- |
| `defaults` | Optional `generator: "sinq"`, `strip_width: 64`, `iterations: 16`, `strength: 1.0`; omitted values take these defaults |
| `targets` | Required `include`, either `"eligible"` or a nonempty exact-name array; optional `exclude` exact-name array |
| Override | Required `selector` and `parameters` |
| `selector` | Exactly one of `tensor` (exact name), `layer` (nonnegative integer), `role` (one supported projection role) |
| Override `parameters` | Partial direct defaults, applied over the root defaults |

Names must resolve. Explicit included tensors must be eligible; exclusions must
exist. Each selector must match selected eligible tensors, and override rules
must be disjoint even when they assign the same value. No selected tensors is an
error. For example, to override only down projections, replace the layer rule
with `{"selector":{"role":"ffn_down"},"parameters":{"strip_width":128}}`.
Do not combine it with an overlapping layer rule.

### Optional encoding controls

The existing `--sinq-config` file can additionally contain a global `encoding`
object. These controls affect direct quantization only, not inference or offline
optimizer candidates. They do not belong inside normalization `defaults` or
per-tensor `overrides`:

```json
{
  "schema_version": 2,
  "defaults": {"generator": "sinq", "strip_width": 64, "iterations": 16, "strength": 1.0},
  "targets": {"include": "eligible"},
  "encoding": {
    "scale_refinement_lambda": 0.17,
    "imatrix_exponent": 1.73
  }
}
```

- `scale_refinement_lambda` is any finite floating-point value in `[0,1]`,
  default **0** (disabled). After encoding all rows with the original serialized
  diagonal `u0`, positive per-column least squares fits the original weights
  against the fixed native decoded payload `B`. Only the companion changes:
  `F16((1-lambda)*u0 + lambda*sum(W*B)/sum(B*B))`. Row slabs contribute to one
  whole-tensor fit; no re-encoding or alternating optimization occurs. This is
  distinct from normalization strength. Zero/nonfinite denominators, nonpositive or
  nonrepresentable F16 solutions retain `u0`, with counts in logs/diagnostics.
- `imatrix_exponent` is any finite floating-point value, default **2**. Conditioned
  tensors with importance entries use `I_prime = I * u0^p`. At `p=2` the original
  FP32 multiplication order is preserved exactly. Missing optional entries remain
  unaffected; required low-bit entries still fail closed. Invalid/overflowed
  transformed values fail rather than falling back. Without an imatrix, changing
  this exponent has no effect and produces a warning.

Neither control is restricted to the historical experimental grid: `0.17`,
`0.63`, `1.73`, and `2.12` are ordinary valid values in their respective domains.
Omitting `encoding`, or explicitly using lambda 0 and exponent 2, preserves the
previous payloads, companions and metadata. Non-default controls are recorded as
F64 producer provenance in `quantize.sinq.scale_refinement_lambda` and
`quantize.sinq.imatrix_exponent`, outside the closed inference namespace. The v2
companion layout, normalization recipes, codec allocations, and runtime math are
unchanged. Non-default refinement may change model quality adversely even when
weight-reconstruction error improves; opt in only after matched evaluation.

The public API exposes `llama_model_quantize_params.sinq_config` and
`sinq_diagnostics_json`. Initialize the structure with
`llama_model_quantize_default_params()` before setting them.

## Offline optimizer

Run from the repository root with Python, NumPy and the local `gguf` package
from `gguf-py`. Build the native helpers and point `bin_dir` at the directory
containing the binaries. Add `-DGGML_CUDA=ON` for CUDA.

```sh
cmake -B build-sinq -DLLAMA_BUILD_SINQ_OPTIMIZER=ON
cmake --build build-sinq --target llama-quantize llama-perplexity llama-sinq-native llama-sinq-model llama-sinq-groupwise
python -m tools.sinq.optimizer.cli inputs.json --output run --budget 6
```

### Selector inputs

Save this two-GPU example as `inputs.json`. Paths resolve relative to that file.
On Windows, keep the source GGUF and output directory on the same drive.
The candidate registry records a relative path to the source.
Adjust the resource limits to fit the model, corpus and available storage.

```json
{
  "version": 1,
  "source": "source-bf16.gguf",
  "imatrix": "imatrix.gguf",
  "allocation": {"types": "IQ4_XS.rules"},
  "selection": "selection.txt",
  "bin_dir": "build-sinq/bin",
  "execution": {
    "backend": "cuda", "devices": [0, 1], "threads": 16,
    "context": 512, "batch": 256, "microbatch": 128,
    "cache_type_k": "bf16", "cache_type_v": "bf16", "flash_attention": "on"
  },
  "limits": {
    "workspace_bytes": 536870912, "max_output_bytes": 17179869184,
    "cache_bytes": 107374182400, "scratch_bytes": 68719476736,
    "max_files": 100000, "timeout_seconds": 1800
  }
}
```

- Choose exactly one allocation. Use `types` for a native tensor-type rules
  file or `"allocation": {"quant": "Q4_K"}` for a quantization preset. The
  selector runs `llama-quantize --pure` and locks the actual type of every
  tensor. Supply `imatrix` when required by the codecs. An optional `stock`
  GGUF must match independent stock encoding. Unselected tensors keep stock bytes.
- Supply local selection text. The selector builds a complete logits reference
  from the source or verifies a supplied `reference` object with `file` and
  `manifest` paths. Keep context, batch, microbatch, KV types and numerical
  policy matched. Optional `final_test` points to a corpus partition manifest
  from `tools.sinq.optimizer.corpora.lock_corpora`. Its selection token count
  and hash must match. Keep held-out token ranges disjoint.
- For CPU use `"backend": "cpu", "devices": []`. For CUDA list distinct GPU
  indices or UUIDs. The Windows resident pool keeps a complete model per GPU
  and evaluates independent assignments in parallel, committing results in
  proposal order. Each device needs full offload capacity. Match GPU model and
  driver and allow `threads` CPU threads per worker. Check `fallbacks` in
  `selection.json` for retries or independent evaluation outside the pool.
  CUDA requests cannot silently switch to CPU.

### Budget and selection

The optional `--budget [N|DURATION]` defaults to `6`. Any integer `N >= 1`
caps the number of unique candidates screened. Duplicate assignments, full
stock scoring and full confirmations do not consume this count.

| Count | Work in proposal order |
| --- | --- |
| `2` | Screen global recipes G1 and G2 for a fast comparison. Use `1` for G1 alone. |
| `6` (default) | Add four mixes by depth and block type in both directions. These reuse quantized tensors without further quantization. |
| `8` | Add global recipes G3 and G4. |
| `26` | Run the full ladder with two alternatives per layer band across eight bands, then G5 and G6. |

A count can stop partway through a pair or band. If assignments repeat,
the same count can reach later rungs. The search stops on exhaustion or
a plateau. Starting with rung three, two consecutive rungs that screen
new candidates without sufficient improvement trigger a plateau.

For a wall-clock cap, use a positive duration such as `90s`, `15m`, `30m`,
`1h` or `2h`. Allow more than the fixed cost of control, full confirmation
and publication so at least one donor can be generated and screened. A cold
run can reject a short duration before starting.

Use a private output directory. Repeat the command with unchanged inputs
to reopen a completed result, or increase the count to reuse generations,
screens and full confirmations. A count below the number of committed
screens is rejected.

Screening uses `llama-perplexity --ppl-full --kl-divergence` with
`--ppl-full-ctx-limit 8192`. The limit keeps the first N prediction positions
of **each** context, including a shorter final prefix. Generate the complete
reference without a limit. Omit the limit or set it to zero for full scoring.
A positive limit requires comparison mode and N of at least 2.

Lower mean KLD wins. The selector confirms finalists on the full selection
corpus. A mix must improve on the best global by more than
`max(1e-7, 0.001 * global_KLD)` at screening and again at full confirmation.
The stock safety check reports `delta = winner_full_kld - stock_full_kld`.
**If delta >= 0, the selector warns and still exports the conditioned SINQ
winner.** Without a confirmed conditioned winner and exact independent
full-selection parity, the run cannot publish a successful result.

### Results and native replay

Open the printed `run/result-*` directory. It contains five files.

| File | Contents |
| --- | --- |
| `best.gguf` | Assembled BeeLlama model |
| `best.sinq.json` | Direct v2 recipe for conditioned tensors |
| `best.types.txt` | Exact native type allocation, including stock tensors |
| `final-selection-parity.json` | Independent full score, prediction count and per-token row hash compared with confirmation |
| `selection.json` | Winner, stock comparison, warning, trial ledger, file hashes and `replay_argv` |

Use `replay_argv` from the result directory with the original source, imatrix
and quantizer. Change its output path to `../reproduced.gguf` to preserve the
five-file inventory. For the example above, substitute absolute input paths.

```sh
llama-quantize --pure --tensor-type-file best.types.txt --sinq-config best.sinq.json --imatrix /data/imatrix.gguf --max-buffer-size 512 /data/source-bf16.gguf ../reproduced.gguf Q8_0 16
```

The type file fixes the actual codecs even though the positional fallback is
`Q8_0`. Omit `--imatrix` only if selection used none. Compare tensor payloads,
serialized scales and canonical recipes independently of whole-file metadata.

## GGUF runtime contract

**Breaking change in v0.5.3.** BeeLlama rejects legacy AWQ SINQ recipes on
load. There is no read-only fallback. Regenerate affected GGUFs from the
original floating-point source with ordinary SINQ.

The closed `beellama.qk_sinq.` namespace contains exactly five keys:

| Key | GGUF type | Value |
| --- | --- | --- |
| `version` | UINT32 | `2` |
| `transform` | STRING | `f16_input_diagonal` |
| `tensors` | ARRAY of STRING | Strictly sorted base tensor names |
| `recipes` | ARRAY of STRING | Aligned complete canonical candidate JSON records |
| `producer` | STRING | Nonempty producer identity, at most 1024 bytes |

Recipes use sorted keys, no whitespace and finite numbers. Each is at most
4096 bytes; there are at most 100000 conditioned tensors and 16 MiB of aggregate
recipe/name metadata. There are no global width, iteration, algorithm or numerics
keys. Version-1 metadata and unknown namespace keys fail, not migrate implicitly.
Each `<base>.sinq_scale2` companion is contiguous positive finite F16 `{K}` in
the same shard as its base. Missing coverage, orphans and invalid per-tensor
role, codec, shape or alignment fail.

Inference still computes `(W/u) * (u*x)`; LoRA receives original inputs.
Ordinary SINQ forms `u = F16(t^strength)` and uses the serialized diagonal for
weight compensation and imatrix transformation. Per-tensor production settings
do not introduce different inference math. Source, corpus and recipe hashes and
detailed evidence belong in external manifests.

The loader checks companion values even when optional general tensor checking is
disabled. It promotes them once into placement-matched F32 runtime buffers,
shares equal vectors outside tensor mode and omits exact all-one diagonals from
the activation graph. Tensor mode keeps separate runtime vectors per base matrix
so equal values cannot accidentally reuse a different channel partition.
Identical input/scale products can be reused before ordinary matrix multiplication.
The serialized companion costs `2*K` bytes per matrix, or `16/N` idealized bits
per original weight, excluding metadata and alignment.

## Validation and troubleshooting

Build the helpers with `LLAMA_BUILD_SINQ_OPTIMIZER=ON`. `llama-sinq-model` accepts:

```text
llama-sinq-model --load-only MODEL
llama-sinq-model --forward MODEL [--gpu-layers N] [--threads N] TOKEN...
```

The forward command takes 1..32 integer token IDs, not text. `--threads` accepts
1..1024 and `--gpu-layers` a positive integer. CPU is the default;
explicit GPU offload fails if no GPU backend is available. Device visibility
follows the caller's environment. Loading checks the runtime contract; a forward
also exercises the model graph. Neither measures quality.

Check selector input syntax before running the model.

```sh
python -c "from tools.sinq.optimizer.schemas import load_config; load_config('inputs.json')"
```

This checks the schema only. The run verifies files, devices and compatibility.

### Common failures

| Failure | Action |
| --- | --- |
| Unknown field, old schema or obsolete option | Use selector version 1 for inputs and schema version 2 for direct recipes |
| Overlapping override | Make selectors disjoint or combine the assignment |
| Selected tensor alignment or codec fallback | Choose a compatible width and explicit supported codec |
| Workspace, file or memory bound exceeded | Adjust declared budgets with physical headroom, or reduce the explicit workload |
| Existing output or resume identity mismatch | Use a fresh directory for changed inputs |
| Missing/orphan companion, wrong shard or unknown metadata key | Recreate the model from original floats with a supported producer |
| Base/companion placement mismatch | Apply matching placement overrides; row split is unsupported |
| Native CUDA offload evidence missing | Check build, device selection and capacity; CPU fallback is not accepted as CUDA evaluation |

Run targeted regressions with
`ctest --test-dir build-sinq -R 'sinq|perplexity-full' --output-on-failure`.
Optional-dependency skips and unavailable devices do not establish coverage.
For quality evaluation, keep calibration, selection and final-test data disjoint;
use matching source, codec allocation, imatrix, tokens, context, batch/ubatch,
sampling and backend policy for the stock and conditioned models. Keep detailed
run records outside the source repository.

The numerical adaptation and reference fixtures retain Apache-2.0 attribution
in [LICENSE-SINQ](../licenses/LICENSE-SINQ) and
[NOTICE-SINQ](../licenses/NOTICE-SINQ). BeeLlama is not the original Python SINQ
serving implementation.
