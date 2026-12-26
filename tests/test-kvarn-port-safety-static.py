#!/usr/bin/env python3
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
CACHE = (ROOT / "src/llama-kv-cache-kvarn.cpp").read_text(encoding="utf-8")
DECODE = (ROOT / "ggml/src/ggml-cuda/fattn-mma-kvarn-decode.cuh").read_text(encoding="utf-8")
DECODE_VEC = (ROOT / "ggml/src/ggml-cuda/fattn-kvarn-vec.cuh").read_text(encoding="utf-8")
DECODE_COMBINE = (ROOT / "ggml/src/ggml-cuda/fattn-mma-kvarn-decode-combine.cuh").read_text(encoding="utf-8")
WINDOW_CASE = (ROOT / "ggml/src/ggml-cuda/fattn-mma-kvarn-case.cuh").read_text(encoding="utf-8")
WINDOW_COMMON = (ROOT / "ggml/src/ggml-cuda/fattn-mma-kvarn-window-common.cuh").read_text(encoding="utf-8")
GGML_HEADER = (ROOT / "ggml/include/ggml.h").read_text(encoding="utf-8")
LLAMA_GRAPH = (ROOT / "src/llama-graph.cpp").read_text(encoding="utf-8")
GENERATOR = (ROOT / "ggml/src/ggml-cuda/template-instances/generate_cu_files.py").read_text(encoding="utf-8")
DECODE_COMBINE_INSTANCE = (ROOT / "ggml/src/ggml-cuda/template-instances/fattn-mma-kvarn-decode-combine-instance.cu").read_text(encoding="utf-8")
WINDOW_COMMON_INSTANCE = (ROOT / "ggml/src/ggml-cuda/template-instances/fattn-mma-kvarn-window-common-instance.cu").read_text(encoding="utf-8")
GGML_CMAKE = (ROOT / "ggml/CMakeLists.txt").read_text(encoding="utf-8")
CUDA_COMMON_CMAKE = (ROOT / "ggml/cmake/common.cmake").read_text(encoding="utf-8")
BACKEND_CMAKE = {
    name: (ROOT / path).read_text(encoding="utf-8")
    for name, path in {
        "CUDA": "ggml/src/ggml-cuda/CMakeLists.txt",
        "HIP": "ggml/src/ggml-hip/CMakeLists.txt",
        "MUSA": "ggml/src/ggml-musa/CMakeLists.txt",
    }.items()
}


def function_body(source: str, signature: str) -> str:
    start = source.index(signature)
    brace = source.index("{", start)
    depth = 0
    for pos in range(brace, len(source)):
        if source[pos] == "{":
            depth += 1
        elif source[pos] == "}":
            depth -= 1
            if depth == 0:
                return source[brace + 1:pos]
    raise AssertionError(f"unterminated function: {signature}")


next_body = function_body(CACHE, "bool llama_kv_cache_kvarn_context::next()")
apply_body = function_body(CACHE, "bool llama_kv_cache_kvarn_context::apply()")
assert "compact_read_plan_cache.clear();" in next_body, \
    "KVarN compact read plan must be invalidated when advancing to another ubatch"
assert "compact_read_plan_cache.clear();" in apply_body, \
    "KVarN compact read plan must be invalidated before applying changed slot metadata"

physical = re.search(r"constexpr int Q_ROWS\s*=\s*MAX_GQA\s*<\s*8\s*\?\s*8\s*:\s*MAX_GQA\s*;", DECODE)
assert physical, "KVarN MMA decode must pad physical query storage to the eight-row ldmatrix tile"
assert re.search(r"q_sh\s*\[Q_TILE\]\s*\[Q_ROWS\]\s*\[Q_STRIDE2\]", DECODE), \
    "KVarN MMA decode query shared storage does not use the padded physical row count"
assert "i < Q_ROWS * D" in DECODE, \
    "KVarN MMA decode does not initialize every physical query row read by ldmatrix"

padded = re.search(r"constexpr int P_ROWS\s*=\s*MAX_GQA\s*<\s*8\s*\?\s*8\s*:\s*MAX_GQA\s*;", DECODE)
assert padded, "KVarN MMA decode must pad physical probability storage to the eight-row ldmatrix tile"
assert re.search(r"p_sh\s*\[Q_TILE\]\s*\[P_ROWS\]\s*\[P_STRIDE2\]", DECODE), \
    "KVarN MMA decode probability shared storage does not use the padded physical row count"
assert re.search(
    r"for \(int i = tid; i < \(P_ROWS - MAX_GQA\) \* SPLIT_TOKENS;\s*i \+= NWARPS \* PHYSICAL_WAVE_SIZE\).*?"
    r"p_h\[.*?\] = __float2half\(0\.0f\);",
    DECODE,
    re.DOTALL,
), "KVarN MMA decode does not initialize padded probability rows for every query tile row"

assert "static __global__ void ggml_cuda_fattn_kvarn_decode_combine_kernel" not in DECODE, \
    "bit-pair decode instances still define the bit-independent combine kernel"
assert "static __global__ void ggml_cuda_fattn_kvarn_decode_combine_kernel" not in DECODE_VEC, \
    "vec bit-pair instances still define the common combine kernel"
assert "ggml_cuda_fattn_kvarn_decode_combine_kernel" in DECODE_COMBINE and \
       "ggml_cuda_fattn_kvarn_decode_combine_get_kernel" in DECODE_COMBINE, \
    "KVarN decode combine machinery lacks a canonical implementation"
assert "ggml_cuda_fattn_kvarn_decode_combine_launch" not in DECODE_COMBINE and \
       "ggml_cuda_fattn_kvarn_decode_combine_launch" not in DECODE and \
       "ggml_cuda_fattn_kvarn_decode_combine_launch" not in DECODE_VEC, \
    "decode still pays a cross-TU host-wrapper call on every launch"
assert "static __global__ void ggml_cuda_fattn_kvarn_window_dequant_kernel" not in WINDOW_CASE and \
       "static __global__ void ggml_cuda_fattn_kvarn_window_finalize_kernel" not in WINDOW_CASE, \
    "column-geometry instances still define D-only window kernels"
assert "ggml_cuda_fattn_kvarn_window_dequant_kernel" in WINDOW_COMMON and \
       "ggml_cuda_fattn_kvarn_window_finalize_kernel" in WINDOW_COMMON, \
    "D-only window kernels lack canonical implementations"
assert "SOURCE_FATTN_MMA_KVARN_DECODE_COMBINE" in GENERATOR and \
       "SOURCE_FATTN_MMA_KVARN_WINDOW_COMMON" in GENERATOR, \
    "KVarN common kernel instance files are not generator-owned"
assert 'list(FILTER _sources EXCLUDE REGEX "fattn-mma-kvarn")' in GGML_CMAKE and \
       'if (NOT SRC MATCHES "fattn-mma-kvarn-decode-instance-")' in GGML_CMAKE, \
    "KVarN source selection no longer excludes all KVarN-off instances or preserves common TUs"
instance_selection = CUDA_COMMON_CMAKE.split("function(ggml_cuda_fattn_instances ", 1)[1].split("endfunction()", 1)[0]
assert 'file(GLOB KVARN_SRCS "${DIR}/template-instances/fattn-mma-kvarn*.cu")' in instance_selection and \
       'ggml_cuda_select_kvarn_fast_decode_sources(KVARN_SRCS "${DIR}/template-instances" ${KVARN_SRCS})' in instance_selection and \
       "list(APPEND SRCS ${KVARN_SRCS})" in instance_selection, \
    "shared CUDA instance selection must filter and include the generated KVarN sources"
for backend, cmake in BACKEND_CMAKE.items():
    assert re.search(r"ggml_cuda_fattn_instances\([^\n]+ SRCS\)", cmake), \
        f"{backend} backend does not use the shared FlashAttention instance selection"
assert re.findall(r"DECL_FATTN_KVARN_DECODE_COMBINE\((128|256|512)\);", DECODE_COMBINE_INSTANCE) == ["128", "256", "512"], \
    "decode combine common TU must instantiate exactly D128/D256/D512"
assert re.findall(r"DECL_FATTN_KVARN_WINDOW_COMMON\((128|256|512)\);", WINDOW_COMMON_INSTANCE) == ["128", "256", "512"], \
    "window common TU must instantiate exactly D128/D256/D512"
assert "ggml_cuda_fattn_kvarn_decode_combine_get_kernel<D>()" in DECODE and \
       "ggml_cuda_fattn_kvarn_decode_combine_get_kernel<D>()" in DECODE_VEC, \
    "MMA or vec decode does not cache the canonical combine kernel"
assert "<<<blocks_combine, GGML_CUDA_FATTN_KVARN_DECODE_THREADS, nbytes_shared_combine, args.stream>>>" in DECODE and \
       "<<<blocks_combine, GGML_CUDA_FATTN_KVARN_DECODE_THREADS," in DECODE_VEC, \
    "MMA or vec decode changed the existing direct-launch block, shared-memory, or stream arguments"
assert "ggml_cuda_fattn_kvarn_window_dequant_get_kernel<DKQ>()" in WINDOW_CASE and \
       "ggml_cuda_fattn_kvarn_window_finalize_get_kernel<DV>()" in WINDOW_CASE, \
    "window path still pays a cross-TU host-wrapper call on every chunk"
assert "GGML_CUDA_FATTN_KVARN_DECODE_RESOURCE_PAD" in DECODE and \
       "__CUDA_ARCH__ == 860" in DECODE and \
       "__CUDACC_VER_MAJOR__ == 13" in DECODE and \
       "__CUDACC_VER_MINOR__ == 1" in DECODE and \
       "!defined(__HIPCC__)" in DECODE and \
       "!defined(GGML_USE_MUSA)" in DECODE, \
    "decode resource compensation is not restricted to the verified NVCC 13.1/sm_86 build"
assert "__shared__ float denom_sh[Q_TILE][MAX_GQA + GGML_CUDA_FATTN_KVARN_DECODE_RESOURCE_PAD]" in DECODE, \
    "decode dedup no longer preserves the verified baseline shared-memory footprint"
assert "static constexpr int GGML_CUDA_FATTN_KVARN_WINDOW_CHUNK = 65536;" in WINDOW_CASE, \
    "default KVarN window must retain a single 64K materialization chunk"
assert "GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_WINDOW_CHUNK = 7" in GGML_HEADER, \
    "KVarN context window lacks a dedicated FlashAttention operation parameter"
window_chunk = function_body(
    WINDOW_CASE,
    "static inline int ggml_cuda_fattn_kvarn_window_chunk(const ggml_tensor * dst, const int n_kv)",
)
assert "GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_WINDOW_CHUNK" in window_chunk and \
       window_chunk.index("GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_WINDOW_CHUNK") < window_chunk.index("getenv"), \
    "CUDA KVarN window selection must prefer the per-context value before the environment fallback"
assert "cur->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_WINDOW_CHUNK]" in LLAMA_GRAPH and \
       "static_cast<int32_t>(cparams.kvarn.window_chunk)" in LLAMA_GRAPH, \
    "llama graph construction does not propagate the context KVarN window into FlashAttention"
for duplicate in (
    "GGML_CUDA_FATTN_KVARN_WINDOW_CHUNK",
    "ggml_cuda_fattn_kvarn_window_enabled",
    "ggml_cuda_fattn_kvarn_window_chunk",
    "ggml_cuda_flash_attn_ext_mma_kvarn_select_kernel",
    "ggml_cuda_fattn_kernel_attr_ptr_t",
):
    assert duplicate not in WINDOW_COMMON, f"window common TU duplicates unrelated case helper: {duplicate}"
assert "const dim3 dequant_block((uint32_t) (2 * plan.slices * warp_size_host), 1, 1)" in WINDOW_CASE and \
       "const dim3 merge_block(DV, 1, 1)" in WINDOW_CASE, \
    "window kernel getter refactor changed dequant or finalize block geometry"

DISPATCH = (ROOT / "ggml/src/ggml-cuda/fattn-kvarn-dispatch.cu").read_text(encoding="utf-8")
# Route diagnostics must report a successful wide launch, not shape eligibility.
wide_dispatch = function_body(DISPATCH, "static bool ggml_cuda_flash_attn_ext_mma_kvarn_switch_ncols2(")
assert re.search(
    r"wide_mma = ggml_cuda_flash_attn_ext_mma_kvarn_launch_case<DKQ, DV, 16, 8>\(ctx, dst\);\s*"
    r"return wide_mma;", wide_dispatch,
), "wide_mma must reflect the actual wide-kernel launch result"
assert wide_dispatch.count("wide_mma =") == 1, "ordinary MMA must not report a wide launch"
assert "ggml_cuda_fattn_kvarn_wide_mma_supported<DKQ, DV, 16, 8>(ctx, dst)" in wide_dispatch
mma_dispatch = function_body(DISPATCH, "static bool ggml_cuda_flash_attn_ext_mma_kvarn(")
assert "wide_mma = false;" in mma_dispatch, "rejected and ordinary MMA must reset wide_mma"
for dim in (128, 256, 512):
    assert f"switch_ncols2<{dim}, {dim}>(ctx, dst, wide_mma)" in mma_dispatch
route_log = function_body(DISPATCH, "static void ggml_cuda_fattn_kvarn_debug_route(")
assert "wide_mma=%d" in route_log and "int(wide_mma)" in route_log
assert "const bool wide_mma = false)" in DISPATCH, "non-MMA routes must default to wide_mma=0"
assert "generic_shape_supported = ggml_cuda_flash_attn_ext_mma_kvarn(ctx, dst, wide_mma);" in DISPATCH
assert 'split_eligible ? "split-geometry-rejected" : nullptr, wide_mma);' in DISPATCH

assert "GGML_CUDA_FATTN_KVARN_DESCS_THREADS = 1024" in DISPATCH, \
    "KVarN descriptor scan does not use the profiled 1024-thread reduction"
live_index = function_body(DISPATCH, "static __device__ __forceinline__ int ggml_cuda_fattn_kvarn_live_index_for_thread")
assert "uint32_t(payload)" in live_index, \
    "KVarN descriptor scan lost low-32-bit physical-cell decoding"
assert "single_stream" in live_index, \
    "KVarN descriptor scan lacks the single-stream division-free path"

plan_tile = function_body(DECODE, "ggml_cuda_fattn_kvarn_decode_plan_tile(")
assert "const int g1" in plan_tile and "g0 == g1" in plan_tile, \
    "KVarN fast decode does not reject tiles crossing a physical record boundary"

combine = function_body(DECODE_COMBINE, "ggml_cuda_fattn_kvarn_decode_combine_kernel(")
max_read = combine.index("const float m = reduce_sh[0];")
denominator = combine.index("float local_denom", max_read)
assert "__syncthreads();" in combine[max_read:denominator], \
    "KVarN decode combine can overwrite the shared maximum before every warp reads it"

for signature in (
    "static bool ggml_cuda_flash_attn_ext_kvarn_vec_d(",
    "static bool ggml_cuda_flash_attn_ext_kvarn_decode_d(",
):
    dispatch_body = function_body(DISPATCH, signature)
    assert re.search(
        r"ggml_cuda_pool_alloc<float2> partial_meta\(pool, meta_count\);\s*"
        r"CUDA_CHECK\(cudaMemsetAsync\(partial_meta\.get\(\), 0,\s*"
        r"meta_count \* sizeof\(float2\), stream\)\);",
        dispatch_body,
    ), f"{signature} does not initialize pooled split metadata"

selector = function_body(DECODE, "ggml_cuda_fattn_kvarn_decode_select(")
assert "const int n_q_geometry = 1;" in selector, \
    "KVarN split geometry still depends on the verification query count"
assert "only_split" in selector and "only_nwarps" in selector and "only_gqa" in selector, \
    "KVarN split geometry lacks the query-tile-only second selection pass"

STATE = (ROOT / "src/llama-kv-cache-kvarn.cpp").read_text(encoding="utf-8")
STATE_TEST = (ROOT / "tests/test-save-load-state.cpp").read_text(encoding="utf-8")
state_version = int(re.search(r"KVAR_N_STATE_VERSION\s*=\s*(\d+);", STATE).group(1))
expected_version = int(re.search(r"version != (\d+)\)", STATE_TEST).group(1))
unsupported_version = int(re.search(r"unsupported_version = (\d+);", STATE_TEST).group(1))
assert state_version == 18 and "KVAR_N_STATE_VERSION_MIN = 18;" in STATE
assert "legacy_version = 17;" in STATE_TEST and "rejects_field(1, legacy_version)" in STATE_TEST
assert expected_version == state_version, \
    f"KVarN state test expects v{expected_version}, production writes v{state_version}"
assert unsupported_version == state_version + 1, \
    "KVarN state test must reject the version immediately after the current format"

print("KVarN port safety source invariants: OK")
