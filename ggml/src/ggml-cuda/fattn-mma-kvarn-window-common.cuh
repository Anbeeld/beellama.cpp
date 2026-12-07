#pragma once

#include "fattn-mma-f16.cuh"
#include "fattn-mma-kvarn-case-decl.cuh"
#include "fattn-mma-kvarn-impl.cuh"

// These D-only kernels are instantiated once per head dimension instead of
// once per KVarN MMA column geometry.
template <int D>
static __global__ void ggml_cuda_fattn_kvarn_window_dequant_kernel(
        const ggml_cuda_fattn_kvarn_desc * k_descs,
        const ggml_cuda_fattn_kvarn_desc * v_descs,
        half * k_f16,
        half * v_f16,
        int chunk_begin,
        int chunk_len,
        int n_kv_heads,
        const uint32_t * active_row_bits,
        int active_words,
        int active_mask_ne3) {
    static_assert(D == 128 || D == 256 || D == 512, "windowed KVarN prefill supports 128-wide slices through D512");
    constexpr int slices = D / GGML_CUDA_FATTN_KVARN_DIM;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int token = blockIdx.x;
    const int head  = blockIdx.y;
    const int seq   = blockIdx.z;
    const int warp  = threadIdx.x / warp_size;
    const int side  = warp / slices;
    const int slice = warp - side * slices;
    const int lane  = threadIdx.x - warp * warp_size;

    if (side >= 2 || token >= chunk_len) {
        return;
    }

    // Always dequantize token 0 when active_row_bits is set because sparse cp_async
    // gather reads row 0 on padded (-1) slots before masking with -inf.
    if (active_row_bits != nullptr && token != 0) {
        const int mask_seq = active_mask_ne3 > 0 ? (seq % active_mask_ne3) : 0;
        const uint32_t word = active_row_bits[(size_t) mask_seq * active_words + (token >> 5)];
        if (((word >> (token & 31)) & 1u) == 0u) {
            return;
        }
    }

    const ggml_cuda_fattn_kvarn_desc & desc = side == 0 ?
        k_descs[(size_t) seq * n_kv_heads + head] :
        v_descs[(size_t) seq * n_kv_heads + head];

    constexpr int scratch_planes = warp_size == 32 ? 1 : 2;
    __shared__ float row_scratch[2][slices][scratch_planes][GGML_CUDA_FATTN_KVARN_DIM];
    float * row0 = row_scratch[side][slice][0];

    ggml_cuda_fattn_kvarn_load_rotated_slice_warp(
            desc, chunk_begin + token, slice, true, row0, lane);
    const bool needs_original = desc.original_domain != 0;
    __syncthreads();

    const bool combine_slices = needs_original && desc.head_slices > 1;
    half * dst = (side == 0 ? k_f16 : v_f16) +
        (((size_t) seq * n_kv_heads + head) * chunk_len + token) * D;

    if constexpr (warp_size == 32) {
        constexpr float inv_sqrt_slices = slices == 1 ? 1.0f : (slices == 2 ? 0.7071067811865475f : 0.5f);
        float v[4];
        const int d0 = 4 * lane;
        if (combine_slices) {
            for (int r = 0; r < 4; ++r) {
                float x = 0.0f;
#pragma unroll
                for (int src_slice = 0; src_slice < slices; ++src_slice) {
                    x += ggml_cuda_fattn_kvarn_hslice_sign(slice, src_slice) *
                        row_scratch[side][src_slice][0][d0 + r];
                }
                v[r] = x * inv_sqrt_slices;
            }
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                v[r] = row0[d0 + r];
            }
        }

        if (needs_original) {
            const float a0 = v[0], b0 = v[1];
            const float a2 = v[2], b2 = v[3];
            v[0] = a0 + b0; v[1] = a0 - b0;
            v[2] = a2 + b2; v[3] = a2 - b2;

            const float t0 = v[0], t2 = v[2];
            const float t1 = v[1], t3 = v[3];
            v[0] = t0 + t2; v[2] = t0 - t2;
            v[1] = t1 + t3; v[3] = t1 - t3;

#pragma unroll
            for (int xor_lane = 1; xor_lane <= 16; xor_lane <<= 1) {
                const bool negate = (lane & xor_lane) != 0;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float peer = __shfl_xor_sync(0xffffffffu, v[r], xor_lane);
                    v[r] = negate ? (peer - v[r]) : (v[r] + peer);
                }
            }

            constexpr float inv_sqrt_128 = 0.08838834764831845f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                v[r] *= inv_sqrt_128;
            }
        }

        half2 * dst_h2 = (half2 *) (dst + slice * GGML_CUDA_FATTN_KVARN_DIM + d0);
        dst_h2[0] = __floats2half2_rn(v[0], v[1]);
        dst_h2[1] = __floats2half2_rn(v[2], v[3]);
    } else {
        float * row1 = row_scratch[side][slice][1];
        float * out = row0;
        if (combine_slices) {
            constexpr float inv_sqrt_slices = slices == 1 ? 1.0f : (slices == 2 ? 0.7071067811865475f : 0.5f);
            for (int d = lane; d < GGML_CUDA_FATTN_KVARN_DIM; d += warp_size) {
                float x = 0.0f;
#pragma unroll
                for (int src_slice = 0; src_slice < slices; ++src_slice) {
                    x += ggml_cuda_fattn_kvarn_hslice_sign(slice, src_slice) *
                        row_scratch[side][src_slice][0][d];
                }
                row1[d] = x * inv_sqrt_slices;
            }
        }
        // Every combining warp reads row0 from every peer slice above. Keep this
        // barrier unconditional because K and V may use different domains.
        __syncthreads();
        if (needs_original) {
            if (combine_slices) {
                out = ggml_cuda_fattn_kvarn_inverse_wht_128_warp(row1, row0, lane);
            } else {
                out = ggml_cuda_fattn_kvarn_inverse_wht_128_warp(row0, row1, lane);
            }
        }

        for (int d = lane; d < GGML_CUDA_FATTN_KVARN_DIM; d += warp_size) {
            dst[slice * GGML_CUDA_FATTN_KVARN_DIM + d] = __float2half(out[d]);
        }
    }
}

template<int D>
__launch_bounds__(D, 1)
static __global__ void ggml_cuda_fattn_kvarn_window_finalize_kernel(
        float * acc_ptr,
        const float2 * acc_meta_ptr,
        float2 * dst_meta_ptr,
        const int n_rows) {
    const int row = blockIdx.x;
    const int d = threadIdx.x;
    if (row >= n_rows) {
        return;
    }

    const float rowsum = acc_meta_ptr[row].y;
    float & v = acc_ptr[(size_t) row * D + d];
    v = rowsum > 0.0f ? v / rowsum : 0.0f;
    if (d == 0 && dst_meta_ptr != nullptr) {
        dst_meta_ptr[row] = acc_meta_ptr[row];
    }
}

template <int D>
ggml_cuda_fattn_kvarn_window_dequant_kernel_t ggml_cuda_fattn_kvarn_window_dequant_get_kernel() {
    return ggml_cuda_fattn_kvarn_window_dequant_kernel<D>;
}

template<int D>
ggml_cuda_fattn_kvarn_window_finalize_kernel_t ggml_cuda_fattn_kvarn_window_finalize_get_kernel() {
    return ggml_cuda_fattn_kvarn_window_finalize_kernel<D>;
}
