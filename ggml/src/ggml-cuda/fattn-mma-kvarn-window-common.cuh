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

// Coalesced 32-token-tile dequantizer for direct non-SWA, non-indirect ROTATED_K_ORIGINAL_V
// layouts on warp_size==32 CUDA GPUs: K reads across 32 consecutive tokens in one 128-token
// group are sector-coalesced along lanes and transposed cleanly to coalesced F16 stores.
template <int D>
__launch_bounds__((D / GGML_CUDA_FATTN_KVARN_DIM) * 32, 4)
static __global__ void ggml_cuda_fattn_kvarn_window_dequant_tiled_kernel(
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
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(k_descs, v_descs, k_f16, v_f16, chunk_begin, chunk_len, n_kv_heads,
        active_row_bits, active_words, active_mask_ne3);
    return;
#else
    constexpr int slices = D / GGML_CUDA_FATTN_KVARN_DIM;
    constexpr int warp_size = 32;

    const int token_base = blockIdx.x * 32;
    const int head       = blockIdx.y;
    const int seq        = blockIdx.z;
    const int tile_len   = min(32, chunk_len - token_base);
    if (tile_len <= 0) {
        return;
    }

    uint32_t active_mask = tile_len == 32 ? 0xffffffffu : ((1u << tile_len) - 1u);
    if (active_row_bits != nullptr) {
        const int mask_seq = active_mask_ne3 > 0 ? (seq % active_mask_ne3) : 0;
        uint32_t word = active_row_bits[(size_t) mask_seq * active_words + (token_base >> 5)];
        if (token_base == 0) {
            word |= 1u;
        }
        active_mask &= word;
        if (active_mask == 0u) {
            return;
        }
    }

    const int slice = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    if (slice >= slices) {
        return;
    }

    const int global_base = chunk_begin + token_base;
    const int group       = global_base >> 7;
    const int pos_base    = global_base & 127;

    union SharedTile {
        half  k_tile[slices][32][34];
        float v_row[slices][GGML_CUDA_FATTN_KVARN_DIM];
    };
    __shared__ SharedTile smem;

    // Phase 1: K (rotated domain: no WHT, no cross-slice combine).
    {
        const ggml_cuda_fattn_kvarn_desc & k_desc = k_descs[(size_t) seq * n_kv_heads + head];
        const int  k_record_head = k_desc.head_base + slice;
        const bool k_from_stage  = ggml_cuda_fattn_kvarn_group_from_stage(k_desc, group);
        const bool k_from_record = ggml_cuda_fattn_kvarn_group_from_record(k_desc, group);
        const size_t k_head_base = (((size_t) seq * n_kv_heads + head) * chunk_len + token_base) * D +
            slice * GGML_CUDA_FATTN_KVARN_DIM;

        if (k_from_stage) {
            const int stage_base = k_desc.stream * GGML_CUDA_FATTN_KVARN_DIM * k_desc.stage_groups;
            const int stage_pos_base = stage_base + (group == 0 ? pos_base :
                GGML_CUDA_FATTN_KVARN_DIM + ((group - 1) % k_desc.tail_groups) * GGML_CUDA_FATTN_KVARN_DIM + pos_base);
            uint32_t rem = active_mask;
            while (rem != 0u) {
                const int t = __ffs(rem) - 1;
                rem &= (rem - 1u);
                const half * src_k = k_desc.stage +
                    ((int64_t) (stage_pos_base + t) * k_desc.n_record_heads + k_record_head) * GGML_CUDA_FATTN_KVARN_DIM;
                half * dst_k = k_f16 + k_head_base + (size_t) t * D;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int d = k * 32 + lane;
                    dst_k[d] = src_k[d];
                }
            }
        } else if (k_from_record) {
            const int k_record_group = k_desc.stream * k_desc.groups_per_stream + group;
            const uint8_t * k_record = k_desc.records +
                ((int64_t) k_record_group * k_desc.n_record_heads + k_record_head) * k_desc.record_bytes;
            const int k_payload_bytes = ggml_cuda_fattn_kvarn_mma_record_payload_bytes(k_desc.bits);
            const half * k_scale_axis = (const half *) (k_record + k_payload_bytes);
            const half * k_zp_axis    = k_scale_axis + GGML_CUDA_FATTN_KVARN_DIM;
            const half * k_other_axis = k_zp_axis + GGML_CUDA_FATTN_KVARN_DIM;

            const bool lane_active = ((active_mask >> lane) & 1u) != 0u;
            const int  pos         = pos_base + lane;
            const float other_pos  = lane_active ? __half2float(k_other_axis[pos]) : 0.0f;

            for (int d_blk = 0; d_blk < GGML_CUDA_FATTN_KVARN_DIM; d_blk += 32) {
                if (lane_active) {
                    for (int r = 0; r < 32; ++r) {
                        const int d = d_blk + r;
                        const uint8_t q = ggml_cuda_fattn_kvarn_unpack_record(
                            k_record, d * GGML_CUDA_FATTN_KVARN_DIM + pos, k_desc.bits);
                        const float x = (float(q) * __half2float(k_scale_axis[d]) + __half2float(k_zp_axis[d])) * other_pos;
                        smem.k_tile[slice][lane][r] = __float2half(x);
                    }
                }
                __syncwarp();
                uint32_t rem = active_mask;
                while (rem != 0u) {
                    const int t = __ffs(rem) - 1;
                    rem &= (rem - 1u);
                    half * dst_k = k_f16 + k_head_base + (size_t) t * D + d_blk;
                    dst_k[lane] = smem.k_tile[slice][t][lane];
                }
                __syncwarp();
            }
        } else {
            uint32_t rem = active_mask;
            const half zero_h = __float2half(0.0f);
            while (rem != 0u) {
                const int t = __ffs(rem) - 1;
                rem &= (rem - 1u);
                half * dst_k = k_f16 + k_head_base + (size_t) t * D;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    dst_k[k * 32 + lane] = zero_h;
                }
            }
        }
    }

    __syncthreads();

    // Phase 2: V (original domain: slice combine + 128-pt inverse WHT).
    {
        const ggml_cuda_fattn_kvarn_desc & v_desc = v_descs[(size_t) seq * n_kv_heads + head];
        const int  v_record_head = v_desc.head_base + slice;
        const bool v_from_stage  = ggml_cuda_fattn_kvarn_group_from_stage(v_desc, group);
        const bool v_from_record = ggml_cuda_fattn_kvarn_group_from_record(v_desc, group);
        const size_t v_head_base = (((size_t) seq * n_kv_heads + head) * chunk_len + token_base) * D +
            slice * GGML_CUDA_FATTN_KVARN_DIM;

        const uint8_t * v_record = nullptr;
        const half * v_scale_axis = nullptr;
        const half * v_zp_axis    = nullptr;
        float v_other_reg[4]      = { 0.0f, 0.0f, 0.0f, 0.0f };
        int   v_stage_pos_base    = 0;

        if (v_from_stage) {
            const int stage_base = v_desc.stream * GGML_CUDA_FATTN_KVARN_DIM * v_desc.stage_groups;
            v_stage_pos_base = stage_base + (group == 0 ? pos_base :
                GGML_CUDA_FATTN_KVARN_DIM + ((group - 1) % v_desc.tail_groups) * GGML_CUDA_FATTN_KVARN_DIM + pos_base);
        } else if (v_from_record) {
            const int v_record_group = v_desc.stream * v_desc.groups_per_stream + group;
            v_record = v_desc.records +
                ((int64_t) v_record_group * v_desc.n_record_heads + v_record_head) * v_desc.record_bytes;
            const int v_payload_bytes = ggml_cuda_fattn_kvarn_mma_record_payload_bytes(v_desc.bits);
            v_scale_axis = (const half *) (v_record + v_payload_bytes);
            v_zp_axis    = v_scale_axis + GGML_CUDA_FATTN_KVARN_DIM;
            const half * v_other_axis = v_zp_axis + GGML_CUDA_FATTN_KVARN_DIM;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v_other_reg[k] = __half2float(v_other_axis[k * 32 + lane]);
            }
        }

        const bool combine_slices = v_desc.head_slices > 1;
        constexpr float inv_sqrt_slices = slices == 1 ? 1.0f : (slices == 2 ? 0.7071067811865475f : 0.5f);
        const int d0 = 4 * lane;

        uint32_t rem = active_mask;
        while (rem != 0u) {
            const int t = __ffs(rem) - 1;
            rem &= (rem - 1u);

            if (v_from_stage) {
                const half * src_v = v_desc.stage +
                    ((int64_t) (v_stage_pos_base + t) * v_desc.n_record_heads + v_record_head) * GGML_CUDA_FATTN_KVARN_DIM;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int d = k * 32 + lane;
                    smem.v_row[slice][d] = __half2float(src_v[d]);
                }
            } else if (v_from_record) {
                const int   pos    = pos_base + t;
                const float sc_pos = __half2float(v_scale_axis[pos]);
                const float zp_pos = __half2float(v_zp_axis[pos]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int d = k * 32 + lane;
                    const uint8_t q = ggml_cuda_fattn_kvarn_unpack_record(
                        v_record, pos * GGML_CUDA_FATTN_KVARN_DIM + d, v_desc.bits);
                    smem.v_row[slice][d] = (float(q) * sc_pos + zp_pos) * v_other_reg[k];
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    smem.v_row[slice][k * 32 + lane] = 0.0f;
                }
            }

            __syncthreads();

            float v[4];
            if (combine_slices) {
                for (int r = 0; r < 4; ++r) {
                    float x = 0.0f;
#pragma unroll
                    for (int src_slice = 0; src_slice < slices; ++src_slice) {
                        x += ggml_cuda_fattn_kvarn_hslice_sign(slice, src_slice) *
                            smem.v_row[src_slice][d0 + r];
                    }
                    v[r] = x * inv_sqrt_slices;
                }
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    v[r] = smem.v_row[slice][d0 + r];
                }
            }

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

            half2 * dst_h2 = (half2 *) (v_f16 + v_head_base + (size_t) t * D + d0);
            dst_h2[0] = __floats2half2_rn(v[0], v[1]);
            dst_h2[1] = __floats2half2_rn(v[2], v[3]);

            if (rem != 0u) {
                __syncthreads();
            }
        }
    }
#endif
}

template <int D>
ggml_cuda_fattn_kvarn_window_dequant_kernel_t ggml_cuda_fattn_kvarn_window_dequant_get_kernel() {
    return ggml_cuda_fattn_kvarn_window_dequant_kernel<D>;
}

template <int D>
ggml_cuda_fattn_kvarn_window_dequant_kernel_t ggml_cuda_fattn_kvarn_window_dequant_tiled_get_kernel() {
    return ggml_cuda_fattn_kvarn_window_dequant_tiled_kernel<D>;
}

template<int D>
ggml_cuda_fattn_kvarn_window_finalize_kernel_t ggml_cuda_fattn_kvarn_window_finalize_get_kernel() {
    return ggml_cuda_fattn_kvarn_window_finalize_kernel<D>;
}
