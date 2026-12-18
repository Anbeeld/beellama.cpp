#include "common.cuh"
#include "fattn.cuh"
#include "fattn-common.cuh"
#include "fattn-kvarn-dispatch.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-mma-kvarn-case-decl.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"

#if !defined(GGML_USE_MUSA)

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr,
        uint32_t * active_row_bits, const int active_words,
        const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) selected);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + ggml_cuda_popc(selected_warp[item] & lane_mask);
            const bool emitted = (selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max;
            if (emitted) {
                indices[dst] = i;
            }
            if (active_row_bits != nullptr) {
                const ggml_cuda_thread_mask_t emit_mask = ggml_cuda_ballot((int) emitted);
                if (emit_mask != 0 && lane == 0) {
                    const int word_base = (i0 + (warp*values_per_lane + item)*warp_size) >> 5;
                    if constexpr (warp_size == 32) {
                        atomicOr(&active_row_bits[int64_t(sequence) * active_words + word_base], uint32_t(emit_mask));
                    } else {
                        const uint32_t lo = uint32_t(emit_mask);
                        const uint32_t hi = uint32_t(uint64_t(emit_mask) >> 32);
                        if (lo != 0) {
                            atomicOr(&active_row_bits[int64_t(sequence) * active_words + word_base + 0], lo);
                        }
                        if (hi != 0) {
                            atomicOr(&active_row_bits[int64_t(sequence) * active_words + word_base + 1], hi);
                        }
                    }
                }
            }
            warp_item_offset += ggml_cuda_popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask_active(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts,
        uint32_t * active_row_bits, int32_t n_queries, int32_t ncols1,
        int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, active_row_bits, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int active_words = (int(mask->ne[0]) + 31) / 32;
    if (active_row_bits != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(active_row_bits, 0, size_t(mask->ne[3]) * active_words * sizeof(uint32_t), stream));
    }
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :
                                             flash_attn_mask_to_sparse_indices<8, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts,
        active_row_bits, active_words,
        int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
    ggml_cuda_flash_attn_ext_compact_mask_active(mask, indices, counts, nullptr, n_queries, ncols1, n_kv_max, stream);
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f) {
        return false;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5] && dst->src[5]->type == GGML_TYPE_I32 ? dst->src[5] : nullptr;

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        int ncols2 = 1;
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
        return ncols2;
    }

    int ncols2 = 1;
    while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
        ncols2 *= 2;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 8:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
            break;
        case 4:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
            break;
        case 2:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
            break;
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(512, type_K_case, type_V_case)

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
// Enumerates the full Bee cache-type matrix; the GGML_CUDA_FA_<K>_<V> gates from
// GGML_CUDA_FA_QUANTS select the compiled subset and the rest falls back to f16.
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16   , F16)
    FATTN_VEC_CASES_ALL_D(F16   , BF16)
    FATTN_VEC_CASES_ALL_D(F16   , Q8_0)
    FATTN_VEC_CASES_ALL_D(F16   , Q6_1)
    FATTN_VEC_CASES_ALL_D(F16   , Q6_0)
    FATTN_VEC_CASES_ALL_D(F16   , Q5_1)
    FATTN_VEC_CASES_ALL_D(F16   , Q5_0)
    FATTN_VEC_CASES_ALL_D(F16   , Q4_1)
    FATTN_VEC_CASES_ALL_D(F16   , Q4_0)
    FATTN_VEC_CASES_ALL_D(F16   , Q3_1)
    FATTN_VEC_CASES_ALL_D(F16   , Q3_0)
    FATTN_VEC_CASES_ALL_D(F16   , Q2_1)
    FATTN_VEC_CASES_ALL_D(F16   , Q2_0S)


    FATTN_VEC_CASES_ALL_D(BF16  , F16)
    FATTN_VEC_CASES_ALL_D(BF16  , BF16)
    FATTN_VEC_CASES_ALL_D(BF16  , Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16  , Q6_1)
    FATTN_VEC_CASES_ALL_D(BF16  , Q6_0)
    FATTN_VEC_CASES_ALL_D(BF16  , Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16  , Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16  , Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16  , Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16  , Q3_1)
    FATTN_VEC_CASES_ALL_D(BF16  , Q3_0)
    FATTN_VEC_CASES_ALL_D(BF16  , Q2_1)
    FATTN_VEC_CASES_ALL_D(BF16  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q8_0  , F16)
    FATTN_VEC_CASES_ALL_D(Q8_0  , BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q8_0  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q6_1  , F16)
    FATTN_VEC_CASES_ALL_D(Q6_1  , BF16)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q6_1  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q6_0  , F16)
    FATTN_VEC_CASES_ALL_D(Q6_0  , BF16)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q6_0  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q5_1  , F16)
    FATTN_VEC_CASES_ALL_D(Q5_1  , BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q5_1  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q5_0  , F16)
    FATTN_VEC_CASES_ALL_D(Q5_0  , BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q5_0  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q4_1  , F16)
    FATTN_VEC_CASES_ALL_D(Q4_1  , BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q4_1  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q4_0  , F16)
    FATTN_VEC_CASES_ALL_D(Q4_0  , BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q4_0  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q3_1  , F16)
    FATTN_VEC_CASES_ALL_D(Q3_1  , BF16)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q3_1  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q3_0  , F16)
    FATTN_VEC_CASES_ALL_D(Q3_0  , BF16)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q3_0  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q2_1  , F16)
    FATTN_VEC_CASES_ALL_D(Q2_1  , BF16)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q2_1  , Q2_0S)

    FATTN_VEC_CASES_ALL_D(Q2_0S , F16)
    FATTN_VEC_CASES_ALL_D(Q2_0S , BF16)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q8_0)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q6_1)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q6_0)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q5_1)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q5_0)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q4_1)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q4_0)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q3_1)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q3_0)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q2_1)
    FATTN_VEC_CASES_ALL_D(Q2_0S , Q2_0S)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)
    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q6_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q6_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q3_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q3_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q2_0S)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q2_1)
    FATTN_VEC_CASES_ALL_D(Q6_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q6_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q3_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q3_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q2_0S, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q2_1, F8_E4M3)

    return nullptr;
}

static ggml_type ggml_cuda_fattn_canonical_kv_type(ggml_type type) {
    return type == GGML_TYPE_F32 ? GGML_TYPE_F16 : type;
}

static bool ggml_cuda_fattn_kv_type_supported(ggml_type type) {
    switch (ggml_cuda_fattn_canonical_kv_type(type)) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q3_1:
        case GGML_TYPE_Q3_0:
        case GGML_TYPE_Q2_1:
        case GGML_TYPE_Q2_0S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static bool ggml_cuda_fattn_pair_compiled(ggml_type type_K, ggml_type type_V) {
    return ggml_cuda_get_fattn_vec_case(128, type_K, type_V) != nullptr;
}

bool ggml_cuda_fa_pair_compiled(ggml_type type_K, ggml_type type_V) {
    return ggml_cuda_fattn_pair_compiled(type_K, type_V);
}

bool ggml_cuda_flash_attn_ext_tail_supported(
        ggml_type body_k, ggml_type body_v, ggml_type tail_k, ggml_type tail_v, int64_t d_k, int64_t d_v) {
    const bool body_supported = ggml_cuda_fattn_pair_compiled(body_k, body_v) ||
        (body_k == GGML_TYPE_IQ4_NL && body_v == GGML_TYPE_IQ4_NL);
    return body_supported &&
        (tail_k == GGML_TYPE_F16 || tail_k == GGML_TYPE_BF16) &&
        (tail_v == GGML_TYPE_F16 || tail_v == GGML_TYPE_BF16) &&
        ggml_cuda_fattn_pair_compiled(tail_k, tail_v) &&
        d_k > 0 && d_k <= 512 && d_v > 0 && d_v <= 512;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// Internal hint used by the compact exact-tail pass. On pre-Ada tensor-core
// GPUs, q=1 BF16 attention otherwise converts the complete K/V source to F16
// on every token even though the compiled vector kernel consumes BF16
// directly. The hint is applied only after the tail wrapper has produced an
// aligned, contiguous pass that satisfies the ordinary vector eligibility
// contract below.
static constexpr int GGML_CUDA_FATTN_OP_PARAM_FORCE_VEC = 7;

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5] && dst->src[5]->type == GGML_TYPE_I32 ? dst->src[5] : nullptr;

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // the tile and vec kernels implement the indexed bias, the mma kernel does not
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        for (int i = 6; i < GGML_MAX_SRC; ++i) {
            if (dst->src[i]) {
                return BEST_FATTN_KERNEL_NONE;
            }
        }
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const bool can_use_vector_kernel =
        ggml_cuda_fattn_pair_compiled(K->type, V->type) &&
        Q->ne[0] <= 512 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 &&
        K->ne[1] % FATTN_KQ_STRIDE == 0;

    const bool force_vector_kernel =
        ggml_get_op_params_i32(KQV, GGML_CUDA_FATTN_OP_PARAM_FORCE_VEC) != 0;
    if (force_vector_kernel && turing_mma_available(cc) &&
            can_use_vector_kernel && Q->ne[1] == 1 && Q->ne[3] == 1) {
        return BEST_FATTN_KERNEL_VEC;
    }

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4
                const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                    ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                    ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];

    if (ggml_cuda_flash_attn_ext_kvarn_uses_views(dst)) {
        // Descriptor-native KVarN does not need materialized F16 K/V buffers,
        // but the upstream MMA kernels still use the fixup workspace placed
        // after the output tensor when attention spans multiple KV batches.
        // Allocation planning can run before backend route selection, so it
        // must be structural and must not assert execution eligibility.
        const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
            ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, false, false);
        return f16_extra.end - (uintptr_t) dst->data;
    }

    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

static void ggml_cuda_flash_attn_ext_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

#include "fattn-tail.cuh"

static bool ggml_cuda_flash_attn_ext_tail_pass_supported(int device, const ggml_tensor * dst) {
    const ggml_tensor * qo = dst->src[8];
    const ggml_tensor * rd = dst->src[9];
    const ggml_tensor * kt = dst->src[5];
    const ggml_tensor * vt = dst->src[6];
    const ggml_tensor * kt_current = dst->src[10];
    const ggml_tensor * vt_current = dst->src[11];
    const int64_t tail_stride = dst->src[7]->ne[0];
    const int64_t compute_stride = ggml_cuda_tail_compute_stride(tail_stride);
    const int64_t body_map_offset = 6 + tail_stride;
    if (!qo || !rd || qo->ne[0] <= 0 || qo->ne[1] <= 0 ||
            rd->ne[0] < body_map_offset || rd->ne[1] != qo->ne[1]) {
        return false;
    }
    if ((kt_current == nullptr) != (vt_current == nullptr)) {
        return false;
    }
    if (kt_current != nullptr &&
            (kt_current->type != kt->type || vt_current->type != vt->type ||
             kt_current->ne[0] != kt->ne[0] || vt_current->ne[0] != vt->ne[0] ||
             kt_current->ne[1] != vt_current->ne[1] ||
             kt_current->ne[2] != kt->ne[2] || vt_current->ne[2] != vt->ne[2] ||
             kt_current->ne[3] != 1 || vt_current->ne[3] != 1 ||
             kt->ne[1] + kt_current->ne[1] < tail_stride)) {
        return false;
    }
    ggml_tensor q = *dst->src[0];
    ggml_cuda_tail_make_contiguous(q, q.ne[0], qo->ne[0], q.ne[2], qo->ne[1], sizeof(float));
    ggml_tensor k = *kt;
    ggml_cuda_tail_make_contiguous(k, k.ne[0], compute_stride, k.ne[2], qo->ne[1], ggml_type_size(k.type));
    ggml_tensor v = *vt;
    ggml_cuda_tail_make_contiguous(v, v.ne[0], compute_stride, v.ne[2], qo->ne[1], ggml_type_size(v.type));
    ggml_tensor mask = *dst->src[7];
    ggml_cuda_tail_make_contiguous(mask, compute_stride, qo->ne[0], 1, qo->ne[1], sizeof(half));
    ggml_tensor pass = *dst;
    pass.src[0] = &q;
    pass.src[1] = &k;
    pass.src[2] = &v;
    pass.src[3] = &mask;
    pass.src[4] = nullptr;
    for (int i = 5; i < GGML_MAX_SRC; ++i) {
        pass.src[i] = nullptr;
    }
    ggml_cuda_tail_make_contiguous(pass, pass.ne[0], pass.ne[1], qo->ne[0], qo->ne[1], sizeof(float));
    // Compact decode tails up to two native KVarN groups use the direct
    // indexed-small kernel
    // below, so they do not need to satisfy the padded upstream FA geometry.
    // This matters for D512, whose generic FA route requires a 256-token KV
    // stride even though the direct exact-tail kernel supports 128 tokens.
    if (tail_stride > 256 &&
            ggml_cuda_get_best_fattn_kernel(device, &pass) == BEST_FATTN_KERNEL_NONE) {
        return false;
    }
    if (ggml_cuda_flash_attn_ext_kvarn_uses_views(dst)) {
        return rd->ne[0] == body_map_offset &&
            ggml_cuda_flash_attn_ext_kvarn_supported(device, dst);
    }
    if (rd->ne[0] > body_map_offset) {
        const int64_t body_stride = rd->ne[0] - body_map_offset;
        ggml_tensor kb = *dst->src[1];
        ggml_cuda_tail_make_contiguous_type(kb, kb.ne[0], body_stride, kb.ne[2], qo->ne[1]);
        ggml_tensor vb = *dst->src[2];
        ggml_cuda_tail_make_contiguous_type(vb, vb.ne[0], body_stride, vb.ne[2], qo->ne[1]);
        ggml_tensor mb = *dst->src[3];
        ggml_cuda_tail_make_contiguous(mb, body_stride, qo->ne[0], 1, qo->ne[1], sizeof(half));
        ggml_tensor body = pass;
        body.src[1] = &kb;
        body.src[2] = &vb;
        body.src[3] = &mb;
        body.src[4] = dst->src[4];
        return ggml_cuda_get_best_fattn_kernel(device, &body) != BEST_FATTN_KERNEL_NONE;
    }
    return true;
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);

    const bool has_exact_tail = dst->src[5] != nullptr &&
        (dst->src[5]->type == GGML_TYPE_F32 || dst->src[5]->type == GGML_TYPE_F16 || dst->src[5]->type == GGML_TYPE_BF16) &&
        dst->src[6] != nullptr && dst->src[7] != nullptr && dst->src[8] != nullptr && dst->src[9] != nullptr;
    const bool uses_kvarn = ggml_cuda_flash_attn_ext_kvarn_uses_views(dst);
    GGML_ASSERT(ggml_validate_flash_attn_ext_indexed_bias(dst));
    if (uses_kvarn && (ggml_flash_attn_ext_has_bias(dst) || (dst->src[5] && dst->src[5]->type == GGML_TYPE_I32))) {
        GGML_ABORT("KVarN FlashAttention does not support indexed bias or row lists");
    }
    const bool portable_kvarn_tail = uses_kvarn && has_exact_tail &&
        ggml_cuda_flash_attn_ext_kvarn_direct_tail_supported(ctx.device, dst);
    if (portable_kvarn_tail) {
        if (!ggml_cuda_flash_attn_ext_kvarn(ctx, dst)) {
            GGML_ABORT("unsupported portable KVarN exact-tail FlashAttention route");
        }
        return;
    }
    if (has_exact_tail) {
        ggml_cuda_flash_attn_ext_tail(ctx, dst);
        return;
    }

    if (uses_kvarn) {
        if (!ggml_cuda_flash_attn_ext_kvarn(ctx, dst)) {
            GGML_ABORT("unsupported KVarN CUDA FlashAttention route");
        }
        return;
    }

    ggml_cuda_flash_attn_ext_dispatch(ctx, dst);
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    const bool has_exact_tail = dst->src[5] != nullptr &&
        (dst->src[5]->type == GGML_TYPE_F32 || dst->src[5]->type == GGML_TYPE_F16 || dst->src[5]->type == GGML_TYPE_BF16) &&
        dst->src[6] != nullptr && dst->src[7] != nullptr && dst->src[8] != nullptr && dst->src[9] != nullptr;
    const bool uses_kvarn = ggml_cuda_flash_attn_ext_kvarn_uses_views(dst);
    if (!ggml_validate_flash_attn_ext_indexed_bias(dst) ||
            (uses_kvarn && (ggml_flash_attn_ext_has_bias(dst) || (dst->src[5] && dst->src[5]->type == GGML_TYPE_I32)))) {
        return false;
    }
    const bool portable_kvarn_tail = uses_kvarn && has_exact_tail &&
        ggml_cuda_flash_attn_ext_kvarn_direct_tail_supported(device, dst);
    if (portable_kvarn_tail) {
        return ggml_cuda_flash_attn_ext_kvarn_supported(device, dst);
    }
    if (has_exact_tail) {
        if (!ggml_cuda_flash_attn_ext_tail_supported(
                    dst->src[1]->type, dst->src[2]->type, dst->src[5]->type, dst->src[6]->type,
                    dst->src[0]->ne[0], dst->ne[0]) ||
                !ggml_cuda_flash_attn_ext_tail_pass_supported(device, dst)) {
            return false;
        }
        return true;
    }

    if (uses_kvarn) {
        return ggml_cuda_flash_attn_ext_kvarn_supported(device, dst);
    }
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
