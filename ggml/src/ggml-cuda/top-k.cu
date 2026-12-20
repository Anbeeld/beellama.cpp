#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"
#if defined(GGML_USE_HIP)
#include <hip/hip_version.h>
#endif

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// Two-stage top-k for wide rows: a global top-k element has at most k-1 larger
// elements, so at most k-1 inside its own tile and tiling cannot drop a winner.
#define TOPK_CAND  1024   // argsort_f32_i32_cuda_bitonic's row limit

// measured on H200 and A10G
#define TOPK_BLOCK     256
#define TOPK_TILE_WIDE 8192
#define TOPK_TILE      4096

static __device__ __forceinline__ void topk_store_candidate(const float * row, float * values, int * indices,
                                                             int ncols, size_t i, uint64_t key) {
    const int col = ncols - 1 - (int) (key & 0xFFFFFFFFu);
    values[i]  = key ? row[col] : -FLT_MAX;
    indices[i] = key ? col : 0;
}

template <int TILE, int BLOCK, bool PARALLEL_SORT = false>
static __global__ void topk_tile(const float * src, float * cand_val, int * cand_idx,
                                 const int ncols, const int ntiles, const int k) {
    const int     row     = blockIdx.x / ntiles;
    const int     tile    = blockIdx.x % ntiles;
    const float * row_ptr = src + (size_t) row * ncols;

    uint64_t keys[TILE / BLOCK];
#pragma unroll
    for (int i = 0; i < TILE / BLOCK; ++i) {
        const int col = tile * TILE + threadIdx.x + i * BLOCK;
        uint32_t  b   = col < ncols ? __float_as_uint(row_ptr[col]) : 0;
        b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
        keys[i] = col < ncols ? (((uint64_t) b << 32) | (uint32_t) (ncols - 1 - col)) : 0;
    }

    const size_t out = ((size_t) row * ntiles + tile) * k;
#if defined(GGML_CUDA_USE_CUB) && !defined(GGML_USE_MUSA)
    if constexpr (PARALLEL_SORT) {
        using block_sort = cub::BlockRadixSort<uint64_t, BLOCK, TILE / BLOCK>;
        __shared__ typename block_sort::TempStorage storage;
        // Sort the same packed keys in the same order before the bitonic merge.
        block_sort(storage).SortDescendingBlockedToStriped(keys);
#pragma unroll
        for (int i = 0; i < TILE / BLOCK; ++i) {
            const int j = threadIdx.x + i * BLOCK;
            if (j < k) {
                topk_store_candidate(row_ptr, cand_val, cand_idx, ncols, out + j, keys[i]);
            }
        }
    }
#endif
    if constexpr (!PARALLEL_SORT) {
        __shared__ uint64_t smem[BLOCK];
        for (int j = 0; j < k; ++j) {
            uint64_t local = 0;
#pragma unroll
            for (int i = 0; i < TILE / BLOCK; ++i) {
                local = max(local, keys[i]);
            }
            smem[threadIdx.x] = local;
            __syncthreads();
            for (int s = BLOCK / 2; s > 0; s >>= 1) {
                if (threadIdx.x < s) {
                    smem[threadIdx.x] = max(smem[threadIdx.x], smem[threadIdx.x + s]);
                }
                __syncthreads();
            }
            const uint64_t best = smem[0];
            if (threadIdx.x == 0) {
                topk_store_candidate(row_ptr, cand_val, cand_idx, ncols, out + j, best);
            }
#pragma unroll
            for (int i = 0; i < TILE / BLOCK; ++i) {
                if (keys[i] == best) {
                    keys[i] = 0;
                }
            }
            __syncthreads();
        }
    }
}

// The argsort ranks candidates; turn its positions back into columns.
static __global__ void topk_unmap(const int * cand_idx, const int * order, int * dst,
                                  const int ncand, const int k) {
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        dst[(size_t) blockIdx.x * k + i] = cand_idx[(size_t) blockIdx.x * ncand + order[(size_t) blockIdx.x * ncand + i]];
    }
}

static bool ggml_cuda_top_k_tiled(ggml_cuda_pool & pool, const float * src, int * dst,
                                  const int ncols, const int nrows, const int k,
                                  cudaStream_t stream) {
    // Narrow rows are already handled whole by the bitonic sort below.
    const int tile   = ncols >= 65536 ? TOPK_TILE_WIDE : TOPK_TILE;
    const int ntiles = (ncols + tile - 1) / tile;
    const int ncand  = ntiles * k;
    if (ncols <= TOPK_CAND || ncand > TOPK_CAND) {
        return false;
    }

    ggml_cuda_pool_alloc<float> cand_val(pool, (size_t) nrows * ncand);
    ggml_cuda_pool_alloc<int>   cand_idx(pool, (size_t) nrows * ncand);
    ggml_cuda_pool_alloc<int>   order   (pool, (size_t) nrows * ncand);

#if defined(GGML_CUDA_USE_CUB) && !defined(GGML_USE_MUSA)
    // Large selections over many rows make repeated block reductions expensive.
    if (tile == TOPK_TILE && k >= 512 && nrows > ggml_cuda_info().devices[ggml_cuda_get_device()].nsm) {
        topk_tile<TOPK_TILE, TOPK_BLOCK, true><<<nrows * ntiles, TOPK_BLOCK, 0, stream>>>(
                src, cand_val.get(), cand_idx.get(), ncols, ntiles, k);
    } else
#endif
    if (tile == TOPK_TILE_WIDE) {
        topk_tile<TOPK_TILE_WIDE, TOPK_BLOCK><<<nrows * ntiles, TOPK_BLOCK, 0, stream>>>(
                src, cand_val.get(), cand_idx.get(), ncols, ntiles, k);
    } else {
        topk_tile<TOPK_TILE, TOPK_BLOCK><<<nrows * ntiles, TOPK_BLOCK, 0, stream>>>(
                src, cand_val.get(), cand_idx.get(), ncols, ntiles, k);
    }
    argsort_f32_i32_cuda_bitonic(cand_val.get(), order.get(), ncand, nrows,
            GGML_SORT_ORDER_DESC, stream);
    topk_unmap<<<nrows, TOPK_BLOCK, 0, stream>>>(cand_idx.get(), order.get(), dst, ncand, k);
    return true;
}

#if !defined(GGML_CUDA_USE_CUB) && defined(GGML_USE_HIP)

template<int BLOCK_SIZE>
static __global__ void top_k_nary_search_cuda(
        const float * __restrict__ src,
        const int2 * __restrict__ src_pairs,
        int * __restrict__ dst,
        int2 * __restrict__ dst_pairs,
        int original_ncols,
        int ncols_input,
        int ncols_output,
        int k,
        int nrows,
        bool first_pass,
        bool last_pass) {
    const int tid = threadIdx.x;
    const int lane = tid % warpSize;
    const int warp = tid / warpSize;
    const int warp_count = BLOCK_SIZE / warpSize;

    __shared__ int2 candidates[BLOCK_SIZE];
    __shared__ uint32_t counts[64];
    __shared__ uint32_t selected_bucket;
    __shared__ uint32_t selected_total;
    __shared__ uint32_t warp_offsets[32];
    __shared__ uint32_t warp_equal_offsets[32];

    for (int row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int col = blockIdx.x * BLOCK_SIZE + tid;
        const bool valid = col < ncols_input;
        int2 value;
        if (valid) {
            value = first_pass
                ? make_int2(col, __float_as_int(src[(size_t) row * ncols_input + col]))
                : src_pairs[(size_t) row * ncols_input + col];
        } else {
            value = make_int2(original_ncols, (int) 0xff800000U);
        }
        candidates[tid] = value;
        __syncthreads();

        const int limit = min(k, ncols_input - blockIdx.x * BLOCK_SIZE);
        if (k == 1) {
#pragma unroll
            for (int stride = BLOCK_SIZE / 2; stride >= 1; stride /= 2) {
                if (tid < stride) {
                    const int2 a = candidates[tid];
                    const int2 b = candidates[tid + stride];
                    if (a.x >= original_ncols ||
                        (b.x < original_ncols && __int_as_float(b.y) > __int_as_float(a.y))) {
                        candidates[tid] = b;
                    }
                }
                __syncthreads();
            }
        } else {
            constexpr int radix_bits = 6;
            constexpr int radix_size = 1 << radix_bits;
            int shift = 32 - radix_bits;
            uint32_t mask = ((1U << radix_bits) - 1) << shift;
            uint32_t prefix = 0;
            uint32_t prefix_mask = 0;
            uint32_t total = 0;

            while (mask != 0) {
                __syncthreads();
                if (tid < radix_size) {
                    counts[tid] = 0;
                }
                __syncthreads();

                const uint32_t key = top_k_float_to_ordered(__int_as_float(value.y));
                if (valid && (key & prefix_mask) == prefix) {
                    atomicAdd(&counts[(key & mask) >> shift], 1U);
                }
                __syncthreads();

                if (tid < 32) {
                    uint32_t high_partial = counts[radix_size - 1 - tid];
                    uint32_t low_partial  = counts[31 - tid];
                    for (int offset = 1; offset < 32; offset *= 2) {
                        const uint32_t high_previous = __shfl_up(high_partial, offset, 32);
                        const uint32_t low_previous  = __shfl_up(low_partial, offset, 32);
                        if (tid >= offset) {
                            high_partial += high_previous;
                            low_partial += low_previous;
                        }
                    }
                    high_partial += total;
                    low_partial += __shfl(high_partial, 31, 32);
                    const unsigned long long high_selected = __ballot(high_partial >= (uint32_t) limit);
                    if (high_selected != 0) {
                        const int first = __ffsll(high_selected) - 1;
                        if (tid == first) {
                            selected_bucket = radix_size - 1 - first;
                            selected_total  = high_partial;
                        }
                    } else {
                        const unsigned long long low_selected = __ballot(low_partial >= (uint32_t) limit);
                        const int                first        = __ffsll(low_selected) - 1;
                        if (tid == first) {
                            selected_bucket = 31 - first;
                            selected_total  = low_partial;
                        }
                    }
                }
                __syncthreads();

                const uint32_t bucket = selected_bucket;
                total = selected_total;
                prefix |= bucket << shift;
                prefix_mask |= mask;
                if (total == (uint32_t) limit) {
                    break;
                }
                total -= counts[bucket];
                mask >>= radix_bits;
                shift -= radix_bits;
                if (shift < 0) {
                    shift = 0;
                }
            }

            const uint32_t key = top_k_float_to_ordered(__int_as_float(value.y));
            const bool above = valid && key > prefix;
            const bool equal = valid && key == prefix;
            const unsigned long long above_mask = __ballot(above);
            const unsigned long long equal_mask = __ballot(equal);
            if (lane == 0) {
                warp_offsets[warp] = __popcll(above_mask);
                warp_equal_offsets[warp] = __popcll(equal_mask);
            }
            __syncthreads();

            uint32_t above_base = 0;
            uint32_t equal_base = 0;
            uint32_t above_total = 0;
            for (int i = 0; i < warp_count; ++i) {
                if (i < warp) {
                    above_base += warp_offsets[i];
                    equal_base += warp_equal_offsets[i];
                }
                above_total += warp_offsets[i];
            }
            equal_base += above_total;

            const unsigned long long lane_mask = lane == 0 ? 0 : (1ULL << lane) - 1;
            if (above) {
                candidates[above_base + __popcll(above_mask & lane_mask)] = value;
            }
            const uint32_t equal_index = equal_base + __popcll(equal_mask & lane_mask);
            if (equal && equal_index < (uint32_t) limit) {
                candidates[equal_index] = value;
            }
            __syncthreads();
        }

        if (tid < k) {
            if (last_pass) {
                dst[(size_t) row * k + tid] = candidates[tid].x;
            } else {
                const int output_col = blockIdx.x * k + tid;
                if (output_col < ncols_output) {
                    dst_pairs[(size_t) row * ncols_output + output_col] = candidates[tid];
                }
            }
        }
        __syncthreads();
    }
}

template <int BLOCK_SIZE, bool USE_SHUFFLE>
static __device__ __forceinline__ int2 top_k_one_reduce(int2 * candidates, int2 value, int original_ncols) {
    const int tid = threadIdx.x;
    if constexpr (USE_SHUFFLE) {
        const int     lane       = tid & 31;
        const int     wave       = tid >> 5;
        constexpr int wave_count = BLOCK_SIZE / 32;

#    pragma unroll
        for (int offset = 16; offset >= 1; offset /= 2) {
            const int2 other = make_int2(__shfl_down(value.x, offset, 32), __shfl_down(value.y, offset, 32));
            if (lane + offset < 32 &&
                (value.x >= original_ncols ||
                 (other.x < original_ncols && __int_as_float(other.y) > __int_as_float(value.y)))) {
                value = other;
            }
        }
        if (lane == 0) {
            candidates[wave] = value;
        }
        __syncthreads();

        if (wave == 0) {
            value = lane < wave_count ? candidates[lane] : make_int2(original_ncols, (int) 0xff800000U);
#    pragma unroll
            for (int offset = 16; offset >= 1; offset /= 2) {
                const int2 other = make_int2(__shfl_down(value.x, offset, 32), __shfl_down(value.y, offset, 32));
                if (lane + offset < 32 &&
                    (value.x >= original_ncols ||
                     (other.x < original_ncols && __int_as_float(other.y) > __int_as_float(value.y)))) {
                    value = other;
                }
            }
        }
        return value;
    } else {
        candidates[tid] = value;
        __syncthreads();

#    pragma unroll
        for (int stride = BLOCK_SIZE / 2; stride >= 1; stride /= 2) {
            if (tid < stride) {
                const int2 a = candidates[tid];
                const int2 b = candidates[tid + stride];
                if (a.x >= original_ncols || (b.x < original_ncols && __int_as_float(b.y) > __int_as_float(a.y))) {
                    candidates[tid] = b;
                }
            }
            __syncthreads();
        }
        return candidates[0];
    }
}

template <int BLOCK_SIZE, int ITEMS_PER_THREAD, bool USE_SHUFFLE>
static __global__ void top_k_one_first_cuda(const float * __restrict__ src,
                                            int2 * __restrict__ dst_pairs,
                                            int original_ncols,
                                            int ncols_input,
                                            int ncols_output,
                                            int nrows) {
    const int tid = threadIdx.x;
    __shared__ int2 candidates[USE_SHUFFLE ? BLOCK_SIZE / 32 : BLOCK_SIZE];

    for (int row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int col   = blockIdx.x * (ITEMS_PER_THREAD * BLOCK_SIZE) + tid;
        int2      value = col < ncols_input ? make_int2(col, __float_as_int(src[(size_t) row * ncols_input + col])) :
                                              make_int2(original_ncols, (int) 0xff800000U);
#    pragma unroll
        for (int item = 1; item < ITEMS_PER_THREAD; ++item) {
            const int other_col = col + item * BLOCK_SIZE;
            if (other_col < ncols_input) {
                const int2 other = make_int2(other_col, __float_as_int(src[(size_t) row * ncols_input + other_col]));
                if (value.x >= original_ncols || __int_as_float(other.y) > __int_as_float(value.y)) {
                    value = other;
                }
            }
        }
        const int2 result = top_k_one_reduce<BLOCK_SIZE, USE_SHUFFLE>(candidates, value, original_ncols);
        if (tid == 0) {
            dst_pairs[(size_t) row * ncols_output + blockIdx.x] = result;
        }
        __syncthreads();
    }
}

template <int BLOCK_SIZE, int ITEMS_PER_THREAD, bool USE_SHUFFLE>
static __global__ void top_k_one_first_last_cuda(const float * __restrict__ src,
                                                 int * __restrict__ dst,
                                                 int original_ncols,
                                                 int ncols_input,
                                                 int nrows) {
    const int tid = threadIdx.x;
    __shared__ int2 candidates[USE_SHUFFLE ? BLOCK_SIZE / 32 : BLOCK_SIZE];

    for (int row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int col   = blockIdx.x * (ITEMS_PER_THREAD * BLOCK_SIZE) + tid;
        int2      value = col < ncols_input ? make_int2(col, __float_as_int(src[(size_t) row * ncols_input + col])) :
                                              make_int2(original_ncols, (int) 0xff800000U);
#    pragma unroll
        for (int item = 1; item < ITEMS_PER_THREAD; ++item) {
            const int other_col = col + item * BLOCK_SIZE;
            if (other_col < ncols_input) {
                const int2 other = make_int2(other_col, __float_as_int(src[(size_t) row * ncols_input + other_col]));
                if (value.x >= original_ncols || __int_as_float(other.y) > __int_as_float(value.y)) {
                    value = other;
                }
            }
        }
        const int2 result = top_k_one_reduce<BLOCK_SIZE, USE_SHUFFLE>(candidates, value, original_ncols);
        if (tid == 0) {
            dst[row] = result.x;
        }
        __syncthreads();
    }
}

template <int BLOCK_SIZE, int ITEMS_PER_THREAD, bool USE_SHUFFLE>
static __global__ void top_k_one_middle_cuda(const int2 * __restrict__ src_pairs,
                                             int2 * __restrict__ dst_pairs,
                                             int original_ncols,
                                             int ncols_input,
                                             int ncols_output,
                                             int nrows) {
    const int tid = threadIdx.x;
    __shared__ int2 candidates[USE_SHUFFLE ? BLOCK_SIZE / 32 : BLOCK_SIZE];

    for (int row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int col   = blockIdx.x * (ITEMS_PER_THREAD * BLOCK_SIZE) + tid;
        int2      value = col < ncols_input ? src_pairs[(size_t) row * ncols_input + col] :
                                              make_int2(original_ncols, (int) 0xff800000U);
#    pragma unroll
        for (int item = 1; item < ITEMS_PER_THREAD; ++item) {
            const int other_col = col + item * BLOCK_SIZE;
            if (other_col < ncols_input) {
                const int2 other = src_pairs[(size_t) row * ncols_input + other_col];
                if (value.x >= original_ncols || __int_as_float(other.y) > __int_as_float(value.y)) {
                    value = other;
                }
            }
        }
        const int2 result = top_k_one_reduce<BLOCK_SIZE, USE_SHUFFLE>(candidates, value, original_ncols);
        if (tid == 0) {
            dst_pairs[(size_t) row * ncols_output + blockIdx.x] = result;
        }
        __syncthreads();
    }
}

template <int BLOCK_SIZE, int ITEMS_PER_THREAD, bool USE_SHUFFLE>
static __global__ void top_k_one_last_cuda(const int2 * __restrict__ src_pairs,
                                           int * __restrict__ dst,
                                           int original_ncols,
                                           int ncols_input,
                                           int nrows) {
    const int tid = threadIdx.x;
    __shared__ int2 candidates[USE_SHUFFLE ? BLOCK_SIZE / 32 : BLOCK_SIZE];

    for (int row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int col   = blockIdx.x * (ITEMS_PER_THREAD * BLOCK_SIZE) + tid;
        int2      value = col < ncols_input ? src_pairs[(size_t) row * ncols_input + col] :
                                              make_int2(original_ncols, (int) 0xff800000U);
#    pragma unroll
        for (int item = 1; item < ITEMS_PER_THREAD; ++item) {
            const int other_col = col + item * BLOCK_SIZE;
            if (other_col < ncols_input) {
                const int2 other = src_pairs[(size_t) row * ncols_input + other_col];
                if (value.x >= original_ncols || __int_as_float(other.y) > __int_as_float(value.y)) {
                    value = other;
                }
            }
        }
        const int2 result = top_k_one_reduce<BLOCK_SIZE, USE_SHUFFLE>(candidates, value, original_ncols);
        if (tid == 0) {
            dst[row] = result.x;
        }
        __syncthreads();
    }
}

template<int BLOCK_SIZE>
static __global__ void top_k_radix_select_cuda(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int nrows,
        int k) {
    constexpr int RADIX_BITS = 8;
    constexpr int RADIX_SIZE = 1 << RADIX_BITS;

    const int tid = threadIdx.x;
    __shared__ uint32_t histogram[RADIX_SIZE];
    __shared__ uint32_t selected_bucket;
    __shared__ uint32_t count_above;
    __shared__ uint32_t output_count;

    for (int row = blockIdx.x; row < nrows; row += gridDim.x) {
        const float * row_src = src + (size_t) row * ncols;
        int * row_dst = dst + (size_t) row * k;
        uint32_t prefix = 0;
        uint32_t desired = k;

#pragma unroll
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            for (int bin = tid; bin < RADIX_SIZE; bin += BLOCK_SIZE) {
                histogram[bin] = 0;
            }
            __syncthreads();

            const uint32_t high_mask = shift == 32 - RADIX_BITS ? 0 : 0xffffffffU << (shift + RADIX_BITS);
            const uint32_t prefix_high = prefix & high_mask;
            for (int col = tid; col < ncols; col += BLOCK_SIZE) {
                const uint32_t key = top_k_float_to_ordered(row_src[col]);
                if ((key & high_mask) == prefix_high) {
                    atomicAdd(&histogram[(key >> shift) & (RADIX_SIZE - 1)], 1U);
                }
            }
            __syncthreads();

            if (tid == 0) {
                uint32_t above = 0;
                uint32_t bucket = 0;
                for (int bin = RADIX_SIZE - 1; bin >= 0; --bin) {
                    const uint32_t count = histogram[bin];
                    if (above + count >= desired) {
                        bucket = bin;
                        break;
                    }
                    above += count;
                }
                selected_bucket = bucket;
                count_above = above;
            }
            __syncthreads();

            prefix |= selected_bucket << shift;
            desired -= count_above;
            __syncthreads();
        }

        if (tid == 0) {
            output_count = 0;
        }
        __syncthreads();

        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            if (top_k_float_to_ordered(row_src[col]) > prefix) {
                row_dst[atomicAdd(&output_count, 1U)] = col;
            }
        }
        __syncthreads();

        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            if (top_k_float_to_ordered(row_src[col]) == prefix) {
                const uint32_t output = atomicAdd(&output_count, 1U);
                if (output < (uint32_t) k) {
                    row_dst[output] = col;
                }
            }
        }
        __syncthreads();
    }
}

static void top_k_radix_select_cuda(
        const float * src, int * dst, int ncols, int nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 1024;
    const int grid_size = std::min(nrows, 65535);
    top_k_radix_select_cuda<BLOCK_SIZE><<<grid_size, BLOCK_SIZE, 0, stream>>>(src, dst, ncols, nrows, k);
}

static int top_k_floor_log2(int value) {
    int result = 0;
    while (value > 1) {
        value >>= 1;
        ++result;
    }
    return result;
}

static int top_k_ceil_log2(int value) {
    const int floor = top_k_floor_log2(value);
    return value == (1 << floor) ? floor : floor + 1;
}

static int top_k_nary_block_log2(int ncols, int k) {
    const int min_block = std::max(top_k_floor_log2(k) + 1, 6);
    if (min_block > 10) {
        return -1;
    }
    const int max_block = std::min(std::max(top_k_floor_log2(k) + 2, 8), 10);
    int block = std::min(std::max(top_k_ceil_log2(ncols), min_block), max_block);
    if (ncols > (1 << block)) {
        for (int candidate = block; candidate <= 10; ++candidate) {
            if (ncols <= (1 << candidate)) {
                block = candidate;
                break;
            }
        }
    }
    return block;
}

template <int BLOCK_SIZE, int ITEMS_PER_THREAD, bool USE_SHUFFLE>
static void top_k_one_cuda_launch(const float * src,
                                  const int2 *  src_pairs,
                                  int *         dst,
                                  int2 *        dst_pairs,
                                  int           original_ncols,
                                  int           ncols_input,
                                  int           ncols_output,
                                  int           nrows,
                                  bool          first_pass,
                                  bool          last_pass,
                                  cudaStream_t  stream) {
    constexpr int TILE_SIZE = BLOCK_SIZE * ITEMS_PER_THREAD;
    const dim3    grid((ncols_input + TILE_SIZE - 1) / TILE_SIZE, std::min(nrows, 65535), 1);
    if (first_pass && last_pass) {
        top_k_one_first_last_cuda<BLOCK_SIZE, ITEMS_PER_THREAD, USE_SHUFFLE>
            <<<grid, BLOCK_SIZE, 0, stream>>>(src, dst, original_ncols, ncols_input, nrows);
    } else if (first_pass) {
        top_k_one_first_cuda<BLOCK_SIZE, ITEMS_PER_THREAD, USE_SHUFFLE>
            <<<grid, BLOCK_SIZE, 0, stream>>>(src, dst_pairs, original_ncols, ncols_input, ncols_output, nrows);
    } else if (last_pass) {
        top_k_one_last_cuda<BLOCK_SIZE, ITEMS_PER_THREAD, USE_SHUFFLE>
            <<<grid, BLOCK_SIZE, 0, stream>>>(src_pairs, dst, original_ncols, ncols_input, nrows);
    } else {
        top_k_one_middle_cuda<BLOCK_SIZE, ITEMS_PER_THREAD, USE_SHUFFLE>
            <<<grid, BLOCK_SIZE, 0, stream>>>(src_pairs, dst_pairs, original_ncols, ncols_input, ncols_output, nrows);
    }
}

template <bool USE_SHUFFLE>
static void top_k_one_cuda_launch(int           block_log2,
                                  const float * src,
                                  const int2 *  src_pairs,
                                  int *         dst,
                                  int2 *        dst_pairs,
                                  int           original_ncols,
                                  int           ncols_input,
                                  int           ncols_output,
                                  int           nrows,
                                  bool          first_pass,
                                  bool          last_pass,
                                  cudaStream_t  stream) {
    switch (block_log2) {
        case 6:
            top_k_one_cuda_launch<64, 1, USE_SHUFFLE>(src, src_pairs, dst, dst_pairs, original_ncols, ncols_input,
                                                      ncols_output, nrows, first_pass, last_pass, stream);
            break;
        case 7:
            top_k_one_cuda_launch<128, 1, USE_SHUFFLE>(src, src_pairs, dst, dst_pairs, original_ncols, ncols_input,
                                                       ncols_output, nrows, first_pass, last_pass, stream);
            break;
        case 8:
            top_k_one_cuda_launch<256, 1, USE_SHUFFLE>(src, src_pairs, dst, dst_pairs, original_ncols, ncols_input,
                                                       ncols_output, nrows, first_pass, last_pass, stream);
            break;
        case 9:
            top_k_one_cuda_launch<512, 1, USE_SHUFFLE>(src, src_pairs, dst, dst_pairs, original_ncols, ncols_input,
                                                       ncols_output, nrows, first_pass, last_pass, stream);
            break;
        case 10:
            top_k_one_cuda_launch<1024, 1, USE_SHUFFLE>(src, src_pairs, dst, dst_pairs, original_ncols, ncols_input,
                                                        ncols_output, nrows, first_pass, last_pass, stream);
            break;
        default:
            GGML_ABORT("invalid HIP TOP_K block size");
    }
}

enum top_k_one_mode {
    TOP_K_ONE_SHARED,
    TOP_K_ONE_SHUFFLE,
    TOP_K_ONE_SHUFFLE_2,
    TOP_K_ONE_SHUFFLE_4,
};

static top_k_one_mode top_k_one_select_mode(int ncols, int nrows) {
    if (ncols <= 32 || (nrows == 1 && ncols > 131072)) {
        return TOP_K_ONE_SHARED;
    }
    if (ncols <= 4096) {
        return TOP_K_ONE_SHUFFLE;
    }
    return nrows > 1 ? TOP_K_ONE_SHUFFLE_4 : TOP_K_ONE_SHUFFLE_2;
}

static int top_k_one_items_per_thread(top_k_one_mode mode) {
    switch (mode) {
        case TOP_K_ONE_SHUFFLE_2:
            return 2;
        case TOP_K_ONE_SHUFFLE_4:
            return 4;
        default:
            return 1;
    }
}

static int top_k_one_block_log2(top_k_one_mode mode, int ncols) {
    switch (mode) {
        case TOP_K_ONE_SHUFFLE_2:
            return 7;
        case TOP_K_ONE_SHUFFLE_4:
            return 6;
        default:
            return top_k_nary_block_log2(ncols, 1);
    }
}

static void top_k_one_cuda_launch(top_k_one_mode mode,
                                  int            block_log2,
                                  const float *  src,
                                  const int2 *   src_pairs,
                                  int *          dst,
                                  int2 *         dst_pairs,
                                  int            original_ncols,
                                  int            ncols_input,
                                  int            ncols_output,
                                  int            nrows,
                                  bool           first_pass,
                                  bool           last_pass,
                                  cudaStream_t   stream) {
    switch (mode) {
        case TOP_K_ONE_SHARED:
            top_k_one_cuda_launch<false>(block_log2, src, src_pairs, dst, dst_pairs, original_ncols, ncols_input,
                                         ncols_output, nrows, first_pass, last_pass, stream);
            break;
        case TOP_K_ONE_SHUFFLE:
            top_k_one_cuda_launch<true>(block_log2, src, src_pairs, dst, dst_pairs, original_ncols, ncols_input,
                                        ncols_output, nrows, first_pass, last_pass, stream);
            break;
        case TOP_K_ONE_SHUFFLE_2:
            top_k_one_cuda_launch<128, 2, true>(src, src_pairs, dst, dst_pairs, original_ncols, ncols_input,
                                                ncols_output, nrows, first_pass, last_pass, stream);
            break;
        case TOP_K_ONE_SHUFFLE_4:
            top_k_one_cuda_launch<64, 4, true>(src, src_pairs, dst, dst_pairs, original_ncols, ncols_input,
                                               ncols_output, nrows, first_pass, last_pass, stream);
            break;
    }
}

template<int BLOCK_SIZE>
static void top_k_nary_search_cuda_launch(
        const float * src,
        const int2 * src_pairs,
        int * dst,
        int2 * dst_pairs,
        int original_ncols,
        int ncols_input,
        int ncols_output,
        int k,
        int nrows,
        bool first_pass,
        bool last_pass,
        cudaStream_t stream) {
    const dim3 grid((ncols_input + BLOCK_SIZE - 1) / BLOCK_SIZE, std::min(nrows, 65535), 1);
    top_k_nary_search_cuda<BLOCK_SIZE><<<grid, BLOCK_SIZE, 0, stream>>>(
        src, src_pairs, dst, dst_pairs, original_ncols, ncols_input, ncols_output,
        k, nrows, first_pass, last_pass);
}

static void top_k_nary_search_cuda_launch(
        int block_log2,
        const float * src,
        const int2 * src_pairs,
        int * dst,
        int2 * dst_pairs,
        int original_ncols,
        int ncols_input,
        int ncols_output,
        int k,
        int nrows,
        bool first_pass,
        bool last_pass,
        cudaStream_t stream) {
    switch (block_log2) {
        case 6:
            top_k_nary_search_cuda_launch<64>(src, src_pairs, dst, dst_pairs, original_ncols, ncols_input, ncols_output, k, nrows, first_pass, last_pass, stream);
            break;
        case 7:
            top_k_nary_search_cuda_launch<128>(src, src_pairs, dst, dst_pairs, original_ncols, ncols_input, ncols_output, k, nrows, first_pass, last_pass, stream);
            break;
        case 8:
            top_k_nary_search_cuda_launch<256>(src, src_pairs, dst, dst_pairs, original_ncols, ncols_input, ncols_output, k, nrows, first_pass, last_pass, stream);
            break;
        case 9:
            top_k_nary_search_cuda_launch<512>(src, src_pairs, dst, dst_pairs, original_ncols, ncols_input, ncols_output, k, nrows, first_pass, last_pass, stream);
            break;
        case 10:
            top_k_nary_search_cuda_launch<1024>(src, src_pairs, dst, dst_pairs, original_ncols, ncols_input, ncols_output, k, nrows, first_pass, last_pass, stream);
            break;
        default:
            GGML_ABORT("invalid HIP TOP_K block size");
    }
}

static void top_k_small_cuda(
        ggml_cuda_pool & pool,
        const float * src,
        int * dst,
        int ncols,
        int nrows,
        int k,
        cudaStream_t stream) {
    const top_k_one_mode one_mode             = top_k_one_select_mode(ncols, nrows);
    const int            one_items_per_thread = top_k_one_items_per_thread(one_mode);
    int                  block_log2 = k == 1 ? top_k_one_block_log2(one_mode, ncols) : top_k_nary_block_log2(ncols, k);
    if (block_log2 < 0) {
        top_k_radix_select_cuda(src, dst, ncols, nrows, k, stream);
        return;
    }

    const int                  block_size       = (k == 1 ? one_items_per_thread : 1) << block_log2;
    const int first_output = (ncols / block_size) * k + std::min(k, ncols % block_size);
    const size_t scratch_elements = (size_t) first_output * nrows;
    ggml_cuda_pool_alloc<int2> scratch_alloc(pool, 2 * scratch_elements);
    int2 * scratch[2] = {scratch_alloc.get(), scratch_alloc.get() + scratch_elements};

    int ncols_input = ncols;
    int buffer = 0;
    bool first_pass = true;
    while (ncols_input > k || first_pass) {
        block_log2 = k == 1 ? top_k_one_block_log2(one_mode, ncols_input) : top_k_nary_block_log2(ncols_input, k);
        const int  current_block_size = (k == 1 ? one_items_per_thread : 1) << block_log2;
        const int ncols_output = (ncols_input / current_block_size) * k + std::min(k, ncols_input % current_block_size);
        const bool last_pass = ncols_output == k;
        if (k == 1) {
            top_k_one_cuda_launch(one_mode, block_log2, src, first_pass ? nullptr : scratch[buffer], dst,
                                  last_pass ? nullptr : scratch[buffer ^ 1], ncols, ncols_input, ncols_output, nrows,
                                  first_pass, last_pass, stream);
        } else {
            top_k_nary_search_cuda_launch(
                block_log2, src, first_pass ? nullptr : scratch[buffer], dst,
                last_pass ? nullptr : scratch[buffer ^ 1], ncols, ncols_input,
                ncols_output, k, nrows, first_pass, last_pass, stream);
        }
        ncols_input = ncols_output;
        first_pass = false;
        buffer ^= 1;
    }
}

static bool top_k_use_small_kernel(int ncols, int nrows, int k) {
    if (k == 1) {
        return true;
    }
#if HIP_VERSION >= 71500000
    if (ncols <= 1024) {
        return true;
    }
    const uint64_t elements = (uint64_t) ncols * nrows;
    if (k <= 32) {
        return elements <= (1U << 20);
    }
    return nrows == 1 && ncols <= (1U << 17);
#else
    GGML_UNUSED(ncols);
    GGML_UNUSED(nrows);
    return false;
#endif
}
#endif // !defined(GGML_CUDA_USE_CUB) && defined(GGML_USE_HIP)

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    if (nrows <= GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
            ggml_cuda_top_k_tiled(pool, src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }

#if !defined(GGML_CUDA_USE_CUB) && defined(GGML_USE_HIP)
    if (top_k_use_small_kernel(ncols, nrows, k)) {
        top_k_small_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }
#endif

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
