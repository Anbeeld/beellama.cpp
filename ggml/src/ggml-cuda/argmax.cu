#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(
        const float * __restrict__ x, int32_t * __restrict__ dst,
        const int32_t ncols, const int64_t s00, const int64_t s01) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * s01;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col * s00];
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_matrix(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    GGML_ASSERT(ne00 <= INT32_MAX - num_threads);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(
        src0_d, dst_d, ne00, src0->nb[0] / sizeof(float), src0->nb[1] / sizeof(float));
}

namespace {

struct greedy_max {
    float value;
    int32_t token;
    bool tie;
    bool has_nan;
};

__device__ greedy_max merge_greedy_max(greedy_max a, greedy_max b) {
    const bool has_nan = a.has_nan || b.has_nan;
    if (b.value > a.value) {
        a = b;
    } else if (a.value == b.value) {
        a.tie = true;
    }
    a.has_nan = has_nan;
    return a;
}

constexpr int greedy_block_size = 256;
constexpr int greedy_tile_size = 4096;

__device__ greedy_max reduce_greedy_block(greedy_max result) {
    __shared__ greedy_max tile[greedy_block_size];
    tile[threadIdx.x] = result;
    __syncthreads();
    for (int stride = greedy_block_size / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            tile[threadIdx.x] = merge_greedy_max(tile[threadIdx.x], tile[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    return tile[0];
}

__global__ void greedy_logits_tiles(const float * logits, int ncols, greedy_max * tiles) {
    const int first = blockIdx.x * greedy_tile_size;
    const float * row = logits + (size_t) blockIdx.y * ncols;
    greedy_max result = { -INFINITY, -1, false, false };
    for (int i = first + threadIdx.x; i < min(first + greedy_tile_size, ncols); i += blockDim.x) {
        const float value = row[i];
        result = merge_greedy_max(result, { value, i, false, isnan(value) });
    }

    result = reduce_greedy_block(result);
    if (threadIdx.x == 0) {
        tiles[blockIdx.y * gridDim.x + blockIdx.x] = result;
    }
}

__global__ void greedy_logits_ids(const greedy_max * tiles, int n_tiles, int32_t * ids) {
    greedy_max result = { -INFINITY, -1, false, false };
    for (int i = threadIdx.x; i < n_tiles; i += blockDim.x) {
        result = merge_greedy_max(result, tiles[blockIdx.x * n_tiles + i]);
    }

    result = reduce_greedy_block(result);
    if (threadIdx.x == 0) {
        // Ties, NaNs and non-finite winners defer to the original sampler.
        ids[blockIdx.x] = result.tie || result.has_nan || !isfinite(result.value) ? -1 : result.token;
    }
}

} // namespace

void ggml_cuda_greedy_ids(ggml_backend_cuda_context & ctx, const ggml_tensor * logits, void * out) {
    const int ncols = logits->ne[0];
    const int nrows = ggml_nrows(logits);
    const int n_tiles = (ncols + greedy_tile_size - 1) / greedy_tile_size;
    const auto stream = ctx.stream();
    ggml_cuda_pool_alloc<greedy_max> tiles(ctx.pool(), n_tiles * nrows);
    ggml_cuda_pool_alloc<int32_t> ids(ctx.pool(), nrows);

    greedy_logits_tiles<<<dim3(n_tiles, nrows), greedy_block_size, 0, stream>>>(
        static_cast<const float *>(logits->data), ncols, tiles.get());
    greedy_logits_ids<<<nrows, greedy_block_size, 0, stream>>>(tiles.get(), n_tiles, ids.get());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(out, ids.get(), nrows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
}
