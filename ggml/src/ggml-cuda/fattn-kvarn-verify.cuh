#pragma once

#include "fattn-mma-kvarn-load.cuh"

struct ggml_cuda_kvarn_verify_side {
    const half * history;
    const half * current;
    size_t history_stride, history_head;
    size_t current_stride, current_head;
};

// K and V are already in the same rotated domain as their exact rows.
// Share one unpacked tile across the verification block.
static __global__ void ggml_cuda_kvarn_verify_pack(
        const ggml_cuda_fattn_kvarn_desc * __restrict__ descs, ggml_cuda_kvarn_verify_side k, ggml_cuda_kvarn_verify_side v,
        const int32_t * run, int history_slots, int body_rows, int rows, int heads,
        const half * body_mask, size_t body_stride, const half * tail_mask, size_t tail_stride,
        int nq, half * __restrict__ kv, half * __restrict__ mask) {
    const int block = blockIdx.x;
    const int kv_blocks = 2 * rows * heads / 16;
    // Copy consecutive mask elements together, independently of the KV row
    // warps. The mask has one row per query and is shared by all KV heads.
    if (block >= kv_blocks) {
        const int i = (block - kv_blocks) * 256 + threadIdx.x;
        const int iq = i / rows;
        const int column = i - iq * rows;
        const int tail = column - body_rows;
        if (iq < nq) {
            mask[i] = tail < 0 ? body_mask[iq * body_stride + column] :
                    (tail < run[4] ? tail_mask[iq * tail_stride + tail] : __float2half(-INFINITY));
        }
        return;
    }
    // K records are dimension-major. Read adjacent positions together and
    // transpose a 16-row tile in shared memory for coalesced output stores.
    const int linear = block * 16;
    const int index = linear / rows;
    const int start = linear - index * rows;
    const int tid = threadIdx.x;
    const int row = tid / 16;
    const int col = tid % 16;
    half * out = kv + linear * 128;
    if (start < body_rows) {
        const auto & desc = descs[index];
        const bool key = !desc.value;
        const auto rt = ggml_cuda_fattn_kvarn_resolve_token(desc, start + (key ? col : row));
        __shared__ half2 tile[16][66];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = 2 * ((key ? row : col) + 16 * i);
            const float x = ggml_cuda_fattn_kvarn_load_resolved(desc, rt, 0, d);
            const float y = ggml_cuda_fattn_kvarn_load_resolved(desc, rt, 0, d + 1);
            const half2 pair = __floats2half2_rn(x, y);
            if (key) {
                tile[col][d / 2] = pair;
            } else {
                ((half2 *) out)[row * 64 + d / 2] = pair;
            }
        }
        if (key) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ((half2 *) out)[row * 64 + col + 16 * i] = tile[row][col + 16 * i];
            }
        }
    } else {
        const int tail = start + row - body_rows;
        const bool exact = tail < run[4];
        const int head = index % heads;
        const auto & src = index < heads ? k : v;
        const int slot = exact ? run[6 + tail] : 0;
        const bool current = src.current && slot >= history_slots;
        const half * ptr = current ?
            src.current + (slot - history_slots) * src.current_stride + head * src.current_head :
            src.history + slot * src.history_stride + head * src.history_head;
#pragma unroll
        for (int d = col; d < 128; d += 16) {
            out[row * 128 + d] = exact ? ptr[d] : __float2half(0.0f);
        }
    }
}

static bool ggml_cuda_fattn_kvarn_verify(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int history_slots) {
    ggml_cuda_fattn_kvarn_plan plan;
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * mb = dst->src[3];
    const ggml_tensor * mt = dst->src[7];
    const ggml_tensor * rd = dst->src[9];
    const char * window = getenv("GGML_KVARN_WINDOW");
    if (!ggml_cuda_fattn_kvarn_supported(ctx.device, dst, &plan) ||
            !ggml_cuda_fattn_kvarn_rotated_decode_domain(dst) ||
            plan.n_stream != 1 || plan.slices != 1 || plan.n_kv % 16 != 0 || !ggml_is_contiguous(dst) ||
            !ggml_cuda_fattn_kvarn_device_capabilities(ctx.device).generic_mma ||
            !ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc) ||
            mb->type != GGML_TYPE_F16 || mt->type != GGML_TYPE_F16 ||
            mb->nb[0] != sizeof(half) || mt->nb[0] != sizeof(half) ||
            mb->ne[2] != 1 || mt->ne[2] != 1 || mb->ne[0] != plan.n_kv ||
            mb->ne[1] < q->ne[1] || mt->ne[1] < q->ne[1] || rd->ne[0] != 6 + mt->ne[0] ||
            (window && atoi(window) == 0) || getenv("GGML_KVARN_TEST_FORCE_MATERIALIZE_FATTN") ||
            getenv("GGML_KVARN_TEST_FORCE_PORTABLE_FATTN")) {
        return false;
    }
    const int heads = plan.n_kv_heads;
    const int64_t padded = GGML_PAD(plan.n_kv + mt->ne[0], FATTN_KQ_STRIDE);
    if (!ggml_cuda_fattn_kvarn_verify_window(plan.head_dim, q->ne[1], q->ne[2] / heads,
            plan.k.bits, plan.v.bits, padded * heads)) {
        return false;
    }
    ggml_cuda_kvarn_verify_side sides[2];
    for (int i = 0; i < 2; ++i) {
        const auto * h = dst->src[5+i];
        const auto * c = dst->src[10+i];
        if (h->type != GGML_TYPE_F16 || h->nb[0] != sizeof(half) || (c && c->nb[0] != sizeof(half))) {
            return false;
        }
        sides[i] = { (const half *) h->data, c ? (const half *) c->data : nullptr,
            h->nb[1]/sizeof(half), h->nb[2]/sizeof(half),
            c ? c->nb[1]/sizeof(half) : 0, c ? c->nb[2]/sizeof(half) : 0 };
    }

    const int rows = int(padded);
    const int nq = int(q->ne[1]);
    ggml_cuda_pool_alloc<ggml_cuda_fattn_kvarn_desc> descs(ctx.pool(), 2 * heads);
    ggml_cuda_pool_alloc<half> kv(ctx.pool(), 2 * heads * rows * 128);
    ggml_cuda_pool_alloc<half> mask(ctx.pool(), nq * rows);
    ggml_cuda_fattn_kvarn_init_descs(plan, descs.get(), descs.get() + heads, 0, 0, ctx.stream());
    const int blocks = 2 * rows * heads / 16 + (rows * nq + 255) / 256;
    ggml_cuda_kvarn_verify_pack<<<blocks, 256, 0, ctx.stream()>>>(
        descs.get(), sides[0], sides[1], (const int32_t *) rd->data, history_slots, plan.n_kv, rows, heads,
        (const half *) mb->data, mb->nb[1]/sizeof(half), (const half *) mt->data, mt->nb[1]/sizeof(half),
        nq, kv.get(), mask.get());
    CUDA_CHECK(cudaGetLastError());

    // Keep the original Q, output and sinks. Both masks address the same
    // query order for a single active stream, so one softmax covers both.
    ggml_tensor pass = *dst;
    ggml_tensor k = *dst->src[1], v = *dst->src[2], m = *mb;
    ggml_cuda_tail_clear_tensor_sources(k);
    ggml_cuda_tail_clear_tensor_sources(v);
    ggml_cuda_tail_make_contiguous(k, 128, rows, heads, 1, sizeof(half));
    ggml_cuda_tail_make_contiguous(v, 128, rows, heads, 1, sizeof(half));
    ggml_cuda_tail_make_contiguous(m, rows, nq, 1, 1, sizeof(half));
    k.data = kv.get();
    v.data = kv.get() + heads * rows * 128;
    m.data = mask.get();
    pass.src[1] = &k;
    pass.src[2] = &v;
    pass.src[3] = &m;
    for (int i = 5; i < GGML_MAX_SRC; ++i) {
        pass.src[i] = nullptr;
    }
    ggml_cuda_flash_attn_ext_mma_f16(ctx, &pass);
    ggml_cuda_fattn_kvarn_record_verify(ctx.device, dst);
    const size_t bytes = kv.actual_size + mask.actual_size + descs.actual_size;
    ggml_cuda_kv_memory_transient_stats_record_tail(0, 0, bytes, 0, 0,
        ggml_nbytes(mt) + ggml_nbytes(dst->src[8]) + ggml_nbytes(rd), bytes);
    return true;
}
