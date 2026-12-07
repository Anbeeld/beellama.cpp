#include "internal-ops.cuh"
#include "convert.cuh"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

#define CUDA_QSA_TAIL_MASK_BLOCK_SIZE 512
#define CUDA_QSA_TAIL_MASK_MAX_KV     262144

template <typename T>
static __global__ void qsa_tail_mask_kernel(
        const T       * __restrict__ src_tail,
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra,
        const int32_t * __restrict__ bias_read_idxs,
        T             * __restrict__ dst_tail,
        const int32_t n_kv,
        const int64_t n_tail,
        const int64_t ne1,
        const int64_t n_top,
        const int64_t n_pick,
        const int64_t n_blk,
        const int64_t n_extra,
        const int64_t st1,  const int64_t st3,
        const int64_t sd1,  const int64_t sd3,
        const int64_t sk0,  const int64_t sk1,
        const int64_t ss0,  const int64_t ss1,
        const int64_t sb0,  const int64_t sb1,
        const int64_t se0,  const int64_t se1,
        const int64_t sbi0, const int64_t sbi1) {
    extern __shared__ uint32_t bits[];

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i3 = ir / ne1;

    const int n_words = (n_kv + 31) >> 5;
    for (int w = threadIdx.x; w < n_words; w += blockDim.x) {
        bits[w] = 0u;
    }
    __syncthreads();

    const int32_t * top_k_row = top_k + ir * sk1;
    const int32_t * extra_row = extra + ir * se1;

    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra_row[(i - n_top) * se0];
            if (c >= 0 && c < n_kv) {
                atomicOr(&bits[c >> 5], 1u << (c & 31));
            }
            continue;
        }

        const int32_t p = top_k_row[i * sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score != nullptr && !(score[p * ss0 + ir * ss1] > -INFINITY)) {
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k * sb0 + p * sb1];
            if (c >= 0 && c < n_kv) {
                atomicOr(&bits[c >> 5], 1u << (c & 31));
            }
        }
    }
    __syncthreads();

    const T       * src_row  = src_tail       + i1 * st1 + i3 * st3;
    T             * dst_row  = dst_tail       + i1 * sd1 + i3 * sd3;
    const int32_t * bias_row = bias_read_idxs + ir * sbi1;
    const T         ninf     = ggml_cuda_cast<T>(-INFINITY);
    const int64_t   row_off  = ir * int64_t(n_kv);

    for (int64_t t = threadIdx.x; t < n_tail; t += blockDim.x) {
        const T v = src_row[t];
        if (!isfinite(ggml_cuda_cast<float>(v))) {
            dst_row[t] = ninf;
            continue;
        }
        const int64_t cell = int64_t(bias_row[t * sbi0]) - row_off;
        const bool keep = cell >= 0 && cell < n_kv && ((bits[cell >> 5] >> (cell & 31)) & 1u) != 0u;
        dst_row[t] = keep ? v : ninf;
    }
}

static bool ggml_cuda_internal_qsa_tail_mask_supported(const ggml_tensor * op) {
    const ggml_tensor * src_tail       = op->src[0];
    const ggml_tensor * top_k          = op->src[1];
    const ggml_tensor * score          = op->src[2];
    const ggml_tensor * blocks         = op->src[3];
    const ggml_tensor * extra          = op->src[4];
    const ggml_tensor * bias_read_idxs = op->src[5];

    if (!src_tail || !top_k || !score || !blocks || !extra || !bias_read_idxs) {
        return false;
    }
    if ((op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) ||
            src_tail->type != op->type ||
            src_tail->ne[2] != 1 || op->ne[2] != 1 ||
            !ggml_are_same_shape(src_tail, op) ||
            src_tail->nb[0] != ggml_type_size(op->type) ||
            op->nb[0] != ggml_type_size(op->type)) {
        return false;
    }
    int32_t n_kv = 0;
    memcpy(&n_kv, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(n_kv));
    if (n_kv <= 0 || n_kv > CUDA_QSA_TAIL_MASK_MAX_KV) {
        return false;
    }
    const int64_t n_tokens = op->ne[1] * op->ne[3];
    return n_tokens > 0 &&
        top_k->type == GGML_TYPE_I32          && top_k->ne[1] == n_tokens          && top_k->ne[2] == 1          && top_k->ne[3] == 1 &&
        score->type == GGML_TYPE_F32          && score->ne[1] == n_tokens          && score->ne[2] == 1          && score->ne[3] == 1 &&
        blocks->type == GGML_TYPE_I32         && blocks->ne[1] == score->ne[0]     && blocks->ne[2] == 1         && blocks->ne[3] == 1 &&
        extra->type == GGML_TYPE_I32          && extra->ne[1] == n_tokens          && extra->ne[2] == 1          && extra->ne[3] == 1 &&
        bias_read_idxs->type == GGML_TYPE_I32 && bias_read_idxs->ne[0] == op->ne[0] &&
        bias_read_idxs->ne[1] == n_tokens     && bias_read_idxs->ne[2] == 1        && bias_read_idxs->ne[3] == 1;
}

template <typename T>
static void ggml_cuda_internal_qsa_tail_mask_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src_tail       = dst->src[0];
    const ggml_tensor * top_k          = dst->src[1];
    const ggml_tensor * score          = dst->src[2];
    const ggml_tensor * blocks         = dst->src[3];
    const ggml_tensor * extra          = dst->src[4];
    const ggml_tensor * bias_read_idxs = dst->src[5];

    int32_t n_kv = 0;
    memcpy(&n_kv, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(n_kv));

    const int64_t n_tokens = dst->ne[1] * dst->ne[3];
    const size_t  ts       = sizeof(T);
    const size_t  si       = sizeof(int32_t);
    const size_t  sf       = sizeof(float);
    const size_t  smem     = size_t((n_kv + 31) >> 5) * sizeof(uint32_t);

    qsa_tail_mask_kernel<T><<<dim3((uint32_t) n_tokens, 1, 1), CUDA_QSA_TAIL_MASK_BLOCK_SIZE, smem, ctx.stream()>>>(
        (const T *) src_tail->data,
        (const int32_t *) top_k->data,
        (const float *) score->data,
        (const int32_t *) blocks->data,
        (const int32_t *) extra->data,
        (const int32_t *) bias_read_idxs->data,
        (T *) dst->data,
        n_kv,
        dst->ne[0],
        dst->ne[1],
        top_k->ne[0],
        blocks->ne[1],
        blocks->ne[0],
        extra->ne[0],
        src_tail->nb[1] / ts, src_tail->nb[3] / ts,
        dst->nb[1] / ts, dst->nb[3] / ts,
        top_k->nb[0] / si, top_k->nb[1] / si,
        score->nb[0] / sf, score->nb[1] / sf,
        blocks->nb[0] / si, blocks->nb[1] / si,
        extra->nb[0] / si, extra->nb[1] / si,
        bias_read_idxs->nb[0] / si, bias_read_idxs->nb[1] / si);
}

static void ggml_cuda_internal_qsa_tail_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            ggml_cuda_internal_qsa_tail_mask_launch<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            ggml_cuda_internal_qsa_tail_mask_launch<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

template <typename T>
static __global__ void qsa_body_mask_kernel(
        const T       * __restrict__ src_tail,
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra,
        const int32_t * __restrict__ bias_read_idxs,
        T             * __restrict__ dst,
        const int64_t n_kv,
        const int64_t n_tail,
        const int64_t ne1,
        const int64_t n_top,
        const int64_t n_pick,
        const int64_t n_blk,
        const int64_t n_extra,
        const int64_t st1,  const int64_t st3,
        const int64_t sd1,
        const int64_t sk0,  const int64_t sk1,
        const int64_t ss0,  const int64_t ss1,
        const int64_t sb0,  const int64_t sb1,
        const int64_t se0,  const int64_t se1,
        const int64_t sbi0, const int64_t sbi1,
        const bool vec) {
    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i3 = ir / ne1;

    T * dst_row = dst + ir * sd1;
    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    const T zero = ggml_cuda_cast<T>(0.0f);

    if (vec) {
        constexpr int nv = sizeof(int4) / sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv / nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    const int32_t * top_k_row = top_k + ir * sk1;
    const int32_t * extra_row = extra + ir * se1;
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra_row[(i - n_top) * se0];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = zero;
            }
            continue;
        }

        const int32_t p = top_k_row[i * sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score != nullptr && !(score[p * ss0 + ir * ss1] > -INFINITY)) {
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k * sb0 + p * sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = zero;
            }
        }
    }

    __syncthreads();

    const T       * src_row  = src_tail       + i1 * st1 + i3 * st3;
    const int32_t * bias_row = bias_read_idxs + ir * sbi1;
    const int64_t   row_off  = ir * n_kv;
    for (int64_t t = threadIdx.x; t < n_tail; t += blockDim.x) {
        const T v = src_row[t];
        if (!isfinite(ggml_cuda_cast<float>(v))) {
            continue;
        }
        const int64_t cell = int64_t(bias_row[t * sbi0]) - row_off;
        if (cell >= 0 && cell < n_kv) {
            dst_row[cell] = ninf;
        }
    }
}

static bool ggml_cuda_internal_qsa_body_mask_supported(const ggml_tensor * op) {
    const ggml_tensor * src_tail       = op->src[0];
    const ggml_tensor * top_k          = op->src[1];
    const ggml_tensor * score          = op->src[2];
    const ggml_tensor * blocks         = op->src[3];
    const ggml_tensor * extra          = op->src[4];
    const ggml_tensor * bias_read_idxs = op->src[5];

    if (!src_tail || !top_k || !score || !blocks || !extra || !bias_read_idxs) {
        return false;
    }
    if ((op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) ||
            src_tail->type != op->type ||
            src_tail->ne[2] != 1 || op->ne[2] != 1 || op->ne[3] != 1 ||
            op->ne[0] <= 0 ||
            src_tail->ne[1] * src_tail->ne[3] != op->ne[1] ||
            src_tail->nb[0] != ggml_type_size(op->type) ||
            op->nb[0] != ggml_type_size(op->type) ||
            op->nb[1] % ggml_type_size(op->type) != 0) {
        return false;
    }
    const int64_t n_tokens = op->ne[1];
    return n_tokens > 0 &&
        top_k->type == GGML_TYPE_I32          && top_k->ne[1] == n_tokens                 && top_k->ne[2] == 1 && top_k->ne[3] == 1 &&
        score->type == GGML_TYPE_F32          && score->ne[1] == n_tokens                 && score->ne[2] == 1 && score->ne[3] == 1 &&
        blocks->type == GGML_TYPE_I32         && blocks->ne[1] == score->ne[0]            && blocks->ne[2] == 1 && blocks->ne[3] == 1 &&
        extra->type == GGML_TYPE_I32          && extra->ne[1] == n_tokens                 && extra->ne[2] == 1 && extra->ne[3] == 1 &&
        bias_read_idxs->type == GGML_TYPE_I32 && bias_read_idxs->ne[0] == src_tail->ne[0] &&
        bias_read_idxs->ne[1] == n_tokens     && bias_read_idxs->ne[2] == 1               && bias_read_idxs->ne[3] == 1;
}

template <typename T>
static void ggml_cuda_internal_qsa_body_mask_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src_tail       = dst->src[0];
    const ggml_tensor * top_k          = dst->src[1];
    const ggml_tensor * score          = dst->src[2];
    const ggml_tensor * blocks         = dst->src[3];
    const ggml_tensor * extra          = dst->src[4];
    const ggml_tensor * bias_read_idxs = dst->src[5];

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
    const size_t  ts       = sizeof(T);
    const size_t  si       = sizeof(int32_t);
    const size_t  sf       = sizeof(float);
    const bool vec = (n_kv * ts) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    qsa_body_mask_kernel<T><<<dim3((uint32_t) n_tokens, 1, 1), CUDA_QSA_TAIL_MASK_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const T *) src_tail->data,
        (const int32_t *) top_k->data,
        (const float *) score->data,
        (const int32_t *) blocks->data,
        (const int32_t *) extra->data,
        (const int32_t *) bias_read_idxs->data,
        (T *) dst->data,
        n_kv,
        src_tail->ne[0],
        src_tail->ne[1],
        top_k->ne[0],
        blocks->ne[1],
        blocks->ne[0],
        extra->ne[0],
        src_tail->nb[1] / ts, src_tail->nb[3] / ts,
        dst->nb[1] / ts,
        top_k->nb[0] / si, top_k->nb[1] / si,
        score->nb[0] / sf, score->nb[1] / sf,
        blocks->nb[0] / si, blocks->nb[1] / si,
        extra->nb[0] / si, extra->nb[1] / si,
        bias_read_idxs->nb[0] / si, bias_read_idxs->nb[1] / si,
        vec);
}

static void ggml_cuda_internal_qsa_body_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            ggml_cuda_internal_qsa_body_mask_launch<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            ggml_cuda_internal_qsa_body_mask_launch<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",         ggml_cuda_internal_saxpy_supported,         ggml_cuda_internal_saxpy         },
    { "ggml_internal_qsa_tail_mask", ggml_cuda_internal_qsa_tail_mask_supported, ggml_cuda_internal_qsa_tail_mask },
    { "ggml_internal_qsa_body_mask", ggml_cuda_internal_qsa_body_mask_supported, ggml_cuda_internal_qsa_body_mask },
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
