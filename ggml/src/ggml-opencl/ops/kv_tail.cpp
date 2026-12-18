#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_kv_tail(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "kv_tail.cl.h"
    };
#else
    const std::string kernel_src = read_file("kv_tail.cl");
#endif
    cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), backend_ctx->kernel_compile_opts);
    CL_CHECK((backend_ctx->kv_tail.get_rows = clCreateKernel(prog, "kernel_kv_get_rows", &err), err));
    CL_CHECK((backend_ctx->kv_tail.set_rows = clCreateKernel(prog, "kernel_kv_set_rows", &err), err));
    CL_CHECK((backend_ctx->kv_tail.out_prod = clCreateKernel(prog, "kernel_kv_out_prod", &err), err));
    CL_CHECK((backend_ctx->kv_tail.dequant_copy = clCreateKernel(prog, "kernel_kv_dequant_copy", &err), err));
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_CONT(".");
}

enum ggml_cl_kv_type {
    GGML_CL_KV_F32 = 0,
    GGML_CL_KV_F16 = 1,
    GGML_CL_KV_BF16 = 2,
    GGML_CL_KV_Q8_0 = 3,
    GGML_CL_KV_Q4_0 = 4,
    GGML_CL_KV_Q4_1 = 5,
    GGML_CL_KV_IQ4_NL = 6,
    GGML_CL_KV_Q5_0 = 7,
    GGML_CL_KV_Q5_1 = 8,
    GGML_CL_KV_Q6_0 = 9,
    GGML_CL_KV_Q6_1 = 10,
    GGML_CL_KV_Q3_0 = 11,
    GGML_CL_KV_Q3_1 = 12,
    GGML_CL_KV_Q2_0S = 13,
    GGML_CL_KV_Q2_1 = 14,
};

static int ggml_cl_kv_type_id(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:    return GGML_CL_KV_F32;
        case GGML_TYPE_F16:    return GGML_CL_KV_F16;
        case GGML_TYPE_BF16:   return GGML_CL_KV_BF16;
        case GGML_TYPE_Q8_0:   return GGML_CL_KV_Q8_0;
        case GGML_TYPE_Q4_0:   return GGML_CL_KV_Q4_0;
        case GGML_TYPE_Q4_1:   return GGML_CL_KV_Q4_1;
        case GGML_TYPE_IQ4_NL: return GGML_CL_KV_IQ4_NL;
        case GGML_TYPE_Q5_0:   return GGML_CL_KV_Q5_0;
        case GGML_TYPE_Q5_1:   return GGML_CL_KV_Q5_1;
        case GGML_TYPE_Q6_0:   return GGML_CL_KV_Q6_0;
        case GGML_TYPE_Q6_1:   return GGML_CL_KV_Q6_1;
        case GGML_TYPE_Q3_0:   return GGML_CL_KV_Q3_0;
        case GGML_TYPE_Q3_1:   return GGML_CL_KV_Q3_1;
        case GGML_TYPE_Q2_0S:  return GGML_CL_KV_Q2_0S;
        case GGML_TYPE_Q2_1:   return GGML_CL_KV_Q2_1;
        default:               return -1;
    }
}

bool ggml_cl_is_standard_cache_quant(enum ggml_type type) {
    const int id = ggml_cl_kv_type_id(type);
    return id >= GGML_CL_KV_Q8_0;
}

struct ggml_cl_kv_storage {
    cl_mem raw = nullptr;
    cl_mem q = nullptr;
    cl_mem qh = nullptr;
    cl_mem d = nullptr;
    cl_mem m = nullptr;
    cl_ulong raw_offset = 0;
    cl_int layout = 0;
};

static ggml_cl_kv_storage ggml_cl_get_kv_storage(const ggml_tensor * tensor) {
    GGML_ASSERT(tensor != nullptr && tensor->extra != nullptr && tensor->buffer != nullptr);
    auto * buffer_ctx = (ggml_backend_opencl_buffer_context *) tensor->buffer->context;
    const ggml_tensor * owner = tensor->view_src != nullptr ? tensor->view_src : tensor;
    const bool split = buffer_ctx != nullptr && buffer_ctx->split_quant_tensors.count(owner) != 0;
    ggml_cl_kv_storage storage;

    if (!split) {
        auto * extra = (ggml_tensor_extra_cl *) tensor->extra;
        storage.raw = extra->data_device;
        storage.q = storage.qh = storage.d = storage.m = storage.raw;
        storage.raw_offset = extra->offset + tensor->view_offs;
        return storage;
    }

    GGML_ASSERT(tensor->view_offs % ggml_type_size(owner->type) == 0);
    storage.layout = 1;
    storage.raw_offset = tensor->view_offs;
    switch (owner->type) {
        case GGML_TYPE_Q4_0: {
            auto * extra = (ggml_tensor_extra_cl_q4_0 *) owner->extra;
            storage.q = extra->q; storage.d = extra->d;
        } break;
        case GGML_TYPE_Q4_1: {
            auto * extra = (ggml_tensor_extra_cl_q4_1 *) owner->extra;
            storage.q = extra->q; storage.d = extra->d; storage.m = extra->m;
        } break;
        case GGML_TYPE_Q5_0: {
            auto * extra = (ggml_tensor_extra_cl_q5_0 *) owner->extra;
            storage.q = extra->qs; storage.qh = extra->qh; storage.d = extra->d;
        } break;
        case GGML_TYPE_Q5_1: {
            auto * extra = (ggml_tensor_extra_cl_q5_1 *) owner->extra;
            storage.q = extra->qs; storage.qh = extra->qh; storage.d = extra->d; storage.m = extra->m;
        } break;
        case GGML_TYPE_Q8_0: {
            auto * extra = (ggml_tensor_extra_cl_q8_0 *) owner->extra;
            storage.q = extra->q; storage.d = extra->d;
        } break;
        case GGML_TYPE_IQ4_NL: {
            auto * extra = (ggml_tensor_extra_cl_iq4_nl *) owner->extra;
            storage.q = extra->q; storage.d = extra->d;
        } break;
        default:
            GGML_ABORT("unsupported split OpenCL tail type %s", ggml_type_name(owner->type));
    }
    // OpenCL requires every cl_mem kernel argument to name a valid object even
    // when that branch does not consume it.
    storage.raw = storage.q;
    if (storage.qh == nullptr) storage.qh = storage.q;
    if (storage.d == nullptr) storage.d = storage.q;
    if (storage.m == nullptr) storage.m = storage.d;
    return storage;
}

bool ggml_cl_standard_quant_layout_supported(const ggml_tensor * tensor) {
    if (tensor == nullptr || !ggml_cl_is_standard_cache_quant(tensor->type) || tensor->buffer == nullptr ||
        tensor->buffer->iface.set_tensor != ggml_backend_opencl_buffer_set_tensor) {
        return true;
    }
    auto * ctx = (ggml_backend_opencl_buffer_context *) tensor->buffer->context;
    if (ctx == nullptr) {
        return true;
    }
    const ggml_tensor * owner = tensor->view_src != nullptr ? tensor->view_src : tensor;
    return ctx->transformed_quant_tensors.count(owner) == 0;
}

bool ggml_cl_set_rows_shapes_supported(
        const struct ggml_tensor * dst,
        const struct ggml_tensor * src,
        const struct ggml_tensor * indices) {
    return dst != nullptr && src != nullptr && indices != nullptr &&
           dst->ne[0] == src->ne[0] && dst->ne[2] == src->ne[2] && dst->ne[3] == src->ne[3] &&
           src->ne[1] == indices->ne[0] && indices->ne[1] > 0 && indices->ne[2] > 0 && indices->ne[3] == 1 &&
           src->ne[2] % indices->ne[1] == 0 && src->ne[3] % indices->ne[2] == 0 &&
           src->ne[0] % ggml_blck_size(dst->type) == 0 &&
           ggml_is_contiguous_rows(dst) && ggml_is_contiguous_rows(src);
}

bool ggml_cl_get_rows_kv(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb,  dst,  nb);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int src_type = ggml_cl_kv_type_id(src0->type);
    const int dst_type = ggml_cl_kv_type_id(dst->type);
    if (!ggml_cl_is_standard_cache_quant(src0->type) && src0->type != GGML_TYPE_BF16 &&
        dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) {
        return false;
    }

    GGML_ASSERT(src_type >= 0 && dst_type >= GGML_CL_KV_F32 && dst_type <= GGML_CL_KV_BF16);
    const ggml_cl_kv_storage storage = ggml_cl_get_kv_storage(src0);
    cl_kernel kernel = backend_ctx->kv_tail.get_rows;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &storage.raw));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &storage.q));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &storage.qh));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &storage.d));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &storage.m));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &storage.raw_offset));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(cl_ulong), &nb3));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &src_type));
    CL_CHECK(clSetKernelArg(kernel, 24, sizeof(int),      &dst_type));
    CL_CHECK(clSetKernelArg(kernel, 25, sizeof(cl_int),   &storage.layout));

    int nth = 1;
    const int max_workgroup_size = backend_ctx->get_kernel_workgroup_size(kernel);
    while (nth < ne00 && 2*nth <= max_workgroup_size) nth *= 2;
    size_t global_work_size[] = {(size_t) ne10*nth, (size_t) ne11, (size_t) ne12};
    size_t local_work_size[] = {(size_t) nth, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static void ggml_cl_set_rows_kv_one(ggml_backend_t backend, const ggml_tensor * src0,
                                    const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0 && src0->extra && src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1 && src1->extra && (src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32));
    GGML_ASSERT(dst && dst->extra);
    GGML_ASSERT(!ggml_cl_is_standard_cache_quant(dst->type) || dst->ne[0] % 32 == 0);

    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    auto * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    auto * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    const ggml_cl_kv_storage storage = ggml_cl_get_kv_storage(dst);
    cl_kernel kernel = backend_ctx->kv_tail.set_rows;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const int ne01 = src0->ne[1];
    const cl_ulong nb01 = src0->nb[1];
    const cl_ulong nb02 = src0->nb[2];
    const cl_ulong nb03 = src0->nb[3];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];
    const cl_ulong nb10 = src1->nb[0];
    const cl_ulong nb11 = src1->nb[1];
    const cl_ulong nb12 = src1->nb[2];
    const int dne0 = dst->ne[0];
    const int nblk = (dne0 + 31)/32;
    const int dne1 = dst->ne[1];
    const int dne2 = dst->ne[2];
    const cl_ulong dnb1 = dst->nb[1];
    const cl_ulong dnb2 = dst->nb[2];
    const cl_ulong dnb3 = dst->nb[3];
    const int index_i64 = src1->type == GGML_TYPE_I64;
    const int dst_type = ggml_cl_kv_type_id(dst->type);
    GGML_ASSERT(dst_type >= 0);

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &storage.raw));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &storage.q));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &storage.qh));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),   &storage.d));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),   &storage.m));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &storage.raw_offset));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &dne0));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &nblk));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &dne1));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &dne2));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(cl_ulong), &dnb1));
    CL_CHECK(clSetKernelArg(kernel, 24, sizeof(cl_ulong), &dnb2));
    CL_CHECK(clSetKernelArg(kernel, 25, sizeof(cl_ulong), &dnb3));
    CL_CHECK(clSetKernelArg(kernel, 26, sizeof(int),      &index_i64));
    CL_CHECK(clSetKernelArg(kernel, 27, sizeof(int),      &dst_type));
    CL_CHECK(clSetKernelArg(kernel, 28, sizeof(cl_int),   &storage.layout));

    size_t global_work_size[] = {(size_t) nblk, (size_t) src0->ne[1],
                                 (size_t) src0->ne[2]*src0->ne[3]};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, nullptr, dst);
}

bool ggml_cl_set_rows_kv(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);
    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    if (dst->src[3] != nullptr) {
        GGML_ASSERT(dst->src[2] != nullptr && dst->src[4] != nullptr);
        ggml_cl_set_rows_kv_one(backend, src0, src1, dst->src[2]);
        const ggml_tensor * shadow_indices = dst->src[4];
        for (int64_t level = 0; level < shadow_indices->ne[1]; ++level) {
            ggml_tensor level_indices = *shadow_indices;
            level_indices.ne[1] = level_indices.ne[2] = level_indices.ne[3] = 1;
            level_indices.data = (char *) shadow_indices->data + level*shadow_indices->nb[1];
            level_indices.view_offs += level*shadow_indices->nb[1];
            ggml_cl_set_rows_kv_one(backend, src0, &level_indices, dst->src[3]);
        }
        return true;
    }

    if (ggml_cl_is_standard_cache_quant(dst->type) || dst->type == GGML_TYPE_BF16) {
        ggml_cl_set_rows_kv_one(backend, src0, src1, dst);
        return true;
    }

    return false;
}

void ggml_cl_out_prod(ggml_backend_t backend, const ggml_tensor * src0,
                             const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0 && src1 && dst && src0->extra && src1->extra && dst->extra);
    GGML_ASSERT(ggml_cl_is_standard_cache_quant(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    auto * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    auto * extrad = (ggml_tensor_extra_cl *) dst->extra;
    const ggml_cl_kv_storage storage = ggml_cl_get_kv_storage(src0);
    cl_kernel kernel = backend_ctx->kv_tail.out_prod;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const cl_ulong nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    const int ne10 = src1->ne[0];
    const cl_ulong nb10 = src1->nb[0], nb11 = src1->nb[1], nb12 = src1->nb[2], nb13 = src1->nb[3];
    const int ne22 = dst->ne[2], ne23 = dst->ne[3];
    const cl_ulong nb20 = dst->nb[0], nb21 = dst->nb[1], nb22 = dst->nb[2], nb23 = dst->nb[3];
    const int src_type = ggml_cl_kv_type_id(src0->type);

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &storage.raw));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &storage.q));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &storage.qh));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &storage.d));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &storage.m));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &storage.raw_offset));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne03));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &ne22));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &ne23));
    CL_CHECK(clSetKernelArg(kernel, 24, sizeof(cl_ulong), &nb20));
    CL_CHECK(clSetKernelArg(kernel, 25, sizeof(cl_ulong), &nb21));
    CL_CHECK(clSetKernelArg(kernel, 26, sizeof(cl_ulong), &nb22));
    CL_CHECK(clSetKernelArg(kernel, 27, sizeof(cl_ulong), &nb23));
    CL_CHECK(clSetKernelArg(kernel, 28, sizeof(int),      &src_type));
    CL_CHECK(clSetKernelArg(kernel, 29, sizeof(cl_int),   &storage.layout));

    size_t global_work_size[] = {(size_t) dst->ne[0], (size_t) dst->ne[1],
                                 (size_t) dst->ne[2]*dst->ne[3]};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, nullptr, dst);
}

void ggml_cl_dequant_copy_kv(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * dst) {
    const ggml_type src0t = src0->type;
    const ggml_type src1t = dst->type;
    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    auto * extra1 = (ggml_tensor_extra_cl *) dst->extra;
    GGML_ASSERT(src1t == GGML_TYPE_F32 || src1t == GGML_TYPE_F16 || src1t == GGML_TYPE_BF16);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));
    const ggml_cl_kv_storage storage = ggml_cl_get_kv_storage(src0);
    cl_kernel kv_kernel = backend_ctx->kv_tail.dequant_copy;
    const cl_ulong offset1_kv = extra1->offset + dst->view_offs;
    const cl_ulong ne_kv = ggml_nelements(src0);
    const int src_type_kv = ggml_cl_kv_type_id(src0t);
    const int dst_type_kv = ggml_cl_kv_type_id(src1t);
    CL_CHECK(clSetKernelArg(kv_kernel,  0, sizeof(cl_mem),   &storage.raw));
    CL_CHECK(clSetKernelArg(kv_kernel,  1, sizeof(cl_mem),   &storage.q));
    CL_CHECK(clSetKernelArg(kv_kernel,  2, sizeof(cl_mem),   &storage.qh));
    CL_CHECK(clSetKernelArg(kv_kernel,  3, sizeof(cl_mem),   &storage.d));
    CL_CHECK(clSetKernelArg(kv_kernel,  4, sizeof(cl_mem),   &storage.m));
    CL_CHECK(clSetKernelArg(kv_kernel,  5, sizeof(cl_ulong), &storage.raw_offset));
    CL_CHECK(clSetKernelArg(kv_kernel,  6, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kv_kernel,  7, sizeof(cl_ulong), &offset1_kv));
    CL_CHECK(clSetKernelArg(kv_kernel,  8, sizeof(cl_ulong), &ne_kv));
    CL_CHECK(clSetKernelArg(kv_kernel,  9, sizeof(int),      &src_type_kv));
    CL_CHECK(clSetKernelArg(kv_kernel, 10, sizeof(int),      &dst_type_kv));
    CL_CHECK(clSetKernelArg(kv_kernel, 11, sizeof(cl_int),   &storage.layout));
    size_t local = (size_t) MIN(64, backend_ctx->get_kernel_workgroup_size(kv_kernel));
    size_t global = (size_t) CEIL_DIV(ne_kv, local)*local;
    backend_ctx->enqueue_ndrange_kernel(kv_kernel, 1, &global, &local, dst);
}
