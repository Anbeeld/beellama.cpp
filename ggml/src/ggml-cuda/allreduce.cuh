#pragma once

#include "common-context.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

#if defined(_WIN32) && defined(USE_CUDA_GRAPH) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
bool ggml_cuda_ar_graph_eligible(const ggml_cuda_ar_pipeline * pipeline, const ggml_tensor * lhs, const ggml_tensor * rhs);
bool ggml_cuda_ar_graph_prepare(ggml_cuda_ar_pipeline * pipeline, ggml_backend_t * backends);
void ggml_cuda_ar_graph_begin(ggml_cuda_ar_pipeline * pipeline, int rank, uint32_t n_reductions);
void ggml_cuda_ar_graph_reduce(ggml_cuda_ar_pipeline * pipeline, int rank, ggml_tensor * tensor, uint32_t remaining);
#endif
