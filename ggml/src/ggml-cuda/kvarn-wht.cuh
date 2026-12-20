#pragma once

#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "common-fastdiv.cuh"
#include "quantize-types.cuh"

void ggml_cuda_op_kvarn_wht(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
