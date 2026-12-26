#pragma once
#include "ggml.h"
#include <functional>
#include <string>
#include <vector>
namespace sinq {
constexpr int schema_version=2;
struct candidate_spec {
    int strip_width=64;
    int iterations=16;
    double strength=1;
};
using weight_reader=std::function<void(int64_t,int64_t,float*)>;
using native_encoder=std::function<size_t(const float*,void*,int64_t,int64_t,const float*)>;
struct candidate_result {
    candidate_spec spec;
    std::vector<ggml_fp16_t> scales;
    bool encoded=false;
};
}
