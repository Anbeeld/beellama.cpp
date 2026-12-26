#pragma once
#include "../llama-sinq.h"
#include "sinq-types.h"
#include <algorithm>
#include <thread>
namespace sinq {
struct search_options {
    int threads=int(std::max(1u,std::thread::hardware_concurrency()));
    std::vector<candidate_spec> candidates;
    size_t max_candidates=128;
};
struct search_result {
    std::vector<candidate_result> candidates;
    size_t encode_count=0,workspace_bytes=0;
    int effective_threads=1;
    int64_t slab_rows=0;
    double emit_seconds=0;
};
using candidate_writer=std::function<void(size_t,const std::vector<ggml_fp16_t>&,int64_t,int64_t,const uint8_t*,size_t)>;
// One cache per immutable source. Strength is applied to unrounded FP32 factors.
class normalization_cache {
    struct entry {
        int width, iterations;
        std::vector<float> factors;
        llama_sinq_statistics statistics;
    };
    std::vector<entry> entries;
    const void * source;
    ggml_type type;
    int64_t rows, columns;
    int threads;
public:
    size_t calls=0, hits=0;
    double normalize_seconds=0, derive_seconds=0;
    normalization_cache(const void * source, ggml_type type, int64_t rows, int64_t columns, int threads)
        : source(source), type(type), rows(rows), columns(columns), threads(threads) {}
    std::vector<ggml_fp16_t> compute(const candidate_spec &, llama_sinq_statistics &);
};
using scale_computer=std::function<std::vector<ggml_fp16_t>(const candidate_spec&)>;
search_result materialize_candidates(ggml_type,int64_t,int64_t,
    const float*,size_t,
    const weight_reader&,const native_encoder&,const candidate_writer&,const scale_computer&,const search_options&);
}
