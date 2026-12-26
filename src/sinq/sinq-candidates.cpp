#include "sinq-candidates.h"
#include "sinq-native-codec.h"
#include "sinq-numeric.h"
#include "sinq-parallel.h"
#include <algorithm>
#include <cmath>
#include <chrono>
namespace sinq {
using steady_clock = std::chrono::steady_clock;
static double elapsed(steady_clock::time_point begin) {
    return std::chrono::duration<double>(steady_clock::now()-begin).count();
}

std::vector<ggml_fp16_t> normalization_cache::compute(const candidate_spec & spec, llama_sinq_statistics & stats) {
    llama_sinq_options options;
    options.strip_width=spec.strip_width;
    options.iterations=spec.iterations;
    std::vector<ggml_fp16_t> ordinary;
    if (spec.strength==0) {
        const auto begin=steady_clock::now();
        options.strength=0;
        require(llama_sinq_compute_scales(source,type,rows,columns,options,threads,ordinary,stats),"Sinkhorn failed");
        derive_seconds+=elapsed(begin);
        return ordinary;
    }
    auto found=std::find_if(entries.begin(),entries.end(),[&](const entry & e) {
        return e.width==spec.strip_width && e.iterations==spec.iterations;
    });
    if (found==entries.end()) {
        const auto begin=steady_clock::now();
        entry fresh{spec.strip_width,spec.iterations,{},{}};
        options.strength=1.f;
        require(llama_sinq_compute_scales(source,type,rows,columns,options,threads,ordinary,
                fresh.statistics,&fresh.factors),"Sinkhorn failed");
        ++calls;
        normalize_seconds+=elapsed(begin);
        if (entries.size()==4) entries.erase(entries.begin());
        entries.push_back(std::move(fresh));
        found=entries.end()-1;
    } else {
        ++hits;
    }
    const auto begin=steady_clock::now();
    stats=found->statistics;
    require(llama_sinq_apply_strength(found->factors,float(spec.strength),ordinary,stats),"Sinkhorn strength failed");
    derive_seconds+=elapsed(begin);
    return ordinary;
}

search_result materialize_candidates(ggml_type codec,int64_t n,int64_t k,
        const float*importance,size_t limit,const weight_reader&read,const native_encoder&encode,
        const candidate_writer&emit,const scale_computer&compute,const search_options&options) {
    require(llama_sinq_supported_type(codec)&&n>=2&&k>0&&k%ggml_blck_size(codec)==0&&read&&encode&&emit&&compute,"invalid materialization codec/shape/callback");
    require(uint64_t(k)<=SIZE_MAX/1024&&uint64_t(n)<=SIZE_MAX/uint64_t(k)/4,"materialization shape overflow");
    require(options.threads>0&&options.max_candidates>0&&options.max_candidates<=1024&&!options.candidates.empty()&&options.candidates.size()<=options.max_candidates,"invalid candidate budget/threads");
    require(importance||!ggml_quantize_requires_imatrix(codec),"codec requires imatrix");
    for(int64_t j=0;importance&&j<k;++j)require(std::isfinite(importance[j])&&importance[j]>=0,"invalid importance");
    // Validate every complete specification before encoding anything.
    for(const auto&s:options.candidates) {
        require(llama_sinq_valid_strip_width(s.strip_width)&&k%s.strip_width==0&&(s.iterations==4||s.iterations==8||s.iterations==16)&&std::isfinite(s.strength)&&s.strength>=0&&s.strength<=1,"invalid candidate normalization");
    }
    // Retain each serialized diagonal, one optional transformed imatrix and two FP32 slabs.
    const size_t count=options.candidates.size();
    const size_t overhead=4096+count*sizeof(candidate_result);
    const size_t per_column=count*sizeof(ggml_fp16_t)+(importance?sizeof(float):0);
    require(size_t(k)<=(SIZE_MAX-overhead)/per_column,"candidate workspace overflow");
    const size_t fixed=overhead+size_t(k)*per_column;
    const size_t row_bytes=ggml_row_size(codec,k),per_row=size_t(k)*2*sizeof(float)+row_bytes;
    require(limit>fixed&&limit-fixed>=per_row,"workspace cannot fit one row");
    const int64_t slab=std::min<int64_t>(n,(limit-fixed)/per_row);
    const int threads=int(std::min<int64_t>(slab,options.threads));
    std::vector<float>w(size_t(slab)*k),pre(w.size()),im(importance?size_t(k):0);
    std::vector<uint8_t>packed(size_t(slab)*row_bytes);
    search_result result;
    result.candidates.reserve(count);
    result.workspace_bytes=fixed+size_t(slab)*per_row;
    result.effective_threads=threads;result.slab_rows=slab;
    // A bad final slab must fail before any candidate is emitted.
    for(int64_t first=0;first<n;first+=slab) {
        const auto rows=std::min(slab,n-first);read(first,rows,w.data());
        parallel_for(rows*k,threads,[&](int64_t begin,int64_t end){
            for(int64_t i=begin;i<end;++i)require(std::isfinite(w[i]),"nonfinite source weight");
        });
    }
    for(size_t index=0;index<options.candidates.size();++index) {
        candidate_result r;r.spec=options.candidates[index];
        r.scales=compute(r.spec);
        require(r.scales.size()==size_t(k),"normalization cardinality mismatch");
        // Always materialize every requested descriptor; equal payloads never erase provenance.
        if(importance)transform_importance(importance,im.data(),k,r.scales.data());
        for(int64_t first=0;first<n;first+=slab) {
            const auto rows=std::min(slab,n-first);read(first,rows,w.data());
            precondition_weights(w.data(),pre.data(),rows,k,r.scales.data(),threads);
            const size_t bytes=encode(pre.data(),packed.data(),first,rows,importance?im.data():nullptr);
            require(bytes==size_t(rows)*row_bytes&&ggml_validate_row_data(codec,packed.data(),bytes),"invalid native packed bytes");
            const auto emit_start=steady_clock::now();
            emit(index,r.scales,first,rows,packed.data(),bytes);
            result.emit_seconds+=elapsed(emit_start);
        }
        r.encoded=true;++result.encode_count;result.candidates.push_back(std::move(r));
    }
    return result;
}
}
