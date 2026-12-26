#include "sinq/sinq-candidates.h"
#include "sinq/sinq-native-codec.h"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <cmath>
#include <limits>
static void check(bool x,const char*s){if(!x)throw std::runtime_error(s);}

int main()try {
    auto*ctx=ggml_init({1024,nullptr,true});ggml_free(ctx);
    {
        const ggml_fp16_t u[] = {ggml_fp32_to_fp16(.5f), ggml_fp32_to_fp16(2.f)};
        const float weights[] = {1.f, 4.f, -2.f, 8.f}, importance[] = {3.f, 5.f};
        float conditioned[4], transformed[2];
        sinq::precondition_weights(weights, conditioned, 2, 2, u, 2);
        sinq::transform_importance(importance, transformed, 2, u);
        check(conditioned[0]==2.f && conditioned[1]==2.f && conditioned[2]==-4.f && conditioned[3]==4.f, "serialized weight transform");
        check(transformed[0]==.75f && transformed[1]==20.f, "serialized importance transform");
        const float invalid[] = {-1.f, 0.f};
        bool rejected=false;try{sinq::transform_importance(invalid, transformed, 2, u);}catch(...){rejected=true;}
        check(rejected, "negative importance rejected");
    }
    constexpr int n=3,k=512;
    constexpr auto codec=GGML_TYPE_Q5_0;
    const size_t row_bytes=ggml_row_size(codec,k);
    std::vector<float>w(n*k),importance(k,1.f);
    for(int i=0;i<n*k;++i)w[i]=float(sin(i*.17)*(1+i%7));
    auto read=[&](int64_t first,int64_t rows,float*out){std::copy_n(w.data()+first*k,rows*k,out);};
    auto encode=[&](const float*in,void*out,int64_t,int64_t rows,const float*im){
        return ggml_quantize_chunk(codec,in,out,0,rows,k,im);
    };
    sinq::search_options opt;opt.threads=1;
    for(int width:{4,8,16,32,64,128,256,512})for(int it:{4,8,16})for(double strength:{0.,.5,1.})
        opt.candidates.push_back({width,it,strength});
    // A hit on the oldest key must not promote it. The fifth insertion evicts it.
    const sinq::candidate_spec first={4,4,.375};
    opt.candidates.insert(opt.candidates.end(),{first,{8,4,.5},{16,4,.5},{32,4,.5},first,
                                                {64,4,0.},{64,4,.5},first,first});
    sinq::normalization_cache cache(w.data(),GGML_TYPE_F32,n,k,1);
    auto compute=[&](const sinq::candidate_spec & spec) {
        llama_sinq_statistics stats;
        return cache.compute(spec,stats);
    };
    const size_t limit=4096+opt.candidates.size()*(sizeof(sinq::candidate_result)+k*sizeof(ggml_fp16_t))
                       +k*sizeof(float)+2*k*sizeof(float)+row_bytes;
    size_t emissions=0;
    std::vector<ggml_fp16_t> direct;
    std::vector<float>pre(k),im(k);
    std::vector<uint8_t>expected(row_bytes);
    auto emit=[&](size_t id,const std::vector<ggml_fp16_t>&u,int64_t row,int64_t rows,const uint8_t*p,size_t bytes){
        check(id==emissions/n&&row==int64_t(emissions%n)&&rows==1,"candidate and slab order");
        if(row==0) {
            const auto & spec=opt.candidates[id];
            llama_sinq_options o;
            o.strip_width=spec.strip_width;o.iterations=spec.iterations;o.strength=float(spec.strength);
            llama_sinq_statistics stats;
            check(llama_sinq_compute_scales(w.data(),GGML_TYPE_F32,n,k,o,1,direct,stats),"direct normalization");
            if(spec.strength==0)check(u==std::vector<ggml_fp16_t>(k,ggml_fp32_to_fp16(1.f)),"zero strength identity");
            sinq::transform_importance(importance.data(),im.data(),k,direct.data());
        }
        check(u==direct,"cached F16 scale parity");
        sinq::precondition_weights(w.data()+row*k,pre.data(),1,k,direct.data(),1);
        check(encode(pre.data(),expected.data(),row,1,im.data())==bytes&&bytes==row_bytes,"reference size");
        check(std::equal(p,p+bytes,expected.begin()),"cached native payload parity");
        ++emissions;
    };
    auto result=sinq::materialize_candidates(codec,n,k,importance.data(),limit,read,encode,emit,compute,opt);
    check(result.workspace_bytes==limit&&result.slab_rows==1,"one-row budget");
    check(result.encode_count==81&&result.candidates.size()==81&&emissions==81*n,"full grid and repeated tuples");
    check(cache.calls==24+6&&cache.hits==24+2,"FIFO eviction, zero bypass and repeated hits");

    size_t reads=0,computes=0,encodes=0;
    auto count_read=[&](int64_t first,int64_t rows,float*out){++reads;read(first,rows,out);};
    auto count_compute=[&](const sinq::candidate_spec&s){++computes;return compute(s);};
    auto count_encode=[&](const float*in,void*out,int64_t first,int64_t rows,const float*imatrix){
        ++encodes;return encode(in,out,first,rows,imatrix);
    };
    auto rejects=[&](ggml_type type,int columns,const float*weights,size_t budget,size_t expected_reads){
        reads=emissions=0;
        bool rejected=false;
        try {
            sinq::materialize_candidates(type,n,columns,weights,budget,count_read,count_encode,emit,count_compute,opt);
        } catch(const std::runtime_error&){rejected=true;}
        check(rejected&&reads==expected_reads&&!computes&&!encodes&&!emissions,"validation before candidate work");
    };
    rejects(codec,k,importance.data(),limit-1,0);
    rejects(codec,k-1,nullptr,limit,0);
    rejects(GGML_TYPE_IQ2_XXS,k,nullptr,limit,0);
    for(float bad:{std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        importance.back()=bad;
        rejects(codec,k,importance.data(),limit,0);
        importance.back()=1.f;
        w.back()=bad;
        rejects(codec,k,importance.data(),limit,n);
    }
    ggml_quantize_free();puts("test-sinq-candidates: PASS");return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}
