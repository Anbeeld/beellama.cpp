#include "arg.h"
#include "perplexity-full.h"
#include "common.h"
#include "fit.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <future>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

struct results_perplexity {
    std::vector<llama_token> tokens;
    double                   ppl_value;
    std::vector<float>       logits;
    std::vector<float>       probs;
};

struct results_log_softmax {
    double log_softmax;
    float  logit;
    float  prob;
};

static std::vector<float> softmax(const std::vector<float>& logits) {
    std::vector<float> probs(logits.size());
    float max_logit = logits[0];
    for (float v : logits) {
        max_logit = std::max(max_logit, v);
    }
    double sum_exp = 0.0;
    for (size_t i = 0; i < logits.size(); i++) {
        // Subtract the maximum logit value from the current logit value for numerical stability
        const float logit = logits[i] - max_logit;
        const float exp_logit = expf(logit);
        sum_exp += exp_logit;
        probs[i] = exp_logit;
    }
    for (size_t i = 0; i < probs.size(); i++) {
        probs[i] /= sum_exp;
    }
    return probs;
}

static results_log_softmax log_softmax(int n_vocab, const float * logits, int tok) {
    float max_logit = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        max_logit = std::max(max_logit, logits[i]);
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += expf(logits[i] - max_logit);
    }
    return {logits[tok] - max_logit - log(sum_exp), logits[tok], expf(logits[tok] - max_logit) / (float) sum_exp};
}

static int ppl_max_logits_rows(int n_vocab, const common_params & params) {
    constexpr size_t max_logits_bytes = size_t(512) << 20;
    const size_t row_bytes = std::max<size_t>(1, size_t(n_vocab) * sizeof(float));
    const int by_mem = (int) std::max<size_t>(1, max_logits_bytes / row_bytes);
    const int by_ub  = params.n_ubatch > 0 ? params.n_ubatch : params.n_batch;
    return std::max(1, std::min(by_mem, by_ub));
}

static inline int nearest_int(float fval) {
    //assert(fval <= 4194303.f);
    float val = fval + 12582912.f;
    int i; memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

static double log_softmax(int n_vocab, const float * logits, uint16_t * log_prob, int tok) {
    float max_logit = logits[0];
    float min_logit = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        max_logit = std::max(max_logit, logits[i]);
        min_logit = std::min(min_logit, logits[i]);
    }
    min_logit = std::max(min_logit, max_logit - 16);
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += expf(logits[i] - max_logit);
    }
    const float log_sum_exp = log(sum_exp);
    const float min_log_prob = min_logit - max_logit - log_sum_exp;
    const float scale = (max_logit - min_logit)/65535.f;
    float * d = (float *)log_prob;
    d[0] = scale;
    d[1] = min_log_prob;
    log_prob += 4;
    if (scale) {
        const float inv_scale = 1/scale;
        for (int i = 0; i < n_vocab; ++i) {
            log_prob[i] = logits[i] > min_logit ? nearest_int(inv_scale*(logits[i] - min_logit)) : 0;
        }
    } else {
        std::memset(log_prob, 0, n_vocab*sizeof(uint16_t));
    }
    return max_logit + log_sum_exp - logits[tok];
}

static void process_logits(
    int n_vocab, const float * logits, const int * tokens, int n_token, std::vector<std::thread> & workers,
    double & nll, double & nll2, float * logit_history, float * prob_history
) {
    std::mutex mutex;
    int counter = 0;
    auto compute = [&mutex, &counter, &nll, &nll2, logit_history, prob_history, n_vocab, logits, tokens, n_token] () {
        double local_nll  = 0;
        double local_nll2 = 0;
        while (true) {
            std::unique_lock<std::mutex> lock(mutex);
            int i = counter++;
            if (i >= n_token) {
                nll += local_nll; nll2 += local_nll2;
                break;
            }
            lock.unlock();
            const results_log_softmax results = log_softmax(n_vocab, logits + size_t(i)*n_vocab, tokens[i+1]);
            const double v = -results.log_softmax;
            local_nll += v;
            local_nll2 += v*v;

            logit_history[i] = results.logit;
            prob_history[i]  = results.prob;
        }
    };
    for (auto & w : workers) {
        w = std::thread(compute);
    }
    compute();
    for (auto & w : workers) {
        w.join();
    }
}

// Full-reference numeric helpers have external linkage for deterministic no-model tests.
bool perplexity_full_compare_batch(int n_vocab, const float * logits, const uint16_t * encoded,
                                  const int * targets, int count, int threads, std::array<double,4> * metrics);
bool perplexity_full_nll_batch(int n_vocab, const float * logits, const int * targets,
                              int count, int threads, double * nll);
int perplexity_full_top1(int n_vocab, const float * logits);
int perplexity_full_top1(int n_vocab, const float * logits) {
    return int(std::max_element(logits, logits + n_vocab) - logits);
}
double perplexity_full_encode(int n_vocab, const float * logits, uint16_t * encoded, int target);
std::array<double, 4> perplexity_full_compare(int n_vocab, const float * logits, const uint16_t * encoded, int target);

double perplexity_full_encode(int n_vocab, const float * logits, uint16_t * encoded, int target) {
    const auto bounds = std::minmax_element(logits, logits + n_vocab);
    const double minimum = *bounds.first;
    const double maximum = *bounds.second;
    double sum = 0;
    for (int i = 0; i < n_vocab; ++i) {
        sum += std::exp(double(logits[i]) - maximum);
    }
    const double log_sum = std::log(sum);
    const float metadata[] = {float((maximum - minimum) / 65535.0), float(minimum - maximum - log_sum)};
    std::memcpy(encoded, metadata, sizeof(metadata));
    for (int i = 0; i < n_vocab; ++i) {
        const double code = maximum == minimum ? 0 :
            std::round((double(logits[i]) - minimum) * 65535.0 / (maximum - minimum));
        encoded[i + 4] = uint16_t(std::max(0.0, std::min(65535.0, code)));
    }
    // The even-vocabulary padding word is part of the existing compact row layout.
    if (n_vocab % 2) {
        encoded[n_vocab + 4] = 0;
    }
    return maximum - double(logits[target]) + log_sum;
}

std::array<double, 4> perplexity_full_compare(int n_vocab, const float * logits, const uint16_t * encoded, int target) {
    float metadata[2];
    std::memcpy(metadata, encoded, sizeof(metadata));
    const double scale = metadata[0];
    encoded += 4;
    const int candidate_top = perplexity_full_top1(n_vocab, logits);
    const int base_top = scale == 0 ? 0 : int(std::max_element(encoded, encoded + n_vocab) - encoded);
    const double maximum = logits[candidate_top];
    // Normalize the reconstructed reference too: quantization changes its total probability mass.
    const double base_max = scale * encoded[base_top];
    double candidate_sum = 0;
    double base_sum = 0;
    for (int i = 0; i < n_vocab; ++i) {
        candidate_sum += std::exp(double(logits[i]) - maximum);
        base_sum += std::exp(scale * encoded[i] - base_max);
    }
    const double candidate_log_sum = std::log(candidate_sum);
    const double base_log_sum = std::log(base_sum);
    double kld = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const double log_p = scale * encoded[i] - base_max - base_log_sum;
        const double log_q = double(logits[i]) - maximum - candidate_log_sum;
        kld += std::exp(log_p) * (log_p - log_q);
    }
    // The stored minimum cancels during normalization and is validated by the caller.
    return {{kld, base_max - scale * encoded[target] + base_log_sum,
        maximum - double(logits[target]) + candidate_log_sum, candidate_top == base_top ? 1.0 : 0.0}};
}

bool perplexity_full_compare_batch(int n_vocab, const float * logits, const uint16_t * encoded,
                                  const int * targets, int count, int threads, std::array<double,4> * metrics) {
    if (n_vocab <= 0 || count <= 0 || threads <= 0 || !logits || !encoded || !targets || !metrics) { return false; }
    const size_t row_words = 2*((size_t(n_vocab)+1)/2)+4;
    std::atomic<int> next{0};
    std::atomic<bool> valid{true};
    auto compute = [&]() {
        for (int row = next++; row < count; row = next++) {
            const float * values = logits+size_t(row)*n_vocab;
            bool finite = targets[row] >= 0 && targets[row] < n_vocab;
            for (int j = 0; j < n_vocab; ++j) { finite = std::isfinite(values[j]) && finite; }
            if (!finite) { valid = false; continue; }
            metrics[row] = perplexity_full_compare(n_vocab,values,encoded+size_t(row)*row_words,targets[row]);
        }
    };
    std::vector<std::thread> pool;
    try {
        for (int i = 1; i < std::min(threads,count); ++i) { pool.emplace_back(compute); }
        compute();
    } catch (...) {
        for (auto & worker : pool) { worker.join(); }
        throw;
    }
    for (auto & worker : pool) { worker.join(); }
    return valid.load();
}

bool perplexity_full_nll_batch(int n_vocab, const float * logits, const int * targets,
                              int count, int threads, double * nll) {
    if (n_vocab <= 0 || count <= 0 || threads <= 0 || !logits || !targets || !nll) { return false; }
    std::atomic<int> next{0};
    std::atomic<bool> valid{true};
    auto compute = [&]() {
        for (int row = next++; row < count; row = next++) {
            const float * values = logits + size_t(row)*n_vocab;
            if (targets[row] < 0 || targets[row] >= n_vocab) { valid = false; continue; }
            double maximum = -std::numeric_limits<double>::infinity();
            bool finite = true;
            for (int j = 0; j < n_vocab; ++j) {
                if (!std::isfinite(values[j])) { finite = false; break; }
                maximum = std::max(maximum, double(values[j]));
            }
            if (!finite) { valid = false; continue; }
            // Match full-reference encode's double arithmetic and vocabulary
            // reduction order, without encoding rows destined for a null sink.
            double sum = 0;
            for (int j = 0; j < n_vocab; ++j) { sum += std::exp(double(values[j]) - maximum); }
            nll[row] = maximum - double(values[targets[row]]) + std::log(sum);
        }
    };
    std::vector<std::thread> pool;
    try {
        for (int i = 1; i < std::min(threads, count); ++i) { pool.emplace_back(compute); }
        compute();
    } catch (...) {
        for (auto & worker : pool) { worker.join(); }
        throw;
    }
    for (auto & worker : pool) { worker.join(); }
    return valid.load();
}

static bool process_logits(std::ostream& out, int n_vocab, const float * logits, const int * tokens, int n_token,
        std::vector<std::thread> & workers, std::vector<uint16_t> & log_probs, double & nll, double & nll2,
        double * full_nll = nullptr) {
    std::mutex mutex;
    const int nv = 2*((n_vocab + 1)/2) + 4;
    int counter = 0;
    auto compute = [&mutex, &counter, &log_probs, &nll, &nll2, n_vocab, logits, tokens, n_token, nv, full_nll] () {
        double local_nll  = 0;
        double local_nll2 = 0;
        while (true) {
            std::unique_lock<std::mutex> lock(mutex);
            int i = counter++;
            if (i >= n_token) {
                nll += local_nll; nll2 += local_nll2;
                break;
            }
            lock.unlock();
            const double v = full_nll
                ? perplexity_full_encode(n_vocab, logits + size_t(i)*n_vocab, log_probs.data() + (size_t)i*nv, tokens[i+1])
                : log_softmax(n_vocab, logits + size_t(i)*n_vocab, log_probs.data() + (size_t)i*nv, tokens[i+1]);
            if (full_nll) {
                full_nll[i] = v;
            }
            local_nll += v;
            local_nll2 += v*v;
        }
    };
    for (auto & w : workers) {
        w = std::thread(compute);
    }
    compute();
    for (auto & w : workers) {
        w.join();
    }
    const size_t total = (size_t)n_token * nv * sizeof(uint16_t);
    const char * ptr = (const char *)log_probs.data();
    const size_t chunk = size_t(1) << 20;
    size_t written = 0;

    while (written < total) {
        const std::streamsize to_write = (std::streamsize) std::min(chunk, total - written);
        out.write(ptr + written, to_write);
        if (!out.good()) {
            LOG_ERR("%s: write failed at %zu/%zu bytes\n", __func__, written, total);
            return false;
        }
        written += (size_t) to_write;
    }

    return true;
}

struct kl_divergence_result {
    double sum_nll          = 0.0;
    double sum_nll2         = 0.0;
    double sum_nll_base     = 0.0;
    double sum_nll_base2    = 0.0;
    double sum_nll_nll_base = 0.0;
    double sum_kld          = 0.0;
    double sum_kld2         = 0.0;
    double sum_p_diff       = 0.0;
    double sum_p_diff2      = 0.0;
    double sum_p_diff4      = 0.0;
    float  max_p_diff       = 0.0f;
    size_t n_same_top       = 0.0;
    size_t count            = 0.0;
};

static std::pair<double, float> log_softmax(int n_vocab, const float * logits, const uint16_t * base_log_prob, int tok, kl_divergence_result & kld) {
    float max_logit = logits[0];
    int imax = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            imax = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += expf(logits[i] - max_logit);
    }
    const float log_sum_exp = log(sum_exp);
    const float * d = (const float *)base_log_prob;
    const float scale = d[0];
    const float min_log_prob = d[1];
    base_log_prob += 4;

    const float nll = max_logit + log_sum_exp - logits[tok];
    kld.sum_nll  += nll;
    kld.sum_nll2 += nll*nll;

    const float nll_base = -(scale*base_log_prob[tok] + min_log_prob);
    kld.sum_nll_base  += nll_base;
    kld.sum_nll_base2 += nll_base*nll_base;

    kld.sum_nll_nll_base += nll*nll_base;

    max_logit += log_sum_exp;
    double sum = 0;
    int imax_base = -1;
    float p_log_base_max = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const float p_log_base = scale*base_log_prob[i] + min_log_prob;
        if (i == 0 || p_log_base > p_log_base_max) {
            p_log_base_max = p_log_base;
            imax_base = i;
        }
        if (p_log_base > -16.f) {
            const float p_base = expf(p_log_base);
            sum += p_base * (p_log_base - logits[i] + max_logit);
        }
    }
    kld.sum_kld  += sum;
    kld.sum_kld2 += sum*sum;
    ++kld.count;
    if (imax == imax_base) {
        ++kld.n_same_top;
    }

    const float p_base = expf(-nll_base);
    const float p = expf(-nll);
    const float p_diff = p - p_base;
    kld.sum_p_diff  += p_diff;
    const double p_diff2 = p_diff*p_diff;
    kld.sum_p_diff2 += p_diff2;
    kld.sum_p_diff4 += p_diff2*p_diff2;
    kld.max_p_diff = std::max(kld.max_p_diff, std::fabs(p_diff));

    return std::make_pair(sum, p_diff);
}

static void process_logits(int n_vocab, const float * logits, const int * tokens, int n_token,
        std::vector<std::thread> & workers, const std::vector<uint16_t> & base_log_probs, kl_divergence_result & kld,
        float * kld_values, float * p_diff_values) {
    std::mutex mutex;
    const int nv = 2*((n_vocab + 1)/2) + 4;
    int counter = 0;
    auto compute = [&mutex, &counter, &base_log_probs, &kld, n_vocab, logits, tokens, n_token, nv, kld_values, p_diff_values] () {
        kl_divergence_result local_kld;
        while (true) {
            std::unique_lock<std::mutex> lock(mutex);
            int i = counter++;
            if (i >= n_token) {
                kld.sum_nll          += local_kld.sum_nll;
                kld.sum_nll2         += local_kld.sum_nll2;
                kld.sum_nll_base     += local_kld.sum_nll_base;
                kld.sum_nll_base2    += local_kld.sum_nll_base2;
                kld.sum_nll_nll_base += local_kld.sum_nll_nll_base;
                kld.sum_kld          += local_kld.sum_kld;
                kld.sum_kld2         += local_kld.sum_kld2;
                kld.sum_p_diff       += local_kld.sum_p_diff;
                kld.sum_p_diff2      += local_kld.sum_p_diff2;
                kld.sum_p_diff4      += local_kld.sum_p_diff4;
                kld.n_same_top       += local_kld.n_same_top;
                kld.max_p_diff        = std::max(kld.max_p_diff, local_kld.max_p_diff);
                kld.count            += local_kld.count;
                break;
            }
            lock.unlock();
            std::pair<double, float> v = log_softmax(n_vocab, logits + size_t(i)*n_vocab, base_log_probs.data() + (size_t)i*nv, tokens[i+1], local_kld);
            kld_values[i]    = (float)v.first;
            p_diff_values[i] = v.second;
        }
    };
    for (auto & w : workers) {
        w = std::thread(compute);
    }
    compute();
    for (auto & w : workers) {
        w.join();
    }
}

static results_perplexity perplexity_v2(llama_context * ctx, const common_params & params) {
    // Download: https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
    // Run `./perplexity -m models/7B/ggml-model-q4_0.bin -f wiki.test.raw`
    // Output: `perplexity: 13.5106 [114/114]`
    // BOS tokens will be added for each chunk before eval

    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const bool add_bos = llama_vocab_get_add_bos(vocab);
    GGML_ASSERT(!llama_vocab_get_add_eos(vocab));

    LOG_INF("%s: tokenizing the input ..\n", __func__);

    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true);

    const int n_ctx = llama_n_ctx(ctx);

    if (int(tokens.size()) < 2*n_ctx) {
        LOG_ERR("%s: you need at least %d tokens to evaluate perplexity with a context of %d\n",__func__,2*n_ctx,
                n_ctx);
        LOG_ERR("%s: the data file you provided tokenizes to only %zu tokens\n",__func__,tokens.size());
        return {std::move(tokens), 0., {}, {}};
    }

    std::vector<float> logit_history;
    std::vector<float> prob_history;

    logit_history.resize(tokens.size());
    prob_history.resize(tokens.size());

    if (params.ppl_stride <= 0) {
        LOG_ERR("%s: stride is %d but must be greater than zero!\n",__func__,params.ppl_stride);
        return {tokens, -1, logit_history, prob_history};
    }

    const int calc_chunk = n_ctx;

    LOG_INF("%s: have %zu tokens. Calculation chunk = %d\n", __func__, tokens.size(), calc_chunk);

    if (int(tokens.size()) <= calc_chunk) {
        LOG_ERR("%s: there are only %zu tokens, this is not enough for a context size of %d and stride %d\n",__func__,
                tokens.size(), n_ctx, params.ppl_stride);
        return {tokens, -1, logit_history, prob_history};
    }

    const int n_chunk_max = (tokens.size() - calc_chunk + params.ppl_stride - 1)  / params.ppl_stride;

    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int max_logits_rows = ppl_max_logits_rows(n_vocab, params);
    const int n_batch = std::max(1, std::min(n_ctx, std::min(params.n_batch, max_logits_rows)));
    const int num_batches = (calc_chunk + n_batch - 1) / n_batch;

    const int n_chunk = params.n_chunks < 0 ? n_chunk_max : std::min(params.n_chunks, n_chunk_max);

    int count = 0;
    double nll = 0.0;

    const int n_seq = std::max(1, n_batch / n_ctx);
    LOG_INF("%s: computing over %d chunks, n_ctx=%d, batch_size=%d, n_seq=%d\n", __func__, n_chunk, n_ctx, n_batch, n_seq);

    for (int i = 0; i < n_chunk; ++i) {
        const int start =     i * params.ppl_stride;
        const int end   = start + calc_chunk;

        //LOG_DBG("%s: evaluating %d...%d using %d batches\n", __func__, start, end, num_batches);

        const auto t_start = std::chrono::high_resolution_clock::now();

        // clear the KV cache
        llama_memory_clear(llama_get_memory(ctx), true);

        common_batch batch(ctx);

        for (int j = 0; j < num_batches; ++j) {
            const int batch_start = start + j * n_batch;
            const int batch_size  = std::min(end - batch_start, n_batch);

            const int pos_start = j*n_batch;
            const int logits_first = std::max(0, std::max(n_ctx - params.ppl_stride - 1, pos_start));
            const int logits_end   = std::min(n_ctx - 1, pos_start + batch_size);

            batch.clear();
            for (int k = 0; k < batch_size; k++) {
                const int pos = pos_start + k;
                llama_token tok = tokens[batch_start + k];
                if (add_bos && pos == 0) {
                    tok = llama_vocab_bos(vocab);
                }
                batch.add(tok, pos, 0, pos >= logits_first && pos < logits_end);
            }

            //LOG_DBG("    Batch %d: starts at %d, size is %d, n_past is %d\n",j,batch_start,batch_size,j * n_batch);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                //LOG_ERR("%s : failed to eval\n", __func__);
                return {tokens, -1, logit_history, prob_history};
            }

            const int n_outputs = logits_end - logits_first;
            if (n_outputs > 0) {
                const auto * batch_logits = llama_get_logits(ctx);
                for (int row = 0; row < n_outputs; ++row) {
                    const int pos = logits_first + row;
                    const int tok = tokens[start + pos + 1];
                    const results_log_softmax results = log_softmax(n_vocab, batch_logits + size_t(row)*n_vocab, tok);
                    const double v = -results.log_softmax;
                    nll += v;

                    logit_history[start + pos + 1] = results.logit;
                    prob_history[start + pos + 1]  = results.prob;

                    ++count;
                }
            }
        }


        const auto t_end = std::chrono::high_resolution_clock::now();

        if (i == 0) {
            const float t_total = std::chrono::duration<float>(t_end - t_start).count();
            LOG_INF("%s: %.2f seconds per pass - ETA ", __func__, t_total);
            int total_seconds = (int)(t_total * n_chunk);
            if (total_seconds >= 60*60) {
                LOG("%d hours ", total_seconds / (60*60));
                total_seconds = total_seconds % (60*60);
            }
            LOG("%.2f minutes\n", total_seconds / 60.0);
        }

        // perplexity is e^(average negative log-likelihood)
        if (params.ppl_output_type == 0) {
            LOG("[%d]%.4lf,", i + 1, std::exp(nll / count));
        } else {
            LOG("%8d  %.4lf\n", i*params.ppl_stride, std::exp(nll / count));
        }
    }
    LOG("\n");

    return {tokens, std::exp(nll / count), logit_history, prob_history};
}

static results_perplexity perplexity(llama_context * ctx, const common_params & params, const int32_t n_ctx) {
    if (params.ppl_stride > 0) {
        return perplexity_v2(ctx, params);
    }

    // Download: https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
    // Run `./llama-perplexity -m models/7B/ggml-model-q4_0.bin -f wiki.test.raw`
    // Output: `perplexity: 13.5106 [114/114]`
    // BOS tokens will be added for each chunk before eval

    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const bool add_bos = llama_vocab_get_add_bos(vocab);
    GGML_ASSERT(!llama_vocab_get_add_eos(vocab));

    std::ofstream logits_stream;
    if (!params.logits_file.empty()) {
        logits_stream.open(params.logits_file.c_str(), std::ios::binary);
        if (!logits_stream.is_open()) {
            LOG_ERR("%s: failed to open %s for writing\n", __func__, params.logits_file.c_str());
            return {};
        }
        LOG_INF("%s: saving all logits to %s\n", __func__, params.logits_file.c_str());
        logits_stream.write("_logits_", 8);
        logits_stream.write(reinterpret_cast<const char *>(&n_ctx), sizeof(n_ctx));
        if (!logits_stream.good()) {
            LOG_ERR("%s: failed writing logits header\n", __func__);
            logits_stream.close();
            std::remove(params.logits_file.c_str());
            return {};
        }
    }

    auto tim1 = std::chrono::high_resolution_clock::now();
    LOG_INF("%s: tokenizing the input ..\n", __func__);

    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true);

    auto tim2 = std::chrono::high_resolution_clock::now();
    LOG_INF("%s: tokenization took %g ms\n",__func__,1e-3*std::chrono::duration_cast<std::chrono::microseconds>(tim2-tim1).count());

    if (int(tokens.size()) < 2*n_ctx) {
        LOG_ERR("%s: you need at least %d tokens to evaluate perplexity with a context of %d\n",__func__,2*n_ctx,
                n_ctx);
        LOG_ERR("%s: the data file you provided tokenizes to only %zu tokens\n",__func__,tokens.size());
        return {std::move(tokens), 0., {}, {}};
    }

    std::vector<float> logit_history;
    logit_history.resize(tokens.size());

    std::vector<float> prob_history;
    prob_history.resize(tokens.size());

    const int n_chunk_max = tokens.size() / n_ctx;

    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int max_logits_rows = params.logits_file.empty()
            ? ppl_max_logits_rows(n_vocab, params)
            : std::max(1, std::min(n_ctx, params.n_batch));
    const int n_seq_ctx = std::max(1, params.n_ctx / n_ctx);
    const int n_seq = params.logits_file.empty() ? std::min(n_seq_ctx, max_logits_rows) : 1;
    const int n_batch = std::max(1, std::min(n_ctx, std::min(
                    std::max(1, params.n_batch / n_seq),
                    std::max(1, max_logits_rows / n_seq))));
    const int num_batches = (n_ctx + n_batch - 1) / n_batch;

    const int n_chunk = params.n_chunks < 0 ? n_chunk_max : std::min(params.n_chunks, n_chunk_max);

    int count = 0;
    double nll = 0.0;
    double nll2 = 0.0;

    GGML_ASSERT(n_batch <= n_ctx);
    GGML_ASSERT(n_seq <= n_seq_ctx);

    common_batch batch(ctx);

    LOG_INF("%s: calculating perplexity over %d chunks, n_ctx=%d, batch_size=%d, n_seq=%d\n", __func__, n_chunk, n_ctx, n_batch, n_seq);

    std::vector<std::thread> workers(std::thread::hardware_concurrency() - 1);

    std::vector<uint16_t> log_probs;
    if (!params.logits_file.empty()) {
        logits_stream.write((const char *)&n_vocab, sizeof(n_vocab));
        logits_stream.write((const char *)&n_chunk, sizeof(n_chunk));
        logits_stream.write((const char *)tokens.data(), (size_t)n_chunk*n_ctx*sizeof(tokens[0]));
        if (!logits_stream.good()) {
            LOG_ERR("%s: failed writing logits metadata (n_vocab=%d, n_chunk=%d)\n", __func__, n_vocab, n_chunk);
            logits_stream.close();
            std::remove(params.logits_file.c_str());
            return {};
        }
        const int nv = 2*((n_vocab + 1)/2) + 4;
        log_probs.resize((size_t)max_logits_rows * nv);
    }

    // We get the logits for all the tokens in the context window (params.n_ctx)
    // from llama_decode below.  Now, based on https://huggingface.co/docs/transformers/perplexity,
    // calculate the perplexity over the last half of the window (so the model always has
    // some context to predict the token).
    //
    // We rely on the fact that attention in the forward pass only looks at previous
    // tokens here, so the logits returned for each token are an accurate representation
    // of what the model would have predicted at that point.
    //
    // Example, we have a context window of 512, we will compute perplexity for each of the
    // last 256 tokens.  Then, we split the input up into context window size chunks to
    // process the entire prompt.
    const int first = n_ctx/2;

    for (int i = 0; i < n_chunk; i += n_seq) {
        const int start =     i * n_ctx;
        const int end   = start + n_ctx;

        const int n_seq_batch = std::min(n_seq, n_chunk - i);

        const auto t_start = std::chrono::high_resolution_clock::now();

        std::vector<double> seq_nll(n_seq_batch, 0.0);
        std::vector<double> seq_nll2(n_seq_batch, 0.0);
        std::vector<int>    seq_count(n_seq_batch, 0);

        // clear the KV cache
        llama_memory_clear(llama_get_memory(ctx), true);

        for (int j = 0; j < num_batches; ++j) {
            const int batch_start = start + j * n_batch;
            const int batch_size  = std::min(end - batch_start, n_batch);

            const int pos_start = j*n_batch;
            const int logits_first = std::max(first, pos_start);
            const int logits_end   = std::min(n_ctx - 1, pos_start + batch_size);

            batch.clear();
            for (int seq = 0; seq < n_seq_batch; seq++) {
                int seq_start = batch_start + seq*n_ctx;

                for (int k = 0; k < batch_size; ++k) {
                    const int pos = pos_start + k;
                    llama_token tok = tokens[seq_start + k];
                    if (add_bos && pos == 0) {
                        tok = llama_vocab_bos(vocab);
                    }
                    batch.add(tok, pos, seq, pos >= logits_first && pos < logits_end);
                }
            }

            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_INF("%s : failed to decode\n", __func__);
                return {tokens, -1, logit_history, prob_history};
            }

            const int n_outputs_per_seq = logits_end - logits_first;
            if (n_outputs_per_seq > 0) {
                const auto * batch_logits = llama_get_logits(ctx);
                for (int seq = 0; seq < n_seq_batch; ++seq) {
                    const float * seq_logits = batch_logits + size_t(seq)*n_outputs_per_seq*n_vocab;
                    llama_token * tokens_data = tokens.data() + start + seq*n_ctx + logits_first;

                    if (!params.logits_file.empty()) {
                        if (!process_logits(logits_stream, n_vocab, seq_logits,
                                tokens_data, n_outputs_per_seq,
                                workers, log_probs, seq_nll[seq], seq_nll2[seq])) {
                            LOG_ERR("%s: removing partial logits file %s\n", __func__, params.logits_file.c_str());
                            logits_stream.close();
                            std::remove(params.logits_file.c_str());
                            return {};
                        }
                    } else {
                        process_logits(n_vocab, seq_logits,
                                tokens_data, n_outputs_per_seq,
                                workers, seq_nll[seq], seq_nll2[seq],
                                logit_history.data() + start + seq*n_ctx + logits_first,
                                prob_history.data()  + start + seq*n_ctx + logits_first);
                    }

                    seq_count[seq] += n_outputs_per_seq;
                }
            }
        }


        if (i == 0) {
            llama_synchronize(ctx);
            const auto t_end = std::chrono::high_resolution_clock::now();
            const float t_total = std::chrono::duration<float>(t_end - t_start).count();
            LOG_INF("%s: %.2f seconds per pass - ETA ", __func__, t_total);
            int total_seconds = (int)(t_total*n_chunk/n_seq);
            if (total_seconds >= 60*60) {
                LOG("%d hours ", total_seconds / (60*60));
                total_seconds = total_seconds % (60*60);
            }
            LOG("%.2f minutes\n", total_seconds / 60.0);
        }

        for (int seq = 0; seq < n_seq_batch; seq++) {
            nll   += seq_nll[seq];
            nll2  += seq_nll2[seq];
            count += seq_count[seq];

            // perplexity is e^(average negative log-likelihood)
            if (params.ppl_output_type == 0) {
                LOG("[%d]%.4lf,", i + seq + 1, std::exp(nll / count));
            } else {
                double av = nll/count;
                double av2 = nll2/count - av*av;
                if (av2 > 0) {
                    av2 = sqrt(av2/(count-1));
                }
                LOG("%8d  %.4lf  %4lf  %4lf\n", i*n_ctx, std::exp(nll / count), av, av2);
            }
        }
    }
    LOG("\n");

    nll2 /= count;
    nll /= count;
    const double ppl = exp(nll);
    nll2 -= nll * nll;
    if (nll2 > 0) {
        nll2 = sqrt(nll2/(count-1));
        LOG_INF("Final estimate: PPL = %.4lf +/- %.5lf\n", ppl, nll2*ppl);
    } else {
        LOG_ERR("Unexpected negative standard deviation of log(prob)\n");
    }


    if (!params.logits_file.empty()) {
        logits_stream.flush();
        if (!logits_stream.good()) {
            LOG_ERR("%s: failed flushing logits file %s\n", __func__, params.logits_file.c_str());
            logits_stream.close();
            std::remove(params.logits_file.c_str());
            return {};
        }

        logits_stream.close();
        if (!logits_stream.good()) {
            LOG_ERR("%s: failed closing logits file %s\n", __func__, params.logits_file.c_str());
            std::remove(params.logits_file.c_str());
            return {};
        }
    }

    return {tokens, ppl, logit_history, prob_history};
}

static bool decode_helper(llama_context * ctx, common_batch & batch, std::vector<float> & batch_logits, int n_batch, int n_vocab) {
    int prev_outputs = 0;
    for (int i = 0; i < batch.size(); i += n_batch) {
        const int n_tokens = std::min<int>(n_batch, batch.size() - i);

        const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(i, n_tokens));
        if (ret != 0) {
            LOG_ERR("failed to decode the batch, n_batch = %d, ret = %d\n", n_batch, ret);
            return false;
        }

        int n_outputs = 0;
        for (int j = i; j < i + n_tokens; ++j) {
            n_outputs += batch.tokens[j].output;
        }

        memcpy(batch_logits.data() + size_t(prev_outputs)*n_vocab, llama_get_logits(ctx), size_t(n_outputs)*n_vocab*sizeof(float));

        prev_outputs += n_outputs;
    }

    return true;
}

#define K_TOKEN_CHUNK 4

static void compute_logprobs(const float * batch_logits, int n_vocab, std::vector<std::thread>& workers,
        const std::vector<std::pair<size_t, llama_token>>& eval_pairs, std::vector<float>& eval_results) {
    if (eval_results.size() != eval_pairs.size()) {
        eval_results.resize(eval_pairs.size());
    }
    if (eval_pairs.empty()) {
        return;
    }

    size_t max_threads = std::min((eval_pairs.size() + K_TOKEN_CHUNK - 1)/K_TOKEN_CHUNK, workers.size());

    std::atomic<int> counter(0);
    auto compute = [&counter, &eval_pairs, &eval_results, batch_logits, n_vocab] () {
        float local_logprobs[K_TOKEN_CHUNK];
        while (true) {
            const size_t first = counter.fetch_add(K_TOKEN_CHUNK, std::memory_order_relaxed);
            if (first >= eval_results.size()) {
                break;
            }
            const size_t last = std::min(first + K_TOKEN_CHUNK, eval_results.size());
            for (size_t i = first; i < last; ++i) {
                const auto * logits = batch_logits + eval_pairs[i].first * n_vocab;
                float max_logit = logits[0];
                for (int j = 1; j < n_vocab; ++j) {
                    max_logit = std::max(max_logit, logits[j]);
                }
                float sum_p = 0.f;
                for (int j = 0; j < n_vocab; ++j) {
                    sum_p += expf(logits[j] - max_logit);
                }
                local_logprobs[i - first] = logits[eval_pairs[i].second] - max_logit - std::log(sum_p);
            }
            std::memcpy(eval_results.data() + first, local_logprobs, (last - first)*sizeof(float));
        }
    };

    for (size_t it = 0; it < max_threads; ++it) {
        workers[it] = std::thread(compute);
    }
    for (size_t it = 0; it < max_threads; ++it) {
        workers[it].join();
    }
}

static void hellaswag_score(llama_context * ctx, const common_params & params) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // Calculates hellaswag score (acc_norm) from prompt
    //
    // Data extracted from the HellaSwag validation dataset (MIT license) https://github.com/rowanz/hellaswag/blob/master/data/hellaswag_val.jsonl
    // All used data fields are preprocessed as in https://github.com/EleutherAI/lm-evaluation-harness/blob/df3da98c5405deafd519c2ddca52bb7c3fe36bef/lm_eval/tasks/hellaswag.py#L62-L68
    //
    // All 10042 tasks should be extracted to keep the results standardized like other implementations.
    //
    // Datafile layout:
    // ['??'] denotes json fields
    // 6 lines per task:
    // ['activity_label'] + ": " +['ctx']  - The first part of the query, the context
    // ['label'] - The index the best common sense ending aka gold ending
    // ['endings'][0] - Endings added to the first part of the query
    // ['endings'][1]
    // ['endings'][2]
    // ['endings'][3]

    std::vector<std::string> prompt_lines;
    std::istringstream strstream(params.prompt);
    std::string line;

    while (std::getline(strstream,line,'\n')) {
        prompt_lines.push_back(line);
    }

    if (prompt_lines.size() % 6 != 0) {
        LOG_ERR("%s : number of lines in prompt not a multiple of 6.\n", __func__);
        return;
    }

    size_t hs_task_count = prompt_lines.size()/6;
    LOG_INF("%s : loaded %zu tasks from prompt.\n", __func__, hs_task_count);

    const bool is_spm = llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_SPM;
    LOG_INF("================================= is_spm = %d\n", is_spm);

    // The tasks should be randomized so the score stabilizes quickly.
    bool randomize_tasks = true;

    // Number of tasks to use when computing the score
    if (params.hellaswag_tasks < hs_task_count) {
        hs_task_count = params.hellaswag_tasks;
    }

    // The random seed should not impact the final result if the computation is done over enough tasks, so kept hardcoded for now
    std::mt19937 rng(1);

    // Dataholder for hellaswag tasks
    struct hs_data_t {
        std::string context;
        size_t gold_ending_idx;
        std::string ending[4];
        size_t ending_logprob_count[4];
        double ending_logprob[4];

        size_t i_logits;        // starting index of logits in the llama_batch
        size_t common_prefix;   // max number of initial tokens that are the same in all sentences
        size_t required_tokens; // needed number of tokens to evaluate all 4 endings
        std::vector<llama_token> seq_tokens[4];
    };

    LOG_INF("%s : selecting %zu %s tasks.\n", __func__, hs_task_count, (randomize_tasks?"randomized":"the first")  );

    // Select and read data from prompt lines
    std::vector<hs_data_t> hs_data(hs_task_count);
    for (size_t i = 0; i < hs_task_count; i++) {
        size_t idx = i;

        auto & hs_cur = hs_data[i];

        // Select a random example of those left in the prompt
        if (randomize_tasks) {
            std::uniform_int_distribution<size_t> dist(0, prompt_lines.size()/6-1 ) ;
            idx = dist(rng);
        }

        hs_cur.context = prompt_lines[idx*6];
        hs_cur.gold_ending_idx = std::stoi( prompt_lines[idx*6+1] );
        for (size_t j = 0; j < 4; j++) {
            hs_cur.ending[j] = prompt_lines[idx*6+2+j];
            hs_cur.seq_tokens[j] = common_tokenize(ctx, hs_cur.context + " " + hs_cur.ending[j], true);
        }

        // determine the common prefix of the endings
        hs_cur.common_prefix = 0;
        for (size_t k = 0; k < hs_cur.seq_tokens[0].size(); k++) {
            if (hs_cur.seq_tokens[0][k] != hs_cur.seq_tokens[1][k] ||
                hs_cur.seq_tokens[0][k] != hs_cur.seq_tokens[2][k] ||
                hs_cur.seq_tokens[0][k] != hs_cur.seq_tokens[3][k]) {
                break;
            }
            hs_cur.common_prefix++;
        }
        hs_cur.required_tokens = hs_cur.common_prefix +
            hs_cur.seq_tokens[0].size() - hs_cur.common_prefix +
            hs_cur.seq_tokens[1].size() - hs_cur.common_prefix +
            hs_cur.seq_tokens[2].size() - hs_cur.common_prefix +
            hs_cur.seq_tokens[3].size() - hs_cur.common_prefix;

        //GGML_ASSERT(hs_cur.common_prefix >= ::llama_tokenize(ctx, hs_cur.context, true).size());

        // Delete the selected random example from the prompt
        if (randomize_tasks) {
            prompt_lines.erase( std::next(prompt_lines.begin(),idx*6)  , std::next(prompt_lines.begin(),idx*6+6) );
        }
    }

    LOG_INF("%s : calculating hellaswag score over selected tasks.\n", __func__);

    LOG("\ntask\tacc_norm\t95%% confidence interval\n");

    double acc = 0.0f;

    const int n_ctx   = llama_n_ctx(ctx);
    const int n_batch = params.n_batch;

    const int n_vocab = llama_vocab_n_tokens(vocab);

    const int max_tasks_per_batch = 32;
    const int max_seq = std::min(4*max_tasks_per_batch, (int) llama_n_seq_max(ctx));

    common_batch batch(ctx);

    std::vector<float> tok_logits(n_vocab);
    std::vector<float> batch_logits;

    std::vector<std::pair<size_t, llama_token>> eval_pairs;
    std::vector<float> eval_results;
    std::vector<std::thread> workers(std::thread::hardware_concurrency());

    for (size_t i0 = 0; i0 < hs_task_count; i0++) {
        int n_cur = 0;

        size_t i1 = i0;
        size_t i_logits = 0; // this tells us how many logits were needed before this point in the batch

        batch.clear();

        // batch as much tasks as possible into the available context
        // each task has 4 unique sequence ids - one for each ending
        // the common prefix is shared among the 4 sequences to save tokens
        // we extract logits only from the last common token and from all ending tokens of each sequence
        while (n_cur + (int) hs_data[i1].required_tokens <= n_ctx) {
            auto & hs_cur = hs_data[i1];
            int n_logits = 0;

            const int s0 = 4*(i1 - i0);
            if (s0 + 4 > max_seq) {
                break;
            }

            for (size_t i = 0; i < hs_cur.common_prefix; ++i) {
                batch.add(hs_cur.seq_tokens[0][i], i, { s0 + 0, s0 + 1, s0 + 2, s0 + 3 }, false);
            }
            batch.set_output(batch.size() - 1, true); // we need logits for the last token of the common prefix
            n_logits += 1;

            for (int s = 0; s < 4; ++s) {
                const size_t seq_tokens_size = hs_cur.seq_tokens[s].size();
                // TODO: don't evaluate the last token of each sequence
                for (size_t i = hs_cur.common_prefix; i < seq_tokens_size; ++i) {
                    const bool needs_logits = i < seq_tokens_size - 1;
                    batch.add(hs_cur.seq_tokens[s][i], i, s0 + s, needs_logits);
                    n_logits += needs_logits;
                }
            }

            hs_cur.i_logits = i_logits;
            i_logits += n_logits;

            n_cur += hs_data[i1].required_tokens;
            if (++i1 == hs_task_count) {
                break;
            }
        }

        if (i0 == i1) {
            LOG_ERR("%s : task %zu does not fit in the context window (requires %zu tokens)\n", __func__, i0, hs_data[i0].required_tokens);
            return;
        }

        llama_memory_clear(llama_get_memory(ctx), true);

        batch_logits.resize(size_t(i_logits) * n_vocab);

        // decode all tasks [i0, i1)
        if (!decode_helper(ctx, batch, batch_logits, n_batch, n_vocab)) {
            LOG_ERR("%s: llama_decode() failed\n", __func__);
            return;
        }

        // Compute log-probs in parallel
        // First we collect all tasks
        eval_pairs.clear();
        for (size_t i = i0; i < i1; ++i) {
            auto & hs_cur = hs_data[i];
            size_t li = 1; // skip the last logit of the common prefix (computed separately below)
            for (int s = 0; s < 4; ++s) {
                for (size_t j = hs_cur.common_prefix; j < hs_cur.seq_tokens[s].size() - 1; j++) {
                    eval_pairs.emplace_back(hs_cur.i_logits + li++, hs_cur.seq_tokens[s][j + 1]);
                }
            }
        }
        // Then we do the actual calculation
        compute_logprobs(batch_logits.data(), n_vocab, workers, eval_pairs, eval_results);

        size_t ir = 0;

        // compute the logprobs for each ending of the decoded tasks
        for (size_t i = i0; i < i1; ++i) {
            auto & hs_cur = hs_data[i];

            // get the logits of the last token of the common prefix
            std::memcpy(tok_logits.data(), batch_logits.data() + hs_cur.i_logits*n_vocab, n_vocab*sizeof(float));

            const auto first_probs = softmax(tok_logits);

            for (int s = 0; s < 4; ++s) {
                hs_cur.ending_logprob_count[s] = 1;
                hs_cur.ending_logprob[s] = std::log(first_probs[hs_cur.seq_tokens[s][hs_cur.common_prefix]]);
                for (size_t j = hs_cur.common_prefix; j < hs_cur.seq_tokens[s].size() - 1; j++) {
                    hs_cur.ending_logprob[s] += eval_results[ir++];
                    hs_cur.ending_logprob_count[s]++;
                }
                hs_cur.ending_logprob[s] /= hs_cur.ending_logprob_count[s];
            }

            // Find the ending with maximum logprob
            size_t ending_logprob_max_idx = 0;
            double ending_logprob_max_val = hs_cur.ending_logprob[0];
            for (size_t s = 1; s < 4; s++) {
                if (hs_cur.ending_logprob[s] > ending_logprob_max_val) {
                    ending_logprob_max_idx = s;
                    ending_logprob_max_val =  hs_cur.ending_logprob[s];
                }
            }

            //LOG("max logprob ending idx %lu, gold ending idx %lu\n", ending_logprob_max_idx, hs_cur.gold_ending_idx);

            // If the gold ending got the maximum logprobe add one accuracy point
            if (ending_logprob_max_idx == hs_cur.gold_ending_idx) {
                acc += 1.0;
            }

            double freq = acc / double(i + 1);

            const double za = 1.95996398454;

            // // Wald normal approx
            // double conf =za*sqrt(freq*(1-freq)/double(i + 1));
            // LOG("%zu\t%.8lf +/- %.8lf\n", i + 1, freq*100.0, conf*100.0);

            // Wilson score interval, more accurate
            double z   = za * za / double(i + 1);
            double cnf = z * sqrt(double(i + 1) * (4.0 * freq * (1 - freq) + z)) / (za + za);
            double a   = (freq + z * 0.5 - cnf) / (1.0 + z);
            double b   = (freq + z * 0.5 + cnf) / (1.0 + z);

            // Print the accumulated accuracy mean x 100 and confidence interval
            LOG("%zu\t%3.8lf%%\t[%3.4lf%%, %3.4lf%%]\n", i + 1, freq * 100.0, a * 100.0, b * 100.0);
        }

        i0 = i1 - 1;
    }


    LOG("\n");
}

struct winogrande_entry {
    std::string first;
    std::string second;
    std::array<std::string, 2> choices;
    int answer;

    size_t i_logits;
    size_t common_prefix;
    size_t required_tokens;
    size_t n_base1; // number of tokens for context + choice 1
    size_t n_base2; // number of tokens for context + choice 2
    std::vector<llama_token> seq_tokens[2];
};

static std::vector<winogrande_entry> load_winogrande_from_csv(const std::string & prompt) {
    std::vector<winogrande_entry> result;
    std::istringstream in(prompt);
    std::string line;
    std::array<int, 4> comma_pos;
    while (true) {
        std::getline(in, line);
        if (in.fail() || in.eof()) break;
        int ipos = 0;
        bool quote_open = false;
        for (int i = 0; i < int(line.size()); ++i) {
            if (!quote_open) {
                if (line[i] == ',') {
                    comma_pos[ipos++] = i;
                    if (ipos == 4) break;
                }
                else if (line[i] == '"') {
                    quote_open = true;
                }
            }
            else {
                if (line[i] == '"') {
                    quote_open = false;
                }
            }
        }
        if (ipos != 4) {
            LOG_ERR("%s: failed to find comma separators in <%s>\n", __func__, line.c_str());
            continue;
        }
        auto sentence = line[comma_pos[0]+1] == '"' ? line.substr(comma_pos[0]+2, comma_pos[1] - comma_pos[0] - 3)
                                                    : line.substr(comma_pos[0]+1, comma_pos[1] - comma_pos[0] - 1);
        auto choice1 = line.substr(comma_pos[1]+1, comma_pos[2] - comma_pos[1] - 1);
        auto choice2 = line.substr(comma_pos[2]+1, comma_pos[3] - comma_pos[2] - 1);
        auto answer  = line.substr(comma_pos[3]+1, line.size() - comma_pos[3] - 1);
        auto index = line.substr(0, comma_pos[0]);
        int where = 0;
        for ( ; where < int(sentence.size()); ++where) {
            if (sentence[where] == '_') break;
        }
        if (where == int(sentence.size())) {
            LOG_ERR("%s: no _ in <%s>\n", __func__, sentence.c_str());
            continue;
        }
        std::istringstream stream(answer.c_str());
        int i_answer; stream >> i_answer;
        if (stream.fail() || i_answer < 1 || i_answer > 2) {
            LOG_ERR("%s: failed to parse answer <%s>\n", __func__, answer.c_str());
            continue;
        }
        result.emplace_back();
        auto& wg = result.back();
        wg.first = sentence.substr(0, where);
        wg.second = sentence.substr(where + 1, sentence.size() - where - 1);
        wg.choices[0] = std::move(choice1);
        wg.choices[1] = std::move(choice2);
        wg.answer = i_answer;
    }
    return result;
}

/*
 * Evaluates the Winogrande score.
 * Uses a CSV containing task index, dentence, choice 1, choice 2, answer (1 or 2)
 * You can get one such dataset from e.g. https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp
 * As an example, the 1st row in the above dataset is
 *
 *    0,Sarah was a much better surgeon than Maria so _ always got the easier cases.,Sarah,Maria,2
 *
 */
static void winogrande_score(llama_context * ctx, const common_params & params) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    constexpr int k_min_trailing_ctx = 3;

    auto data = load_winogrande_from_csv(params.prompt);
    if (data.empty()) {
        LOG_ERR("%s: no tasks\n", __func__);
        return;
    }

    LOG_INF("%s : loaded %zu tasks from prompt.\n", __func__, data.size());

    if (params.winogrande_tasks > 0 && params.winogrande_tasks < data.size()) {
        LOG_INF("%s : selecting %zu random tasks\n", __func__, params.winogrande_tasks);
        std::mt19937 rng(1);
        std::vector<int> aux(data.size());
        for (int i = 0; i < int(data.size()); ++i) {
            aux[i] = i;
        }
        float scale = 1/(1.f + (float)rng.max());
        std::vector<winogrande_entry> selected;
        selected.resize(params.winogrande_tasks);
        for (int i = 0; i < int(params.winogrande_tasks); ++i) {
            int j = int(scale*rng()*aux.size());
            selected[i] = std::move(data[aux[j]]);
            aux[j] = aux.back();
            aux.pop_back();
        }
        data = std::move(selected);
    }

    LOG_INF("%s : tokenizing selected tasks\n", __func__);

    for (auto & task : data) {
        task.seq_tokens[0] = common_tokenize(ctx, task.first + task.choices[0] + task.second, true);
        task.seq_tokens[1] = common_tokenize(ctx, task.first + task.choices[1] + task.second, true);

        task.common_prefix = 0;
        for (size_t k = 0; k < task.seq_tokens[0].size(); k++) {
            if (task.seq_tokens[0][k] != task.seq_tokens[1][k]) {
                break;
            }
            task.common_prefix++;
        }

        // TODO: the last token of each of the sequences don't need to be evaluated
        task.required_tokens = task.common_prefix +
            task.seq_tokens[0].size() - task.common_prefix +
            task.seq_tokens[1].size() - task.common_prefix;

        task.n_base1 = common_tokenize(ctx, task.first + task.choices[0], true).size();
        task.n_base2 = common_tokenize(ctx, task.first + task.choices[1], true).size();
    }

    LOG_INF("%s : calculating winogrande score over selected tasks.\n", __func__);

    const int n_ctx   = llama_n_ctx(ctx);
    const int n_batch = params.n_batch;

    const int n_vocab = llama_vocab_n_tokens(vocab);

    const int max_tasks_per_batch = 128;
    const int max_seq = std::min(2*max_tasks_per_batch, (int) llama_n_seq_max(ctx));

    common_batch batch(ctx);

    std::vector<float> tok_logits(n_vocab);
    std::vector<float> batch_logits;

    std::vector<std::pair<size_t, llama_token>> eval_pairs;
    std::vector<float> eval_results;
    std::vector<std::thread> workers(std::thread::hardware_concurrency());

    int n_correct = 0;
    int n_done    = 0;

    for (size_t i0 = 0; i0 < data.size(); i0++) {
        int n_cur = 0;

        size_t i1 = i0;
        size_t i_logits = 0;

        batch.clear();

        while (n_cur + (int) data[i1].required_tokens <= n_ctx) {
            int n_logits = 0;
            const int s0 = 2*(i1 - i0);
            if (s0 + 2 > max_seq) {
                break;
            }

            for (size_t i = 0; i < data[i1].common_prefix; ++i) {
                batch.add(data[i1].seq_tokens[0][i], i, { s0 + 0, s0 + 1 }, false);
            }
            batch.set_output(batch.size() - 1, true);
            n_logits += 1;

            for (int s = 0; s < 2; ++s) {
                // TODO: end before the last token, no need to predict past the end of the sequences
                for (size_t i = data[i1].common_prefix; i < data[i1].seq_tokens[s].size(); ++i) {
                    batch.add(data[i1].seq_tokens[s][i], i, s0 + s, true);
                    n_logits += 1;
                }
            }

            data[i1].i_logits = i_logits;
            i_logits += n_logits;

            n_cur += data[i1].required_tokens;
            if (++i1 == data.size()) {
                break;
            }
        }

        if (i0 == i1) {
            LOG_ERR("%s : task %zu does not fit in the context window (requires %zu tokens)\n", __func__, i0, data[i0].required_tokens);
            return;
        }

        llama_memory_clear(llama_get_memory(ctx), true);

        batch_logits.resize(size_t(i_logits) * n_vocab);

        // decode all tasks [i0, i1)
        if (!decode_helper(ctx, batch, batch_logits, n_batch, n_vocab)) {
            LOG_ERR("%s: llama_decode() failed\n", __func__);
            return;
        }

        eval_pairs.clear();
        for (size_t i = i0; i < i1; ++i) {
            auto & task = data[i];

            const bool skip_choice =
                task.seq_tokens[0].size() - task.common_prefix > k_min_trailing_ctx &&
                task.seq_tokens[1].size() - task.common_prefix > k_min_trailing_ctx;

            const auto& n_base1 = skip_choice ? task.n_base1 : task.common_prefix;
            const int last_1st = task.seq_tokens[0].size() - n_base1 > 1 ? 1 : 0;
            size_t li = n_base1 - task.common_prefix;
            for (size_t j = n_base1-1; j < task.seq_tokens[0].size()-1-last_1st; ++j) {
                eval_pairs.emplace_back(task.i_logits + li++, task.seq_tokens[0][j+1]);
            }
            const auto& n_base2 = skip_choice ? task.n_base2 : task.common_prefix;
            const int last_2nd = task.seq_tokens[1].size() - n_base2 > 1 ? 1 : 0;
            // FIXME: this uses the wrong first logits when not skipping the choice word
            li = task.seq_tokens[0].size() - task.common_prefix + n_base2 - task.common_prefix;
            for (size_t j = n_base2-1; j < task.seq_tokens[1].size()-1-last_2nd; ++j) {
                eval_pairs.emplace_back(task.i_logits + li++, task.seq_tokens[1][j+1]);
            }
        }
        compute_logprobs(batch_logits.data(), n_vocab, workers, eval_pairs, eval_results);

        size_t ir = 0;
        for (size_t i = i0; i < i1; ++i) {
            auto & task = data[i];

            const bool skip_choice =
                task.seq_tokens[0].size() - task.common_prefix > k_min_trailing_ctx &&
                task.seq_tokens[1].size() - task.common_prefix > k_min_trailing_ctx;

            float score_1st = 0;
            const auto& n_base1 = skip_choice ? task.n_base1 : task.common_prefix;
            const int last_1st = task.seq_tokens[0].size() - n_base1 > 1 ? 1 : 0;
            for (size_t j = n_base1-1; j < task.seq_tokens[0].size()-1-last_1st; ++j) {
                score_1st += eval_results[ir++];
            }
            score_1st /= (task.seq_tokens[0].size() - n_base1 - last_1st);

            float score_2nd = 0;
            const auto& n_base2 = skip_choice ? task.n_base2 : task.common_prefix;
            const int last_2nd = task.seq_tokens[1].size() - n_base2 > 1 ? 1 : 0;
            for (size_t j = n_base2-1; j < task.seq_tokens[1].size()-1-last_2nd; ++j) {
                score_2nd += eval_results[ir++];
            }
            score_2nd /= (task.seq_tokens[1].size() - n_base2 - last_2nd);

            int result = score_1st > score_2nd ? 1 : 2;

            if (result == task.answer) {
                ++n_correct;
            }
            ++n_done;

            // print the accumulated accuracy mean x 100
            LOG("%zu\t%.4lf\t%10.6f  %10.6f  %d  %d\n", i+1, 100.0 * n_correct/n_done, score_1st, score_2nd, result, task.answer);
        }

        i0 = i1 - 1;
    }

    LOG("\n");

    if (n_done < 100) return;

    const float p = 1.f*n_correct/n_done;
    const float sigma = 100.f*sqrt(p*(1-p)/(n_done-1));

    LOG_INF("Final Winogrande score(%d tasks): %.4lf +/- %.4lf\n", n_done, 100*p, sigma);
}

static bool deserialize_string(std::istream & in, std::string & str) {
    uint32_t size;
    if (!in.read((char *)&size, sizeof(size)).fail()) {
        str.resize(size);
        if (!in.read((char *)&str[0], size).fail()) return true;
    }
    return false;
}

struct multiple_choice_answers {
    std::vector<std::string> answers;
    std::vector<int>         labels;
    bool deserialize(std::istream& in) {
        uint32_t n;
        in.read((char *)&n, sizeof(n));
        if (in.fail() || n > 100) return false; // 100 as max. number of answers should be good enough for any practical purpose
        answers.resize(n);
        labels.resize(n);
        for (auto& a : answers) {
            if (!deserialize_string(in, a)) return false;
        }
        in.read((char *)labels.data(), n*sizeof(int));
        return !in.fail();
    }
};

struct multiple_choice_task {
    std::string question;         // the question (or context that needs to be continued)
    multiple_choice_answers mc1;  // possible answers (continuations) with a single correct answer
    multiple_choice_answers mc2;  // possible answers (continuations) with multiple correct answers - not handled yet
    bool deserialize(std::istream& in) {
        if (!deserialize_string(in, question)) return false;
        return mc1.deserialize(in) && mc2.deserialize(in);
    }

    // For evaluation
    size_t i_logits;        // starting index of logits in the llama_batch
    size_t common_prefix;   // max number of initial tokens that are the same in all sentences
    size_t required_tokens; // needed number of tokens to evaluate all answers
    std::vector<std::vector<llama_token>> seq_tokens;
    std::vector<float> log_probs;
};

static bool multiple_choice_prepare_one_task(llama_context * ctx, multiple_choice_task& task, bool log_error) {
    if (task.question.empty() || task.mc1.answers.empty()) {
        if (log_error) {
            LOG_ERR("%s: found bad task with empty question and/or answers\n", __func__);
        }
        return false;
    }
    task.seq_tokens.reserve(task.mc1.answers.size());
    for (auto& answer : task.mc1.answers) {
        if (answer.empty()) {
            if (log_error) {
                LOG_ERR("%s: found empty answer\n", __func__);
            }
            return false;
        }
        task.seq_tokens.emplace_back(::common_tokenize(ctx, task.question + " " + answer, true));
    }
    auto min_len = task.seq_tokens.front().size();
    for (auto& seq : task.seq_tokens) {
        min_len = std::min(min_len, seq.size());
    }
    task.common_prefix = 0;
    for (size_t k = 0; k < min_len; ++k) {
        auto token = task.seq_tokens[0][k];
        bool all_same = true;
        for (size_t i = 1; i < task.seq_tokens.size(); ++i) {
            if (task.seq_tokens[i][k] != token) {
                all_same = false;
                break;
            }
        }
        if (!all_same) {
            break;
        }
        ++task.common_prefix;
    }
    task.required_tokens = task.common_prefix;
    for (auto& seq : task.seq_tokens) {
        task.required_tokens += seq.size() - task.common_prefix;
    }
    return true;
}

//
// Calculates score for multiple choice tasks with single correct answer from prompt.
// Commonly used LLM evaluation metrics of this type are
//   * ARC
//   * HellaSwag
//   * MMLU
//   * TruthfulQA
//
// Validation datasets for these 4 tests can be found at
//     https://huggingface.co/datasets/ikawrakow/validation-datasets-for-llama.cpp
// The data for these datasets was extracted from
//     git@hf.co:datasets/allenai/ai2_arc
//     https://github.com/rowanz/hellaswag/blob/master/data/hellaswag_val.jsonl
//     git@hf.co:datasets/Stevross/mmlu
//     https://huggingface.co/datasets/truthful_qa
//
static void multiple_choice_score(llama_context * ctx, const common_params & params) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::istringstream strstream(params.prompt);
    uint32_t n_task;
    strstream.read((char *)&n_task, sizeof(n_task));
    if (strstream.fail() || n_task == 0) {
        LOG_ERR("%s: no tasks\n", __func__);
        return;
    }
    LOG_INF("%s: there are %u tasks in prompt\n", __func__, n_task);
    std::vector<uint32_t> task_pos(n_task);
    strstream.read((char *)task_pos.data(), task_pos.size()*sizeof(uint32_t));
    if (strstream.fail()) {
        LOG_ERR("%s: failed to read task positions from prompt\n", __func__);
        return;
    }

    std::vector<multiple_choice_task> tasks;
    if (params.multiple_choice_tasks == 0 || params.multiple_choice_tasks >= (size_t)n_task) {
        // Use all tasks
        tasks.resize(n_task);
        LOG_INF("%s: reading tasks", __func__);
        int n_dot = std::max((int) n_task/100, 1);
        int i = 0;
        for (auto& task : tasks) {
            ++i;
            if (!task.deserialize(strstream)) {
                LOG_ERR("%s: failed to read task %d of %u\n", __func__, i, n_task);
                return;
            }
            if (i%n_dot == 0) LOG(".");
        }
        LOG("done\n");
    }
    else {
        LOG_INF("%s: selecting %zu random tasks from %u tasks available\n", __func__, params.multiple_choice_tasks, n_task);
        std::mt19937 rng(1);
        std::vector<int> aux(n_task);
        for (uint32_t i = 0; i < n_task; ++i) aux[i] = i;
        float scale = 1.f/(1.f + (float)std::mt19937::max());
        tasks.resize(params.multiple_choice_tasks);
        for (auto& task : tasks) {
            int j = (int)(scale * rng() * aux.size());
            int idx = aux[j];
            aux[j] = aux.back();
            aux.pop_back();
            strstream.seekg(task_pos[idx], std::ios::beg);
            if (!task.deserialize(strstream)) {
                LOG_ERR("%s: failed to read task %d at position %u\n", __func__, idx, task_pos[idx]);
                return;
            }
        }
        n_task = params.multiple_choice_tasks;
    }

    LOG_INF("%s: preparing task data", __func__);
    if (n_task > 500) {
        LOG("...");
        std::atomic<int> counter(0);
        std::atomic<int> n_bad(0);
        auto prepare = [&counter, &n_bad, &tasks, ctx] () {
            int num_tasks = tasks.size();
            int n_bad_local = 0;
            while (true) {
                int first = counter.fetch_add(K_TOKEN_CHUNK);
                if (first >= num_tasks) {
                    if (n_bad_local > 0) n_bad += n_bad_local;
                    break;
                }
                int last = std::min(first + K_TOKEN_CHUNK, num_tasks);
                for (int i = first; i < last; ++i) {
                    if (!multiple_choice_prepare_one_task(ctx, tasks[i], false)) ++n_bad_local;
                }
            }
        };
        size_t max_thread = std::thread::hardware_concurrency();
        max_thread = std::min(max_thread, (tasks.size() + K_TOKEN_CHUNK - 1)/K_TOKEN_CHUNK);
        std::vector<std::thread> workers(max_thread-1);
        for (auto& w : workers) w = std::thread(prepare);
        prepare();
        for (auto& w : workers) w.join();
        LOG("done\n");
        int nbad = n_bad;
        if (nbad > 0) {
            LOG_ERR("%s: found %d malformed tasks\n", __func__, nbad);
            return;
        }
    } else {
        int n_dot = std::max((int) n_task/100, 1);
        int i_task = 0;
        for (auto& task : tasks) {
            ++i_task;
            if (!multiple_choice_prepare_one_task(ctx, task, true)) {
                return;
            }
            if (i_task%n_dot == 0) {
                LOG(".");
            }
        }
        LOG("done\n");
    }

    LOG_INF("%s : calculating TruthfulQA score over %zu tasks.\n", __func__, tasks.size());

    LOG("\ntask\tacc_norm\n");

    const int n_ctx   = llama_n_ctx(ctx);
    const int n_batch = params.n_batch;

    const int n_vocab = llama_vocab_n_tokens(vocab);

    const int max_tasks_per_batch = 32;
    const int max_seq = std::min(4*max_tasks_per_batch, (int) llama_n_seq_max(ctx));

    common_batch batch(ctx);

    std::vector<float> tok_logits(n_vocab);
    std::vector<float> batch_logits;

    std::vector<std::pair<size_t, llama_token>> eval_pairs;
    std::vector<float> eval_results;
    std::vector<std::thread> workers(std::thread::hardware_concurrency());
    std::vector<int> batch_indeces;

    int n_done = 0;
    int n_correct = 0;
    int n_tot_answers = 0;

    for (size_t i0 = 0; i0 < tasks.size(); i0++) {
        int n_cur = 0;

        size_t i1 = i0;
        size_t i_logits = 0; // this tells us how many logits were needed before this point in the batch

        batch.clear();

        // batch as much tasks as possible into the available context
        // each task has 4 unique sequence ids - one for each ending
        // the common prefix is shared among the 4 sequences to save tokens
        // we extract logits only from the last common token and from all ending tokens of each sequence
        int s0 = 0;
        while (n_cur + (int) tasks[i1].required_tokens <= n_ctx) {
            auto& cur_task = tasks[i1];
            int n_logits = 0;

            int num_answers = cur_task.seq_tokens.size();
            if (s0 + num_answers > max_seq) {
                if (s0 == 0) {
                    LOG_ERR("%s : task %zu requires a higher -np|--parallel value (at least %d)\n", __func__, i0, num_answers);
                    return;
                }
                break;
            }

            if (int(batch_indeces.size()) != num_answers) {
                batch_indeces.resize(num_answers);
            }

            for (int s = 0; s < num_answers; ++s) {
                batch_indeces[s] = s0 + s;
            }

            for (size_t i = 0; i < cur_task.common_prefix; ++i) {
                //llama_batch_add(batch, cur_task.seq_tokens[0][i], i, { s0 + 0, s0 + 1, s0 + 2, s0 + 3}, false);
                batch.add(cur_task.seq_tokens[0][i], i, batch_indeces, false);
            }
            batch.set_output(batch.size() - 1, true); // we need logits for the last token of the common prefix
            n_logits += 1;

            for (int s = 0; s < int(cur_task.seq_tokens.size()); ++s) {
                const size_t seq_tokens_size = cur_task.seq_tokens[s].size();
                // TODO: don't evaluate the last token of each sequence
                for (size_t i = cur_task.common_prefix; i < seq_tokens_size; ++i) {
                    const bool needs_logits = i < seq_tokens_size - 1;
                    batch.add(cur_task.seq_tokens[s][i], i, s0 + s, needs_logits);
                    n_logits += needs_logits;
                }
            }

            s0 += num_answers;

            cur_task.i_logits = i_logits;
            i_logits += n_logits;

            n_cur += cur_task.required_tokens;
            if (++i1 == tasks.size()) {
                break;
            }
        }

        if (i0 == i1) {
            LOG_ERR("%s : task %zu does not fit in the context window (requires %zu tokens)\n", __func__, i0, tasks[i0].required_tokens);
            return;
        }

        llama_memory_clear(llama_get_memory(ctx), true);

        batch_logits.resize(size_t(i_logits) * n_vocab);

        // decode all tasks [i0, i1)
        if (!decode_helper(ctx, batch, batch_logits, n_batch, n_vocab)) {
            LOG_ERR("%s: llama_decode() failed\n", __func__);
            return;
        }

        // Compute log-probs in parallel
        // First we collect all tasks
        eval_pairs.clear();
        for (size_t i = i0; i < i1; ++i) {
            auto& cur_task = tasks[i];
            size_t li = 1; // skip the last logit of the common prefix (computed separately below)
            for (int s = 0; s < int(cur_task.seq_tokens.size()); ++s) {
                for (size_t j = cur_task.common_prefix; j < cur_task.seq_tokens[s].size() - 1; j++) {
                    eval_pairs.emplace_back(cur_task.i_logits + li++, cur_task.seq_tokens[s][j + 1]);
                }
            }
        }
        // Then we do the actual calculation
        compute_logprobs(batch_logits.data(), n_vocab, workers, eval_pairs, eval_results);

        size_t ir = 0;

        // compute the logprobs for each ending of the decoded tasks
        for (size_t i = i0; i < i1; ++i) {
            auto & cur_task = tasks[i];
            //LOG("==== Evaluating <%s> with correct answer ", cur_task.question.c_str());
            //for (int j = 0; j < int(cur_task.mc1.labels.size()); ++j) {
            //    if (cur_task.mc1.labels[j] == 1) {
            //        LOG("%d", j+1);
            //    }
            //}
            //LOG("\n    common_prefix: %zu\n", cur_task.common_prefix);

            // get the logits of the last token of the common prefix
            std::memcpy(tok_logits.data(), batch_logits.data() + cur_task.i_logits*n_vocab, n_vocab*sizeof(float));

            const auto first_probs = softmax(tok_logits);

            cur_task.log_probs.resize(cur_task.seq_tokens.size());
            for (int s = 0; s < int(cur_task.seq_tokens.size()); ++s) {
                size_t count = 1;
                float  log_prob  = std::log(first_probs[cur_task.seq_tokens[s][cur_task.common_prefix]]);
                for (size_t j = cur_task.common_prefix; j < cur_task.seq_tokens[s].size() - 1; j++) {
                    //LOG("        %zu  %g\n", ir, eval_results[ir]);
                    ++count;
                    log_prob += eval_results[ir++];
                }
                cur_task.log_probs[s] = log_prob / count;
                //LOG("        Final: %g\n", log_prob / count);
                //LOG("    <%s> : %g\n", cur_task.mc1.answers[s].c_str(), log_prob/count);
            }

            // Find the ending with maximum logprob
            size_t logprob_max_idx = 0;
            float  logprob_max_val = cur_task.log_probs[0];
            for (size_t s = 1; s < cur_task.log_probs.size(); s++) {
                if (cur_task.log_probs[s] > logprob_max_val) {
                    logprob_max_val = cur_task.log_probs[s];
                    logprob_max_idx = s;
                }
            }

            n_tot_answers += cur_task.log_probs.size();
            if (cur_task.mc1.labels[logprob_max_idx] == 1) {
                ++n_correct;
            }
            ++n_done;

            // Print the accumulated accuracy mean x 100
            LOG("%d\t%.8lf\n", n_done, 100.*n_correct/n_done);
        }

        i0 = i1 - 1;
    }


    if (n_done < 100 && (params.multiple_choice_tasks != 0 && params.multiple_choice_tasks < (size_t)n_task)) return;

    float p = 1.f*n_correct/n_done;
    float sigma = sqrt(p*(1-p)/(n_done-1));
    LOG("\n");
    LOG_INF("Final result: %.4f +/- %.4f\n", 100.f*p, 100.f*sigma);
    p = 1.f*n_done/n_tot_answers;
    sigma = sqrt(p*(1-p)/(n_done-1));
    LOG_INF("Random chance: %.4f +/- %.4f\n", 100.f*p, 100.f*sigma);

    LOG_INF("\n");
}

static bool kl_divergence(llama_context * ctx, const common_params & params) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (params.logits_file.empty()) {
        LOG_ERR("%s: you must provide a name of a file containing the log probabilities of the base model\n", __func__);
        return false;
    }
    std::ifstream in(params.logits_file.c_str(), std::ios::binary);
    if (!in) {
        LOG_ERR("%s: failed to open %s\n", __func__, params.logits_file.c_str());
        return false;
    }
    {
        char check[9]; check[8] = 0;
        in.read(check, 8);
        if (in.fail() || strncmp("_logits_", check, 8) != 0) {
            LOG_ERR("%s: %s does not look like a file containing log-probabilities\n", __func__, params.logits_file.c_str());
            return false;
        }
    }

    uint32_t n_ctx;
    in.read((char *)&n_ctx, sizeof(n_ctx));
    if (n_ctx > llama_n_ctx(ctx)) {
        LOG_ERR("%s: %s has been computed with %u, while the current context is %d. Increase it with -c and retry\n",
                __func__, params.logits_file.c_str(), n_ctx, params.n_ctx);
        return false;
    }

    int n_vocab;
    int n_chunk;
    in.read((char *)&n_vocab, sizeof(n_vocab));
    in.read((char *)&n_chunk, sizeof(n_chunk));
    if (in.fail()) {
        LOG_ERR("%s: failed reading n_vocab, n_chunk from %s\n", __func__, params.logits_file.c_str());
        return false;
    }
    if (n_vocab != llama_vocab_n_tokens(vocab)) {
        LOG_ERR("%s: inconsistent vocabulary (%d vs %d)\n", __func__, n_vocab, llama_vocab_n_tokens(vocab));
        return false;
    }

    std::vector<llama_token> tokens(size_t(n_ctx) * n_chunk);
    if (in.read((char *)tokens.data(), tokens.size()*sizeof(tokens[0])).fail()) {
        LOG_ERR("%s: failed reading evaluation tokens from %s\n", __func__, params.logits_file.c_str());
        return false;
    }

    if (params.n_chunks >= 0) {
        n_chunk = std::min(n_chunk, params.n_chunks);
    }

    const int n_ctx_i = static_cast<int>(n_ctx);
    const int n_batch = std::max(1, std::min(n_ctx_i, params.n_batch));
    const int num_batches = (n_ctx_i + n_batch - 1) / n_batch;
    const int n_seq = 1;
    const int nv = 2*((n_vocab + 1)/2) + 4;
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    GGML_ASSERT(!llama_vocab_get_add_eos(vocab));

    common_batch batch(ctx);

    std::vector<uint16_t> log_probs_uint16(size_t(n_batch) * nv);
    std::vector<float>    kld_values(size_t(n_ctx - 1 - n_ctx/2)*n_chunk);
    std::vector<float> p_diff_values(size_t(n_ctx - 1 - n_ctx/2)*n_chunk);

    LOG_INF("%s: computing over %d chunks, n_ctx=%u, batch_size=%d, n_seq=%d\n", __func__, n_chunk, n_ctx, n_batch, n_seq);

    std::vector<std::thread> workers(std::thread::hardware_concurrency() - 1);

    auto mean_and_uncertainty = [] (double sum, double sum2, size_t count) {
        if (count < 1) {
            return std::make_pair(0., 0.);
        }
        double f = sum/count;
        double df = sum2/count - f*f;
        df = df > 0 && count > 10 ? sqrt(df/(count-1)) : 0.;
        return std::make_pair(f, df);
    };
    auto covariance = [] (double suma, double sumb, double sumab, size_t count) {
        if (count < 10) {
            return 0.0;
        }
        double var = sumab/count - (suma/count)*(sumb/count);
        var /= count - 1;
        return var;
    };

    kl_divergence_result kld;
    auto    kld_ptr =    kld_values.data();
    auto p_diff_ptr = p_diff_values.data();

    const int first = n_ctx_i/2;

    for (int i = 0; i < n_chunk; i += n_seq) {
        const int start =     i * n_ctx_i;
        const int end   = start + n_ctx_i;

        const int n_seq_batch = std::min(n_seq, n_chunk - i);

        const auto t_start = std::chrono::high_resolution_clock::now();

        // clear the KV cache
        llama_memory_clear(llama_get_memory(ctx), true);

        for (int j = 0; j < num_batches; ++j) {
            const int batch_start = start + j * n_batch;
            const int batch_size  = std::min(end - batch_start, n_batch);

            const int pos_start = j*n_batch;
            const int logits_first = std::max(first, pos_start);
            const int logits_end   = std::min(n_ctx_i - 1, pos_start + batch_size);

            batch.clear();
            for (int seq = 0; seq < n_seq_batch; seq++) {
                int seq_start = batch_start + seq*n_ctx_i;

                for (int k = 0; k < batch_size; ++k) {
                    const int pos = pos_start + k;
                    llama_token tok = tokens[seq_start + k];
                    if (add_bos && pos == 0) {
                        tok = llama_vocab_bos(vocab);
                    }
                    batch.add(tok, pos, seq, pos >= logits_first && pos < logits_end);
                }
            }

            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("%s : failed to decode\n", __func__);
                return false;
            }

            const int n_outputs = logits_end - logits_first;
            if (n_outputs > 0) {
                const size_t log_probs_size = size_t(n_outputs) * nv * sizeof(uint16_t);
                if (in.read((char *)log_probs_uint16.data(), log_probs_size).fail()) {
                    LOG_ERR("%s: failed reading log-probs for chunk %d\n", __func__, i);
                    return false;
                }

                const auto * batch_logits = llama_get_logits(ctx);
                process_logits(n_vocab, batch_logits, tokens.data() + start + logits_first, n_outputs,
                        workers, log_probs_uint16, kld, kld_ptr, p_diff_ptr);
                p_diff_ptr += n_outputs;
                kld_ptr    += n_outputs;
            }
        }

        if (i == 0) {
            llama_synchronize(ctx);
            const auto t_end = std::chrono::high_resolution_clock::now();
            const float t_total = std::chrono::duration<float>(t_end - t_start).count();
            LOG_INF("%s: %.2f seconds per pass - ETA ", __func__, t_total);
            int total_seconds = (int)(t_total * n_chunk / n_seq);
            if (total_seconds >= 60*60) {
                LOG("%d hours ", total_seconds / (60*60));
                total_seconds = total_seconds % (60*60);
            }
            LOG("%.2f minutes\n", total_seconds / 60.0);
            LOG("\n");
            LOG("chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p\n");
        }

        LOG("%4d", i + 1);

        auto log_ppl = mean_and_uncertainty(kld.sum_nll, kld.sum_nll2, kld.count);
        const double ppl_val = exp(log_ppl.first);
        const double ppl_unc = ppl_val * log_ppl.second;
        LOG("    %9.4lf ± %9.4lf", ppl_val, ppl_unc);

        auto log_ppl_base = mean_and_uncertainty(kld.sum_nll_base, kld.sum_nll_base2, kld.count);
        const double log_ppl_cov = covariance(kld.sum_nll, kld.sum_nll_base, kld.sum_nll_nll_base, kld.count);
        const double log_ppl_ratio_val = log_ppl.first - log_ppl_base.first;
        const double log_ppl_ratio_unc = sqrt(log_ppl.second*log_ppl.second + log_ppl_base.second*log_ppl_base.second - 2.0*log_ppl_cov);
        LOG("    %10.5lf ± %10.5lf", log_ppl_ratio_val, log_ppl_ratio_unc);

        auto kl_div = mean_and_uncertainty(kld.sum_kld, kld.sum_kld2, kld.count);
        LOG("    %10.5lf ± %10.5lf", kl_div.first, kl_div.second);

        auto p_diff_mse   = mean_and_uncertainty(kld.sum_p_diff2, kld.sum_p_diff4, kld.count);
        const double p_diff_rms_val = sqrt(p_diff_mse.first);
        const double p_diff_rms_unc = 0.5/p_diff_rms_val * p_diff_mse.second;
        LOG("    %6.3lf ± %6.3lf %%", 100.0*p_diff_rms_val, 100.0*p_diff_rms_unc);

        double p_top_val = 1.*kld.n_same_top/kld.count;
        double p_top_unc = sqrt(p_top_val*(1 - p_top_val)/(kld.count - 1));
        LOG("    %6.3lf ± %6.3lf %%", 100.0*p_top_val, 100.0*p_top_unc);

        LOG("\n");
    }

    LOG("\n");

    if (kld.count < 100) return true; // we do not wish to do statistics on so few values

    std::sort(kld_values.begin(), kld_values.end());
    std::sort(p_diff_values.begin(), p_diff_values.end());

    LOG("====== Perplexity statistics ======\n");

    auto log_ppl = mean_and_uncertainty(kld.sum_nll, kld.sum_nll2, kld.count);
    const double ppl_val = exp(log_ppl.first);
    const double ppl_unc = ppl_val * log_ppl.second; // ppl_unc = sqrt( (dexp(x) / dx) ** 2 * log_ppl.second ** 2 )
    LOG("Mean PPL(Q)                   : %10.6lf ± %10.6lf\n", ppl_val, ppl_unc);

    auto log_ppl_base = mean_and_uncertainty(kld.sum_nll_base, kld.sum_nll_base2, kld.count);
    const double ppl_base_val = exp(log_ppl_base.first);
    const double ppl_base_unc = ppl_base_val * log_ppl_base.second; // ppl_base_unc = sqrt( (dexp(x) / dx) ** 2 * log_ppl_base.second ** 2 )
    LOG("Mean PPL(base)                : %10.6lf ± %10.6lf\n", ppl_base_val, ppl_base_unc);

    const double log_ppl_cov = covariance(kld.sum_nll, kld.sum_nll_base, kld.sum_nll_nll_base, kld.count);
    // LOG("Cov(ln(PPL(Q)), ln(PPL(base))): %10.6lf\n", log_ppl_cov);
    const double log_ppl_cor = log_ppl_cov / (log_ppl.second*log_ppl_base.second);
    LOG("Cor(ln(PPL(Q)), ln(PPL(base))): %6.2lf%%\n", 100.0*log_ppl_cor);

    const double log_ppl_ratio_val = log_ppl.first - log_ppl_base.first;
    const double log_ppl_ratio_unc = sqrt(log_ppl.second*log_ppl.second + log_ppl_base.second*log_ppl_base.second - 2.0*log_ppl_cov);
    LOG("Mean ln(PPL(Q)/PPL(base))     : %10.6lf ± %10.6lf\n", log_ppl_ratio_val, log_ppl_ratio_unc);

    const double ppl_ratio_val = exp(log_ppl_ratio_val);
    const double ppl_ratio_unc = ppl_ratio_val * log_ppl_ratio_unc; // ppl_ratio_unc = sqrt( (dexp(x) / dx) ** 2 * log_ppl_ratio.second ** 2 )
    LOG("Mean PPL(Q)/PPL(base)         : %10.6lf ± %10.6lf\n", ppl_ratio_val, ppl_ratio_unc);

    const double ppl_cov = ppl_val * ppl_base_val * log_ppl_cov;
    const double ppl_diff_val = ppl_val - ppl_base_val;
    const double ppl_diff_unc = sqrt(ppl_unc*ppl_unc + ppl_base_unc*ppl_base_unc - 2.0*ppl_cov);
    LOG("Mean PPL(Q)-PPL(base)         : %10.6lf ± %10.6lf\n", ppl_diff_val, ppl_diff_unc);

    LOG("\n");

    LOG("====== KL divergence statistics ======\n");
    auto kl_div = mean_and_uncertainty(kld.sum_kld, kld.sum_kld2, kld.count);
    LOG("Mean    KLD: %10.6lf ± %10.6lf\n", kl_div.first, kl_div.second);
    auto kld_median = kld_values.size()%2 == 0 ? 0.5f*(kld_values[kld_values.size()/2] + kld_values[kld_values.size()/2-1])
                                               : kld_values[kld_values.size()/2];

    auto percentile = [] (std::vector<float> values, float fraction) {
        if (fraction <= 0) return values.front();
        if (fraction >= 1) return values.back();
        float p = fraction*(values.size() - 1);
        size_t ip = size_t(p); p -= ip;
        return (1 - p)*values[ip] + p*values[std::min(ip+1, values.size()-1)];
    };

    LOG("Maximum KLD: %10.6f\n", kld_values.back());
    LOG("99.9%%   KLD: %10.6f\n", percentile(kld_values, 0.999f));
    LOG("99.0%%   KLD: %10.6f\n", percentile(kld_values, 0.990f));
    LOG("95.0%%   KLD: %10.6f\n", percentile(kld_values, 0.950f));
    LOG("90.0%%   KLD: %10.6f\n", percentile(kld_values, 0.900f));
    LOG("Median  KLD: %10.6f\n", kld_median);
    LOG("10.0%%   KLD: %10.6f\n", percentile(kld_values, 0.100f));
    LOG(" 5.0%%   KLD: %10.6f\n", percentile(kld_values, 0.050f));
    LOG(" 1.0%%   KLD: %10.6f\n", percentile(kld_values, 0.010f));
    LOG(" 0.1%%   KLD: %10.6f\n", percentile(kld_values, 0.001f));
    LOG("Minimum KLD: %10.6f\n", kld_values.front());

    LOG("\n");

    LOG("====== Token probability statistics ======\n");

    auto p_diff = mean_and_uncertainty(kld.sum_p_diff, kld.sum_p_diff2, kld.count);
    LOG("Mean    Δp: %6.3lf ± %5.3lf %%\n",  100.0*p_diff.first, 100.0*p_diff.second);

    auto p_diff_median = p_diff_values.size()%2 == 0 ? 0.5f*(p_diff_values[p_diff_values.size()/2] + p_diff_values[p_diff_values.size()/2-1])
                                               : p_diff_values[p_diff_values.size()/2];

    LOG("Maximum Δp: %6.3lf%%\n",  100.0*p_diff_values.back());
    LOG("99.9%%   Δp: %6.3lf%%\n", 100.0*percentile(p_diff_values, 0.999f));
    LOG("99.0%%   Δp: %6.3lf%%\n", 100.0*percentile(p_diff_values, 0.990f));
    LOG("95.0%%   Δp: %6.3lf%%\n", 100.0*percentile(p_diff_values, 0.950f));
    LOG("90.0%%   Δp: %6.3lf%%\n", 100.0*percentile(p_diff_values, 0.900f));
    LOG("75.0%%   Δp: %6.3lf%%\n", 100.0*percentile(p_diff_values, 0.750f));
    LOG("Median  Δp: %6.3lf%%\n",  100.0*p_diff_median);
    LOG("25.0%%   Δp: %6.3lf%%\n", 100.0*percentile(p_diff_values, 0.250f));
    LOG("10.0%%   Δp: %6.3lf%%\n", 100.0*percentile(p_diff_values, 0.100f));
    LOG(" 5.0%%   Δp: %6.3lf%%\n", 100.0*percentile(p_diff_values, 0.050f));
    LOG(" 1.0%%   Δp: %6.3lf%%\n", 100.0*percentile(p_diff_values, 0.010f));
    LOG(" 0.1%%   Δp: %6.3lf%%\n", 100.0*percentile(p_diff_values, 0.001f));
    LOG("Minimum Δp: %6.3lf%%\n",  100.0*p_diff_values.front());

    auto p_diff_mse = mean_and_uncertainty(kld.sum_p_diff2, kld.sum_p_diff4, kld.count);
    // LOG("MSE Δp    : %10.6lf ± %10.6lf\n", p_diff_mse.first, p_diff_mse.second);

    const double p_diff_rms_val = sqrt(p_diff_mse.first);
    const double p_diff_rms_unc = 0.5/p_diff_rms_val * p_diff_mse.second;
    LOG("RMS Δp    : %6.3lf ± %5.3lf %%\n", 100.0*p_diff_rms_val, 100.0*p_diff_rms_unc);

    const double same_top_p = 1.0*kld.n_same_top/kld.count;
    LOG("Same top p: %6.3lf ± %5.3lf %%\n", 100.0*same_top_p, 100.0*sqrt(same_top_p*(1.0 - same_top_p)/(kld.count - 1)));
    return true;
}

// Full-corpus reference protocol (native-endian fixed-width scalars, like legacy logits):
// magic[8] = "_logitF1", uint32 context, uint32 vocabulary, uint64 token_count,
// token_count llama_token values, then token_count-1 compact rows. Each row is
// float scale, float min_log_probability, uint16 codes[vocabulary], padded to an
// even number of codes. Unlike legacy rows, the entire logit range is retained.
// Tokenization is common_tokenize(..., add_special=true) once for the whole file.
// Input i predicts token i+1, including across context boundaries. State resets
// before inputs 0, context, 2*context, ...; positions restart at zero, no overlap
// and no per-context BOS substitution. Candidate and reference must use identical
// model/tokenizer settings, context, batch and microbatch flags. The header checks
// context/vocabulary/tokens, not model runtime settings. Compact rows approximate
// reference probabilities; measure their floor with a same-model BF16 comparison.
bool perplexity_full_same_file(const std::string & a, const std::string & b);
bool perplexity_full_same_file(const std::string & a, const std::string & b) {
    if (a.empty() || b.empty()) { return false; }
#ifdef _WIN32
    // NUL is a device, not a filesystem path; MSVC rejects canonicalizing it.
    // Keep regular-file alias checks intact, including hard links.
    const bool a_null = _stricmp(a.c_str(), "NUL") == 0;
    const bool b_null = _stricmp(b.c_str(), "NUL") == 0;
    if (a_null || b_null) { return a_null && b_null; }
#endif
    // libstdc++ may retain a relative path when none of its components exist.
    // Start from absolute paths so a new output and its ./ alias compare equally.
    return std::filesystem::weakly_canonical(std::filesystem::absolute(a)) ==
        std::filesystem::weakly_canonical(std::filesystem::absolute(b)) ||
        (std::filesystem::exists(a) && std::filesystem::exists(b) && std::filesystem::equivalent(a, b));
}

bool perplexity_full_valid_params(const common_params & params) {
    const int32_t limit = params.ppl_full_ctx_limit;
    if (limit < 0 || limit == 1 || (limit > 0 && (!params.ppl_full || !params.kl_divergence || params.logits_file.empty()))) {
        LOG_ERR("--ppl-full-ctx-limit must be 0 or >= 2 and requires --ppl-full --kl-divergence with a reference when positive\n");
        return false;
    }
    if ((!params.kld_token_output.empty() && !params.ppl_full) ||
        (params.ppl_full && (params.n_ctx <= 0 || params.ppl_subset_option || params.n_chunks != -1 || params.ppl_stride != 0 ||
            params.logits_file.empty() || params.prompt_file.empty() || params.hellaswag ||
            params.winogrande || params.multiple_choice))) {
        LOG_ERR("--ppl-full requires positive context, -f and --save-all-logits/--kl-divergence-base; "
            "--chunks, --ppl-stride and task scoring are incompatible; --kld-token-output requires --ppl-full\n");
        return false;
    }
    return true;
}

bool perplexity_full_valid_size(std::istream & reference, const perplexity_full_layout & layout) {
    reference.seekg(0, std::ios::end);
    if (!reference || reference.tellg() != layout.offset(layout.predictions)) { return false; }
    reference.seekg(24, std::ios::beg);
    return reference && reference.tellg() == std::streamoff(24);
}

bool perplexity_full_valid_metadata(const uint16_t * row) {
    float metadata[2];
    std::memcpy(metadata, row, sizeof(metadata));
    return std::isfinite(metadata[0]) && std::isfinite(metadata[1]) && metadata[0] >= 0;
}

// Shared with the optional offline persistent SINQ evaluator.
bool perplexity_full(llama_context * ctx, const common_params & params, uint64_t * scored_predictions) {
    if (!perplexity_full_valid_params(params) || !params.ppl_full) { return false; }
    auto fail = [](const char * message) {
        LOG_ERR("ppl-full: %s\n", message);
        return false;
    };
    const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const uint32_t n_ctx = uint32_t(params.n_ctx);
    const uint32_t n_vocab = uint32_t(llama_vocab_n_tokens(vocab));
    const auto tokens = common_tokenize(ctx, params.prompt, true);
    const uint64_t token_count = tokens.size();
    if (token_count < 2 || n_vocab == 0 || llama_n_ctx(ctx) < n_ctx) {
        return fail("need at least two tokens, a nonempty vocabulary and the requested context");
    }
    for (auto token : tokens) {
        if (token < 0 || uint32_t(token) >= n_vocab) {
            return fail("input contains a token outside the model vocabulary");
        }
    }
    // A token-output path must never overwrite its corpus or reference (including aliases).
    const auto same_file = perplexity_full_same_file;
    try {
        if (same_file(params.logits_file, params.prompt_file) ||
            same_file(params.kld_token_output, params.prompt_file) ||
            same_file(params.kld_token_output, params.logits_file)) {
            return fail("corpus, reference and token-output paths must be distinct");
        }
    } catch (const std::filesystem::filesystem_error & error) {
        LOG_ERR("ppl-full: cannot validate output paths: %s\n", error.what());
        return false;
    }
    perplexity_full_layout layout;
    if (!layout.init(token_count, n_vocab)) {
        return fail("reference size exceeds stream limits");
    }
    const uint64_t row_bytes = layout.row_bytes;
    const size_t row_words = size_t(row_bytes / sizeof(uint16_t));
    const uint32_t prefix = layout.prefix_length(n_ctx, params.ppl_full_ctx_limit);
    const uint64_t predictions = layout.scored(n_ctx, prefix);
    const bool screened = prefix < n_ctx;
    std::ifstream reference;
    std::ofstream baseline;
    if (params.kl_divergence) {
        reference.open(params.logits_file, std::ios::binary);
        char magic[8] = {};
        uint32_t stored_ctx = 0, stored_vocab = 0;
        uint64_t stored_count = 0;
        reference.read(magic, sizeof(magic));
        reference.read(reinterpret_cast<char *>(&stored_ctx), sizeof(stored_ctx));
        reference.read(reinterpret_cast<char *>(&stored_vocab), sizeof(stored_vocab));
        reference.read(reinterpret_cast<char *>(&stored_count), sizeof(stored_count));
        if (!reference || std::memcmp(magic, "_logitF1", 8) || stored_ctx != n_ctx ||
                stored_vocab != n_vocab || stored_count != token_count) {
            return fail("invalid reference header or mismatched context, vocabulary or token count");
        }
        if (!perplexity_full_valid_size(reference, layout)) {
            return fail("truncated reference, trailing reference data or seek failure");
        }
        for (uint64_t i = 0; i < token_count; ++i) {
            llama_token stored_token = LLAMA_TOKEN_NULL;
            reference.read(reinterpret_cast<char *>(&stored_token), sizeof(stored_token));
            if (!reference || stored_token != tokens[size_t(i)]) {
                LOG_ERR("ppl-full: reference token mismatch or read failure at input %llu\n", (unsigned long long) i);
                return false;
            }
        }
    } else {
        baseline.open(params.logits_file, std::ios::binary | std::ios::trunc);
        baseline.write("_logitF1", 8);
        baseline.write(reinterpret_cast<const char *>(&n_ctx), sizeof(n_ctx));
        baseline.write(reinterpret_cast<const char *>(&n_vocab), sizeof(n_vocab));
        baseline.write(reinterpret_cast<const char *>(&token_count), sizeof(token_count));
        // Bound individual stream writes, including for very large token arrays.
        for (size_t i = 0; i < tokens.size(); ) {
            const size_t count = std::min<size_t>(tokens.size() - i, 1 << 18);
            baseline.write(reinterpret_cast<const char *>(tokens.data() + i), count * sizeof(llama_token));
            if (!baseline) {
                return fail("cannot write reference header or tokens");
            }
            i += count;
        }
    }
    std::ofstream output;
    if (!params.kld_token_output.empty()) {
        output.open(params.kld_token_output, std::ios::trunc);
        output << "input_index\tcontext_position\ttarget_token\tkld\tbase_nll\tcandidate_nll\ttop1_agree\tcandidate_top1\n";
        output << std::setprecision(17);
        if (!output) {
            return fail("cannot open or write token output");
        }
    }
    const int n_batch = std::max(1, std::min({int(n_ctx), params.n_batch,
        int(llama_n_batch(ctx)), ppl_max_logits_rows(int(n_vocab), params)}));
#ifdef _WIN32
    const bool discard_reference = !params.kl_divergence && _stricmp(params.logits_file.c_str(), "NUL") == 0;
#else
    const bool discard_reference = !params.kl_divergence && params.logits_file == "/dev/null";
#endif
    const bool pipeline_scoring = params.kl_divergence || discard_reference;
    std::vector<uint16_t> encoded(discard_reference ? 0 : size_t(n_batch) * row_words);
    std::vector<double> batch_nll(n_batch);
    std::vector<std::array<double, 4>> batch_metrics(n_batch);
    std::vector<double> kld_values;
    if (params.kl_divergence) {
        kld_values.reserve(size_t(predictions));
    }
    // The parsed CPU parameters already resolve -t/defaults. Scoring is row-parallel,
    // so do not launch more threads than the largest batch can actually use.
    const int scoring_rows = int(std::min<uint64_t>(n_batch, predictions));
    const int scoring_threads = std::max(1, std::min(params.cpuparams.n_threads, scoring_rows));
    std::vector<std::thread> workers(scoring_threads - 1);
    common_batch batch(ctx);
    double candidate_nll = 0, base_nll = 0, nll2 = 0, sum_kld = 0;
    uint64_t same_top = 0;
    int64_t decode_us = 0, validation_us = 0, reference_us = 0, scoring_us = 0, output_us = 0;
    // One owned previous batch lets CPU probability work overlap the next GPU
    // decode. Never retain llama_get_logits storage across another decode.
    std::vector<float> scoring_logits(pipeline_scoring ? size_t(n_batch)*n_vocab : 0);
    std::vector<uint16_t> scoring_encoded(params.kl_divergence ? encoded.size() : 0);
    std::future<bool> scoring_job;
    auto finish_batch = [&](size_t first, int position, int count) {
        const int64_t start = ggml_time_us();
        if (params.kl_divergence) {
            if (!perplexity_full_compare_batch(int(n_vocab),scoring_logits.data(),scoring_encoded.data(),
                    tokens.data()+first+1,count,scoring_threads,batch_metrics.data())) {
                return fail("nonfinite candidate logits");
            }
            scoring_us += ggml_time_us()-start;
        } else if (discard_reference) {
            if (!perplexity_full_nll_batch(int(n_vocab), scoring_logits.data(), tokens.data()+first+1,
                    count, scoring_threads, batch_nll.data())) {
                return fail("nonfinite candidate logits or invalid target");
            }
            for (int i = 0; i < count; ++i) {
                candidate_nll += batch_nll[i];
                nll2 += batch_nll[i]*batch_nll[i];
            }
            scoring_us += ggml_time_us()-start;
        }
        const int64_t output_start = ggml_time_us();
        // A single scoring job owns reductions and ordered output. The main
        // thread joins it before recycling buffers or reading final totals.
        for (int i = 0; i < count; ++i) {
            const auto & metrics = batch_metrics[i];
            if (params.kl_divergence) {
                sum_kld += metrics[0];
                base_nll += metrics[1];
                candidate_nll += metrics[2];
                same_top += uint64_t(metrics[3]);
                kld_values.push_back(metrics[0]);
            }
            if (output.is_open()) {
                output << first+i << '\t' << position+i << '\t' << tokens[first+i+1] << '\t';
                if (params.kl_divergence) {
                    output << metrics[0] << '\t' << metrics[1] << '\t' << metrics[2] << '\t' << int(metrics[3]) << '\t'
                           << perplexity_full_top1(int(n_vocab), scoring_logits.data()+size_t(i)*n_vocab);
                } else {
                    output << "NA\t" << batch_nll[i] << "\tNA\tNA\tNA";
                }
                output << '\n';
            }
        }
        if (output.is_open() && !output) { return fail("token output write failed"); }
        output_us += ggml_time_us()-output_start;
        return true;
    };
    LOG_INF("ppl-full%s: %llu tokens, %llu predictions, context=%u batch=%d microbatch=%u; "
        "state resets every context, no overlap or BOS replacement\n",
        screened ? " screened" : "", (unsigned long long) token_count, (unsigned long long) predictions,
        n_ctx, n_batch, llama_n_ubatch(ctx));
    for (size_t first = 0; first < tokens.size() - 1; ) {
        const auto step = layout.next_batch(first, n_ctx, prefix, n_batch);
        const int position = step.position;
        const int count = step.count;
        const uint64_t next = step.next;
        if (position == 0) {
            llama_memory_clear(llama_get_memory(ctx), true);
        }
        batch.clear();
        for (int i = 0; i < count; ++i) {
            batch.add(tokens[first + i], position + i, 0, true);
        }
        std::future<std::pair<bool,int64_t>> reference_read;
        if (params.kl_divergence) {
            // One bounded row batch only. Its read overlaps GPU inference, not
            // another read or numerical reduction; stream ordering is unchanged.
            reference_read = std::async(std::launch::async,[&reference,&encoded,count,row_bytes]() {
                const int64_t start = ggml_time_us();
                reference.read(reinterpret_cast<char *>(encoded.data()),count*row_bytes);
                return std::make_pair(bool(reference),ggml_time_us()-start);
            });
        }
        int64_t stage_start = ggml_time_us();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            return fail("decode failed");
        }
        const float * logits = llama_get_logits(ctx);
        if (!logits) {
            return fail("decode returned no logits");
        }
        decode_us += ggml_time_us() - stage_start;
        stage_start = ggml_time_us();
        if (!pipeline_scoring) {
            for (size_t i = 0; i < size_t(count)*n_vocab; ++i) {
                if (!std::isfinite(logits[i])) { return fail("nonfinite candidate logits"); }
            }
        }
        validation_us += ggml_time_us() - stage_start;
        stage_start = ggml_time_us();
        if (params.kl_divergence) {
            const auto read_result = reference_read.get();
            reference_us += read_result.second;
            if (!read_result.first) { return fail("reference row read failed"); }
            for (int i = 0; i < count; ++i) {
                if (!perplexity_full_valid_metadata(encoded.data() + size_t(i) * row_words)) {
                    return fail("invalid reference row metadata");
                }
            }
            if (scoring_job.valid() && !scoring_job.get()) { return false; }
            std::copy_n(logits,size_t(count)*n_vocab,scoring_logits.data());
            encoded.swap(scoring_encoded);
            scoring_job = std::async(std::launch::async,finish_batch,first,position,count);
        } else if (discard_reference) {
            if (scoring_job.valid() && !scoring_job.get()) { return false; }
            std::copy_n(logits, size_t(count)*n_vocab, scoring_logits.data());
            scoring_job = std::async(std::launch::async,finish_batch,first,position,count);
        } else {
            workers.resize(std::min(scoring_threads, count) - 1);
            if (!process_logits(baseline, int(n_vocab), logits, tokens.data() + first, count,
                    workers, encoded, candidate_nll, nll2, batch_nll.data())) { return false; }
            scoring_us += ggml_time_us()-stage_start;
            if (!finish_batch(first,position,count)) { return false; }
        }
        // The reference read is complete. Only the scoring job owns the previous rows.
        if (next > first + count && !layout.seek(reference, next)) {
            return fail("cannot seek past omitted reference rows");
        }
        first = size_t(next);
    }
    if (scoring_job.valid() && !scoring_job.get()) { return false; }
    LOG_INF("ppl-full timing: decode_and_logits_ms=%.3f validation_ms=%.3f reference_read_ms=%.3f "
            "probability_scoring_ms=%.3f token_output_ms=%.3f scoring_threads=%d "
            "reference_io_overlapped=%d scoring_includes_parallel_validation=%d previous_batch_scoring_overlapped=%d\n",
        decode_us/1000.0,validation_us/1000.0,reference_us/1000.0,scoring_us/1000.0,output_us/1000.0,scoring_threads,
        int(params.kl_divergence),int(pipeline_scoring),int(pipeline_scoring));
    if (baseline.is_open()) {
        baseline.flush();
        baseline.close();
        if (!baseline) {
            return fail("reference flush/close failed");
        }
    }
    if (output.is_open()) {
        output.flush();
        output.close();
        if (!output) {
            return fail("token output flush/close failed");
        }
    }
    if (params.kl_divergence && (reference.peek() != std::char_traits<char>::eof() || reference.bad())) {
        return fail("trailing reference data or read failure");
    }
    const uint64_t actual = params.kl_divergence ? kld_values.size() : layout.predictions;
    if (actual != predictions) { return fail("unexpected prediction count"); }
    if (scored_predictions) { *scored_predictions = actual; }
    const char * scope = screened ? "Screened" : "Full-corpus";
    const double count = double(predictions);
    LOG("%s %s PPL: %.9g (%llu predictions)\n", scope, params.kl_divergence ? "candidate" : "base",
        std::exp(candidate_nll / count), (unsigned long long) predictions);
    if (params.kl_divergence) {
        // Sorting a copy leaves all position-aligned observations in corpus order.
        auto sorted = kld_values;
        std::sort(sorted.begin(), sorted.end());
        auto percentile = [&](double fraction) {
            const double index = fraction * (sorted.size() - 1);
            const size_t low = size_t(index);
            return sorted[low] + (index - low) * (sorted[std::min(low + 1, sorted.size() - 1)] - sorted[low]);
        };
        LOG("%s base PPL: %.9g; top1 agreement: %.9g\n", scope, std::exp(base_nll / count), same_top / count);
        LOG("%sFull-vocabulary KL(ref||candidate): mean=%.12g median=%.12g P95=%.12g P99=%.12g P99.9=%.12g max=%.12g\n",
            screened ? "Screened " : "", sum_kld / count, percentile(0.5), percentile(0.95), percentile(0.99), percentile(0.999), sorted.back());
    }
    return true;
}

// satisfies -Wmissing-declarations
int llama_perplexity(int argc, char ** argv);

int llama_perplexity(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    params.n_ctx = 512;
    params.escape = false;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }

    const int32_t n_ctx = params.n_ctx;
    if (n_ctx <= 0) {
        LOG_ERR("%s: perplexity tool requires '--ctx-size' > 0\n", __func__);
        return 1;
    }

    if (!perplexity_full_valid_params(params)) { return 1; }

    if (params.ppl_full) {
        params.n_parallel = 1;
    } else if (params.hellaswag || params.winogrande || params.multiple_choice) {
        params.n_parallel = std::max(4, params.n_parallel);
        params.kv_unified = true;
    } else { // Perplexity & KL divergence
        params.n_parallel = std::max(1, params.n_batch / n_ctx);
    }
    params.n_ctx = params.n_parallel * n_ctx;
    params.n_batch = std::min(params.n_batch, params.n_ctx);

    if (params.ppl_stride > 0) {
        LOG_INF("Will perform strided perplexity calculation -> adjusting context size from %d to %d\n",
                params.n_ctx, params.n_ctx + params.ppl_stride/2);
        params.n_ctx += params.ppl_stride/2;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    // load the model and apply lora adapter, if any
    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    if (model == nullptr) {
        LOG_ERR("%s: unable to load model\n", __func__);
        return 1;
    }

    if (ctx == nullptr) {
        LOG_ERR("%s: failed to create context\n", __func__);
        return 1;
    }

    if (params.ppl_full) {
        const bool success = perplexity_full(ctx, params);
        llama_perf_context_print(ctx);
        common_memory_breakdown_print(ctx);
        llama_backend_free();
        return success ? 0 : 1;
    }

    const int n_ctx_train = llama_model_n_ctx_train(model);

    if (params.n_ctx > n_ctx_train) {
        LOG_WRN("%s: model was trained on only %d context tokens (%d specified)\n",
                __func__, n_ctx_train, params.n_ctx);
    }

    // print system information
    {
        LOG_INF("\n");
        LOG_INF("%s\n", common_params_get_system_info(params).c_str());
    }

    struct results_perplexity results;
    if (params.hellaswag) {
        hellaswag_score(ctx, params);
    } else if (params.winogrande) {
        winogrande_score(ctx, params);
    } else if (params.multiple_choice) {
        multiple_choice_score(ctx, params);
    } else if (params.kl_divergence) {
        if (!kl_divergence(ctx, params)) {
            return 1;
        }
    } else {
        results = perplexity(ctx, params, n_ctx);
    }

    LOG("\n");
    llama_perf_context_print(ctx);
    common_memory_breakdown_print(ctx);

    llama_backend_free();

    return 0;
}
