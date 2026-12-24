// Model-backed regression. Pass an interleaved SWA/full GGUF with a window > 256.
#include "common.h"
#include "llama-cpp.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

static void test_restore(llama_model * model, bool unified, bool kvarn, uint32_t tail) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 12288;
    cp.n_seq_max = 2;
    cp.n_batch = cp.n_ubatch = 256;
    cp.kv_unified = unified;
    cp.swa_full = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kv_tail_tokens = tail;
    if (kvarn) {
        cp.kvarn = llama_kvarn_params_for_type(LLAMA_KVARN_K4V4_G128);
    } else {
        cp.type_k = cp.type_v = GGML_TYPE_Q4_0;
    }
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx);
    auto mem = llama_get_memory(ctx.get());
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    // With two owners the shared SWA stream has two windows plus 256
    // cells. Fill the peer first so its oldest 128 cells must be reclaimed
    // on restore, with identical attention reduction order in the oracle.
    const int window = llama_model_n_swa(model);
    const int length = kvarn ? 4096 + 63 : window + 128;
    const int peer_length = window + 256;
    const int rewind = length - 65;
    auto fill = [&](int seq, int count) {
        for (int pos = 0; pos < count; pos += 256) {
            common_batch batch(ctx.get());
            for (int i = 0; i < 256 && pos + i < count; ++i) {
                batch.add(1000 + (pos + i + seq)%3, pos + i, seq, false);
            }
            GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        }
    };
    auto replay = [&]() {
        // Reopen the previous sealed group and read the preceding SWA window.
        GGML_ASSERT(llama_memory_seq_rm(mem, 0, rewind, -1));
        common_batch batch(ctx.get());
        batch.add(42, rewind, 0, true);
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        return std::vector<float>(logits, logits + vocab);
    };
    auto save = [&](llama_state_seq_flags flags) {
        std::vector<uint8_t> data(llama_state_seq_get_size_ext(ctx.get(), 0, flags));
        GGML_ASSERT(!data.empty());
        GGML_ASSERT(llama_state_seq_get_data_ext(ctx.get(), data.data(), data.size(), 0, flags) == data.size());
        return data;
    };
    auto restore = [&](const std::vector<uint8_t> & data, llama_state_seq_flags flags) {
        auto * plan = llama_state_seq_prepare_data_ext(ctx.get(), data.data(), data.size(), 0, flags);
        GGML_ASSERT(plan);
        GGML_ASSERT(llama_state_seq_restore_plan_commit(plan) == data.size());
        llama_state_seq_restore_plan_free(plan);
    };
    if (!kvarn) {
        fill(1, peer_length);
    } else if (!unified) {
        fill(1, 256);
    }
    fill(0, length);
    constexpr auto selective = LLAMA_STATE_SEQ_FLAGS_SELF_CONTAINED;
    const auto snapshot = save(selective);
    const auto full = save(0);
    const auto expected = replay();
    GGML_ASSERT(llama_memory_seq_rm(mem, 0, -1, -1));
    restore(full, 0);
    GGML_ASSERT(unified || llama_memory_seq_pos_max(mem, 1) == 255);
    GGML_ASSERT(replay() == expected);
    GGML_ASSERT(llama_memory_seq_rm(mem, 0, -1, -1));
    if (!kvarn) {
        GGML_ASSERT(llama_memory_seq_rm(mem, 1, -1, -1));
        fill(1, peer_length);
    } else if (unified) {
        fill(1, length);
        GGML_ASSERT(llama_memory_seq_rm(mem, 1, -1, -1));
    }
    restore(snapshot, selective);
    if (!kvarn) {
        GGML_ASSERT(llama_memory_seq_pos_max(mem, 1) == peer_length - 1);
        GGML_ASSERT(llama_memory_seq_pos_min(mem, 1) == 128);
    }
    GGML_ASSERT(replay() == expected);
    std::fprintf(stderr, "PASS: %s unified=%d PT=%u full and selective rollback\n",
            kvarn ? "kvarn4" : "q4_0", unified, tail);
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s model.gguf\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.n_gpu_layers = 99;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
    GGML_ASSERT(model);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    GGML_ASSERT(n_vocab > 1002);

    std::unique_ptr<llama_kv_tail_config, decltype(&llama_kv_tail_config_free)> manifest(
            llama_kv_tail_config_init(model.get()), llama_kv_tail_config_free);
    GGML_ASSERT(llama_kv_tail_config_group_count(manifest.get()) == 2);
    std::unique_ptr<llama_kv_tail_request, decltype(&llama_kv_tail_request_free)> request(
            llama_kv_tail_request_init("swa=128,full=256", GGML_TYPE_F16), llama_kv_tail_request_free);
    auto cp = llama_context_default_params();
    cp.n_ctx = 8192;
    cp.n_seq_max = 2;
    cp.n_batch = cp.n_ubatch = 256;
    cp.kv_unified = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kvarn = llama_kvarn_params_for_type(LLAMA_KVARN_K4V4_G128);
    cp.kv_tail_request = request.get();
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    constexpr int length = 1536;
    auto fill = [&](int seq, llama_token token) {
        for (int pos = 0; pos < length; pos += 256) {
            common_batch batch(ctx.get());
            for (int i = 0; i < 256; ++i) {
                batch.add(token, pos + i, seq, false);
            }
            GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        }
    };
    auto probe = [&](int seq) {
        common_batch batch(ctx.get());
        batch.add(42, length, seq, true);
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        std::vector<float> result(logits, logits + n_vocab);
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), seq, length, -1));
        return result;
    };

    fill(0, 1000);
    const auto expected = probe(0);
    fill(1, 1001);
    const auto other = probe(1);
    GGML_ASSERT(expected != other && probe(0) == expected);
    for (int i = 0; i < 2; ++i) {
        llama_kv_tail_group_info group{};
        llama_kv_tail_coverage_info coverage{};
        GGML_ASSERT(llama_kv_tail_config_get_group_info(manifest.get(), i, &group));
        GGML_ASSERT(llama_kv_tail_get_coverage(ctx.get(), 0, i, &coverage));
        std::fprintf(stderr, "%s requested=%u exact=%u\n", group.id, coverage.requested, coverage.exact);
        GGML_ASSERT(coverage.requested == (std::strcmp(group.role, "swa") == 0 ? 128u : 256u));
        GGML_ASSERT(coverage.exact == coverage.requested);
    }
    constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_SELF_CONTAINED;
    std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx.get(), 0, flags));
    GGML_ASSERT(!state.empty());
    GGML_ASSERT(llama_state_seq_get_data_ext(ctx.get(), state.data(), state.size(), 0, flags) == state.size());
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1));
    fill(0, 1002);
    GGML_ASSERT(probe(1) == other);
    GGML_ASSERT(llama_state_seq_set_data_ext(ctx.get(), state.data(), state.size(), 0, flags) == state.size());
    GGML_ASSERT(probe(0) == expected && probe(1) == other);
    common_batch both(ctx.get());
    both.add(42, length, 0, true);
    both.add(43, length, 1, true);
    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, both.get()) == 0);
    std::fprintf(stderr, "PASS: unified SWA isolation, coverage order and checkpoint (%zu bytes)\n", state.size());
    ctx.reset();
    for (bool unified : { true, false }) {
        for (uint32_t tail : { 0u, 128u, 1024u }) {
            test_restore(model.get(), unified, true, tail);
        }
    }
    test_restore(model.get(), true, false, 128);
}
