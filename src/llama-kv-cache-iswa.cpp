#include "llama-kv-cache-iswa.h"

#include "llama-kv-cache-kvarn.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <string>

namespace {

class llama_kv_cache_kvarn_shared final : public llama_memory_i {
public:
    llama_kv_cache_kvarn_shared(
            llama_kv_cache_kvarn * source,
            std::unique_ptr<llama_kv_cache> metadata,
            std::vector<int32_t> graph_layers) :
        source(source), metadata(std::move(metadata)), graph_layers(std::move(graph_layers)) {
    }

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) override {
        return std::make_unique<llama_kv_cache_kvarn_context>(
                source, metadata->init_batch(balloc, n_ubatch, embd_all), nullptr, graph_layers);
    }

    llama_memory_context_ptr init_full() override {
        return std::make_unique<llama_kv_cache_kvarn_context>(
                source, metadata->init_full(), nullptr, graph_layers);
    }

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override {
        return std::make_unique<llama_kv_cache_kvarn_context>(
                source, metadata->init_update(lctx, optimize), lctx, graph_layers);
    }

    uint32_t get_kv_n_stream() const override { return metadata->get_kv_n_stream(); }
    uint32_t get_kv_size() const override { return metadata->get_kv_size(); }
    llama_memory_context_ptr init_kv_batch(const std::vector<llama_ubatch> & ubatches) override {
        return std::make_unique<llama_kv_cache_kvarn_context>(
                source, metadata->init_kv_batch(ubatches), nullptr, graph_layers);
    }

    bool get_can_shift() const override { return metadata->get_can_shift(); }
    seq_rm_capability get_seq_rm_capability() const override { return metadata->get_seq_rm_capability(); }
    void clear(bool data) override { metadata->clear(data); }
    bool can_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const override {
        return metadata->can_seq_rm(seq_id, p0, p1);
    }
    bool seq_rm_plan(
            llama_seq_id seq_id, llama_pos p0, llama_pos p1,
            llama_pos & planned_p0, llama_pos & planned_p1) const override {
        return metadata->seq_rm_plan(seq_id, p0, p1, planned_p0, planned_p1);
    }
    bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) override {
        return metadata->seq_rm(seq_id, p0, p1);
    }
    bool seq_rm_cell(llama_seq_id seq_id, uint32_t cell_idx) override {
        return metadata->seq_rm_cell(seq_id, cell_idx);
    }
    int cells_at_pos(llama_seq_id seq_id, llama_pos pos, uint32_t * cells, int n_max) override {
        return metadata->cells_at_pos(seq_id, pos, cells, n_max);
    }
    void seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) override {
        metadata->seq_cp(src, dst, p0, p1);
    }
    void seq_keep(llama_seq_id seq_id) override { metadata->seq_keep(seq_id); }
    void seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) override {
        metadata->seq_add(seq_id, p0, p1, shift);
    }
    void seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) override {
        metadata->seq_div(seq_id, p0, p1, d);
    }
    llama_pos seq_pos_min(llama_seq_id seq_id) const override { return metadata->seq_pos_min(seq_id); }
    llama_pos seq_pos_max(llama_seq_id seq_id) const override { return metadata->seq_pos_max(seq_id); }
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override {
        return metadata->memory_breakdown();
    }
    llama_kv_memory_stats kv_memory_stats() const override { return metadata->kv_memory_stats(); }
    ggml_type get_kv_tail_type() const override { return metadata->get_kv_tail_type(); }
    void state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const override {
        metadata->state_write(io, seq_id, flags);
    }
    void state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) override {
        metadata->state_read(io, seq_id, flags);
    }

private:
    llama_kv_cache_kvarn * source;
    std::unique_ptr<llama_kv_cache> metadata;
    std::vector<int32_t> graph_layers;
};

} // namespace

//
// llama_kv_cache_iswa
//

llama_kv_cache_iswa::llama_kv_cache_iswa(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_batch,
                 uint32_t   n_ubatch,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
          llama_kvarn_params kvarn,
                 uint32_t tail_tokens,
                 uint32_t tail_tokens_swa,
                ggml_type tail_type,
                 uint32_t tail_tokens_requested,
                 uint32_t tail_tokens_swa_requested,
                 uint32_t tail_rollback_tokens,
                     bool tail_native_exact_swa) :
    llama_kv_cache_iswa(
            model, no_alloc, model.hparams,
            type_k, type_v,
            v_trans, offload, swa_full, unified,
            kv_size, n_seq_max, n_batch, n_ubatch,
            mem_other, filter, reuse, share, kvarn, tail_tokens, tail_tokens_swa, tail_type,
            tail_tokens_requested, tail_tokens_swa_requested, tail_rollback_tokens,
            tail_native_exact_swa) {
}

llama_kv_cache_iswa::llama_kv_cache_iswa(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_batch,
                 uint32_t   n_ubatch,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
          llama_kvarn_params kvarn,
                 uint32_t tail_tokens,
                 uint32_t tail_tokens_swa,
                ggml_type tail_type,
                 uint32_t tail_tokens_requested,
                 uint32_t tail_tokens_swa_requested,
                 uint32_t tail_rollback_tokens,
                     bool tail_native_exact_swa) : unified(unified) {

    if (tail_tokens_requested == UINT32_MAX) {
        tail_tokens_requested = tail_tokens;
    }
    if (tail_tokens_swa_requested == UINT32_MAX) {
        tail_tokens_swa_requested = tail_tokens_swa;
    }

    // chain filters
    const layer_filter_cb filter_base = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return !hparams.is_swa(il);
    };

    const layer_filter_cb filter_swa  = [filter, hparams](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return  hparams.is_swa(il);
    };

    // Match the model-bound tail manifest's lowest-layer order.
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        if (hparams.has_kv(il) && !hparams.is_recr(il) && (!filter || filter(il))) {
            const bool swa = hparams.is_swa(il);
            if (tail_group_is_swa.empty() || tail_group_is_swa.front() != swa) {
                tail_group_is_swa.push_back(swa);
                if (tail_group_is_swa.size() == 2) {
                    break;
                }
            }
        }
    }

    const uint32_t size_base = kv_size;
    // Structured SWA records are addressed by (stream, position). Each slot
    // needs a private window even when full-attention cells are pooled.
    const bool use_kvarn = kvarn.type != LLAMA_KVARN_TYPE_DISABLED;
    const llama_kvarn_iswa_policy kvarn_policy = llama_kvarn_iswa_policy_for(
            use_kvarn, hparams.n_swa > 0, n_seq_max);
    const bool private_swa = kvarn_policy == LLAMA_KVARN_ISWA_ALL_LAYERS && !tail_native_exact_swa;

    // note: the SWA cache is always padded to 256 for performance
    //       https://github.com/ggml-org/llama.cpp/issues/17037
    uint32_t size_swa = GGML_PAD(std::min(size_base, hparams.n_swa*(unified && !private_swa ? n_seq_max : 1) + n_ubatch), 256);

    if (tail_type == GGML_TYPE_COUNT && use_kvarn) {
        // KVarN's exact representation is F16 by default. Resolve the cache
        // family once here so a standard SWA fallback and a structured group
        // cannot silently allocate different automatic tail types.
        tail_type = GGML_TYPE_F16;
    }
    llama_kvarn_params kvarn_swa = kvarn;
    if (use_kvarn && kvarn.swa_key_bits != 0) {
        const std::string swa_type_name =
            "kvarn_k" + std::to_string(kvarn.swa_key_bits) +
            "v" + std::to_string(kvarn.swa_value_bits) + "_g128";
        const llama_kvarn_type swa_type = llama_kvarn_type_from_name(swa_type_name.c_str());
        GGML_ASSERT(swa_type != LLAMA_KVARN_TYPE_INVALID);

        kvarn_swa = llama_kvarn_params_for_type(swa_type);
        kvarn_swa.sinkhorn_iters      = kvarn.sinkhorn_iters;
        kvarn_swa.sink_tokens         = kvarn.sink_tokens;
        kvarn_swa.fail_if_unsupported = kvarn.fail_if_unsupported;
    }

    // when using full-size SWA cache, we set the SWA cache size to be equal to the base cache size
    if (swa_full) {
        LLAMA_LOG_WARN("%s: using full-size SWA cache (ref: %s)\n",
                __func__, "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");

        size_swa = size_base;
    }
    if (kvarn_policy == LLAMA_KVARN_ISWA_ALL_LAYERS) {
        LLAMA_LOG_INFO("%s: KVarN enabled for all layers (non-SWA %s, SWA %s sliding-window ring)\n",
                __func__, llama_kvarn_type_name(kvarn.type), llama_kvarn_type_name(kvarn_swa.type));
    }

    auto make_cache = [=, &model, &hparams](uint32_t size, uint32_t n_swa, llama_swa_type swa_type,
                          const layer_filter_cb & layer_filter, llama_memory_t cache_mem_other,
                          const llama_kvarn_params & cache_kvarn,
                          const layer_share_cb & cache_share) -> std::unique_ptr<llama_memory_i> {
        const bool is_swa_group = n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE;
        bool has_group_layers = false;
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            if (hparams.has_kv(il) && (!layer_filter || layer_filter(il))) {
                has_group_layers = true;
                break;
            }
        }
        const bool kvarn_ok = has_group_layers &&
            cache_kvarn.type != LLAMA_KVARN_TYPE_DISABLED &&
            (!is_swa_group || kvarn_policy == LLAMA_KVARN_ISWA_ALL_LAYERS);
        if (kvarn_ok) {
            const uint32_t exact_tokens = n_swa > 0 ? tail_tokens_swa : tail_tokens;
            const uint32_t exact_requested = n_swa > 0 ? tail_tokens_swa_requested : tail_tokens_requested;
            const uint32_t visibility_window = n_swa > 0 ? std::min(size, n_swa) : size;
            if ((is_swa_group && tail_native_exact_swa) ||
                    (!is_swa_group && exact_tokens >= visibility_window)) {
                // A fully covered SWA group is a compact exact ring: its
                // quantized types remain planner inputs and the standard cache
                // omits them physically. A fully covered non-SWA group has no
                // compressed body either, so represent it directly as an exact
                // standard cache instead of requiring a compiled quant pair.
                const ggml_type standard_type_k = is_swa_group ? type_k : tail_type;
                const ggml_type standard_type_v = is_swa_group ? type_v : tail_type;
                return std::make_unique<llama_kv_cache>(
                        model, no_alloc, hparams, standard_type_k, standard_type_v,
                        v_trans, offload, unified, size, n_seq_max,
                        n_swa, swa_type, nullptr, layer_filter, reuse, nullptr,
                        n_ubatch, exact_tokens, tail_type, exact_requested,
                        false, is_swa_group ? std::max(128u, tail_rollback_tokens) : tail_rollback_tokens, exact_tokens);
            }
            // Structured KVarN records do not participate in cross-context
            // sharing, so cache_mem_other and share are intentionally omitted.
            return std::make_unique<llama_kv_cache_kvarn>(
                    model, hparams, cache_kvarn, offload, unified && !is_swa_group,
                    size, n_seq_max, n_batch, n_ubatch, 1,
                    n_swa, swa_type, layer_filter, reuse,
                    exact_tokens, tail_type, exact_requested, tail_rollback_tokens,
                    !v_trans && (!reuse || model.arch == LLM_ARCH_GEMMA4) && !cache_share && tail_type == GGML_TYPE_F16 &&
                    (model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_LLAMA ||
                     model.arch == LLM_ARCH_GEMMA4 || model.arch == LLM_ARCH_MUSE_GLIMMER) &&
                    llama_kvarn_split_supported(model, offload, is_swa_group || n_seq_max > 1, n_ubatch));
        }

        if (auto * kvarn_other = dynamic_cast<llama_kv_cache_kvarn *>(cache_mem_other)) {
            if (!cache_share) {
                throw std::runtime_error("structured KVarN cache sharing requires a layer mapping");
            }
            std::vector<int32_t> shared_graph_layers(hparams.n_layer_all, -1);
            for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
                if (layer_filter && layer_filter(il)) {
                    const int32_t shared_il = cache_share(il);
                    if (shared_il < 0) {
                        throw std::runtime_error("structured KVarN auxiliary sharing requires every selected layer to be shared");
                    }
                    try {
                        (void) kvarn_other->mapped_layer_id(shared_il);
                    } catch (const std::out_of_range &) {
                        throw std::runtime_error("structured KVarN auxiliary sharing mapped to an unavailable target layer");
                    }
                    shared_graph_layers[il] = shared_il;
                }
            }

            auto metadata_view = kvarn_other->make_shared_metadata_cache(model);
            return std::make_unique<llama_kv_cache_kvarn_shared>(
                    kvarn_other, std::move(metadata_view), std::move(shared_graph_layers));
        }
        if (cache_mem_other && dynamic_cast<llama_kv_cache *>(cache_mem_other) == nullptr) {
            throw std::runtime_error("cannot share auxiliary KV caches with incompatible representations");
        }

        const uint32_t exact_tokens = has_group_layers
            ? (n_swa > 0 ? tail_tokens_swa : tail_tokens)
            : 0;
        const uint32_t exact_requested = has_group_layers
            ? (n_swa > 0 ? tail_tokens_swa_requested : tail_tokens_requested)
            : 0;
        return std::make_unique<llama_kv_cache>(
                model, no_alloc, hparams, type_k, type_v,
                v_trans, offload, unified, size, n_seq_max,
                n_swa, swa_type, cache_mem_other, layer_filter, reuse, cache_share,
                n_ubatch, exact_tokens, tail_type, exact_requested,
                false, tail_rollback_tokens);
    };

    LLAMA_LOG_INFO("%s: creating non-SWA KV cache, size = %u cells\n", __func__, size_base);

    llama_kv_cache_iswa * mem_other_iswa = nullptr;
    if (mem_other) {
        mem_other_iswa = dynamic_cast<llama_kv_cache_iswa *>(mem_other);
        if (!mem_other_iswa) {
            throw std::runtime_error("cannot share an auxiliary ISWA cache with a non-ISWA target cache");
        }
    }

    llama_memory_t mem_other_base = mem_other_iswa ? mem_other_iswa->get_base() : nullptr;
    llama_memory_t mem_other_swa  = mem_other_iswa ? mem_other_iswa->get_swa()  : nullptr;

    kv_base = make_cache(size_base, 0, LLAMA_SWA_TYPE_NONE, filter_base, mem_other_base, kvarn, share);

    LLAMA_LOG_INFO("%s: creating     SWA KV cache, size = %u cells\n", __func__, size_swa);

    kv_swa = make_cache(size_swa, hparams.n_swa, hparams.swa_type, filter_swa, mem_other_swa, kvarn_swa, share);

    if (model.arch == LLM_ARCH_DFLASH && &hparams == &model.hparams &&
            !swa_full && !mem_other_swa && !share && !filter && !reuse) {
        swa_capacity = size_swa;
        swa_capacity_max = size_base;
        make_swa = [=](uint32_t size) {
            return make_cache(size, hparams.n_swa, hparams.swa_type, filter_swa, nullptr, kvarn_swa, share);
        };
    }
}

bool llama_kv_cache_iswa::grow_swa(
        const std::function<void(llama_memory_i &, llama_memory_i &)> & transfer) {
    if (!swa_growth_pending || !make_swa || swa_capacity >= swa_capacity_max) {
        return false;
    }
    const uint32_t size = uint32_t(std::min<uint64_t>(swa_capacity_max, uint64_t(swa_capacity)*2));
    auto replacement = make_swa(size);
    transfer(*kv_swa, *replacement);
    kv_swa = std::move(replacement);
    LLAMA_LOG_INFO("%s: grew owned DFlash SWA cache from %u to %u cells\n", __func__, swa_capacity, size);
    swa_capacity = size;
    return true;
}

void llama_kv_cache_iswa::clear(bool data) {
    kv_base->clear(data);
    kv_swa ->clear(data);
}

bool llama_kv_cache_iswa::can_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    return kv_base->can_seq_rm(seq_id, p0, p1) &&
           kv_swa ->can_seq_rm(seq_id, p0, p1);
}

bool llama_kv_cache_iswa::seq_rm_plan(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1,
        llama_pos & planned_p0, llama_pos & planned_p1) const {
    return llama_memory_seq_rm_plan_all(
            seq_id, p0, p1, { kv_base.get(), kv_swa.get() }, planned_p0, planned_p1);
}

bool llama_kv_cache_iswa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (!can_seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (!kv_base->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    return kv_swa->seq_rm(seq_id, p0, p1);
}

bool llama_kv_cache_iswa::seq_rm_cell(llama_seq_id seq_id, uint32_t cell_idx) {
    if (!kv_base->seq_rm_cell(seq_id, cell_idx)) {
        return false;
    }

    return kv_swa->seq_rm_cell(seq_id, cell_idx);
}

int llama_kv_cache_iswa::cells_at_pos(llama_seq_id seq_id, llama_pos pos, uint32_t * cell_indices, int n_max) {
    return kv_base->cells_at_pos(seq_id, pos, cell_indices, n_max);
}

void llama_kv_cache_iswa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    kv_base->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_swa ->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_kv_cache_iswa::seq_keep(llama_seq_id seq_id) {
    kv_base->seq_keep(seq_id);
    kv_swa ->seq_keep(seq_id);
}

void llama_kv_cache_iswa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_base->seq_add(seq_id, p0, p1, shift);
    kv_swa ->seq_add(seq_id, p0, p1, shift);
}

void llama_kv_cache_iswa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_base->seq_div(seq_id, p0, p1, d);
    kv_swa ->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_kv_cache_iswa::seq_pos_min(llama_seq_id seq_id) const {
    // the base cache is a superset of the SWA cache, so we can just check the SWA cache
    return kv_swa->seq_pos_min(seq_id);
}

llama_pos llama_kv_cache_iswa::seq_pos_max(llama_seq_id seq_id) const {
    return kv_swa->seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_iswa::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_base->memory_breakdown();
    for (const auto & buft_size : kv_swa->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

llama_kv_memory_stats llama_kv_cache_iswa::kv_memory_stats() const {
    llama_kv_memory_stats result = kv_base->kv_memory_stats();
    result.add(kv_swa->kv_memory_stats());
    return result;
}

ggml_type llama_kv_cache_iswa::get_kv_tail_type() const {
    const ggml_type base = kv_base->get_kv_tail_type();
    const ggml_type swa  = kv_swa ->get_kv_tail_type();
    if (base == GGML_TYPE_COUNT) {
        return swa;
    }
    if (swa == GGML_TYPE_COUNT) {
        return base;
    }
    if (base != swa) {
        throw std::runtime_error(format(
                "KV tail groups resolved to incompatible storage types %s and %s",
                ggml_type_name(base), ggml_type_name(swa)));
    }
    return base;
}

uint32_t llama_kv_cache_iswa::get_kv_tail_group_count() const {
    return uint32_t(tail_group_is_swa.size());
}

bool llama_kv_cache_iswa::get_kv_tail_coverage(
        uint32_t group_index, llama_seq_id seq_id, llama_kv_tail_coverage_info & out) const {
    if (group_index >= tail_group_is_swa.size()) {
        return false;
    }
    const auto & group = tail_group_is_swa[group_index] ? kv_swa : kv_base;
    return group->get_kv_tail_coverage(0, seq_id, out);
}

void llama_kv_cache_iswa::reset_kv_tail_planner_timing() {
    kv_base->reset_kv_tail_planner_timing();
    kv_swa->reset_kv_tail_planner_timing();
}

uint64_t llama_kv_cache_iswa::get_kv_tail_planner_timing_ns() const {
    return kv_base->get_kv_tail_planner_timing_ns() + kv_swa->get_kv_tail_planner_timing_ns();
}

bool llama_kv_cache_iswa::requires_state_for_partial_restore() const {
    return kv_base->requires_state_for_partial_restore() ||
           kv_swa->requires_state_for_partial_restore();
}

llama_memory_context_ptr llama_kv_cache_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    swa_growth_pending = false;

    const bool equal_streams = !unified || kv_swa->get_kv_n_stream() > 1;

    // first try simple split
    do {
        if (equal_streams) {
            // requires equal splits, so we skip the simple split
            break;
        }

        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = balloc.split_simple(n_ubatch);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto ctx_base = kv_base->init_kv_batch(ubatches);
        if (!ctx_base || llama_memory_status_is_fail(ctx_base->get_status())) {
            break;
        }

        auto ctx_swa = kv_swa->init_kv_batch(ubatches);
        if (!ctx_swa || llama_memory_status_is_fail(ctx_swa->get_status())) {
            swa_growth_pending = true;
            break;
        }

        return std::make_unique<llama_kv_cache_iswa_context>(
                std::move(ctx_base), std::move(ctx_swa), std::move(ubatches));
    } while (false);

    // if it fails, try equal split
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, equal_streams, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto ctx_base = kv_base->init_kv_batch(ubatches);
        if (!ctx_base || llama_memory_status_is_fail(ctx_base->get_status())) {
            break;
        }

        auto ctx_swa = kv_swa->init_kv_batch(ubatches);
        if (!ctx_swa || llama_memory_status_is_fail(ctx_swa->get_status())) {
            swa_growth_pending = true;
            break;
        }

        return std::make_unique<llama_kv_cache_iswa_context>(
                std::move(ctx_base), std::move(ctx_swa), std::move(ubatches));
    } while (false);

    // TODO: if we fail again, we should attempt different splitting strategies
    //       but to do that properly, we first have to refactor the batches to be more flexible

    return std::make_unique<llama_kv_cache_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache_iswa::init_full() {
    return std::make_unique<llama_kv_cache_iswa_context>(this);
}

llama_memory_context_ptr llama_kv_cache_iswa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_iswa_context>(this, lctx, optimize);
}

uint32_t llama_kv_cache_iswa::get_kv_n_stream() const {
    return std::max(kv_base->get_kv_n_stream(), kv_swa->get_kv_n_stream());
}

llama_memory_context_ptr llama_kv_cache_iswa::init_kv_batch(const std::vector<llama_ubatch> & ubatches) {
    auto ctx_base = kv_base->init_kv_batch(ubatches);
    if (!ctx_base || llama_memory_status_is_fail(ctx_base->get_status())) {
        return std::make_unique<llama_kv_cache_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    auto ctx_swa = kv_swa->init_kv_batch(ubatches);
    if (!ctx_swa || llama_memory_status_is_fail(ctx_swa->get_status())) {
        return std::make_unique<llama_kv_cache_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    return std::make_unique<llama_kv_cache_iswa_context>(
            std::move(ctx_base), std::move(ctx_swa), ubatches);
}

bool llama_kv_cache_iswa::get_can_shift() const {
    return kv_base->get_can_shift() &&
           kv_swa->get_can_shift() &&
           kv_base->get_kv_size() == kv_swa->get_kv_size();
}

llama_memory_i::seq_rm_capability llama_kv_cache_iswa::get_seq_rm_capability() const {
    return llama_memory_seq_rm_capability_all({ kv_base.get(), kv_swa.get() });
}

bool llama_kv_cache_iswa::state_seq_can_save(llama_seq_id seq_id) const {
    return kv_base->state_seq_can_save(seq_id) &&
           kv_swa->state_seq_can_save(seq_id);
}

bool llama_kv_cache_iswa::state_seq_can_restore(llama_seq_id seq_id) const {
    return kv_base->state_seq_can_restore(seq_id) &&
           kv_swa->state_seq_can_restore(seq_id);
}

bool llama_kv_cache_iswa::state_seq_can_save(
        llama_seq_id seq_id, llama_state_seq_flags flags) const {
    return kv_base->state_seq_can_save(seq_id, flags) &&
           kv_swa->state_seq_can_save(seq_id, flags);
}

bool llama_kv_cache_iswa::state_seq_can_restore(
        llama_seq_id seq_id, llama_state_seq_flags flags) const {
    return kv_base->state_seq_can_restore(seq_id, flags) &&
           kv_swa->state_seq_can_restore(seq_id, flags);
}

void llama_kv_cache_iswa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    const bool include_base = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0 ||
                              kv_base->requires_state_for_partial_restore();
    if (include_base) {
        kv_base->state_write(io, seq_id, flags);
    }

    kv_swa->state_write(io, seq_id, flags);
}

void llama_kv_cache_iswa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    const bool include_base = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0 ||
                              kv_base->requires_state_for_partial_restore();
    if (include_base) {
        kv_base->state_read(io, seq_id, flags);
    }

    kv_swa->state_read(io, seq_id, flags);
}

llama_memory_i * llama_kv_cache_iswa::get_base() const {
    return kv_base.get();
}

llama_memory_i * llama_kv_cache_iswa::get_swa() const {
    return kv_swa.get();
}

//
// llama_kv_cache_iswa_context
//

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(llama_memory_status status) : status(status) {}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv) :
    ctx_base(kv->get_base()->init_full()),
    ctx_swa (kv->get_swa ()->init_full()),
    status(llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status())) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv,
        llama_context * lctx,
        bool optimize) :
    ctx_base(kv->get_base()->init_update(lctx, optimize)),
    ctx_swa (kv->get_swa ()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status())) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_memory_context_ptr ctx_base_in,
        llama_memory_context_ptr ctx_swa_in,
        std::vector<llama_ubatch> ubatches) :
    ubatches(std::move(ubatches)),
    ctx_base(std::move(ctx_base_in)),
    ctx_swa (std::move(ctx_swa_in)),
    status(llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status())) {
}

llama_kv_cache_iswa_context:: ~llama_kv_cache_iswa_context() = default;

bool llama_kv_cache_iswa_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_base->next();
    ctx_swa ->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_iswa_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_base->apply();
    res = res & ctx_swa ->apply();

    return res;
}

void llama_kv_cache_iswa_context::graph_compute_start() {
    ctx_base->graph_compute_start();
    ctx_swa->graph_compute_start();
}

void llama_kv_cache_iswa_context::graph_compute_finish(ggml_status compute_status) {
    ctx_base->graph_compute_finish(compute_status);
    ctx_swa->graph_compute_finish(compute_status);
}

llama_memory_status llama_kv_cache_iswa_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_iswa_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_base() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_base.get());
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_swa()  const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_swa.get());
}
