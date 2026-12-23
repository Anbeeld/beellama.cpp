#include "llama-memory-hybrid.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-context.h"

//
// llama_memory_hybrid
//

llama_memory_hybrid::llama_memory_hybrid(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                 uint32_t   n_ubatch,
                 uint32_t   tail_tokens,
                ggml_type   tail_type,
                 uint32_t   tail_tokens_requested,
                 uint32_t   tail_rollback_tokens,
               const char * attn_mmap_dir,
    const layer_filter_cb & filter_attn_mmap) :
    hparams(model.hparams),
    mem_attn(new llama_kv_cache(
        model,
        no_alloc,
        model.hparams,
        type_k,
        type_v,
        v_trans,
        offload,
        unified,
        kv_size,
        n_seq_max,
        n_swa,
        swa_type,
        nullptr,
        filter_attn == nullptr ?
            [&](int32_t il) { return !hparams.is_recr(il); }
            : filter_attn,
        nullptr,
        nullptr,
        n_ubatch,
        tail_tokens,
        tail_type,
        tail_tokens_requested,
        false,
        tail_rollback_tokens,
        0,
        "",
        false,
        false,
        attn_mmap_dir,
        filter_attn_mmap
    )),
    mem_recr(new llama_memory_recurrent(
        model,
        no_alloc,
        type_r,
        type_s,
        offload,
        rs_size,
        n_seq_max,
        n_rs_seq,
        rs_replay,
        filter_recr == nullptr ?
            [&](int32_t il) { return hparams.is_recr(il); }
            : filter_recr
    )) {}

llama_memory_hybrid::llama_memory_hybrid(
        const llama_model & model,
        std::unique_ptr<llama_memory_i> mem_attn,
        std::unique_ptr<llama_memory_recurrent> mem_recr) :
    hparams(model.hparams),
    mem_attn(std::move(mem_attn)),
    mem_recr(std::move(mem_recr)) {
}

llama_memory_context_ptr llama_memory_hybrid::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (mem_attn->get_kv_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = mem_recr->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!mem_recr->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto ctx_attn = mem_attn->init_kv_batch(ubatches);
        if (!ctx_attn || llama_memory_status_is_fail(ctx_attn->get_status())) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        return std::make_unique<llama_memory_hybrid_context>(
                this, std::move(ctx_attn), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid::init_full() {
    return std::make_unique<llama_memory_hybrid_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_context>(this, lctx, optimize);
}

bool llama_memory_hybrid::get_can_shift() const {
    // Shifting is trivially supported for recurrent
    return mem_attn->get_can_shift();
}

llama_memory_i::seq_rm_capability llama_memory_hybrid::get_seq_rm_capability() const {
    return llama_memory_seq_rm_capability_all({ mem_attn.get(), mem_recr.get() });
}

void llama_memory_hybrid::clear(bool data) {
    mem_attn->clear(data);
    mem_recr->clear(data);
}

bool llama_memory_hybrid::can_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    return mem_recr->can_seq_rm(seq_id, p0, p1) &&
           mem_attn->can_seq_rm(seq_id, p0, p1);
}

bool llama_memory_hybrid::seq_rm_plan(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1,
        llama_pos & planned_p0, llama_pos & planned_p1) const {
    return llama_memory_seq_rm_plan_all(
            seq_id, p0, p1, { mem_attn.get(), mem_recr.get() }, planned_p0, planned_p1);
}

bool llama_memory_hybrid::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (!can_seq_rm(seq_id, p0, p1)) {
        return false;
    }

    // Try removing from the recurrent cache first since it may fail. If it does
    // fail, the cache will not have been mutated.
    if (!mem_recr->seq_rm(seq_id, p0, p1)) {
        return false;
    }
    return mem_attn->seq_rm(seq_id, p0, p1);
}

bool llama_memory_hybrid::seq_rm_cell(llama_seq_id seq_id, uint32_t cell_idx) {
    return mem_attn->seq_rm_cell(seq_id, cell_idx);
}

int llama_memory_hybrid::cells_at_pos(llama_seq_id seq_id, llama_pos pos, uint32_t * cell_indices, int n_max) {
    return mem_attn->cells_at_pos(seq_id, pos, cell_indices, n_max);
}

void llama_memory_hybrid::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    mem_attn->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    mem_recr->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_hybrid::seq_keep(llama_seq_id seq_id) {
    mem_attn->seq_keep(seq_id);
    mem_recr->seq_keep(seq_id);
}

void llama_memory_hybrid::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    mem_attn->seq_add(seq_id, p0, p1, shift);
    mem_recr->seq_add(seq_id, p0, p1, shift);
}

void llama_memory_hybrid::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    mem_attn->seq_div(seq_id, p0, p1, d);
    mem_recr->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_hybrid::seq_pos_min(llama_seq_id seq_id) const {
    // the min of the total cache is the max of the two caches' min values
    return std::max(mem_attn->seq_pos_min(seq_id), mem_recr->seq_pos_min(seq_id));
}

llama_pos llama_memory_hybrid::seq_pos_max(llama_seq_id seq_id) const {
    // the max of the total cache is the min of the two caches' max values
    return std::min(mem_attn->seq_pos_max(seq_id), mem_recr->seq_pos_max(seq_id));
}

uint32_t llama_memory_hybrid::n_layers_in_file() const {
    return mem_attn->n_layers_in_file();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = mem_attn->memory_breakdown();
    for (const auto & buft_size : mem_recr->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

llama_kv_memory_stats llama_memory_hybrid::kv_memory_stats() const {
    return mem_attn->kv_memory_stats();
}

ggml_type llama_memory_hybrid::get_kv_tail_type() const {
    return mem_attn->get_kv_tail_type();
}

uint32_t llama_memory_hybrid::get_kv_tail_group_count() const {
    return mem_attn->get_kv_tail_group_count();
}

bool llama_memory_hybrid::get_kv_tail_coverage(
        uint32_t group_index, llama_seq_id seq_id, llama_kv_tail_coverage_info & out) const {
    return mem_attn->get_kv_tail_coverage(group_index, seq_id, out);
}

void llama_memory_hybrid::reset_kv_tail_planner_timing() {
    mem_attn->reset_kv_tail_planner_timing();
}

uint64_t llama_memory_hybrid::get_kv_tail_planner_timing_ns() const {
    return mem_attn->get_kv_tail_planner_timing_ns();
}

bool llama_memory_hybrid::requires_state_for_partial_restore() const {
    return mem_attn->requires_state_for_partial_restore() ||
           mem_recr->requires_state_for_partial_restore();
}

bool llama_memory_hybrid::state_seq_can_save(llama_seq_id seq_id) const {
    return mem_attn->state_seq_can_save(seq_id) &&
           mem_recr->state_seq_can_save(seq_id);
}

bool llama_memory_hybrid::state_seq_can_restore(llama_seq_id seq_id) const {
    return mem_attn->state_seq_can_restore(seq_id) &&
           mem_recr->state_seq_can_restore(seq_id);
}

bool llama_memory_hybrid::state_seq_can_save(
        llama_seq_id seq_id, llama_state_seq_flags flags) const {
    return mem_attn->state_seq_can_save(seq_id, flags) &&
           mem_recr->state_seq_can_save(seq_id, flags);
}

bool llama_memory_hybrid::state_seq_can_restore(
        llama_seq_id seq_id, llama_state_seq_flags flags) const {
    return mem_attn->state_seq_can_restore(seq_id, flags) &&
           mem_recr->state_seq_can_restore(seq_id, flags);
}

void llama_memory_hybrid::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    const bool include_attn = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0 ||
                              mem_attn->requires_state_for_partial_restore();
    if (include_attn) {
        mem_attn->state_write(io, seq_id, flags);
    }
    mem_recr->state_write(io, seq_id, flags);
}

void llama_memory_hybrid::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    const bool include_attn = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0 ||
                              mem_attn->requires_state_for_partial_restore();
    if (include_attn) {
        mem_attn->state_read(io, seq_id, flags);
    }
    // Both caches stage changes until the reader commits; a failed recurrent
    // read must not clear the live attention cache.
    mem_recr->state_read(io, seq_id, flags);
}

llama_memory_i * llama_memory_hybrid::get_mem_attn() const {
    return mem_attn.get();
}

llama_memory_recurrent * llama_memory_hybrid::get_mem_recr() const {
    return mem_recr.get();
}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_status status) : status(status) {}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_hybrid * mem) :
    ctx_attn(mem->get_mem_attn()->init_full()),
    ctx_recr(mem->get_mem_recr()->init_full()),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize) :
    ctx_attn(mem->get_mem_attn()->init_update(lctx, optimize)),
    ctx_recr(mem->get_mem_recr()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
        llama_memory_context_ptr   ctx_attn_in,
        std::vector<llama_ubatch>   ubatches) :
    ubatches(std::move(ubatches)),
    ctx_attn(std::move(ctx_attn_in)),
    ctx_recr(new llama_memory_recurrent_context(mem->get_mem_recr(), this->ubatches)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

bool llama_memory_hybrid_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_attn->next();
    ctx_recr->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_hybrid_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_attn->apply();
    res = res & ctx_recr->apply();

    return res;
}

void llama_memory_hybrid_context::graph_compute_start() {
    ctx_attn->graph_compute_start();
    ctx_recr->graph_compute_start();
}

void llama_memory_hybrid_context::graph_compute_finish(ggml_status compute_status) {
    ctx_attn->graph_compute_finish(compute_status);
    ctx_recr->graph_compute_finish(compute_status);
}

llama_memory_status llama_memory_hybrid_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_hybrid_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);
    return ubatches[i_next];
}

const llama_kv_cache_context * llama_memory_hybrid_context::get_attn() const {
    auto * result = dynamic_cast<const llama_kv_cache_context *>(ctx_attn.get());
    GGML_ASSERT(result != nullptr);
    return result;
}

const llama_memory_context_i * llama_memory_hybrid_context::get_attn_memory_context() const {
    return ctx_attn.get();
}

const llama_kv_cache_context * llama_memory_hybrid_context::get_attn_kv_context() const {
    auto * result = dynamic_cast<const llama_kv_cache_context *>(ctx_attn.get());
    GGML_ASSERT(result != nullptr);
    return result;
}

const llama_memory_recurrent_context * llama_memory_hybrid_context::get_recr() const {
    return static_cast<const llama_memory_recurrent_context *>(ctx_recr.get());
}
