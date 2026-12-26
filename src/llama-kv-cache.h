#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-kv-cache-tail.h"
#include "llama-memory.h"

#include <atomic>
#include <memory>
#include <set>
#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

//
// llama_kv_cache
//

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            assert(tail_src_slots.size() == tail_dst_slots.size());
            return ssrc.empty() && tail_src_slots.empty() && !tail_transaction;
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
        std::vector<int32_t> tail_src_slots;
        std::vector<int32_t> tail_dst_slots;
        bool tail_transaction = false;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm;              // [ns]
        std::vector<idx_vec_t>    idxs;              // [ns]
        std::vector<idx_vec_t>    stage_slots;       // [ns], structured caches only
        std::vector<int32_t>      previous_stage_slots; // pre-seal assignment for historical reads
        std::vector<int32_t>      group_stage_slots; // complete post-allocation assignment

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
            stage_slots.clear();
            previous_stage_slots.clear();
            group_stage_slots.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
                 uint32_t   n_ubatch = 0,
                 uint32_t   tail_tokens = 0,
                ggml_type   tail_type = GGML_TYPE_F16,
                 uint32_t   tail_tokens_requested = UINT32_MAX,
                     bool   tail_metadata_only = false,
                 uint32_t   tail_rollback_tokens = 0,
                 uint32_t   tail_visibility_window = 0,
                 const char * name_tag = "",
                     bool   disable_attn_rot = false,
                     bool   is_indexer = false,
        // keep the K/V of the filtered layers (all if filter_mmap is null) in a file in this dir, mapped to host memory
                 const char *   mmap_dir = nullptr,
        const layer_filter_cb & filter_mmap = nullptr);

    ~llama_kv_cache() = default;

    // the K/V of layer il are in the file-backed host buffer
    bool layer_in_file(int32_t il) const { return kv_file_layers.count(il) > 0; }

    // t (or the tensor it views) is in a --kv-offload-dir file, also in a no-alloc load
    static bool tensor_in_file(const ggml_tensor * t);

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    uint32_t get_kv_n_stream() const override;
    uint32_t get_kv_size() const override;
    llama_memory_context_ptr init_kv_batch(const std::vector<llama_ubatch> & ubatches) override;

    bool get_can_shift() const override;
    seq_rm_capability get_seq_rm_capability() const override;

    void clear(bool data) override;

    bool can_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const override;
    bool seq_rm_plan(
            llama_seq_id seq_id, llama_pos p0, llama_pos p1,
            llama_pos & planned_p0, llama_pos & planned_p1) const override;
    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    bool seq_rm_cell(llama_seq_id seq_id, uint32_t cell_idx) override;

    int cells_at_pos(llama_seq_id seq_id, llama_pos pos, uint32_t * cell_indices, int n_max) override;

    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;
    llama_kv_memory_stats kv_memory_stats() const override;
    ggml_type get_kv_tail_type() const override { return tail_type; }
    uint32_t get_kv_tail_group_count() const override { return 1; }
    bool get_kv_tail_coverage(
            uint32_t group_index,
            llama_seq_id seq_id,
            llama_kv_tail_coverage_info & out) const override;
    void reset_kv_tail_planner_timing() override;
    uint64_t get_kv_tail_planner_timing_ns() const override;

    uint32_t n_layers_in_file() const override;

    // state write/load

    bool requires_state_for_partial_restore() const override;
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;
    void state_read_sinfo(
            llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags,
            slot_info_vec_t * sinfos_out, const slot_info_vec_t * sinfos_in);

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;
    uint32_t get_stream_for_seq(llama_seq_id seq_id) const;

    // return all cell indices for seq_id at the given position
    std::vector<uint32_t> cells_at(llama_seq_id seq_id, llama_pos p) const;

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    virtual uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_k_tail(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v_tail(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_k_tail_fallback(ggml_context * ctx, int32_t il, ggml_tensor * body_idxs) const;
    ggml_tensor * get_v_tail_fallback(ggml_context * ctx, int32_t il, ggml_tensor * body_idxs) const;
    uint32_t get_tail_slots() const {
        return uses_shared_tail() ? other->get_tail_slots() : (has_tail_overlay() ? tail_slots : 0);
    }
    ggml_type get_tail_type() const { return uses_shared_tail() ? other->get_tail_type() : tail_type; }
    uint32_t get_tail_tokens() const {
        return uses_shared_tail() ? other->get_tail_tokens() : (has_tail_overlay() ? tail_plan.effective_tokens : 0);
    }
    uint32_t get_tail_arena_stride() const {
        return uses_shared_tail() ? other->get_tail_arena_stride() : (has_tail_overlay() ? tail_arena_stride : 0);
    }
    uint32_t get_tail_rollback_tokens() const {
        return uses_shared_tail() ? other->get_tail_rollback_tokens() : tail_plan.compact_layout.rollback_tokens;
    }
    llama_kv_tail_storage_kind get_tail_storage_kind() const {
        return uses_shared_tail() ? other->get_tail_storage_kind() : tail_plan.kind;
    }
    bool has_kv_body() const {
        return uses_shared_tail() ? other->has_kv_body() : tail_plan.kind != LLAMA_KV_TAIL_STORAGE_COMPACT_NATIVE_EXACT;
    }
    bool has_kv_body(int32_t il) const;
    bool has_tail_current(int32_t il) const;
    ggml_backend_dev_t get_tail_backend(int32_t il) const;
    bool has_tail_overlay() const {
        return uses_shared_tail() ? other->has_tail_overlay() :
                tail_plan.kind == LLAMA_KV_TAIL_STORAGE_OVERLAY ||
                tail_plan.kind == LLAMA_KV_TAIL_STORAGE_COMPACT_OVERLAY ||
                tail_plan.kind == LLAMA_KV_TAIL_STORAGE_COMPACT_NATIVE_EXACT;
    }
    bool has_compact_tail() const {
        return uses_shared_tail() ? other->has_compact_tail() :
                tail_plan.kind == LLAMA_KV_TAIL_STORAGE_COMPACT_OVERLAY ||
                tail_plan.kind == LLAMA_KV_TAIL_STORAGE_COMPACT_NATIVE_EXACT;
    }
    uint32_t get_tail_attention_stride(uint32_t n_query_tokens = 0) const;
    uint32_t get_tail_body_execution_stride() const;
    uint32_t get_tail_body_execution_rows(int32_t il) const;
    llama_kv_tail_route get_tail_route(int32_t il) const;
    const llama_kv_tail_layer_route * get_tail_layer_route(int32_t il) const;
    bool get_tail_explicit_bias(int32_t il) const;
    const std::vector<llama_kv_tail_layer_route> & get_tail_layer_routes() const;
    void set_tail_routes(std::vector<llama_kv_tail_layer_route> routes);
    // Structured caches construct their ordinary body before committing any
    // exact-tail metadata. Finalization is idempotent for the owning standard
    // cache and explicit for metadata-only caches.
    void finalize_tail_overlay_metadata();
    stream_copy_info take_pending_tail_copies();
    void commit_pending_tail_copy();
    void cancel_pending_tail_copy();
    std::vector<int32_t> state_tail_cell_ordinals(llama_seq_id seq_id, uint32_t stream) const;
    std::vector<int32_t> state_tail_payload_slots(llama_seq_id seq_id) const;
    std::vector<uint32_t> state_source_cells(llama_seq_id seq_id) const;
    std::vector<std::vector<int32_t>> take_restored_tail_payload_slots();
    void clone_logical_state_from(const llama_kv_cache & source);
    void swap_logical_state_from(llama_kv_cache & source);
    void set_allocation_group_size(uint32_t group_size, uint32_t stage_groups = 1);
    bool allocation_cell_uses_stage(uint32_t cell) const;
    int32_t allocation_cell_stage_slot(uint32_t cell) const;
    const std::vector<int32_t> & get_allocation_stage_slots() const;
    void set_state_remap_group_size(uint32_t group_size);
    const std::vector<std::pair<uint32_t, uint32_t>> & get_state_cell_remap() const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_k_with_tail(
            ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs,
            ggml_tensor * tail_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v_with_tail(
            ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs,
            ggml_tensor * tail_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_k_tail(
            ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * tail_idxs,
            int32_t il, ggml_tensor * dependency = nullptr) const;
    ggml_tensor * cpy_v_tail(
            ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * tail_idxs,
            int32_t il, ggml_tensor * dependency = nullptr) const;
    void finish_tail_batch(bool success, bool payload_may_be_modified);

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    llama_memory_status update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_tail_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_tail_body_idxs(ggml_context * ctx) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_tail_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_tail_body_idxs(ggml_tensor * dst) const;
    void set_input_k_idxs_backend(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs_backend(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;
    void set_input_k_shift_tail(ggml_tensor * dst) const;

    void set_input_kq_mask   (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_kq_mask_mapped(
            ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn,
            const std::vector<int64_t> & read_cells) const;
    void set_input_kq_mask_tail(
            ggml_tensor * body, ggml_tensor * exact,
            ggml_tensor * read_idxs, ggml_tensor * body_read_idxs, ggml_tensor * bias_read_idxs,
            const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_kq_mask_tail_mapped(
            ggml_tensor * body, ggml_tensor * exact,
            ggml_tensor * read_idxs, ggml_tensor * body_read_idxs, ggml_tensor * bias_read_idxs,
            const llama_ubatch * ubatch, bool causal_attn,
            const std::vector<int64_t> & read_cells) const;
    bool can_pack_tail_body(const llama_ubatch & ubatch) const;
    void set_input_tail_body_plan(
            ggml_tensor * query_order, ggml_tensor * run_desc,
            ggml_tensor * body_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // read-only access to the KV cell metadata for a given stream
    const llama_kv_cells & get_cells(uint32_t stream) const { return v_cells[stream]; }
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_attn_mask_mapped(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch,
            bool causal_attn, const std::vector<int64_t> & read_cells) const;
    // pools of kpool consecutive tokens of a sequence, in the order of their positions, for a pooled indexer (hy_v4_flash)
    // the pools are rebuilt from the cells for every ubatch, so no sequence edit can leave them stale
    //   pool_idxs [kpool, n_pool]          I32: member cells of each complete pool, cell 0 for an unused one
    //   pool_pos  [n_pool*n_pos_per_embd]  I32: position of the first member, where the pooled key is rotated
    //   pool_mask [n_pool, n_tokens]       F16: 0 for a pool of the token's sequence that ends before the token's own pool, else -inf
    //   tail_idxs [kpool, n_tokens]        I32: cells of the token's own pool, the token's cell for the members it does not have yet
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;
    void set_input_relative_pos_mapped(ggml_tensor * dst, const llama_ubatch * ubatch,
            uint32_t extent, const std::vector<int64_t> & read_cells) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // entries with no matching cell are set to LLAMA_TOKEN_NULL
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    // collect cell indices in [0, n_kv) for seq_id with position in [p0, p1)
    void get_cells_in_pos_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const;

private:
    bool seq_rm_unchecked(llama_seq_id seq_id, llama_pos p0, llama_pos p1);
    void reset_allocation_head(llama_seq_id seq_id);
    void rebuild_allocation_head(llama_seq_id seq_id);
    bool reconcile_allocation_stage_slots();
    std::vector<uint32_t> allocation_live_stage_groups() const;

    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;
        ggml_tensor * k_tail;
        ggml_tensor * v_tail;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // SWA
    const uint32_t n_swa = 0;

    const uint32_t tail_tokens = 0;
    const uint32_t tail_rollback_tokens = 0;

    // A metadata-only cache does not own the exact payload: its caller keeps a
    // compressed body that still holds every position. Losing exact rows to a
    // deep suffix removal therefore only shrinks coverage to PARTIAL until the
    // tail refills, so no persistent rollback reserve is required.
    const bool tail_metadata_only = false;
    ggml_type tail_type = GGML_TYPE_COUNT;
    llama_kv_tail_storage_plan tail_plan {
        LLAMA_KV_TAIL_STORAGE_DISABLED,
        0,
        0,
        0,
        GGML_TYPE_F16,
        GGML_TYPE_F16,
        GGML_TYPE_F16,
        GGML_TYPE_F16,
        false,
        false,
        GGML_TYPE_COUNT,
        GGML_TYPE_COUNT,
        0,
        { 0, 0, 0 },
        0,
        0,
        0,
        0,
        0,
        false,
        false,
        false,
    };
    uint32_t tail_arena_stride = 0;
    uint32_t tail_attention_stride = 0;
    uint32_t tail_sink_slots = 0;
    uint32_t tail_slots = 0;
    std::unique_ptr<llama_kv_tail_store> tail;
    std::vector<std::vector<uint64_t>> tail_generations;
    std::vector<std::vector<uint64_t>> tail_generations_before_batch;
    uint64_t tail_ordinal = 0;
    std::vector<int64_t> tail_write_slots;
    std::vector<std::vector<int32_t>> restored_tail_payload_slots;
    uint32_t allocation_group_size = 1;
    uint32_t allocation_stage_groups = 1;
    // Structured unified caches reserve whole record groups for one exact
    // sequence-id set. Completed records remain freely shareable capacity;
    // only incomplete groups contend for the small cyclic F16 stage. Keep an
    // independent cursor per logical sequence and select new groups whose
    // stage slot is not occupied by another live frontier.
    std::vector<uint32_t> allocation_seq_heads;
    std::vector<int32_t> allocation_group_stage_slots; // Zero-based slots, -1 for unstaged groups.
    uint32_t state_remap_group_size = 1;
    std::vector<std::pair<uint32_t, uint32_t>> state_cell_remap;
    uint32_t tail_write_levels = 0;
    bool tail_preparing = false;
    bool tail_graph_started = false;
    bool tail_planner_timing_enabled = false;
    mutable std::atomic<uint64_t> tail_planner_timing_ns { 0 };
    const bool is_indexer = false;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // K/V of the sparse attention layers in a file mapped to host memory (--kv-offload-dir)
    struct kv_file_map {
        void * addr = nullptr;
        size_t size = 0;
        int    fd   = -1;
        ~kv_file_map();
    };
    std::unique_ptr<kv_file_map> kv_file;
    std::set<int32_t>            kv_file_layers;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;
    // Shared auxiliary layer id -> source model layer id.
    std::unordered_map<int32_t, int32_t> shared_layer_ids;

    bool uses_shared_tail() const;
    bool is_shared_layer(int32_t il) const;
    int32_t shared_layer_id(int32_t il) const;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    void state_write_body(llama_io_write_i & io, llama_seq_id seq_id) const;
    void state_write_tail(llama_io_write_i & io, llama_seq_id seq_id) const;
    struct state_v2_manifest;
    state_v2_manifest state_v2_collect(llama_seq_id seq_id, bool body_only) const;
    void state_v2_write_manifest(llama_io_write_i & io, const state_v2_manifest & manifest) const;
    state_v2_manifest state_v2_read_manifest(
            llama_io_read_i & io,
            llama_seq_id seq_id,
            bool body_only,
            uint32_t version) const;
    void state_v2_write_body_payload(llama_io_write_i & io, const state_v2_manifest & manifest) const;
    void state_v2_write_tail_payload(llama_io_write_i & io, const state_v2_manifest & manifest) const;
    std::vector<std::vector<uint32_t>> state_v2_read_payload_and_install(
            llama_io_read_i & io,
            llama_seq_id seq_id,
            llama_state_seq_flags flags,
            state_v2_manifest & manifest,
            uint64_t body_payload_size,
            uint64_t tail_payload_size,
            uint32_t version,
            const slot_info_vec_t * sinfos_in);
    void materialize_pending_copies();
    std::vector<std::vector<uint32_t>> state_read_body(
            llama_io_read_i & io, llama_seq_id seq_id, uint32_t n_stream_cur,
            slot_info_vec_t * sinfos_out, const slot_info_vec_t * sinfos_in);
    void state_read_impl(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags,
            slot_info_vec_t * sinfos_out, const slot_info_vec_t * sinfos_in);
    void state_read_tail(
            llama_io_read_i & io,
            llama_seq_id seq_id,
            const std::vector<std::vector<uint32_t>> & restored_cells,
            llama_state_seq_flags flags);

    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,
            slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;
    void graph_compute_start() override;
    void graph_compute_finish(ggml_status status) override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    virtual uint32_t get_n_kv() const;
    virtual llama_kv_cache * get_kv() const;
    virtual const llama_kv_cache::slot_info & current_sinfo() const;
    virtual const slot_info_vec_t & get_sinfos() const;
    virtual uint32_t get_n_kv_rows() const;

    virtual ggml_type type_k() const;
    virtual ggml_type type_v() const;

    // get views of the current state of the cache
    virtual ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    virtual ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;
    virtual ggml_tensor * get_k_tail(ggml_context * ctx, int32_t il) const;
    virtual ggml_tensor * get_v_tail(ggml_context * ctx, int32_t il) const;
    virtual ggml_tensor * get_k_tail_fallback(ggml_context * ctx, int32_t il, ggml_tensor * body_idxs) const;
    virtual ggml_tensor * get_v_tail_fallback(ggml_context * ctx, int32_t il, ggml_tensor * body_idxs) const;
    virtual uint32_t get_tail_slots() const;
    virtual ggml_type get_tail_type() const;
    virtual uint32_t get_tail_tokens() const;
    virtual uint32_t get_tail_arena_stride() const;
    virtual uint32_t get_tail_attention_stride(uint32_t n_query_tokens = 0) const;
    virtual uint32_t get_tail_body_execution_stride() const;
    virtual uint32_t get_tail_body_execution_rows(int32_t il) const;
    virtual bool has_compact_tail() const;
    virtual bool has_kv_body() const;
    virtual bool has_kv_body(int32_t il) const;
    virtual bool has_tail_current(int32_t il) const;
    virtual ggml_backend_dev_t get_tail_backend(int32_t il) const;
    virtual llama_kv_tail_storage_kind get_tail_storage_kind() const;
    virtual uint32_t get_tail_rollback_tokens() const;
    virtual llama_kv_tail_route get_tail_route(int32_t il) const;
    virtual const llama_kv_tail_layer_route * get_tail_layer_route(int32_t il) const;
    virtual bool get_tail_explicit_bias(int32_t il) const;
    virtual bool can_pack_tail_body(const llama_ubatch & ubatch) const;

    virtual ggml_tensor * get_k_scale(int32_t il) const;
    virtual ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    virtual ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    virtual ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;
    virtual ggml_tensor * cpy_k_with_tail(
            ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs,
            ggml_tensor * tail_idxs, int32_t il) const;
    virtual ggml_tensor * cpy_v_with_tail(
            ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs,
            ggml_tensor * tail_idxs, int32_t il) const;
    virtual ggml_tensor * cpy_k_tail(
            ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * tail_idxs,
            int32_t il, ggml_tensor * dependency = nullptr) const;
    virtual ggml_tensor * cpy_v_tail(
            ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * tail_idxs,
            int32_t il, ggml_tensor * dependency = nullptr) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    virtual ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    virtual ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    virtual ggml_tensor * build_input_tail_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    virtual ggml_tensor * build_input_tail_body_idxs(ggml_context * ctx) const;

    virtual std::vector<ggml_tensor *> get_k_rot() const;
    virtual std::vector<ggml_tensor *> get_v_rot() const;

    virtual void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    virtual void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    virtual void set_input_tail_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    virtual void set_input_tail_body_idxs(ggml_tensor * dst) const;
    virtual void set_input_k_idxs_backend(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    virtual void set_input_v_idxs_backend(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    virtual void set_input_k_shift   (ggml_tensor * dst) const;
    virtual void set_input_kq_mask   (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    virtual void set_input_kq_mask_tail(
            ggml_tensor * body, ggml_tensor * exact,
            ggml_tensor * read_idxs, ggml_tensor * body_read_idxs, ggml_tensor * bias_read_idxs,
            const llama_ubatch * ubatch, bool causal_attn) const;
    virtual void set_input_tail_body_plan(
            ggml_tensor * query_order, ggml_tensor * run_desc,
            ggml_tensor * body_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    virtual void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    virtual void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    virtual void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, uint32_t kpool) const;

    // see llama_kv_cache::get_prev_tokens()
    virtual void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;
    bool graph_started = false;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;
};
