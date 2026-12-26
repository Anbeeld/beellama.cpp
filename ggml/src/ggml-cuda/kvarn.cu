#include "kvarn.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "common-arch.cuh"
#endif
#include "fattn-kvarn-route-policy.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <vector>

static constexpr int KVAR_N_DIM = 128;
// Dynamic stage/tail depth is carried explicitly in op_params[7]/[8].
static constexpr int KVAR_N_TILE_VALUES = KVAR_N_DIM * KVAR_N_DIM;
// Pad rows by 8 halfs (4 32-bit banks) so both column and half2 row scans are bank-conflict free
// and tile storage (128 * 136 * 2 = 34,816 B) keeps 16-byte alignment for trailing float arrays.
static constexpr int KVAR_N_TILE_STRIDE = KVAR_N_DIM + 8;
// The serial fitter reads one half per lane down a column. Offset
// consecutive rows by one bank for conflict-free access.
static constexpr int KVAR_N_SPLIT_STRIDE = KVAR_N_DIM + 2;
static constexpr int KVAR_N_TILE_STORAGE = KVAR_N_DIM * KVAR_N_TILE_STRIDE;
static constexpr int KVAR_N_REDUCE_FLOATS = 4 * 4;
// Store shared tile verbatim as half on both CUDA and HIP (~39 KiB total shared, allowing 2 CTAs/SM on SM86).
using kvarn_tile_elem_t = half;
static __device__ __forceinline__ float kvarn_tile_get(half v) { return __half2float(v); }
static __device__ __forceinline__ float kvarn_tile_get(float v) { return v; }
static constexpr int KVAR_N_SHARED_SCRATCH_FLOATS = 10 * KVAR_N_DIM + 2 + KVAR_N_REDUCE_FLOATS;
static constexpr int KVAR_N_SHARED_BYTES =
    KVAR_N_TILE_STORAGE * (int) sizeof(kvarn_tile_elem_t) + KVAR_N_SHARED_SCRATCH_FLOATS * (int) sizeof(float);
static constexpr int KVAR_N_LOWSHMEM_FLOATS = 6 * KVAR_N_DIM + 2 + KVAR_N_REDUCE_FLOATS;
static constexpr int KVAR_N_LOWSHMEM_BYTES = KVAR_N_LOWSHMEM_FLOATS * sizeof(float);
static constexpr int KVAR_N_STAGE_CHUNK = 4;
static constexpr int KVAR_N_OP_PARAM_BITS = 0;
static constexpr int KVAR_N_OP_PARAM_ITERS = 1;
static constexpr int KVAR_N_OP_PARAM_MAT_VALUE = 1;
static constexpr int KVAR_N_OP_PARAM_STORE_VALUE = 2;
static constexpr int KVAR_N_OP_PARAM_MAT_STREAM_START = 2;
static constexpr int KVAR_N_OP_PARAM_MAT_N_STREAM = 3;
static constexpr int KVAR_N_OP_PARAM_TOKENS_PER_STREAM = 3;
static constexpr int KVAR_N_OP_PARAM_MAT_EMIT_ROTATED = 4;
static constexpr int KVAR_N_OP_PARAM_STORE_SWA = 4;     // store: SWA sliding-window ring mode
static constexpr int KVAR_N_OP_PARAM_HEAD_SLICES = 5;   // 1/2/4 slices per logical K/V head
static constexpr int KVAR_N_OP_PARAM_MAT_SWA = 6;
static constexpr int KVAR_N_OP_PARAM_STAGE_GROUPS = 7;  // dynamic F16 stage depth
static constexpr int KVAR_N_OP_PARAM_TAIL_GROUPS = 8;   // lossless tail groups within the stage
static constexpr int KVAR_N_OP_PARAM_EAGER_RECORDS = 9; // materialize a record when its closing token is stored
static constexpr int KVAR_N_OP_PARAM_READ_INDIRECT = 10;
static __device__ __forceinline__ uint64_t kvarn_index_payload(int64_t encoded) {
    return uint64_t(encoded < -1 ? -(encoded + 2) : encoded);
}

static __device__ __forceinline__ int kvarn_index_stage_slot(int64_t encoded) {
    const uint32_t packed = uint32_t(kvarn_index_payload(encoded) >> 32u);
    return packed == 0 ? -1 : int(packed - 1u);
}

static __device__ __forceinline__ int64_t kvarn_index_cell(int64_t encoded) {
    return int64_t(uint32_t(kvarn_index_payload(encoded)));
}

static __device__ __forceinline__ int64_t kvarn_read_cell(
        int64_t encoded, bool read_indirect, bool swa, bool & explicitly_staged,
        int * assigned_slot = nullptr) {
    GGML_UNUSED(read_indirect);
    explicitly_staged = !swa && encoded < -1;
    if (assigned_slot != nullptr) {
        *assigned_slot = swa ? -1 : kvarn_index_stage_slot(encoded);
    }
    return kvarn_index_cell(encoded);
}

static __device__ __forceinline__ int kvarn_swa_stream(int64_t encoded) {
    return int(uint64_t(encoded) >> 32u);
}

static std::atomic<uint64_t> g_kvarn_store_headwide_workspace{0};
static std::atomic<uint64_t> g_kvarn_store_headwide_monolithic{0};
static std::atomic<uint64_t> g_kvarn_store_single_slice_workspace{0};
static std::atomic<uint64_t> g_kvarn_store_direct_store{0};
static std::atomic<uint64_t> g_kvarn_store_high_shared_fallback{0};
static std::atomic<uint64_t> g_kvarn_store_low_shared_store{0};
static std::atomic<uint64_t> g_kvarn_store_sealer_128{0};
static std::atomic<uint64_t> g_kvarn_store_sealer_256{0};
static std::atomic<uint64_t> g_kvarn_store_sealer_candidates{0};

void ggml_cuda_kvarn_store_route_stats_reset() {
    g_kvarn_store_headwide_workspace.store(0, std::memory_order_relaxed);
    g_kvarn_store_headwide_monolithic.store(0, std::memory_order_relaxed);
    g_kvarn_store_single_slice_workspace.store(0, std::memory_order_relaxed);
    g_kvarn_store_direct_store.store(0, std::memory_order_relaxed);
    g_kvarn_store_high_shared_fallback.store(0, std::memory_order_relaxed);
    g_kvarn_store_low_shared_store.store(0, std::memory_order_relaxed);
    g_kvarn_store_sealer_128.store(0, std::memory_order_relaxed);
    g_kvarn_store_sealer_256.store(0, std::memory_order_relaxed);
    g_kvarn_store_sealer_candidates.store(0, std::memory_order_relaxed);
}

void ggml_cuda_kvarn_store_route_stats_get(ggml_cuda_kvarn_store_route_stats * stats) {
    if (stats == nullptr ||
            stats->struct_size < sizeof(ggml_cuda_kvarn_store_route_stats) ||
            stats->abi_version != GGML_CUDA_KVARN_STORE_ROUTE_STATS_ABI_VERSION) {
        return;
    }
    stats->struct_size = sizeof(*stats);
    stats->abi_version = GGML_CUDA_KVARN_STORE_ROUTE_STATS_ABI_VERSION;
    stats->headwide_workspace = g_kvarn_store_headwide_workspace.load(std::memory_order_relaxed);
    stats->headwide_monolithic = g_kvarn_store_headwide_monolithic.load(std::memory_order_relaxed);
    stats->single_slice_workspace = g_kvarn_store_single_slice_workspace.load(std::memory_order_relaxed);
    stats->direct_store = g_kvarn_store_direct_store.load(std::memory_order_relaxed);
    stats->high_shared_fallback = g_kvarn_store_high_shared_fallback.load(std::memory_order_relaxed);
    stats->low_shared_store = g_kvarn_store_low_shared_store.load(std::memory_order_relaxed);
    stats->sealer_128 = g_kvarn_store_sealer_128.load(std::memory_order_relaxed);
    stats->sealer_256 = g_kvarn_store_sealer_256.load(std::memory_order_relaxed);
    stats->sealer_candidates = g_kvarn_store_sealer_candidates.load(std::memory_order_relaxed);
}

// Resolve stage_groups from op_params[7]. Constructors set this explicitly;
// backends assert it before deriving stream counts.
static int kvarn_resolve_stage_groups(const ggml_tensor * dst) {
    return ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_STAGE_GROUPS);
}

static int kvarn_resolve_tail_groups(const ggml_tensor * dst, int stage_groups) {
    const int tail_groups = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_TAIL_GROUPS);
    return tail_groups > 0 ? tail_groups : stage_groups;
}
enum class kvarn_prof_kind : uint8_t {
    STORE_HI = 0,
    STORE_LOW,
    LIVE_GROUPS,
    COUNT,
};

static bool kvarn_profile_enabled() {
    const char * value = std::getenv("GGML_KVARN_PROFILE");
    return value != nullptr && std::atoi(value) != 0;
}

static int kvarn_profile_dump_every() {
    const char * value = std::getenv("GGML_KVARN_PROFILE_DUMP_EVERY");
    return value != nullptr ? std::max(0, std::atoi(value)) : 0;
}

static bool kvarn_profile_cuda_graphs_disabled() {
    return false;
}

struct kvarn_prof_event_pair {
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    int device = -1;
};

struct kvarn_prof_sample {
    kvarn_prof_kind kind = kvarn_prof_kind::STORE_HI;
    uint8_t side = 0;
    uint8_t bits = 0;
    int n_kv = 0;
    size_t bytes_out = 0;
    kvarn_prof_event_pair events;
};

struct kvarn_prof_bucket {
    uint64_t count = 0;
    double total_ms = 0.0;
    double max_ms = 0.0;
    size_t total_bytes = 0;
    int n_kv_min = INT_MAX;
    int n_kv_max = 0;
    std::array<uint64_t, 5> n_kv_buckets = {};
};

struct kvarn_prof_state {
    static constexpr int max_events_per_device = 8192;
    static constexpr int event_batch = 256;
    static constexpr size_t flush_threshold = 4096;

    std::mutex mutex;
    std::array<std::vector<kvarn_prof_event_pair>, GGML_CUDA_MAX_DEVICES> free_events;
    std::array<int, GGML_CUDA_MAX_DEVICES> created_events = {};
    std::vector<kvarn_prof_sample> pending;
    kvarn_prof_bucket aggregates[(int) kvarn_prof_kind::COUNT][2];
    uint64_t flush_count = 0;
    bool final_dump_done = false;

    bool make_event_pair_locked(int device, kvarn_prof_event_pair & pair) {
        if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
            return false;
        }

        if (free_events[device].empty() && created_events[device] < max_events_per_device) {
            ggml_cuda_set_device(device);
            const int remaining = max_events_per_device - created_events[device];
            const int n_create = std::min(event_batch, remaining);
            for (int i = 0; i < n_create; ++i) {
                kvarn_prof_event_pair cur;
                cur.device = device;
                if (cudaEventCreateWithFlags(&cur.ev0, cudaEventDefault) != cudaSuccess) {
                    break;
                }
                if (cudaEventCreateWithFlags(&cur.ev1, cudaEventDefault) != cudaSuccess) {
                    (void) cudaEventDestroy(cur.ev0);
                    break;
                }
                free_events[device].push_back(cur);
                ++created_events[device];
            }
        }

        if (free_events[device].empty()) {
            return false;
        }

        pair = free_events[device].back();
        free_events[device].pop_back();
        return true;
    }

    void release_event_pair_locked(kvarn_prof_event_pair pair) {
        if (pair.device >= 0 && pair.device < GGML_CUDA_MAX_DEVICES && pair.ev0 != nullptr && pair.ev1 != nullptr) {
            free_events[pair.device].push_back(pair);
        }
    }

    static int n_kv_bucket(int n_kv) {
        if (n_kv <= 4096) {
            return 0;
        }
        if (n_kv <= 16384) {
            return 1;
        }
        if (n_kv <= 32768) {
            return 2;
        }
        if (n_kv <= 65536) {
            return 3;
        }
        return 4;
    }

    void accumulate(const kvarn_prof_sample & sample, float ms) {
        const int side = sample.kind == kvarn_prof_kind::LIVE_GROUPS ? 0 : (sample.side ? 1 : 0);
        kvarn_prof_bucket & agg = aggregates[(int) sample.kind][side];
        agg.count += 1;
        agg.total_ms += ms;
        agg.max_ms = std::max<double>(agg.max_ms, ms);
        agg.total_bytes += sample.bytes_out;
        agg.n_kv_min = std::min(agg.n_kv_min, sample.n_kv);
        agg.n_kv_max = std::max(agg.n_kv_max, sample.n_kv);
        agg.n_kv_buckets[n_kv_bucket(sample.n_kv)] += 1;
    }

    void flush_locked(bool print_after) {
        if (pending.empty()) {
            if (print_after) {
                print_locked();
            }
            return;
        }

        std::array<cudaEvent_t, GGML_CUDA_MAX_DEVICES> latest = {};
        for (const kvarn_prof_sample & sample : pending) {
            const int device = sample.events.device;
            if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
                latest[device] = sample.events.ev1;
            }
        }

        std::array<bool, GGML_CUDA_MAX_DEVICES> device_ready = {};
        for (int device = 0; device < GGML_CUDA_MAX_DEVICES; ++device) {
            if (latest[device] != nullptr && cudaEventSynchronize(latest[device]) == cudaSuccess) {
                device_ready[device] = true;
            }
        }

        std::vector<kvarn_prof_sample> still_pending;
        still_pending.reserve(pending.size());
        for (const kvarn_prof_sample & sample : pending) {
            const int device = sample.events.device;
            float ms = 0.0f;
            if (device >= 0 && device < GGML_CUDA_MAX_DEVICES && device_ready[device] &&
                    cudaEventElapsedTime(&ms, sample.events.ev0, sample.events.ev1) == cudaSuccess) {
                accumulate(sample, ms);
                release_event_pair_locked(sample.events);
            } else {
                still_pending.push_back(sample);
            }
        }
        pending.swap(still_pending);

        ++flush_count;
        const int dump_every = kvarn_profile_dump_every();
        if (print_after || (dump_every > 0 && flush_count % (uint64_t) dump_every == 0)) {
            print_locked();
        }
    }

    static const char * kind_name(kvarn_prof_kind kind) {
        switch (kind) {
            case kvarn_prof_kind::STORE_HI:     return "store_hi   ";
            case kvarn_prof_kind::STORE_LOW:    return "store_low  ";
            case kvarn_prof_kind::LIVE_GROUPS:  return "live_groups";
            case kvarn_prof_kind::COUNT:        break;
        }
        return "unknown    ";
    }

    void print_locked() const {
        for (int kind = 0; kind < (int) kvarn_prof_kind::COUNT; ++kind) {
            const int n_sides = kind == (int) kvarn_prof_kind::LIVE_GROUPS ? 1 : 2;
            for (int side = 0; side < n_sides; ++side) {
                const kvarn_prof_bucket & agg = aggregates[kind][side];
                if (agg.count == 0) {
                    continue;
                }

                const double mean_us = 1000.0 * agg.total_ms / (double) agg.count;
                const double gib = (double) agg.total_bytes / (1024.0 * 1024.0 * 1024.0);
                const double gbps = agg.total_ms > 0.0 ? gib * 1000.0 / agg.total_ms : 0.0;
                const int n_kv_min = agg.n_kv_min == INT_MAX ? 0 : agg.n_kv_min;
                std::fprintf(stderr,
                        "kvarn-prof: %s %c | count %llu | total %.3f ms | mean %.3f us | max %.3f ms | out %.3f GiB | %.3f GiB/s | n_kv %d..%d | buckets <=4k:%llu <=16k:%llu <=32k:%llu <=64k:%llu >64k:%llu\n",
                        kind_name((kvarn_prof_kind) kind),
                        kind == (int) kvarn_prof_kind::LIVE_GROUPS ? '-' : (side == 0 ? 'K' : 'V'),
                        (unsigned long long) agg.count,
                        agg.total_ms,
                        mean_us,
                        agg.max_ms,
                        gib,
                        gbps,
                        n_kv_min,
                        agg.n_kv_max,
                        (unsigned long long) agg.n_kv_buckets[0],
                        (unsigned long long) agg.n_kv_buckets[1],
                        (unsigned long long) agg.n_kv_buckets[2],
                        (unsigned long long) agg.n_kv_buckets[3],
                        (unsigned long long) agg.n_kv_buckets[4]);
            }
        }
    }
};

static kvarn_prof_state *& kvarn_prof_state_ptr() {
    static kvarn_prof_state * state = nullptr;
    return state;
}

static void kvarn_prof_dump_atexit() {
    ggml_cuda_kvarn_profile_dump();
}

void ggml_cuda_kvarn_profile_dump() {
    kvarn_prof_state * state = kvarn_prof_state_ptr();
    if (state == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->final_dump_done && state->pending.empty()) {
        return;
    }

    state->flush_locked(true);
    state->final_dump_done = true;
}

static kvarn_prof_state * kvarn_prof_get_state() {
    static std::mutex init_mutex;
    kvarn_prof_state *& state = kvarn_prof_state_ptr();
    if (state != nullptr) {
        return state;
    }

    std::lock_guard<std::mutex> lock(init_mutex);
    if (state == nullptr) {
        state = new kvarn_prof_state();
        state->pending.reserve(kvarn_prof_state::flush_threshold);
        std::atexit(kvarn_prof_dump_atexit);
    }
    return state;
}

struct kvarn_prof_scope {
    kvarn_prof_state * state = nullptr;
    kvarn_prof_sample sample;
    bool active = false;
};

static kvarn_prof_scope kvarn_prof_begin(
        ggml_backend_cuda_context & ctx,
        cudaStream_t stream,
        kvarn_prof_kind kind,
        bool value,
        int bits,
        int n_kv,
        size_t bytes_out) {
    if (!kvarn_profile_enabled()) {
        return {};
    }

#ifdef USE_CUDA_GRAPH
    if (ctx.any_cuda_graph_enabled() && !kvarn_profile_cuda_graphs_disabled()) {
        return {};
    }
#endif

    kvarn_prof_state * state = kvarn_prof_get_state();
    kvarn_prof_scope scope;
    scope.state = state;
    scope.sample.kind = kind;
    scope.sample.side = value ? 1 : 0;
    scope.sample.bits = (uint8_t) bits;
    scope.sample.n_kv = n_kv;
    scope.sample.bytes_out = bytes_out;

    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (!state->make_event_pair_locked(ctx.device, scope.sample.events)) {
            state->flush_locked(false);
            if (!state->make_event_pair_locked(ctx.device, scope.sample.events)) {
                return {};
            }
        }
    }

    ggml_cuda_set_device(ctx.device);
    if (cudaEventRecord(scope.sample.events.ev0, stream) != cudaSuccess) {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->release_event_pair_locked(scope.sample.events);
        return {};
    }

    scope.active = true;
    return scope;
}

static void kvarn_prof_end(kvarn_prof_scope & scope, cudaStream_t stream) {
    if (!scope.active) {
        return;
    }

    if (cudaEventRecord(scope.sample.events.ev1, stream) != cudaSuccess) {
        std::lock_guard<std::mutex> lock(scope.state->mutex);
        scope.state->release_event_pair_locked(scope.sample.events);
        scope.active = false;
        return;
    }

    std::lock_guard<std::mutex> lock(scope.state->mutex);
    scope.state->pending.push_back(scope.sample);
    scope.active = false;
    if (scope.state->pending.size() >= kvarn_prof_state::flush_threshold) {
        scope.state->flush_locked(false);
    }
}
static bool ggml_cuda_kvarn_valid_bits(int bits) {
    return bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

size_t ggml_cuda_kvarn_required_shared_bytes() {
    return KVAR_N_SHARED_BYTES;
}

size_t ggml_cuda_kvarn_low_shared_bytes() {
    return KVAR_N_LOWSHMEM_BYTES;
}

static __device__ void kvarn_wht_128(float * values) {
    __syncthreads();
    for (int stride = 1; stride < KVAR_N_DIM; stride *= 2) {
        if (threadIdx.x < 64) {
            const int j = (threadIdx.x / stride) * (2 * stride) + (threadIdx.x % stride);
            const float a = values[j];
            const float b = values[j + stride];
            values[j] = a + b;
            values[j + stride] = a - b;
        }
        __syncthreads();
    }
    if (threadIdx.x < KVAR_N_DIM) {
        values[threadIdx.x] *= 0.08838834764831845f;
    }
    __syncthreads();
}

static __device__ void kvarn_wht_64_lane(float * values, int lane_dim) {
    __syncthreads();
    for (int stride = 1; stride < 64; stride *= 2) {
        if (lane_dim < 32) {
            const int j = (lane_dim / stride) * (2 * stride) + (lane_dim % stride);
            const float a = values[j];
            const float b = values[j + stride];
            values[j] = a + b;
            values[j + stride] = a - b;
        }
        __syncthreads();
    }
    if (lane_dim < 64) {
        values[lane_dim] *= 0.125f;
    }
    __syncthreads();
}

static __device__ void kvarn_wht_128_lane(float * values, int lane_dim) {
    __syncthreads();
    for (int stride = 1; stride < KVAR_N_DIM; stride *= 2) {
        if (lane_dim < 64) {
            const int j = (lane_dim / stride) * (2 * stride) + (lane_dim % stride);
            const float a = values[j];
            const float b = values[j + stride];
            values[j] = a + b;
            values[j + stride] = a - b;
        }
        __syncthreads();
    }
    if (lane_dim < KVAR_N_DIM) {
        values[lane_dim] *= 0.08838834764831845f;
    }
    __syncthreads();
}

static __device__ void kvarn_wht_cross_slices(float values[4], int head_slices) {
    if (head_slices == 1) {
        return;
    }

    for (int stride = 1; stride < head_slices; stride <<= 1) {
#pragma unroll
        for (int base = 0; base < 4; base += 2 * stride) {
            if (base + stride >= head_slices) {
                continue;
            }
#pragma unroll
            for (int i = 0; i < stride; ++i) {
                const int a_idx = base + i;
                const int b_idx = base + stride + i;
                if (b_idx >= head_slices) {
                    continue;
                }
                const float a = values[a_idx];
                const float b = values[b_idx];
                values[a_idx] = a + b;
                values[b_idx] = a - b;
            }
        }
    }

    const float scale = head_slices == 2 ? 0.7071067811865475f : 0.5f;
#pragma unroll
    for (int slice = 0; slice < 4; ++slice) {
        if (slice < head_slices) {
            values[slice] *= scale;
        }
    }
}

static __device__ float kvarn_std_col(
        const kvarn_tile_elem_t * tile,
        const float * inv_s_col,
        const float * inv_s_row,
        int col) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    const float inv_sc = inv_s_col[col];
    for (int row = 0; row < KVAR_N_DIM; row += 4) {
        const float v0 = __half2float(tile[(row + 0) * KVAR_N_TILE_STRIDE + col]) * inv_s_row[row + 0];
        const float v1 = __half2float(tile[(row + 1) * KVAR_N_TILE_STRIDE + col]) * inv_s_row[row + 1];
        const float v2 = __half2float(tile[(row + 2) * KVAR_N_TILE_STRIDE + col]) * inv_s_row[row + 2];
        const float v3 = __half2float(tile[(row + 3) * KVAR_N_TILE_STRIDE + col]) * inv_s_row[row + 3];
        s0 += v0; s1 += v1; s2 += v2; s3 += v3;
        q0 += v0 * v0; q1 += v1 * v1; q2 += v2 * v2; q3 += v3 * v3;
    }
    const float sum = (s0 + s2) + (s1 + s3);
    const float sum_sq = (q0 + q2) + (q1 + q3);
    const float mean = sum * (1.0f / KVAR_N_DIM);
    return sqrtf(fmaxf((sum_sq - KVAR_N_DIM * mean * mean) / (KVAR_N_DIM - 1), 0.0f)) * inv_sc;
}

static __device__ float kvarn_std_row(
        const kvarn_tile_elem_t * tile,
        const float * inv_s_col,
        const float * inv_s_row,
        int row) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    const float inv_sr = inv_s_row[row];
    const half2 * row_h2 = (const half2 *) (tile + row * KVAR_N_TILE_STRIDE);
    const float2 * inv_sc_f2 = (const float2 *) inv_s_col;
    for (int c2 = 0; c2 < KVAR_N_DIM / 2; c2 += 4) {
        const float2 x0 = __half22float2(row_h2[c2 + 0]); const float2 i0 = inv_sc_f2[c2 + 0];
        const float a0 = x0.x * i0.x, b0 = x0.y * i0.y;
        s0 += a0 + b0; q0 += a0 * a0 + b0 * b0;
        const float2 x1 = __half22float2(row_h2[c2 + 1]); const float2 i1 = inv_sc_f2[c2 + 1];
        const float a1 = x1.x * i1.x, b1 = x1.y * i1.y;
        s1 += a1 + b1; q1 += a1 * a1 + b1 * b1;
        const float2 x2 = __half22float2(row_h2[c2 + 2]); const float2 i2 = inv_sc_f2[c2 + 2];
        const float a2 = x2.x * i2.x, b2 = x2.y * i2.y;
        s2 += a2 + b2; q2 += a2 * a2 + b2 * b2;
        const float2 x3 = __half22float2(row_h2[c2 + 3]); const float2 i3 = inv_sc_f2[c2 + 3];
        const float a3 = x3.x * i3.x, b3 = x3.y * i3.y;
        s3 += a3 + b3; q3 += a3 * a3 + b3 * b3;
    }
    const float sum = (s0 + s2) + (s1 + s3);
    const float sum_sq = (q0 + q2) + (q1 + q3);
    const float mean = sum * (1.0f / KVAR_N_DIM);
    return sqrtf(fmaxf((sum_sq - KVAR_N_DIM * mean * mean) / (KVAR_N_DIM - 1), 0.0f)) * inv_sr;
}

static __device__ __forceinline__ float kvarn_warp_min(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fminf(value, __shfl_down_sync(GGML_CUDA_FULL_THREAD_MASK, value, offset));
    }
    return value;
}

static __device__ __forceinline__ float kvarn_warp_max(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(GGML_CUDA_FULL_THREAD_MASK, value, offset));
    }
    return value;
}

static __device__ void kvarn_reduce_std_ranges(
        const float * col_std,
        const float * row_std,
        float * reduce) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float col_min = kvarn_warp_min(col_std[threadIdx.x]);
    float col_max = kvarn_warp_max(col_std[threadIdx.x]);
    float row_min = kvarn_warp_min(row_std[threadIdx.x]);
    float row_max = kvarn_warp_max(row_std[threadIdx.x]);

    if (lane == 0) {
        reduce[warp * 4 + 0] = col_min;
        reduce[warp * 4 + 1] = col_max;
        reduce[warp * 4 + 2] = row_min;
        reduce[warp * 4 + 3] = row_max;
    }
    __syncthreads();

    if (threadIdx.x < 4) {
        const int metric = threadIdx.x;
        float value = reduce[metric];
        for (int w = 1; w < 4; ++w) {
            const float next = reduce[w * 4 + metric];
            value = (metric == 0 || metric == 2) ? fminf(value, next) : fmaxf(value, next);
        }
        reduce[metric] = value;
    }
    __syncthreads();
}

static __device__ void kvarn_update_best_from_std(
        const float * candidate_col,
        const float * candidate_row,
        bool candidate_is_log,
        float * best_col,
        float * best_row,
        float * col_std,
        float * row_std,
        float * best_imbalance,
        float * better,
        float * reduce) {
    const int i = threadIdx.x;
    kvarn_reduce_std_ranges(col_std, row_std, reduce);

    if (i == 0) {
        const float col_min = reduce[0];
        const float col_max = reduce[1];
        const float row_min = reduce[2];
        const float row_max = reduce[3];
        const float imbalance =
            col_max / fmaxf(col_min, 1e-8f) +
            row_max / fmaxf(row_min, 1e-8f);
        *better = imbalance <= *best_imbalance ? 1.0f : 0.0f;
        if (*better != 0.0f) {
            *best_imbalance = imbalance;
        }
    }
    __syncthreads();

    if (*better != 0.0f) {
        best_col[i] = candidate_is_log ? expf(candidate_col[i]) : candidate_col[i];
        best_row[i] = candidate_is_log ? expf(candidate_row[i]) : candidate_row[i];
    }
    __syncthreads();
}

static __device__ void kvarn_quantize_tile(
        uint8_t * record,
        int bits,
        int iterations,
        float * shared) {
    kvarn_tile_elem_t * tile = (kvarn_tile_elem_t *) shared;
    float * log_s_col = (float *) (tile + KVAR_N_TILE_STORAGE);
    float * log_s_row = log_s_col + KVAR_N_DIM;
    float * s_col = log_s_row + KVAR_N_DIM;
    float * s_row = s_col + KVAR_N_DIM;
    float * best_col = s_row + KVAR_N_DIM;
    float * best_row = best_col + KVAR_N_DIM;
    float * col_std = best_row + KVAR_N_DIM;
    float * row_std = col_std + KVAR_N_DIM;
    float * inv_s_col = row_std + KVAR_N_DIM;
    float * inv_s_row = inv_s_col + KVAR_N_DIM;
    float * best_imbalance = inv_s_row + KVAR_N_DIM;
    float * better = best_imbalance + 1;
    float * reduce = better + 1;

    log_s_col[threadIdx.x] = 0.0f;
    log_s_row[threadIdx.x] = 0.0f;
    s_col[threadIdx.x] = 1.0f;
    s_row[threadIdx.x] = 1.0f;
    best_col[threadIdx.x] = 1.0f;
    best_row[threadIdx.x] = 1.0f;
    inv_s_col[threadIdx.x] = 1.0f;
    inv_s_row[threadIdx.x] = 1.0f;
    __syncthreads();

    col_std[threadIdx.x] = kvarn_std_col(tile, inv_s_col, inv_s_row, threadIdx.x);
    row_std[threadIdx.x] = kvarn_std_row(tile, inv_s_col, inv_s_row, threadIdx.x);
    __syncthreads();
    if (threadIdx.x == 0) {
        *best_imbalance = 3.402823466e+38F;
    }
    __syncthreads();
    kvarn_update_best_from_std(
            s_col, s_row, false,
            best_col, best_row, col_std, row_std,
            best_imbalance, better, reduce);

    for (int iter = 0; iter < iterations; ++iter) {
        const float col = fminf(fmaxf(col_std[threadIdx.x], 1e-3f), 1e3f);
        log_s_col[threadIdx.x] = fminf(fmaxf(log_s_col[threadIdx.x] + logf(col), -0.3f), 10.0f);
        const float sc_new = expf(log_s_col[threadIdx.x]);
        s_col[threadIdx.x] = sc_new;
        inv_s_col[threadIdx.x] = 1.0f / sc_new;
        __syncthreads();

        row_std[threadIdx.x] = kvarn_std_row(tile, inv_s_col, inv_s_row, threadIdx.x);
        __syncthreads();

        const float row = fminf(fmaxf(row_std[threadIdx.x], 1e-3f), 1e3f);
        const float sr_old = s_row[threadIdx.x];
        const float log_s_row_new = fminf(fmaxf(log_s_row[threadIdx.x] + logf(row), -0.3f), 10.0f);
        const float sr_new = expf(log_s_row_new);
        const float inv_sr_new = 1.0f / sr_new;
        log_s_row[threadIdx.x] = log_s_row_new;
        s_row[threadIdx.x] = sr_new;
        inv_s_row[threadIdx.x] = inv_sr_new;
        row_std[threadIdx.x] *= sr_old * inv_sr_new;
        __syncthreads();

        col_std[threadIdx.x] = kvarn_std_col(tile, inv_s_col, inv_s_row, threadIdx.x);
        __syncthreads();

        kvarn_update_best_from_std(
                s_col, s_row, false,
                best_col, best_row, col_std, row_std,
                best_imbalance, better, reduce);
    }

    const int row = threadIdx.x;
    inv_s_col[row] = 1.0f / best_col[row];
    const float inv_br = 1.0f / best_row[row];
    __syncthreads();

    float lo = 3.402823466e+38F;
    float hi = -3.402823466e+38F;
    for (int col = 0; col < KVAR_N_DIM; ++col) {
        const float x = kvarn_tile_get(tile[row * KVAR_N_TILE_STRIDE + col]) * (inv_s_col[col] * inv_br);
        lo = fminf(lo, x);
        hi = fmaxf(hi, x);
    }

    const int qmax = (1 << bits) - 1;
    const float scale = fmaxf((hi - lo) / qmax, 1e-10f);
    const float inv_scale = 1.0f / scale;
    const float mul_scale = inv_br * inv_scale;
    const float neg_lo_scaled = -lo * inv_scale;
    const int row_bytes = KVAR_N_DIM * bits / 8;
    uint8_t * row_payload = record + row * row_bytes;
    uint64_t acc = 0;
    int acc_bits = 0;
    if (((uintptr_t) row_payload & 3) == 0) {
        uint32_t * row_words = (uint32_t *) row_payload;
        int word_idx = 0;
        for (int col = 0; col < KVAR_N_DIM; ++col) {
            const float x_scaled = fmaf(
                kvarn_tile_get(tile[row * KVAR_N_TILE_STRIDE + col]) * inv_s_col[col],
                mul_scale, neg_lo_scaled);
            const uint32_t q = (uint32_t) fminf(fmaxf(roundf(x_scaled), 0.0f), (float) qmax);
            acc |= uint64_t(q) << acc_bits;
            acc_bits += bits;
            if (acc_bits >= 32) {
                row_words[word_idx++] = uint32_t(acc);
                acc >>= 32;
                acc_bits -= 32;
            }
        }
    } else {
        int byte_idx = 0;
        for (int col = 0; col < KVAR_N_DIM; ++col) {
            const float x_scaled = fmaf(
                kvarn_tile_get(tile[row * KVAR_N_TILE_STRIDE + col]) * inv_s_col[col],
                mul_scale, neg_lo_scaled);
            const uint32_t q = (uint32_t) fminf(fmaxf(roundf(x_scaled), 0.0f), (float) qmax);
            acc |= uint64_t(q) << acc_bits;
            acc_bits += bits;
            while (acc_bits >= 8) {
                row_payload[byte_idx++] = uint8_t(acc);
                acc >>= 8;
                acc_bits -= 8;
            }
        }
    }

    const int payload_bytes = KVAR_N_TILE_VALUES * bits / 8;
    half * scale_axis = (half *) (record + payload_bytes);
    half * zp_axis = scale_axis + KVAR_N_DIM;
    half * other_axis = zp_axis + KVAR_N_DIM;
    scale_axis[row] = __float2half_rn(best_row[row] * scale);
    zp_axis[row] = __float2half_rn(best_row[row] * lo);
    other_axis[row] = __float2half_rn(best_col[row]);
    __syncthreads();
}

static __device__ void kvarn_std_col_512(
        const kvarn_tile_elem_t * tile,
        const float * inv_s_col,
        const float * inv_s_row,
        float * col_std) {
    const int col = threadIdx.x >> 2;
    const int sub = threadIdx.x & 3;
    const float inv_sc = inv_s_col[col];
    float sum = 0.0f;
    float sum_sq = 0.0f;
#pragma unroll
    for (int r = 0; r < KVAR_N_DIM; r += 4) {
        const int row = r + sub;
        const float value = __half2float(tile[row * KVAR_N_TILE_STRIDE + col]) * inv_s_row[row];
        sum += value;
        sum_sq += value * value;
    }
    sum += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum, 2);
    sum += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum, 1);
    sum_sq += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_sq, 2);
    sum_sq += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_sq, 1);
    if (sub == 0) {
        const float mean = sum * (1.0f / KVAR_N_DIM);
        col_std[col] = sqrtf(fmaxf((sum_sq - KVAR_N_DIM * mean * mean) / (KVAR_N_DIM - 1), 0.0f)) * inv_sc;
    }
}

static __device__ void kvarn_std_row_512(
        const kvarn_tile_elem_t * tile,
        const float * inv_s_col,
        const float * inv_s_row,
        float * row_std) {
    const int row = threadIdx.x >> 2;
    const int sub = threadIdx.x & 3;
    const float inv_sr = inv_s_row[row];
    const half2 * row_h2 = (const half2 *) (tile + row * KVAR_N_TILE_STRIDE);
    const float2 * inv_sc_f2 = (const float2 *) inv_s_col;
    float sum = 0.0f;
    float sum_sq = 0.0f;
#pragma unroll
    for (int c2 = 0; c2 < KVAR_N_DIM / 2; c2 += 4) {
        const int col2 = c2 + sub;
        const float2 vals = __half22float2(row_h2[col2]);
        const float2 isc = inv_sc_f2[col2];
        const float v0 = vals.x * isc.x;
        const float v1 = vals.y * isc.y;
        sum += v0 + v1;
        sum_sq += v0 * v0 + v1 * v1;
    }
    sum += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum, 2);
    sum += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum, 1);
    sum_sq += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_sq, 2);
    sum_sq += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_sq, 1);
    if (sub == 0) {
        const float mean = sum * (1.0f / KVAR_N_DIM);
        row_std[row] = sqrtf(fmaxf((sum_sq - KVAR_N_DIM * mean * mean) / (KVAR_N_DIM - 1), 0.0f)) * inv_sr;
    }
}

static __device__ void kvarn_update_best_from_std_512(
        const float * candidate_col,
        const float * candidate_row,
        float * best_col,
        float * best_row,
        const float * col_std,
        const float * row_std,
        float * best_imbalance,
        float * better,
        float * reduce) {
    const int tid = threadIdx.x;
    if (tid < KVAR_N_DIM) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const float col_min = kvarn_warp_min(col_std[tid]);
        const float col_max = kvarn_warp_max(col_std[tid]);
        const float row_min = kvarn_warp_min(row_std[tid]);
        const float row_max = kvarn_warp_max(row_std[tid]);
        if (lane == 0) {
            reduce[warp * 4 + 0] = col_min;
            reduce[warp * 4 + 1] = col_max;
            reduce[warp * 4 + 2] = row_min;
            reduce[warp * 4 + 3] = row_max;
        }
    }
    __syncthreads();

    if (tid < 4) {
        float value = reduce[tid];
        for (int w = 1; w < 4; ++w) {
            const float next = reduce[w * 4 + tid];
            value = (tid == 0 || tid == 2) ? fminf(value, next) : fmaxf(value, next);
        }
        reduce[tid] = value;
    }
    __syncthreads();

    if (tid == 0) {
        const float imbalance =
            reduce[1] / fmaxf(reduce[0], 1e-8f) +
            reduce[3] / fmaxf(reduce[2], 1e-8f);
        *better = imbalance <= *best_imbalance ? 1.0f : 0.0f;
        if (*better != 0.0f) {
            *best_imbalance = imbalance;
        }
    }
    __syncthreads();

    if (*better != 0.0f && tid < KVAR_N_DIM) {
        best_col[tid] = candidate_col[tid];
        best_row[tid] = candidate_row[tid];
    }
    __syncthreads();
}

static __device__ void kvarn_quantize_tile_512(
        uint8_t * record,
        int bits,
        int iterations,
        float * shared) {
    kvarn_tile_elem_t * tile = (kvarn_tile_elem_t *) shared;
    float * log_s_col = (float *) (tile + KVAR_N_TILE_STORAGE);
    float * log_s_row = log_s_col + KVAR_N_DIM;
    float * s_col = log_s_row + KVAR_N_DIM;
    float * s_row = s_col + KVAR_N_DIM;
    float * best_col = s_row + KVAR_N_DIM;
    float * best_row = best_col + KVAR_N_DIM;
    float * col_std = best_row + KVAR_N_DIM;
    float * row_std = col_std + KVAR_N_DIM;
    float * inv_s_col = row_std + KVAR_N_DIM;
    float * inv_s_row = inv_s_col + KVAR_N_DIM;
    float * best_imbalance = inv_s_row + KVAR_N_DIM;
    float * better = best_imbalance + 1;
    float * reduce = better + 1;

    const int tid = threadIdx.x;
    if (tid < KVAR_N_DIM) {
        log_s_col[tid] = 0.0f;
        log_s_row[tid] = 0.0f;
        s_col[tid] = 1.0f;
        s_row[tid] = 1.0f;
        best_col[tid] = 1.0f;
        best_row[tid] = 1.0f;
        inv_s_col[tid] = 1.0f;
        inv_s_row[tid] = 1.0f;
        if (tid == 0) {
            *best_imbalance = 3.402823466e+38F;
        }
    }
    __syncthreads();

    kvarn_std_col_512(tile, inv_s_col, inv_s_row, col_std);
    kvarn_std_row_512(tile, inv_s_col, inv_s_row, row_std);
    __syncthreads();

    kvarn_update_best_from_std_512(
            s_col, s_row, best_col, best_row, col_std, row_std,
            best_imbalance, better, reduce);

    for (int iter = 0; iter < iterations; ++iter) {
        if (tid < KVAR_N_DIM) {
            const float col = fminf(fmaxf(col_std[tid], 1e-3f), 1e3f);
            log_s_col[tid] = fminf(fmaxf(log_s_col[tid] + logf(col), -0.3f), 10.0f);
            const float sc_new = expf(log_s_col[tid]);
            s_col[tid] = sc_new;
            inv_s_col[tid] = 1.0f / sc_new;
        }
        __syncthreads();

        kvarn_std_row_512(tile, inv_s_col, inv_s_row, row_std);
        __syncthreads();

        if (tid < KVAR_N_DIM) {
            const float row = fminf(fmaxf(row_std[tid], 1e-3f), 1e3f);
            const float sr_old = s_row[tid];
            const float log_s_row_new = fminf(fmaxf(log_s_row[tid] + logf(row), -0.3f), 10.0f);
            const float sr_new = expf(log_s_row_new);
            const float inv_sr_new = 1.0f / sr_new;
            log_s_row[tid] = log_s_row_new;
            s_row[tid] = sr_new;
            inv_s_row[tid] = inv_sr_new;
            row_std[tid] *= sr_old * inv_sr_new;
        }
        __syncthreads();

        kvarn_std_col_512(tile, inv_s_col, inv_s_row, col_std);
        __syncthreads();

        kvarn_update_best_from_std_512(
                s_col, s_row, best_col, best_row, col_std, row_std,
                best_imbalance, better, reduce);
    }

    if (tid < KVAR_N_DIM) {
        inv_s_col[tid] = 1.0f / best_col[tid];
    }
    __syncthreads();

    const int row = tid >> 2;
    const int sub = tid & 3;
    const float inv_br = 1.0f / best_row[row];
    const half2 * row_h2 = (const half2 *) (tile + row * KVAR_N_TILE_STRIDE + sub * 32);
    const float2 * inv_bc_f2 = (const float2 *) (inv_s_col + sub * 32);

    float lo = 3.402823466e+38F;
    float hi = -3.402823466e+38F;
#pragma unroll
    for (int j2 = 0; j2 < 16; ++j2) {
        const float2 vals = __half22float2(row_h2[j2]);
        const float2 ibc = inv_bc_f2[j2];
        const float x0 = vals.x * (ibc.x * inv_br);
        const float x1 = vals.y * (ibc.y * inv_br);
        lo = fminf(lo, fminf(x0, x1));
        hi = fmaxf(hi, fmaxf(x0, x1));
    }
    lo = fminf(lo, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, lo, 2));
    lo = fminf(lo, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, lo, 1));
    hi = fmaxf(hi, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, hi, 2));
    hi = fmaxf(hi, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, hi, 1));

    const int qmax = (1 << bits) - 1;
    const float scale = fmaxf((hi - lo) / qmax, 1e-10f);
    const float inv_scale = 1.0f / scale;
    const float mul_scale = inv_br * inv_scale;
    const float neg_lo_scaled = -lo * inv_scale;
    const int row_bytes = KVAR_N_DIM * bits / 8;
    uint8_t * row_payload = record + row * row_bytes;
    uint64_t acc = 0;
    int acc_bits = 0;
    if (((uintptr_t) row_payload & 3) == 0) {
        uint32_t * row_words = (uint32_t *) (row_payload + sub * 4 * bits);
        int word_idx = 0;
#pragma unroll
        for (int j2 = 0; j2 < 16; ++j2) {
            const float2 vals = __half22float2(row_h2[j2]);
            const float2 ibc = inv_bc_f2[j2];
            const uint32_t q0 = (uint32_t) fminf(fmaxf(roundf(fmaf(vals.x * ibc.x, mul_scale, neg_lo_scaled)), 0.0f), (float) qmax);
            const uint32_t q1 = (uint32_t) fminf(fmaxf(roundf(fmaf(vals.y * ibc.y, mul_scale, neg_lo_scaled)), 0.0f), (float) qmax);
            acc |= uint64_t(q0) << acc_bits;
            acc_bits += bits;
            acc |= uint64_t(q1) << acc_bits;
            acc_bits += bits;
            if (acc_bits >= 32) {
                row_words[word_idx++] = uint32_t(acc);
                acc >>= 32;
                acc_bits -= 32;
            }
        }
    } else {
        uint8_t * sub_payload = row_payload + sub * 4 * bits;
        int byte_idx = 0;
#pragma unroll
        for (int j2 = 0; j2 < 16; ++j2) {
            const float2 vals = __half22float2(row_h2[j2]);
            const float2 ibc = inv_bc_f2[j2];
            const uint32_t q0 = (uint32_t) fminf(fmaxf(roundf(fmaf(vals.x * ibc.x, mul_scale, neg_lo_scaled)), 0.0f), (float) qmax);
            const uint32_t q1 = (uint32_t) fminf(fmaxf(roundf(fmaf(vals.y * ibc.y, mul_scale, neg_lo_scaled)), 0.0f), (float) qmax);
            acc |= uint64_t(q0) << acc_bits;
            acc_bits += bits;
            acc |= uint64_t(q1) << acc_bits;
            acc_bits += bits;
            while (acc_bits >= 8) {
                sub_payload[byte_idx++] = uint8_t(acc);
                acc >>= 8;
                acc_bits -= 8;
            }
        }
    }

    if (sub == 0) {
        const int payload_bytes = KVAR_N_TILE_VALUES * bits / 8;
        half * scale_axis = (half *) (record + payload_bytes);
        half * zp_axis = scale_axis + KVAR_N_DIM;
        half * other_axis = zp_axis + KVAR_N_DIM;
        scale_axis[row] = __float2half_rn(best_row[row] * scale);
        zp_axis[row] = __float2half_rn(best_row[row] * lo);
        other_axis[row] = __float2half_rn(best_col[row]);
    }
    __syncthreads();
}

static __device__ void kvarn_quantize_stage(
        const half * stage,
        uint8_t * record,
        int n_heads,
        int head,
        int stage_base,
        int stage_group,
        int bits,
        int iterations,
        bool value,
        bool swa,
        int stage_groups,
        int tail_groups,
        float * shared,
        int assigned_slot = -1) {
    kvarn_tile_elem_t * tile = (kvarn_tile_elem_t *) shared;
    // SWA uses a stage_groups-deep ping-pong over absolute tiles; unified
    // non-SWA callers carry an authoritative host-selected assignment.
    const int stage_slot = assigned_slot >= 0 ? assigned_slot :
        (swa ? (stage_group % stage_groups) : (stage_group % tail_groups));
    for (int i = threadIdx.x; i < KVAR_N_TILE_VALUES; i += blockDim.x) {
        const int row = i / KVAR_N_DIM;
        const int col = i % KVAR_N_DIM;
        const int token = value ? row : col;
        const int dim = value ? col : row;
        const int stage_pos = stage_base + stage_slot * KVAR_N_DIM + token;
        tile[row * KVAR_N_TILE_STRIDE + col] = stage[(stage_pos * n_heads + head) * KVAR_N_DIM + dim];
    }
    __syncthreads();
    // Stage and records are rotated-domain for both K and V.
    kvarn_quantize_tile(record, bits, iterations, shared);
}

static __device__ float kvarn_stage_rotated_value(
        const half * stage,
        int n_heads,
        int head,
        int stage_base,
        int stage_group,
        bool value,
        bool swa,
        int stage_groups,
        int tail_groups,
        int row,
        int col,
        int assigned_slot = -1) {
    // A split sealer can supply one padded, transposed-as-needed tile.
    if (n_heads == 0) {
        return __half2float(stage[row*KVAR_N_SPLIT_STRIDE + col]);
    }
    const int stage_slot = (assigned_slot >= 0 ? assigned_slot :
        (swa ? stage_group % stage_groups : stage_group % tail_groups)) * KVAR_N_DIM;
    const int token = value ? row : col;
    const int dim = value ? col : row;
    const int stage_pos = stage_base + stage_slot + token;
    return __half2float(stage[(stage_pos * n_heads + head) * KVAR_N_DIM + dim]);
}

static __device__ float kvarn_std_col_lowshmem(
        const half * stage,
        int n_heads,
        int head,
        int stage_base,
        int stage_group,
        const float * s_col,
        const float * s_row,
        bool value,
        bool swa,
        int stage_groups,
        int tail_groups,
        int col,
        int assigned_slot = -1) {
    float sum = 0.0f;
    float sum_sq = 0.0f;
    const float sc = s_col[col];
    for (int row = 0; row < KVAR_N_DIM; ++row) {
        const float raw = kvarn_stage_rotated_value(
                stage, n_heads, head, stage_base, stage_group, value, swa, stage_groups, tail_groups,
                row, col, assigned_slot);
        const float scaled = raw / (sc * s_row[row]);
        sum += scaled;
        sum_sq += scaled * scaled;
    }
    const float mean = sum / KVAR_N_DIM;
    return sqrtf(fmaxf((sum_sq - KVAR_N_DIM * mean * mean) / (KVAR_N_DIM - 1), 0.0f));
}

static __device__ float kvarn_std_row_lowshmem(
        const half * stage,
        int n_heads,
        int head,
        int stage_base,
        int stage_group,
        const float * s_col,
        const float * s_row,
        bool value,
        bool swa,
        int stage_groups,
        int tail_groups,
        int row,
        int assigned_slot = -1) {
    float sum = 0.0f;
    float sum_sq = 0.0f;
    const float sr = s_row[row];
    for (int col = 0; col < KVAR_N_DIM; ++col) {
        const float raw = kvarn_stage_rotated_value(
                stage, n_heads, head, stage_base, stage_group, value, swa, stage_groups, tail_groups,
                row, col, assigned_slot);
        const float scaled = raw / (s_col[col] * sr);
        sum += scaled;
        sum_sq += scaled * scaled;
    }
    const float mean = sum / KVAR_N_DIM;
    return sqrtf(fmaxf((sum_sq - KVAR_N_DIM * mean * mean) / (KVAR_N_DIM - 1), 0.0f));
}

static __device__ void kvarn_quantize_stage_lowshmem(
        const half * stage,
        uint8_t * record,
        int n_heads,
        int head,
        int stage_base,
        int stage_group,
        int bits,
        int iterations,
        bool value,
        bool swa,
        int stage_groups,
        int tail_groups,
        float * shared,
        int assigned_slot = -1) {
    float * s_col = shared;
    float * s_row = s_col + KVAR_N_DIM;
    float * best_col = s_row + KVAR_N_DIM;
    float * best_row = best_col + KVAR_N_DIM;
    float * col_std = best_row + KVAR_N_DIM;
    float * row_std = col_std + KVAR_N_DIM;
    float * best_imbalance = row_std + KVAR_N_DIM;
    float * better = best_imbalance + 1;
    float * reduce = better + 1;

    // Cache the exponentials once per axis while preserving serial variance order.
    float log_col = 0.0f;
    s_col[threadIdx.x] = 1.0f;
    float log_row = 0.0f;
    s_row[threadIdx.x] = 1.0f;
    best_col[threadIdx.x] = 1.0f;
    best_row[threadIdx.x] = 1.0f;
    __syncthreads();

    col_std[threadIdx.x] = kvarn_std_col_lowshmem(
            stage, n_heads, head, stage_base, stage_group, s_col, s_row,
            value, swa, stage_groups, tail_groups, threadIdx.x, assigned_slot);
    row_std[threadIdx.x] = kvarn_std_row_lowshmem(
            stage, n_heads, head, stage_base, stage_group, s_col, s_row,
            value, swa, stage_groups, tail_groups, threadIdx.x, assigned_slot);
    __syncthreads();

    if (threadIdx.x == 0) {
        *best_imbalance = 3.402823466e+38F;
    }
    __syncthreads();
    kvarn_update_best_from_std(
            s_col, s_row, false,
            best_col, best_row, col_std, row_std,
            best_imbalance, better, reduce);

    for (int iter = 0; iter < iterations; ++iter) {
        const float col = fminf(fmaxf(col_std[threadIdx.x], 1e-3f), 1e3f);
        log_col = fminf(fmaxf(log_col + logf(col), -0.3f), 10.0f);
        s_col[threadIdx.x] = expf(log_col);
        __syncthreads();

        row_std[threadIdx.x] = kvarn_std_row_lowshmem(
                stage, n_heads, head, stage_base, stage_group,
                s_col, s_row, value, swa, stage_groups, tail_groups,
                threadIdx.x, assigned_slot);
        __syncthreads();

        const float row = fminf(fmaxf(row_std[threadIdx.x], 1e-3f), 1e3f);
        log_row = fminf(fmaxf(log_row + logf(row), -0.3f), 10.0f);
        s_row[threadIdx.x] = expf(log_row);
        __syncthreads();

        row_std[threadIdx.x] = kvarn_std_row_lowshmem(
                stage, n_heads, head, stage_base, stage_group,
                s_col, s_row, value, swa, stage_groups, tail_groups,
                threadIdx.x, assigned_slot);
        col_std[threadIdx.x] = kvarn_std_col_lowshmem(
                stage, n_heads, head, stage_base, stage_group,
                s_col, s_row, value, swa, stage_groups, tail_groups,
                threadIdx.x, assigned_slot);
        __syncthreads();

        kvarn_update_best_from_std(
                s_col, s_row, false,
                best_col, best_row, col_std, row_std,
                best_imbalance, better, reduce);
    }

    const int row = threadIdx.x;
    float lo = 3.402823466e+38F;
    float hi = -3.402823466e+38F;
    for (int col = 0; col < KVAR_N_DIM; ++col) {
        const float raw = kvarn_stage_rotated_value(
                stage, n_heads, head, stage_base, stage_group, value, swa, stage_groups, tail_groups,
                row, col, assigned_slot);
        const float x = raw / (best_col[col] * best_row[row]);
        lo = fminf(lo, x);
        hi = fmaxf(hi, x);
    }

    const int qmax = (1 << bits) - 1;
    const float scale = fmaxf((hi - lo) / qmax, 1e-10f);
    const int row_bytes = KVAR_N_DIM * bits / 8;
    uint8_t * row_payload = record + row * row_bytes;
    // Fully overwrite each byte once. The 128 codes always end on a
    // byte boundary, even for odd widths.
    unsigned packed = 0;
    int filled = 0;
    int byte = 0;
    for (int col = 0; col < KVAR_N_DIM; ++col) {
        const float raw = kvarn_stage_rotated_value(
                stage, n_heads, head, stage_base, stage_group, value, swa, stage_groups, tail_groups,
                row, col, assigned_slot);
        const float x = raw / (best_col[col] * best_row[row]);
        const uint8_t q = (uint8_t) fminf(fmaxf(roundf((x - lo) / scale), 0.0f), (float) qmax);
        packed |= unsigned(q) << filled;
        filled += bits;
        if (filled >= 8) {
            row_payload[byte++] = uint8_t(packed);
            packed >>= 8;
            filled -= 8;
        }
    }

    const int payload_bytes = KVAR_N_TILE_VALUES * bits / 8;
    half * scale_axis = (half *) (record + payload_bytes);
    half * zp_axis = scale_axis + KVAR_N_DIM;
    half * other_axis = zp_axis + KVAR_N_DIM;
    scale_axis[row] = __float2half_rn(best_row[row] * scale);
    zp_axis[row] = __float2half_rn(best_row[row] * lo);
    other_axis[row] = __float2half_rn(best_col[row]);
    __syncthreads();
}

static __global__ void kvarn_store_kernel_hishmem(
        const float * current,
        const int64_t * indices,
        half * stage,
        uint8_t * records,
        int n_heads,
        int n_tokens,
        int n_stream,
        int groups_per_stream,
        int record_bytes,
        int bits,
        int iterations,
        bool value,
        bool swa,
        int stage_groups,
        int tail_groups,
        bool eager_records,
        const int * skip_if_workspace_valid) {
    extern __shared__ float shared[];
    const int head = blockIdx.x;
    if (skip_if_workspace_valid != nullptr && skip_if_workspace_valid[0] != 0) {
        return;
    }

    for (int token = 0; token < n_tokens; ++token) {
        const int64_t encoded_idx = indices[token];
        const int assigned_slot = swa ? -1 : kvarn_index_stage_slot(encoded_idx);
        const int64_t idx = kvarn_index_cell(encoded_idx);
        const int group_global = (int) (idx / KVAR_N_DIM);
        const int pos = (int) (idx % KVAR_N_DIM);
        // SWA: idx is the absolute token position; records form an independent
        // ring per encoded stream.
        const int stream = swa ? kvarn_swa_stream(encoded_idx) : group_global / groups_per_stream;
        const int group = swa ? group_global : group_global - stream * groups_per_stream;
        if (stream < 0 || stream >= n_stream || group < 0 || (!swa && group >= groups_per_stream)) {
            return;
        }

        const int stage_base = stream * KVAR_N_DIM * stage_groups;
        if (!eager_records && pos == 0 && group >= tail_groups) {
            const int flush_group = group - tail_groups;
            const int flush_ring = swa ? flush_group % groups_per_stream : flush_group;
            const int flush_record_group = stream * groups_per_stream + flush_ring;
            uint8_t * record = records + (flush_record_group * n_heads + head) * record_bytes;
            kvarn_quantize_stage(stage, record, n_heads, head, stage_base, flush_group,
                    bits, iterations, value, swa, stage_groups, tail_groups, shared, assigned_slot);
        }

        shared[threadIdx.x] = current[(token * n_heads + head) * KVAR_N_DIM + threadIdx.x];
        kvarn_wht_128(shared);
        const int stage_slot = assigned_slot >= 0 ? assigned_slot :
            (swa ? (group % stage_groups) : group % tail_groups);
        const int stage_pos = stage_base + stage_slot * KVAR_N_DIM + pos;
        stage[(stage_pos * n_heads + head) * KVAR_N_DIM + threadIdx.x] =
            __float2half_rn(shared[threadIdx.x]);
        __syncthreads();
        if (eager_records && pos == KVAR_N_DIM - 1) {
            const int record_ring = swa ? group % groups_per_stream : group;
            const int record_group = stream * groups_per_stream + record_ring;
            uint8_t * record = records + ((int64_t) record_group * n_heads + head) * record_bytes;
            kvarn_quantize_stage(stage, record, n_heads, head, stage_base, group,
                    bits, iterations, value, swa, stage_groups, tail_groups, shared, assigned_slot);
        }
    }
}

static __global__ void kvarn_store_kernel_headwide(
        const float * current,
        const int64_t * indices,
        half * stage,
        uint8_t * records,
        int n_heads,
        int n_tokens,
        int n_stream,
        int groups_per_stream,
        int record_bytes,
        int bits,
        int iterations,
        bool value,
        bool swa,
        int stage_groups,
        int tail_groups,
        int head_slices,
        bool eager_records,
        const int * skip_if_workspace_valid,
        bool parallel_decode = false) {
    extern __shared__ float shared[];
    const int head0 = blockIdx.x * head_slices;
    if (head0 + head_slices > n_heads) {
        return;
    }
    if (skip_if_workspace_valid != nullptr && skip_if_workspace_valid[0] != 0) {
        return;
    }
    const int dim = threadIdx.x;

    // One decode token per independent stream can be staged/sealed in parallel.
    // The host hint describes shape, not ownership: validate actual device
    // indices before allowing separate blocks to mutate persistent cache state.
    bool independent = parallel_decode;
    if (parallel_decode) {
        for (int i = 0; i < n_tokens && independent; ++i) {
            const int64_t encoded = indices[i];
            const int stream_i = swa ? kvarn_swa_stream(encoded) :
                int(kvarn_index_cell(encoded) / (int64_t(groups_per_stream) * KVAR_N_DIM));
            independent = stream_i >= 0 && stream_i < n_stream;
            for (int j = 0; j < i && independent; ++j) {
                const int64_t previous = indices[j];
                const int stream_j = swa ? kvarn_swa_stream(previous) :
                    int(kvarn_index_cell(previous) / (int64_t(groups_per_stream) * KVAR_N_DIM));
                independent = stream_i != stream_j;
            }
        }
        if (!independent && blockIdx.y != 0) {
            return;
        }
    }
    const int token_begin = independent ? int(blockIdx.y) : 0;
    const int token_end = independent ? token_begin + 1 : n_tokens;
    for (int token = token_begin; token < token_end; ++token) {
        const int64_t encoded_idx = indices[token];
        const int assigned_slot = swa ? -1 : kvarn_index_stage_slot(encoded_idx);
        const int64_t idx = kvarn_index_cell(encoded_idx);
        const int group_global = (int) (idx / KVAR_N_DIM);
        const int pos = (int) (idx % KVAR_N_DIM);
        const int stream = swa ? kvarn_swa_stream(encoded_idx) : group_global / groups_per_stream;
        const int group = swa ? group_global : group_global - stream * groups_per_stream;
        if (stream < 0 || stream >= n_stream || group < 0 || (!swa && group >= groups_per_stream)) {
            return;
        }

        const int stage_base = stream * KVAR_N_DIM * stage_groups;
        if (!eager_records && pos == 0 && group >= tail_groups) {
            const int flush_group = group - tail_groups;
            const int flush_ring = swa ? flush_group % groups_per_stream : flush_group;
            const int flush_record_group = stream * groups_per_stream + flush_ring;
            for (int slice = 0; slice < head_slices; ++slice) {
                const int head = head0 + slice;
                uint8_t * record = records + ((int64_t) flush_record_group * n_heads + head) * record_bytes;
                kvarn_quantize_stage(stage, record, n_heads, head, stage_base, flush_group,
                        bits, iterations, value, swa, stage_groups, tail_groups, shared, assigned_slot);
            }
        }

        float values[4] = {};
        for (int slice = 0; slice < head_slices; ++slice) {
            const int head = head0 + slice;
            shared[dim] = current[((int64_t) token * n_heads + head) * KVAR_N_DIM + dim];
            kvarn_wht_128(shared);
            values[slice] = shared[dim];
        }

        kvarn_wht_cross_slices(values, head_slices);

        const int stage_slot = assigned_slot >= 0 ? assigned_slot :
            (swa ? (group % stage_groups) : group % tail_groups);
        const int stage_pos = stage_base + stage_slot * KVAR_N_DIM + pos;
        for (int slice = 0; slice < head_slices; ++slice) {
            const int head = head0 + slice;
            stage[((int64_t) stage_pos * n_heads + head) * KVAR_N_DIM + dim] =
                __float2half_rn(values[slice]);
        }
        __syncthreads();
        if (eager_records && pos == KVAR_N_DIM - 1) {
            const int record_ring = swa ? group % groups_per_stream : group;
            const int record_group = stream * groups_per_stream + record_ring;
            for (int slice = 0; slice < head_slices; ++slice) {
                const int head = head0 + slice;
                uint8_t * record = records + ((int64_t) record_group * n_heads + head) * record_bytes;
                kvarn_quantize_stage(stage, record, n_heads, head, stage_base, group,
                        bits, iterations, value, swa, stage_groups, tail_groups, shared, assigned_slot);
            }
        }
    }
}

static __global__ void kvarn_store_kernel_lowshmem(
        const float * current,
        const int64_t * indices,
        half * stage,
        uint8_t * records,
        int n_heads,
        int n_tokens,
        int n_stream,
        int groups_per_stream,
        int record_bytes,
        int bits,
        int iterations,
        bool value,
        bool swa,
        int stage_groups,
        int tail_groups,
        int head_slices,
        bool eager_records) {
    extern __shared__ float shared[];
    const int head0 = blockIdx.x * head_slices;
    if (head0 + head_slices > n_heads) {
        return;
    }

    for (int token = 0; token < n_tokens; ++token) {
        const int64_t encoded_idx = indices[token];
        const int assigned_slot = swa ? -1 : kvarn_index_stage_slot(encoded_idx);
        const int64_t idx = kvarn_index_cell(encoded_idx);
        const int group_global = (int) (idx / KVAR_N_DIM);
        const int stream = swa ? kvarn_swa_stream(encoded_idx) : group_global / groups_per_stream;
        const int group = swa ? group_global : group_global - stream * groups_per_stream;
        const int pos = (int) (idx % KVAR_N_DIM);
        if (stream < 0 || stream >= n_stream || group < 0 || (!swa && group >= groups_per_stream)) {
            return;
        }

        const int stage_base = stream * KVAR_N_DIM * stage_groups;
        if (!eager_records && pos == 0 && group >= tail_groups) {
            const int flush_group = group - tail_groups;
            const int flush_ring = swa ? flush_group % groups_per_stream : flush_group;
            const int flush_record_group = stream * groups_per_stream + flush_ring;
            for (int slice = 0; slice < head_slices; ++slice) {
                const int head = head0 + slice;
                uint8_t * record = records + ((int64_t) flush_record_group * n_heads + head) * record_bytes;
                kvarn_quantize_stage_lowshmem(
                        stage, record, n_heads, head, stage_base, flush_group, bits, iterations,
                        value, swa, stage_groups, tail_groups, shared, assigned_slot);
            }
        }

        float values[4] = {};
        for (int slice = 0; slice < head_slices; ++slice) {
            const int head = head0 + slice;
            shared[threadIdx.x] = current[((int64_t) token * n_heads + head) * KVAR_N_DIM + threadIdx.x];
            kvarn_wht_128(shared);
            values[slice] = shared[threadIdx.x];
        }
        kvarn_wht_cross_slices(values, head_slices);

        const int stage_slot = assigned_slot >= 0 ? assigned_slot :
            (swa ? group % stage_groups : group % tail_groups);
        const int stage_pos = stage_base + stage_slot * KVAR_N_DIM + pos;
        for (int slice = 0; slice < head_slices; ++slice) {
            const int head = head0 + slice;
            stage[((int64_t) stage_pos * n_heads + head) * KVAR_N_DIM + threadIdx.x] =
                __float2half_rn(values[slice]);
        }
        __syncthreads();
        if (eager_records && pos == KVAR_N_DIM - 1) {
            const int record_ring = swa ? group % groups_per_stream : group;
            const int record_group = stream * groups_per_stream + record_ring;
            for (int slice = 0; slice < head_slices; ++slice) {
                const int head = head0 + slice;
                uint8_t * record = records + ((int64_t) record_group * n_heads + head) * record_bytes;
                kvarn_quantize_stage_lowshmem(
                        stage, record, n_heads, head, stage_base, group, bits, iterations,
                        value, swa, stage_groups, tail_groups, shared, assigned_slot);
            }
        }
    }
}

static __global__ void kvarn_store_direct_flush_kernel(
        const int64_t * indices,
        const half * stage,
        uint8_t * records,
        int n_heads,
        int n_tokens,
        int n_stream,
        int groups_per_stream,
        int record_bytes,
        int bits,
        int iterations,
        bool value,
        bool swa,
        int stage_groups,
        int tail_groups) {
    extern __shared__ float shared[];
    const int head = blockIdx.x;
    const int token = blockIdx.y;
    if (head >= n_heads || token >= n_tokens) {
        return;
    }

    const int64_t encoded_idx = indices[token];
    const int assigned_slot = swa ? -1 : kvarn_index_stage_slot(encoded_idx);
    const int64_t idx = kvarn_index_cell(encoded_idx);
    const int group_global = (int) (idx / KVAR_N_DIM);
    const int stream = swa ? kvarn_swa_stream(encoded_idx) : group_global / groups_per_stream;
    const int group = swa ? group_global : group_global - stream * groups_per_stream;
    const int pos = (int) (idx % KVAR_N_DIM);
    if (stream < 0 || stream >= n_stream || group < 0 || (!swa && group >= groups_per_stream) || pos != 0) {
        return;
    }
    if (group < tail_groups) {
        return;
    }

    const int flush_group = group - tail_groups;
    const int stage_base = stream * KVAR_N_DIM * stage_groups;
    const int flush_ring = swa ? flush_group % groups_per_stream : flush_group;
    const int flush_record_group = stream * groups_per_stream + flush_ring;
    uint8_t * record = records + ((int64_t) flush_record_group * n_heads + head) * record_bytes;
    kvarn_quantize_stage(stage, record, n_heads, head, stage_base, flush_group,
            bits, iterations, value, swa, stage_groups, tail_groups, shared, assigned_slot);
}

static __global__ void kvarn_store_direct_stage_kernel(
        const float * current,
        const int64_t * indices,
        half * stage,
        int n_heads,
        int n_tokens,
        int n_stream,
        int groups_per_stream,
        int stage_groups,
        int tail_groups,
        bool value,
        bool swa) {
    const int head = blockIdx.x;
    const int chunk = blockIdx.y;
    const int lane = threadIdx.x / KVAR_N_DIM;
    const int dim = threadIdx.x - lane * KVAR_N_DIM;
    const int token = chunk * KVAR_N_STAGE_CHUNK + lane;
    if (head >= n_heads || lane >= KVAR_N_STAGE_CHUNK) {
        return;
    }

    bool valid = token < n_tokens;
    int stream = 0;
    int group = 0;
    int pos = 0;
    int assigned_slot = -1;
    if (valid) {
        const int64_t encoded_idx = indices[token];
        assigned_slot = swa ? -1 : kvarn_index_stage_slot(encoded_idx);
        const int64_t idx = kvarn_index_cell(encoded_idx);
        const int group_global = (int) (idx / KVAR_N_DIM);
        stream = swa ? kvarn_swa_stream(encoded_idx) : group_global / groups_per_stream;
        group = swa ? group_global : group_global - stream * groups_per_stream;
        pos = (int) (idx % KVAR_N_DIM);
        valid = stream >= 0 && stream < n_stream && group >= 0 && (swa || group < groups_per_stream);
    }

    __shared__ float shared[KVAR_N_STAGE_CHUNK * KVAR_N_DIM];
    float * values = shared + lane * KVAR_N_DIM;
    values[dim] = valid ? current[((int64_t) token * n_heads + head) * KVAR_N_DIM + dim] : 0.0f;
    kvarn_wht_128_lane(values, dim);
    if (!valid) {
        return;
    }

    const int stage_base = stream * KVAR_N_DIM * stage_groups;
    const int stage_slot = assigned_slot >= 0 ? assigned_slot :
        (swa ? group % stage_groups : group % tail_groups);
    const int stage_pos = stage_base + stage_slot*KVAR_N_DIM + pos;
    stage[((int64_t) stage_pos * n_heads + head) * KVAR_N_DIM + dim] =
        __float2half_rn(values[dim]);
}

static __global__ void kvarn_store_workspace_stage_kernel(
        const float * current,
        half * workspace,
        int n_heads,
        int n_tokens,
        bool value) {
    const int head = blockIdx.x;
    const int chunk = blockIdx.y;
    const int lane = threadIdx.x / KVAR_N_DIM;
    const int dim = threadIdx.x - lane * KVAR_N_DIM;
    const int token = chunk * KVAR_N_STAGE_CHUNK + lane;
    if (head >= n_heads || lane >= KVAR_N_STAGE_CHUNK) {
        return;
    }

    __shared__ float shared[KVAR_N_STAGE_CHUNK * KVAR_N_DIM];
    float * values = shared + lane * KVAR_N_DIM;
    values[dim] = token < n_tokens ?
        current[((int64_t) token * n_heads + head) * KVAR_N_DIM + dim] : 0.0f;
    kvarn_wht_128_lane(values, dim);
    if (token < n_tokens) {
        workspace[((int64_t) token * n_heads + head) * KVAR_N_DIM + dim] =
            __float2half_rn(values[dim]);
    }
}

template<int HEAD_SLICES>
static __global__ void kvarn_store_workspace_stage_headwide_kernel(
        const float * current,
        half * workspace,
        int n_heads,
        int n_tokens,
        bool value) {
    GGML_UNUSED(value);

    const int head0 = blockIdx.x * HEAD_SLICES;
    const int chunk = blockIdx.y;
    const int lane = threadIdx.x / KVAR_N_DIM;
    const int dim = threadIdx.x - lane * KVAR_N_DIM;
    const int token = chunk * KVAR_N_STAGE_CHUNK + lane;
    if (head0 + HEAD_SLICES > n_heads || lane >= KVAR_N_STAGE_CHUNK) {
        return;
    }

    __shared__ float shared[KVAR_N_STAGE_CHUNK * HEAD_SLICES * KVAR_N_DIM];
    for (int slice = 0; slice < HEAD_SLICES; ++slice) {
        float * values = shared + (lane * HEAD_SLICES + slice) * KVAR_N_DIM;
        const int head = head0 + slice;
        values[dim] = token < n_tokens ? current[((int64_t) token * n_heads + head) * KVAR_N_DIM + dim] : 0.0f;
        kvarn_wht_128_lane(values, dim);
    }

    if (token >= n_tokens) {
        return;
    }

    float values[4] = {};
    for (int slice = 0; slice < HEAD_SLICES; ++slice) {
        values[slice] = shared[(lane * HEAD_SLICES + slice) * KVAR_N_DIM + dim];
    }
    kvarn_wht_cross_slices(values, HEAD_SLICES);

    for (int slice = 0; slice < HEAD_SLICES; ++slice) {
        const int head = head0 + slice;
        workspace[((int64_t) token * n_heads + head) * KVAR_N_DIM + dim] =
            __float2half_rn(values[slice]);
    }
}

static __global__ void kvarn_store_workspace_validate_kernel(
        const int64_t * indices,
        int n_tokens,
        int n_stream,
        int groups_per_stream,
        int tokens_per_stream,
        int active_streams,
        bool swa,
        bool eager_records,
        bool allow_noncontiguous_eager,
        int * workspace_valid) {
    if (blockIdx.x != 0) {
        return;
    }

    __shared__ int valid;
    if (threadIdx.x == 0) {
        valid =
        tokens_per_stream > 0 &&
        active_streams > 0 &&
        active_streams <= n_stream &&
        n_tokens == active_streams * tokens_per_stream ? 1 : 0;
    }
    __syncthreads();

    for (int active_stream = 0; active_stream < active_streams; ++active_stream) {
        if (valid == 0) {
            break;
        }
        const int token_base = active_stream * tokens_per_stream;
        const int64_t first_encoded = indices[token_base];
        const int64_t first_idx = kvarn_index_cell(first_encoded);

        for (int t = threadIdx.x; t < tokens_per_stream; t += blockDim.x) {
            const int64_t encoded = indices[token_base + t];
            const int64_t idx = kvarn_index_cell(encoded);
            const int64_t prev = t > 0 ? kvarn_index_cell(indices[token_base + t - 1]) : idx;
            const bool continues = t == 0 || idx == prev + 1;
            const bool next_group = t > 0 && idx > prev &&
                    prev % KVAR_N_DIM == KVAR_N_DIM - 1 && idx % KVAR_N_DIM == 0;
            const int group_global = (int) (idx / KVAR_N_DIM);
            const int first_group_global = (int) (first_idx / KVAR_N_DIM);
            const int stream = swa ? kvarn_swa_stream(encoded) : group_global / groups_per_stream;
            const int first_stream = swa ? kvarn_swa_stream(first_encoded) : first_group_global / groups_per_stream;
            const bool allowed_jump = next_group && !swa && eager_records && allow_noncontiguous_eager;
            if ((!continues && !allowed_jump) || stream != first_stream) {
                atomicExch(&valid, 0);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0 && valid != 0) {
            const int first_group_global = (int) (first_idx / KVAR_N_DIM);
            const int stream = swa ? kvarn_swa_stream(first_encoded) : first_group_global / groups_per_stream;
            const int first_group = swa ? first_group_global : first_group_global - stream * groups_per_stream;
            const int first_pos = (int) (first_idx % KVAR_N_DIM);
            const int64_t last_encoded = indices[token_base + tokens_per_stream - 1];
            const int64_t last_idx = kvarn_index_cell(last_encoded);
            const int last_group_global = (int) (last_idx / KVAR_N_DIM);
            const int last_stream = swa ? kvarn_swa_stream(last_encoded) : last_group_global / groups_per_stream;
            if (stream < 0 || stream >= n_stream ||
                    first_group < 0 || (!swa && first_group >= groups_per_stream) ||
                    first_pos < 0 || first_pos >= KVAR_N_DIM ||
                    last_stream != stream ||
                    (!swa && last_group_global - stream * groups_per_stream >= groups_per_stream)) {
                valid = 0;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        workspace_valid[0] = valid;
    }
}

static __global__ void kvarn_store_workspace_flush_kernel(
        const int64_t * indices,
        const half * stage,
        const half * workspace,
        uint8_t * records,
        const int * workspace_valid,
        int n_heads,
        int n_tokens,
        int n_stream,
        int groups_per_stream,
        int record_bytes,
        int tokens_per_stream,
        int flush_candidates,
        int bits,
        int iterations,
        bool value,
        int stage_groups,
        int tail_groups,
        bool swa,
        bool eager_records) {
    extern __shared__ float shared[];
    const int head = blockIdx.x;
    const int active_stream = blockIdx.y / flush_candidates;
    const int candidate = blockIdx.y - active_stream * flush_candidates;
    const int token_base = active_stream * tokens_per_stream;
    if ((workspace_valid != nullptr && workspace_valid[0] == 0) || head >= n_heads || token_base >= n_tokens || tokens_per_stream <= 0) {
        return;
    }

    const int64_t first_encoded = indices[token_base];
    const int64_t first_idx = kvarn_index_cell(first_encoded);
    const int64_t last_idx = kvarn_index_cell(indices[token_base + tokens_per_stream - 1]);
    const bool contiguous = last_idx == first_idx + tokens_per_stream - 1;
    if (!contiguous && (swa || !eager_records)) {
        return;
    }

    const int first_group_global = (int) (first_idx / KVAR_N_DIM);
    const int stream = swa ? kvarn_swa_stream(first_encoded) : first_group_global / groups_per_stream;
    const int first_group = swa ? first_group_global : first_group_global - stream * groups_per_stream;
    const int first_pos = (int) (first_idx % KVAR_N_DIM);
    if (stream < 0 || stream >= n_stream || first_group < 0 || (!swa && first_group >= groups_per_stream) || first_pos < 0) {
        return;
    }

    const int start_local = first_group * KVAR_N_DIM + first_pos;
    const int end_local = start_local + tokens_per_stream;

    if (!contiguous) {
        const int first_count = KVAR_N_DIM - first_pos;
        const int group_token = candidate == 0 ? 0 : first_count + (candidate - 1) * KVAR_N_DIM;
        if (group_token >= tokens_per_stream) {
            return;
        }
        const int64_t group_first_encoded = indices[token_base + group_token];
        const int64_t group_first_idx = kvarn_index_cell(group_first_encoded);
        const int group_global = (int) (group_first_idx / KVAR_N_DIM);
        const int group_stream = group_global / groups_per_stream;
        const int group = group_global - group_stream * groups_per_stream;
        const int group_first_pos = (int) (group_first_idx % KVAR_N_DIM);
        const int group_count = KVAR_N_DIM - group_first_pos;
        if (group_stream < 0 || group_stream >= n_stream || group < 0 ||
                group >= groups_per_stream || group_token + group_count > tokens_per_stream ||
                kvarn_index_cell(indices[token_base + group_token + group_count - 1]) !=
                        (int64_t) group_global * KVAR_N_DIM + KVAR_N_DIM - 1) {
            return;
        }

        const int stage_base = group_stream * KVAR_N_DIM * stage_groups;
        const int assigned_slot = kvarn_index_stage_slot(group_first_encoded);
        const int source_stage_slot = assigned_slot >= 0 ? assigned_slot :
                group % tail_groups;
        kvarn_tile_elem_t * tile = (kvarn_tile_elem_t *) shared;
        for (int i = threadIdx.x; i < KVAR_N_TILE_VALUES; i += blockDim.x) {
            const int row = i / KVAR_N_DIM;
            const int col = i % KVAR_N_DIM;
            const int token = value ? row : col;
            const int dim = value ? col : row;
            const int src_token = group_token + token - group_first_pos;
            if (src_token >= group_token && src_token < group_token + group_count) {
                tile[row * KVAR_N_TILE_STRIDE + col] = workspace[
                        ((int64_t) (token_base + src_token) * n_heads + head) * KVAR_N_DIM + dim];
            } else {
                const int stage_pos = stage_base + source_stage_slot * KVAR_N_DIM + token;
                tile[row * KVAR_N_TILE_STRIDE + col] = stage[(stage_pos * n_heads + head) * KVAR_N_DIM + dim];
            }
        }
        __syncthreads();

        const int flush_record_group = group_stream * groups_per_stream + group;
        uint8_t * record = records + ((int64_t) flush_record_group * n_heads + head) * record_bytes;
        kvarn_quantize_tile_512(record, bits, iterations, shared);
        return;
    }

    // Delayed stores seal a group when it leaves the transient stage, so they
    // enumerate the group boundaries this store crosses. Exact-tail stores
    // instead need a compressed copy as soon as the source tile completes, so
    // they enumerate the groups that COMPLETE inside this store - starting at
    // the group containing start_local. An unaligned start leaves that group
    // straddling the store boundary: its prefix is still resident in the
    // transient stage slot and is picked up by the tile loader below. Anchoring
    // the eager scan on the first crossed boundary instead would skip that
    // group permanently, because no later store enumerates it either.
    const int record_group = eager_records ?
        start_local / KVAR_N_DIM + candidate :
        (start_local + KVAR_N_DIM - 1) / KVAR_N_DIM + candidate - tail_groups;
    if (eager_records) {
        // Only seal a complete tile. A trailing partial group stays in the stage
        // until a later store finishes it; quantizing it early would fold stale
        // stage rows past end_local into its scales.
        if ((record_group + 1) * KVAR_N_DIM > end_local) {
            return;
        }
    } else {
        const int boundary_group = record_group + tail_groups;
        if (boundary_group * KVAR_N_DIM >= end_local) {
            return;
        }
    }
    if (record_group < 0 || (!swa && record_group >= groups_per_stream)) {
        return;
    }
    if (swa) {
        if (eager_records) {
            // The ring slot is rewritten later in this same store; let that
            // candidate win instead of quantizing the older tile first.
            if ((record_group + groups_per_stream + 1) * KVAR_N_DIM <= end_local) {
                return;
            }
        } else if ((record_group + groups_per_stream + tail_groups) * KVAR_N_DIM < end_local) {
            return;
        }
    }

    const int flush_start = record_group * KVAR_N_DIM;
    const int stage_base = stream * KVAR_N_DIM * stage_groups;
    const int flush_group_global = stream * groups_per_stream + record_group;
    int source_stage_slot = swa ? record_group % stage_groups :
            record_group % tail_groups;
    // Delayed sealing reads the slot that the boundary group is about to
    // reuse, not the flushed group's modulo slot. Host stage assignments are
    // stable for live groups but need not follow that modulo mapping.
    const int source_group = eager_records ? record_group : record_group + tail_groups;
    const int source_start = source_group * KVAR_N_DIM;
    const int source_token = source_start > start_local ? source_start - start_local : 0;
    if (source_token < tokens_per_stream) {
        const int64_t source_encoded = indices[token_base + source_token];
        const int source_group_global = stream * groups_per_stream + source_group;
        if (kvarn_index_cell(source_encoded) / KVAR_N_DIM == source_group_global) {
            const int assigned_slot = kvarn_index_stage_slot(source_encoded);
            if (assigned_slot >= 0) {
                source_stage_slot = assigned_slot;
            }
        }
    }
    kvarn_tile_elem_t * tile = (kvarn_tile_elem_t *) shared;
    for (int i = threadIdx.x; i < KVAR_N_TILE_VALUES; i += blockDim.x) {
        const int row = i / KVAR_N_DIM;
        const int col = i % KVAR_N_DIM;
        const int token = value ? row : col;
        const int dim = value ? col : row;
        const int local_pos = flush_start + token;
        if (local_pos >= start_local && local_pos < end_local) {
            const int src_token = token_base + local_pos - start_local;
            tile[row * KVAR_N_TILE_STRIDE + col] = workspace[((int64_t) src_token * n_heads + head) * KVAR_N_DIM + dim];
        } else {
            const int stage_pos = stage_base + source_stage_slot * KVAR_N_DIM + token;
            tile[row * KVAR_N_TILE_STRIDE + col] = stage[(stage_pos * n_heads + head) * KVAR_N_DIM + dim];
        }
    }
    __syncthreads();

    const int flush_record_group = stream * groups_per_stream + (swa ? record_group % groups_per_stream : record_group);
    uint8_t * record = records + ((int64_t) flush_record_group * n_heads + head) * record_bytes;
    kvarn_quantize_tile_512(record, bits, iterations, shared);
}

static __global__ void kvarn_store_workspace_commit_kernel(
        const int64_t * indices,
        const half * workspace,
        half * stage,
        const int * workspace_valid,
        int n_heads,
        int n_tokens,
        int n_stream,
        int groups_per_stream,
        int tokens_per_stream,
        int stage_groups,
        int tail_groups,
        bool swa) {
    const int head = blockIdx.x;
    const int active_stream = blockIdx.y / (KVAR_N_DIM * stage_groups);
    const int stage_local = blockIdx.y - active_stream * (KVAR_N_DIM * stage_groups);
    const int token_base = active_stream * tokens_per_stream;
    if ((workspace_valid != nullptr && workspace_valid[0] == 0) || head >= n_heads || token_base >= n_tokens || tokens_per_stream <= 0) {
        return;
    }

    const int wanted_slot = stage_local / KVAR_N_DIM;
    const int wanted_pos = stage_local % KVAR_N_DIM;
    const int64_t first_idx = kvarn_index_cell(indices[token_base]);
    const int64_t last_idx = kvarn_index_cell(indices[token_base + tokens_per_stream - 1]);
    const bool contiguous = last_idx == first_idx + tokens_per_stream - 1;

    __shared__ int s_sel[2];
    __shared__ int s_best_t[4];
    __shared__ int s_best_stream[4];

    if (contiguous) {
        if (threadIdx.x == 0) {
            int selected_token = -1;
            int selected_stream = -1;
            const int first_pos = int(first_idx % KVAR_N_DIM);
            int delta = wanted_pos - first_pos;
            if (delta < 0) {
                delta += KVAR_N_DIM;
            }
            if (delta < tokens_per_stream) {
                const int t_last = delta + ((tokens_per_stream - 1 - delta) / KVAR_N_DIM) * KVAR_N_DIM;
                for (int t = t_last; t >= 0; t -= KVAR_N_DIM) {
                    const int64_t encoded = indices[token_base + t];
                    const int64_t idx = kvarn_index_cell(encoded);
                    const int group_global = int(idx / KVAR_N_DIM);
                    const int stream = swa ? kvarn_swa_stream(encoded) : group_global / groups_per_stream;
                    const int group = swa ? group_global : group_global - stream * groups_per_stream;
                    if (stream < 0 || stream >= n_stream || group < 0 ||
                            (!swa && group >= groups_per_stream)) {
                        continue;
                    }
                    const int assigned_slot = kvarn_index_stage_slot(encoded);
                    const int slot = assigned_slot >= 0 ? assigned_slot :
                            (swa ? group % stage_groups :
                             group % tail_groups);
                    if (slot == wanted_slot) {
                        selected_token = token_base + t;
                        selected_stream = stream;
                        break;
                    }
                }
            }
            s_sel[0] = selected_token;
            s_sel[1] = selected_stream;
        }
    } else {
        int best_t = -1;
        int best_stream = -1;
        for (int t = threadIdx.x; t < tokens_per_stream; t += KVAR_N_DIM) {
            const int64_t encoded = indices[token_base + t];
            const int64_t idx = kvarn_index_cell(encoded);
            if (idx % KVAR_N_DIM != wanted_pos) {
                continue;
            }
            const int group_global = int(idx / KVAR_N_DIM);
            const int stream = swa ? kvarn_swa_stream(encoded) : group_global / groups_per_stream;
            const int group = swa ? group_global : group_global - stream * groups_per_stream;
            if (stream < 0 || stream >= n_stream || group < 0 ||
                    (!swa && group >= groups_per_stream)) {
                continue;
            }
            const int assigned_slot = kvarn_index_stage_slot(encoded);
            const int slot = assigned_slot >= 0 ? assigned_slot :
                    (swa ? group % stage_groups :
                     group % tail_groups);
            if (slot == wanted_slot) {
                best_t = t;
                best_stream = stream;
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            const int other_t = __shfl_down_sync(GGML_CUDA_FULL_THREAD_MASK, best_t, offset);
            const int other_stream = __shfl_down_sync(GGML_CUDA_FULL_THREAD_MASK, best_stream, offset);
            if (other_t > best_t) {
                best_t = other_t;
                best_stream = other_stream;
            }
        }
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) {
            s_best_t[warp] = best_t;
            s_best_stream[warp] = best_stream;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int final_t = s_best_t[0];
            int final_stream = s_best_stream[0];
            for (int w = 1; w < 4; ++w) {
                if (s_best_t[w] > final_t) {
                    final_t = s_best_t[w];
                    final_stream = s_best_stream[w];
                }
            }
            s_sel[0] = final_t >= 0 ? token_base + final_t : -1;
            s_sel[1] = final_stream;
        }
    }
    __syncthreads();

    const int selected_token = s_sel[0];
    const int selected_stream = s_sel[1];
    if (selected_token < 0) {
        return;
    }

    const int stage_base = selected_stream * KVAR_N_DIM * stage_groups;
    const int stage_pos = stage_base + stage_local;
    stage[(stage_pos * n_heads + head) * KVAR_N_DIM + threadIdx.x] =
        workspace[((int64_t) selected_token * n_heads + head) * KVAR_N_DIM + threadIdx.x];
}

static constexpr int KVAR_N_D64_TILE_VALUES = 64 * KVAR_N_DIM;
static constexpr int KVAR_N_D64_SHARED_FLOATS = KVAR_N_D64_TILE_VALUES + 8 * KVAR_N_DIM + 18;
static constexpr int KVAR_N_D64_SHARED_BYTES = KVAR_N_D64_SHARED_FLOATS * sizeof(float);

static __device__ float kvarn_d64_std_col(
        const float * tile,
        const float * s_col,
        const float * s_row,
        int rows,
        int cols,
        int col) {
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int row = 0; row < rows; ++row) {
        const float x = tile[row * cols + col] / (s_col[col] * s_row[row]);
        sum += x;
        sum_sq += x * x;
    }
    const float mean = sum / rows;
    return sqrtf(fmaxf((sum_sq - rows * mean * mean) / (rows - 1), 0.0f));
}

static __device__ float kvarn_d64_std_row(
        const float * tile,
        const float * s_col,
        const float * s_row,
        int cols,
        int row) {
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int col = 0; col < cols; ++col) {
        const float x = tile[row * cols + col] / (s_col[col] * s_row[row]);
        sum += x;
        sum_sq += x * x;
    }
    const float mean = sum / cols;
    return sqrtf(fmaxf((sum_sq - cols * mean * mean) / (cols - 1), 0.0f));
}

static __device__ void kvarn_d64_update_best(
        const float * s_col,
        const float * s_row,
        float * best_col,
        float * best_row,
        const float * col_std,
        const float * row_std,
        int rows,
        int cols,
        float * best_imbalance,
        float * reduce) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float col_min = threadIdx.x < cols ? col_std[threadIdx.x] : 3.402823466e+38F;
    float col_max = threadIdx.x < cols ? col_std[threadIdx.x] : 0.0f;
    float row_min = threadIdx.x < rows ? row_std[threadIdx.x] : 3.402823466e+38F;
    float row_max = threadIdx.x < rows ? row_std[threadIdx.x] : 0.0f;
    col_min = kvarn_warp_min(col_min);
    col_max = kvarn_warp_max(col_max);
    row_min = kvarn_warp_min(row_min);
    row_max = kvarn_warp_max(row_max);
    if (lane == 0) {
        reduce[warp * 4 + 0] = col_min;
        reduce[warp * 4 + 1] = col_max;
        reduce[warp * 4 + 2] = row_min;
        reduce[warp * 4 + 3] = row_max;
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        const int metric = threadIdx.x;
        float result = reduce[metric];
        for (int w = 1; w < 4; ++w) {
            const float next = reduce[w * 4 + metric];
            result = (metric == 0 || metric == 2) ? fminf(result, next) : fmaxf(result, next);
        }
        reduce[metric] = result;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float imbalance = reduce[1] / fmaxf(reduce[0], 1e-8f) +
            reduce[3] / fmaxf(reduce[2], 1e-8f);
        reduce[16] = imbalance <= *best_imbalance ? 1.0f : 0.0f;
        if (reduce[16] != 0.0f) {
            *best_imbalance = imbalance;
        }
    }
    __syncthreads();
    if (reduce[16] != 0.0f) {
        if (threadIdx.x < cols) {
            best_col[threadIdx.x] = s_col[threadIdx.x];
        }
        if (threadIdx.x < rows) {
            best_row[threadIdx.x] = s_row[threadIdx.x];
        }
    }
    __syncthreads();
}

static __device__ void kvarn_d64_quantize_stage(
        const half * stage,
        uint8_t * record,
        int n_heads,
        int head,
        int stage_base,
        int stage_group,
        int bits,
        int iterations,
        bool value,
        bool swa,
        int stage_groups,
        int tail_groups,
        float * shared,
        int assigned_slot = -1,
        bool tile_preloaded = false) {
    const int rows = value ? KVAR_N_DIM : 64;
    const int cols = value ? 64 : KVAR_N_DIM;
    float * tile = shared;
    float * log_col = tile + KVAR_N_D64_TILE_VALUES;
    float * log_row = log_col + KVAR_N_DIM;
    float * s_col = log_row + KVAR_N_DIM;
    float * s_row = s_col + KVAR_N_DIM;
    float * best_col = s_row + KVAR_N_DIM;
    float * best_row = best_col + KVAR_N_DIM;
    float * col_std = best_row + KVAR_N_DIM;
    float * row_std = col_std + KVAR_N_DIM;
    float * best_imbalance = row_std + KVAR_N_DIM;
    float * reduce = best_imbalance + 1;
    const int stage_slot = assigned_slot >= 0 ? assigned_slot :
        (swa ? stage_group % stage_groups : stage_group % tail_groups);
    if (!tile_preloaded) {
        for (int i = threadIdx.x; i < rows * cols; i += blockDim.x) {
            const int row = i / cols;
            const int col = i % cols;
            const int token = value ? row : col;
            const int dim = value ? col : row;
            const int stage_pos = stage_base + stage_slot * KVAR_N_DIM + token;
            tile[i] = __half2float(stage[(stage_pos * n_heads + head) * 64 + dim]);
        }
    }
    if (threadIdx.x < cols) {
        log_col[threadIdx.x] = 0.0f;
        s_col[threadIdx.x] = 1.0f;
        best_col[threadIdx.x] = 1.0f;
    }
    if (threadIdx.x < rows) {
        log_row[threadIdx.x] = 0.0f;
        s_row[threadIdx.x] = 1.0f;
        best_row[threadIdx.x] = 1.0f;
    }
    if (threadIdx.x == 0) {
        *best_imbalance = 3.402823466e+38F;
    }
    __syncthreads();

    if (threadIdx.x < cols) {
        col_std[threadIdx.x] = kvarn_d64_std_col(tile, s_col, s_row, rows, cols, threadIdx.x);
    }
    if (threadIdx.x < rows) {
        row_std[threadIdx.x] = kvarn_d64_std_row(tile, s_col, s_row, cols, threadIdx.x);
    }
    __syncthreads();
    kvarn_d64_update_best(s_col, s_row, best_col, best_row, col_std, row_std,
        rows, cols, best_imbalance, reduce);

    for (int iter = 0; iter < iterations; ++iter) {
        if (threadIdx.x < cols) {
            const float col = fminf(fmaxf(col_std[threadIdx.x], 1e-3f), 1e3f);
            log_col[threadIdx.x] = fminf(fmaxf(log_col[threadIdx.x] + logf(col), -0.3f), 10.0f);
            s_col[threadIdx.x] = expf(log_col[threadIdx.x]);
        }
        __syncthreads();
        if (threadIdx.x < rows) {
            row_std[threadIdx.x] = kvarn_d64_std_row(tile, s_col, s_row, cols, threadIdx.x);
        }
        __syncthreads();
        if (threadIdx.x < rows) {
            const float row = fminf(fmaxf(row_std[threadIdx.x], 1e-3f), 1e3f);
            log_row[threadIdx.x] = fminf(fmaxf(log_row[threadIdx.x] + logf(row), -0.3f), 10.0f);
            s_row[threadIdx.x] = expf(log_row[threadIdx.x]);
        }
        __syncthreads();
        if (threadIdx.x < cols) {
            col_std[threadIdx.x] = kvarn_d64_std_col(tile, s_col, s_row, rows, cols, threadIdx.x);
        }
        if (threadIdx.x < rows) {
            row_std[threadIdx.x] = kvarn_d64_std_row(tile, s_col, s_row, cols, threadIdx.x);
        }
        __syncthreads();
        kvarn_d64_update_best(s_col, s_row, best_col, best_row, col_std, row_std,
            rows, cols, best_imbalance, reduce);
    }

    const int payload_bytes = rows * cols * bits / 8;
    const int row_bytes = cols * bits / 8;
    half * scale_axis = (half *) (record + payload_bytes);
    half * zp_axis = scale_axis + rows;
    half * other_axis = zp_axis + rows;
    if (threadIdx.x < rows) {
        const int row = threadIdx.x;
        float lo = 3.402823466e+38F;
        float hi = -3.402823466e+38F;
        for (int col = 0; col < cols; ++col) {
            const float x = tile[row * cols + col] / (best_col[col] * best_row[row]);
            lo = fminf(lo, x);
            hi = fmaxf(hi, x);
        }
        const int qmax = (1 << bits) - 1;
        const float scale = fmaxf((hi - lo) / qmax, 1e-10f);
        uint8_t * row_payload = record + row * row_bytes;
        for (int i = 0; i < row_bytes; ++i) {
            row_payload[i] = 0;
        }
        for (int col = 0; col < cols; ++col) {
            const float x = tile[row * cols + col] / (best_col[col] * best_row[row]);
            const uint8_t q = (uint8_t) fminf(fmaxf(roundf((x - lo) / scale), 0.0f), (float) qmax);
            const int bit_offset = col * bits;
            for (int bit = 0; bit < bits; ++bit) {
                const int dst_bit = bit_offset + bit;
                row_payload[dst_bit / 8] |= ((q >> bit) & 1u) << (dst_bit % 8);
            }
        }
        scale_axis[row] = __float2half_rn(best_row[row] * scale);
        zp_axis[row] = __float2half_rn(best_row[row] * lo);
    }
    if (threadIdx.x < cols) {
        other_axis[threadIdx.x] = __float2half_rn(best_col[threadIdx.x]);
    }
    __syncthreads();
}

static __global__ void kvarn_d64_store_kernel(
        const float * current,
        const int64_t * indices,
        half * stage,
        uint8_t * records,
        int n_heads,
        int n_tokens,
        int n_stream,
        int groups_per_stream,
        int record_bytes,
        int bits,
        int iterations,
        bool value,
        bool swa,
        int stage_groups,
        int tail_groups,
        bool eager_records,
        const int * skip_if_workspace_valid = nullptr) {
    extern __shared__ float shared[];
    const int head = blockIdx.x;
    if (skip_if_workspace_valid != nullptr && skip_if_workspace_valid[0] != 0) {
        return;
    }
    float * row = shared;
    for (int token = 0; token < n_tokens; ++token) {
        const int64_t encoded = indices[token];
        const uint64_t payload = kvarn_index_payload(encoded);
        const uint32_t packed_slot = uint32_t(payload >> 32u);
        const int assigned_slot = swa || packed_slot == 0 ? -1 : int(packed_slot - 1u);
        const int64_t idx = int64_t(uint32_t(payload));
        const int group_global = int(idx / KVAR_N_DIM);
        const int pos = int(idx % KVAR_N_DIM);
        const int stream = swa ? kvarn_swa_stream(encoded) : group_global / groups_per_stream;
        const int group = swa ? group_global : group_global - stream * groups_per_stream;
        const int stage_base = stream * KVAR_N_DIM * stage_groups;

        if (!eager_records && pos == 0 && group >= tail_groups) {
            const int flush_group = group - tail_groups;
            const int flush_ring = swa ? flush_group % groups_per_stream : flush_group;
            const int flush_record_group = stream * groups_per_stream + flush_ring;
            uint8_t * record = records + ((int64_t) flush_record_group * n_heads + head) * record_bytes;
            kvarn_d64_quantize_stage(stage, record, n_heads, head, stage_base, flush_group,
                bits, iterations, value, swa, stage_groups, tail_groups, shared);
        }

        if (threadIdx.x < 64) {
            row[threadIdx.x] = current[((int64_t) token * n_heads + head) * 64 + threadIdx.x];
        }
        kvarn_wht_64_lane(row, threadIdx.x);
        const int stage_slot = assigned_slot >= 0 ? assigned_slot :
            (swa ? group % stage_groups : group % tail_groups);
        const int stage_pos = stage_base + stage_slot * KVAR_N_DIM + pos;
        if (threadIdx.x < 64) {
            stage[((int64_t) stage_pos * n_heads + head) * 64 + threadIdx.x] =
                __float2half_rn(row[threadIdx.x]);
        }
        __syncthreads();

        if (eager_records && pos == KVAR_N_DIM - 1) {
            const int record_ring = swa ? group % groups_per_stream : group;
            const int record_group = stream * groups_per_stream + record_ring;
            uint8_t * record = records + ((int64_t) record_group * n_heads + head) * record_bytes;
            kvarn_d64_quantize_stage(stage, record, n_heads, head, stage_base, group,
                bits, iterations, value, swa, stage_groups, tail_groups, shared, stage_slot);
        }
    }
}

static __global__ void kvarn_d64_store_workspace_stage_kernel(
        const float * current,
        half * workspace,
        int n_heads,
        int n_tokens) {
    const int head = (int) blockIdx.x;
    const int token_lane = (int) threadIdx.x / 64;
    const int dim = (int) threadIdx.x % 64;
    const int token = (int) blockIdx.y * KVAR_N_STAGE_CHUNK + token_lane;
    __shared__ float values[KVAR_N_STAGE_CHUNK * 64];
    float * row = values + token_lane * 64;
    row[dim] = token < n_tokens ?
        current[((int64_t) token * n_heads + head) * 64 + dim] : 0.0f;
    kvarn_wht_64_lane(row, dim);
    if (token < n_tokens) {
        workspace[((int64_t) token * n_heads + head) * 64 + dim] =
            __float2half_rn(row[dim]);
    }
}

static __global__ void kvarn_d64_store_workspace_flush_kernel(
        const int64_t * indices,
        const half * stage,
        const half * workspace,
        uint8_t * records,
        const int * workspace_valid,
        int n_heads,
        int n_tokens,
        int n_stream,
        int groups_per_stream,
        int record_bytes,
        int tokens_per_stream,
        int flush_candidates,
        int bits,
        int iterations,
        bool value,
        int stage_groups,
        int tail_groups,
        bool swa,
        bool eager_records) {
    extern __shared__ float shared[];
    const int head = (int) blockIdx.x;
    const int active_stream = (int) blockIdx.y / flush_candidates;
    const int candidate = (int) blockIdx.y - active_stream * flush_candidates;
    const int token_base = active_stream * tokens_per_stream;
    if (workspace_valid[0] == 0 || head >= n_heads ||
            token_base >= n_tokens || tokens_per_stream <= 0) {
        return;
    }

    const int64_t first_encoded = indices[token_base];
    const int64_t first_idx = kvarn_index_cell(first_encoded);
    const int first_group_global = (int) (first_idx / KVAR_N_DIM);
    const int stream = swa ? kvarn_swa_stream(first_encoded) :
        first_group_global / groups_per_stream;
    const int first_group = swa ? first_group_global :
        first_group_global - stream * groups_per_stream;
    const int first_pos = (int) (first_idx % KVAR_N_DIM);
    if (stream < 0 || stream >= n_stream || first_group < 0 ||
            (!swa && first_group >= groups_per_stream)) {
        return;
    }

    const int start_local = first_group * KVAR_N_DIM + first_pos;
    const int end_local = start_local + tokens_per_stream;
    const int record_group = eager_records ?
        start_local / KVAR_N_DIM + candidate :
        (start_local + KVAR_N_DIM - 1) / KVAR_N_DIM + candidate - tail_groups;
    if (eager_records) {
        if ((record_group + 1) * KVAR_N_DIM > end_local) {
            return;
        }
    } else {
        const int boundary_group = record_group + tail_groups;
        if (boundary_group * KVAR_N_DIM >= end_local) {
            return;
        }
    }
    if (record_group < 0 || (!swa && record_group >= groups_per_stream)) {
        return;
    }
    if (swa) {
        if (eager_records) {
            if ((record_group + groups_per_stream + 1) * KVAR_N_DIM <= end_local) {
                return;
            }
        } else if ((record_group + groups_per_stream + tail_groups) * KVAR_N_DIM < end_local) {
            return;
        }
    }

    const int flush_start = record_group * KVAR_N_DIM;
    const int stage_base = stream * KVAR_N_DIM * stage_groups;
    int source_stage_slot = swa ? record_group % stage_groups :
        record_group % tail_groups;
    const int source_group = eager_records ? record_group : record_group + tail_groups;
    const int source_start = source_group * KVAR_N_DIM;
    const int source_token = source_start > start_local ? source_start - start_local : 0;
    if (source_token < tokens_per_stream) {
        const int64_t source_encoded = indices[token_base + source_token];
        const int source_group_global = stream * groups_per_stream + source_group;
        if (kvarn_index_cell(source_encoded) / KVAR_N_DIM == source_group_global) {
            const int assigned_slot = kvarn_index_stage_slot(source_encoded);
            if (assigned_slot >= 0) {
                source_stage_slot = assigned_slot;
            }
        }
    }

    const int rows = value ? KVAR_N_DIM : 64;
    const int cols = value ? 64 : KVAR_N_DIM;
    for (int i = (int) threadIdx.x; i < rows * cols; i += (int) blockDim.x) {
        const int row = i / cols;
        const int col = i - row * cols;
        const int token = value ? row : col;
        const int dim = value ? col : row;
        const int local_pos = flush_start + token;
        if (local_pos >= start_local && local_pos < end_local) {
            const int src_token = token_base + local_pos - start_local;
            shared[i] = __half2float(workspace[
                ((int64_t) src_token * n_heads + head) * 64 + dim]);
        } else {
            const int stage_pos = stage_base + source_stage_slot * KVAR_N_DIM + token;
            shared[i] = __half2float(stage[
                ((int64_t) stage_pos * n_heads + head) * 64 + dim]);
        }
    }
    __syncthreads();

    const int record_ring = swa ? record_group % groups_per_stream : record_group;
    const int record_index = stream * groups_per_stream + record_ring;
    uint8_t * record = records + ((int64_t) record_index * n_heads + head) * record_bytes;
    kvarn_d64_quantize_stage(stage, record, n_heads, head, stage_base, record_group,
        bits, iterations, value, swa, stage_groups, tail_groups, shared,
        source_stage_slot, true);
}

static __global__ void kvarn_d64_store_workspace_commit_kernel(
        const int64_t * indices,
        const half * workspace,
        half * stage,
        const int * workspace_valid,
        int n_heads,
        int n_tokens,
        int n_stream,
        int groups_per_stream,
        int tokens_per_stream,
        int stage_groups,
        int tail_groups,
        bool swa) {
    const int head = (int) blockIdx.x;
    const int active_stream = (int) blockIdx.y / stage_groups;
    const int wanted_slot = (int) blockIdx.y - active_stream * stage_groups;
    const int wanted_pos = (int) threadIdx.x;
    const int token_base = active_stream * tokens_per_stream;
    if (workspace_valid[0] == 0 || head >= n_heads || wanted_pos >= KVAR_N_DIM ||
            token_base >= n_tokens || tokens_per_stream <= 0) {
        return;
    }

    int selected_token = -1;
    int selected_stream = -1;
    const int first_pos = (int) (kvarn_index_cell(indices[token_base]) % KVAR_N_DIM);
    const int first_match = (wanted_pos - first_pos + KVAR_N_DIM) % KVAR_N_DIM;
    int last_match = first_match;
    if (last_match < tokens_per_stream) {
        last_match += ((tokens_per_stream - 1 - last_match) / KVAR_N_DIM) * KVAR_N_DIM;
    }
    for (int t = last_match; t >= 0 && t < tokens_per_stream; t -= KVAR_N_DIM) {
        const int64_t encoded = indices[token_base + t];
        const int64_t idx = kvarn_index_cell(encoded);
        if (idx % KVAR_N_DIM != wanted_pos) {
            continue;
        }
        const int group_global = (int) (idx / KVAR_N_DIM);
        const int stream = swa ? kvarn_swa_stream(encoded) : group_global / groups_per_stream;
        const int group = swa ? group_global : group_global - stream * groups_per_stream;
        if (stream < 0 || stream >= n_stream || group < 0 ||
                (!swa && group >= groups_per_stream)) {
            continue;
        }
        const int assigned_slot = kvarn_index_stage_slot(encoded);
        const int slot = assigned_slot >= 0 ? assigned_slot :
            (swa ? group % stage_groups :
             group % tail_groups);
        if (slot == wanted_slot) {
            selected_token = token_base + t;
            selected_stream = stream;
            break;
        }
    }
    if (selected_token < 0) {
        return;
    }

    const int stage_base = selected_stream * KVAR_N_DIM * stage_groups;
    const int stage_pos = stage_base + wanted_slot * KVAR_N_DIM + wanted_pos;
    for (int dim = 0; dim < 64; ++dim) {
        stage[((int64_t) stage_pos * n_heads + head) * 64 + dim] =
            workspace[((int64_t) selected_token * n_heads + head) * 64 + dim];
    }
}

// Split stores round the current rows exactly as the persistent ring does.
static __device__ __forceinline__ half kvarn_ring_encode(float x, bool bf16) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (bf16) {
        return __ushort_as_half(__bfloat16_as_ushort(__float2bfloat16_rn(x)));
    }
#else
    GGML_UNUSED(bf16);
#endif
    return __float2half_rn(x);
}

static __device__ __forceinline__ float kvarn_ring_decode(half x, bool bf16) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (bf16) {
        return __uint_as_float(uint32_t(__half_as_ushort(x)) << 16);
    }
#else
    GGML_UNUSED(bf16);
#endif
    return __half2float(x);
}

struct kvarn_split_input {
    const char * data;
    bool narrow;

    __device__ void advance(int64_t rows) {
        data += rows*(narrow ? sizeof(half) : sizeof(float));
    }

    __device__ half read(int64_t i, bool bf16) const {
        return narrow ? reinterpret_cast<const half *>(data)[i] :
                kvarn_ring_encode(reinterpret_cast<const float *>(data)[i], bf16);
    }
};

static kvarn_split_input kvarn_split_current(const ggml_tensor * current) {
    return { (const char *) current->data, current->type != GGML_TYPE_F32 };
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template<int N>
static __device__ __forceinline__ void kvarn_shared_wht(float (&x)[N]);
#endif

// Each shared tile owns one output slice. The cross-slice transform reads
// the complete logical head before selecting that slice.
static __global__ void kvarn_split_store(
        kvarn_split_input current, const int64_t * indices, half * stage, uint8_t * records,
        half * scratch, int heads, int slices, int dim, int count, int depth,
        int bytes, int bits, int iterations, bool value, bool retain, int groups, bool mapped, bool swa, bool bf16,
        bool shared_tile) {
    extern __shared__ float shared[];
    const int d = threadIdx.x;
    const bool slice_tile = shared_tile && !retain;
    const int slice = slice_tile ? blockIdx.x%slices : 0;
    const int h = slice_tile ? blockIdx.x-slice : blockIdx.x*slices;
    const int stride = heads*dim;
    indices += blockIdx.z*count;
    current.advance(int64_t(blockIdx.z)*count*stride);
    const int stream = swa ? int(uint64_t(indices[0]) >> 32) : uint32_t(indices[0])/128/groups;
    const int base = swa ? 0 : stream*groups*128;
    const int first = uint32_t(indices[0]) - base;
    stage += int64_t(stream)*depth*128*stride;
    records += int64_t(stream)*groups*heads*bytes;
    if (!retain && !shared_tile) {
        scratch += (int64_t(blockIdx.z)*gridDim.y + blockIdx.y)*128*stride;
    }
    if (retain) {
        const int t = blockIdx.y;
        int row = (first + t)%(depth*128);
        if (mapped) {
            row = kvarn_index_stage_slot(indices[t])*128 + uint32_t(indices[t])%128;
            for (int j = t + 1; j < count; ++j) {
                if (kvarn_index_stage_slot(indices[j])*128 + uint32_t(indices[j])%128 == row) {
                    return;
                }
            }
        }
        if (d < dim && (mapped || t + depth*128 >= count)) {
            for (int a = 0; a < slices; ++a) {
                const int col = (h + a)*dim + d;
                stage[int64_t(row)*stride + col] =
                        current.read(int64_t(t)*stride + col, bf16);
            }
        }
        return;
    }
    __shared__ int sources[128];
    for (int close = mapped ? 0 : 127 - first%128 + 128*int(blockIdx.y); close < count; close += mapped ? 1 : 128*int(gridDim.y)) {
        const int cell = uint32_t(indices[close]) - base;
        if (cell%128 != 127) {
            continue;
        }
        const int g = cell/128;
        const int slot = mapped ? kvarn_index_stage_slot(indices[close]) : g%depth;
        if (mapped) {
            sources[d] = -1;
            for (int j = close; j >= 0; --j) {
                if (uint32_t(indices[j]) == g*128 + d) {
                    sources[d] = j;
                    break;
                }
            }
            __syncthreads();
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (dim == 128) {
            // Four independent rows per CTA, with all butterflies in registers.
            for (int r = d/32; r < 128; r += 4) {
                const int t = mapped ? sources[r] : g*128 + r - first;
                float x[4][4];
#pragma unroll
                for (int a = 0; a < 4; ++a) {
                    if (a >= slices) {
                        break;
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int col = (h+a)*128 + i*32 + d%32;
                        x[a][i] = kvarn_ring_decode(t < 0 ? stage[int64_t(slot*128+r)*stride + col] :
                                current.read(int64_t(t)*stride + col, bf16), bf16);
                    }
                    kvarn_shared_wht(x[a]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float values[4] = {};
#pragma unroll
                    for (int a = 0; a < 4; ++a) {
                        values[a] = a < slices ? x[a][i] : 0;
                    }
                    kvarn_wht_cross_slices(values, slices);
                    const int channel = i*32 + d%32;
                    if (slice_tile) {
                        const int row = value ? r : channel;
                        const int col = value ? channel : r;
                        const int pitch = slices == 1 ? KVAR_N_TILE_STRIDE : KVAR_N_SPLIT_STRIDE;
                        reinterpret_cast<half *>(shared)[row*pitch + col] = __float2half_rn(values[slice]);
                    } else {
                        for (int a = 0; a < slices; ++a) {
                            scratch[r*stride + (h+a)*128 + channel] = __float2half_rn(values[a]);
                        }
                    }
                }
            }
        } else
#endif
        for (int r = 0; r < 128; ++r) {
            const int t = mapped ? sources[r] : g*128 + r - first;
            float values[4] = {};
            for (int a = 0; a < slices; ++a) {
                const int col = (h + a)*dim + d;
                if (d < dim) {
                    shared[d] = kvarn_ring_decode(t < 0 ? stage[int64_t(slot*128 + r)*stride + col] :
                            current.read(int64_t(t)*stride + col, bf16), bf16);
                }
                if (dim == 64) {
                    kvarn_wht_64_lane(shared, d);
                } else {
                    kvarn_wht_128(shared);
                }
                if (d < dim) {
                    values[a] = shared[d];
                }
                __syncthreads();
            }
            kvarn_wht_cross_slices(values, slices);
            if (d < dim) {
                for (int a = 0; a < slices; ++a) {
                    scratch[r*stride + (h + a)*dim + d] = __float2half_rn(values[a]);
                }
            }
        }
        __syncthreads();
        if (slice_tile) {
            uint8_t * record = records + (int64_t(g%groups)*heads + h + slice)*bytes;
            if (slices == 1) {
                kvarn_quantize_tile(record, bits, iterations, shared);
            } else {
                half * tile = reinterpret_cast<half *>(shared);
                kvarn_quantize_stage_lowshmem(tile, record, 0, 0, 0, 0, bits, iterations,
                        value, false, 1, 1, reinterpret_cast<float *>(tile + KVAR_N_TILE_STORAGE));
            }
            __syncthreads();
            continue;
        }
        for (int a = 0; a < slices; ++a) {
            uint8_t * record = records + (int64_t(g%groups)*heads + h + a)*bytes;
            if (dim == 64) {
                kvarn_d64_quantize_stage(scratch, record, heads, h + a, 0, 0, bits, iterations,
                        value, false, 1, 1, shared);
            } else {
                kvarn_quantize_stage_lowshmem(scratch, record, heads, h + a, 0, 0, bits, iterations,
                        value, false, 1, 1, shared);
            }
            __syncthreads();
        }
    }
}

void ggml_cuda_op_kvarn_store(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * current = dst->src[0];
    const ggml_tensor * indices = dst->src[1];
    ggml_tensor * stage = dst->src[2];
    ggml_tensor * records = dst->src[3];
    GGML_ASSERT(ggml_is_contiguous(current));
    GGML_ASSERT(ggml_is_contiguous(indices));
    GGML_ASSERT(ggml_is_contiguous(stage));
    GGML_ASSERT(ggml_is_contiguous(records));

    const int bits = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_BITS);
    const int iterations = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_ITERS);
    const bool value = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_STORE_VALUE) != 0;
    const int tokens_per_stream_hint = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_TOKENS_PER_STREAM);
    const bool swa = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_STORE_SWA) != 0;
    const int head_slices_param = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_HEAD_SLICES);
    const int head_slices = head_slices_param > 0 ? head_slices_param : 1;
    const int stage_groups = kvarn_resolve_stage_groups(dst);
    const int tail_groups = kvarn_resolve_tail_groups(dst, stage_groups);
    const bool eager_records = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_EAGER_RECORDS) != 0;
    GGML_ASSERT(ggml_cuda_kvarn_valid_bits(bits));
    GGML_ASSERT(head_slices == 1 || head_slices == 2 || head_slices == 4);
    const int record_dim = int(stage->ne[0]);
    GGML_ASSERT(record_dim == 64 || record_dim == KVAR_N_DIM);
    GGML_ASSERT(current->ne[0] == record_dim);
    GGML_ASSERT((record_dim == 64 && head_slices == 1) || record_dim == KVAR_N_DIM);
    const int record_rows = value ? KVAR_N_DIM : record_dim;
    const int record_cols = value ? record_dim : KVAR_N_DIM;
    const size_t expected_record_bytes = size_t(record_rows * record_cols * bits) / 8 +
        size_t(2 * record_rows + record_cols) * sizeof(half);
    GGML_ASSERT(records->ne[0] == (int64_t) expected_record_bytes);
    GGML_ASSERT((KVAR_N_TILE_VALUES * bits) % 8 == 0);
    GGML_ASSERT((KVAR_N_DIM * bits) % 8 == 0);
    GGML_ASSERT(stage_groups >= 1);
    GGML_ASSERT(tail_groups >= 1 && tail_groups <= stage_groups);
    GGML_ASSERT(stage->ne[2] % (KVAR_N_DIM * stage_groups) == 0);
    const int n_stream = (int) (stage->ne[2] / (KVAR_N_DIM * stage_groups));
    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(records->ne[2] % n_stream == 0);
    const int groups_per_stream = (int) (records->ne[2] / n_stream);
    size_t smpbo = ggml_cuda_info().devices[ctx.device].smpbo;
    if (std::getenv("GGML_KVARN_TEST_FORCE_LOWSHMEM") != nullptr) {
        smpbo = std::min(smpbo, (size_t) KVAR_N_LOWSHMEM_BYTES);
    }
    cudaStream_t stream = ctx.stream();
    // The production sealer uses one lane per 128-element format axis.
    g_kvarn_store_sealer_candidates.fetch_add(1, std::memory_order_relaxed);
    g_kvarn_store_sealer_128.fetch_add(1, std::memory_order_relaxed);
    const int n_heads = (int) current->ne[1];
    GGML_ASSERT(n_heads % head_slices == 0);
    const int n_tokens = (int) current->ne[2];
    if (dst->op_params[11]) {
        GGML_ASSERT(eager_records && n_tokens <= 65535);
        const int count = n_stream == 1 ? n_tokens : dst->op_params[15];
        GGML_ASSERT(count > 0 && n_tokens%count == 0);
        const int active = n_tokens/count;
        const bool retain = dst->op_params[11] == 2;
        // Concurrent seals need distinct record slots and scratch. Mapped
        // writes can revisit a group, so retain their original order.
        int seals = 1;
        bool shared_tile = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        shared_tile = record_dim == 128 && smpbo >= KVAR_N_SHARED_BYTES;
        if (!retain && !dst->op_params[14] && count <= groups_per_stream*128) {
            seals = (count+127)/128;
            if (!shared_tile) {
                seals = std::min(8, seals);
            }
        }
#endif
        ggml_cuda_pool_alloc<half> scratch(ctx.pool(), retain || shared_tile ? 1 : 128ull*n_heads*record_dim*active*seals);
        const int smem = record_dim == 64 ? KVAR_N_D64_SHARED_BYTES :
                shared_tile ? KVAR_N_SHARED_BYTES : KVAR_N_LOWSHMEM_BYTES;
        kvarn_split_store<<<dim3(shared_tile && !retain ? n_heads : n_heads/head_slices, retain ? count : seals, active), 128, retain ? 0 : smem, stream>>>(
                kvarn_split_current(current), (const int64_t *) indices->data, (half *) stage->data,
                (uint8_t *) records->data, scratch.get(), n_heads, head_slices, record_dim, count,
                stage_groups, int(records->ne[0]), bits, iterations, value, retain, groups_per_stream,
                dst->op_params[14] != 0, swa, stage->type == GGML_TYPE_BF16, shared_tile);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const size_t staged_bytes = (size_t) current->ne[0] * (size_t) current->ne[1] * (size_t) current->ne[2] * sizeof(half);

    if (record_dim == 64) {
        const bool d64_hint_well_formed =
            tokens_per_stream_hint > 0 &&
            tokens_per_stream_hint <= n_tokens &&
            n_tokens % tokens_per_stream_hint == 0;
        const int d64_active_streams = d64_hint_well_formed ?
            n_tokens / tokens_per_stream_hint : 0;
        const bool d64_workspace_hint =
            d64_hint_well_formed &&
            tokens_per_stream_hint >= 3 * KVAR_N_DIM &&
            (!swa || (n_stream == 1 &&
                tokens_per_stream_hint <= groups_per_stream * KVAR_N_DIM));
        const int d64_flush_candidates = d64_workspace_hint ?
            (tokens_per_stream_hint + KVAR_N_DIM - 1) / KVAR_N_DIM + stage_groups : 0;
        const bool d64_use_workspace =
            smpbo >= KVAR_N_D64_SHARED_BYTES &&
            d64_workspace_hint &&
            d64_active_streams > 0 &&
            d64_active_streams <= n_stream &&
            n_tokens <= 65535 &&
            d64_active_streams * d64_flush_candidates <= 65535;
        auto prof = kvarn_prof_begin(ctx, stream, kvarn_prof_kind::STORE_HI,
            value, bits, n_tokens, staged_bytes);
        if (d64_use_workspace) {
            ggml_cuda_pool_alloc<half> workspace(
                ctx.pool(), (size_t) n_tokens * n_heads * 64);
            ggml_cuda_pool_alloc<int> workspace_valid(ctx.pool(), 1);
            kvarn_store_workspace_validate_kernel<<<1, 256, 0, stream>>>(
                (const int64_t *) indices->data,
                n_tokens,
                n_stream,
                groups_per_stream,
                tokens_per_stream_hint,
                d64_active_streams,
                swa,
                eager_records,
                false,
                workspace_valid.get());
            const dim3 stage_blocks(
                n_heads,
                (n_tokens + KVAR_N_STAGE_CHUNK - 1) / KVAR_N_STAGE_CHUNK,
                1);
            kvarn_d64_store_workspace_stage_kernel
                <<<stage_blocks, KVAR_N_STAGE_CHUNK * 64, 0, stream>>>(
                    (const float *) current->data,
                    workspace.get(),
                    n_heads,
                    n_tokens);
            const dim3 flush_blocks(
                n_heads, d64_active_streams * d64_flush_candidates, 1);
            kvarn_d64_store_workspace_flush_kernel
                <<<flush_blocks, 128, KVAR_N_D64_SHARED_BYTES, stream>>>(
                    (const int64_t *) indices->data,
                    (const half *) stage->data,
                    workspace.get(),
                    (uint8_t *) records->data,
                    workspace_valid.get(),
                    n_heads,
                    n_tokens,
                    n_stream,
                    groups_per_stream,
                    (int) records->ne[0],
                    tokens_per_stream_hint,
                    d64_flush_candidates,
                    bits,
                    iterations,
                    value,
                    stage_groups,
                    tail_groups,
                    swa,
                    eager_records);
            const dim3 commit_blocks(
                n_heads,
                d64_active_streams * stage_groups,
                1);
            kvarn_d64_store_workspace_commit_kernel
                <<<commit_blocks, KVAR_N_DIM, 0, stream>>>(
                    (const int64_t *) indices->data,
                    workspace.get(),
                    (half *) stage->data,
                    workspace_valid.get(),
                    n_heads,
                    n_tokens,
                    n_stream,
                    groups_per_stream,
                    tokens_per_stream_hint,
                    stage_groups,
                    tail_groups,
                    swa);
            kvarn_d64_store_kernel<<<n_heads, 128, KVAR_N_D64_SHARED_BYTES, stream>>>(
                (const float *) current->data,
                (const int64_t *) indices->data,
                (half *) stage->data,
                (uint8_t *) records->data,
                n_heads,
                n_tokens,
                n_stream,
                groups_per_stream,
                (int) records->ne[0],
                bits,
                iterations,
                value,
                swa,
                stage_groups,
                tail_groups,
                eager_records,
                workspace_valid.get());
        } else {
            kvarn_d64_store_kernel<<<n_heads, 128, KVAR_N_D64_SHARED_BYTES, stream>>>(
                (const float *) current->data,
                (const int64_t *) indices->data,
                (half *) stage->data,
                (uint8_t *) records->data,
                n_heads,
                n_tokens,
                n_stream,
                groups_per_stream,
                (int) records->ne[0],
                bits,
                iterations,
                value,
                swa,
                stage_groups,
                tail_groups,
                eager_records);
        }
        kvarn_prof_end(prof, stream);
        return;
    }

    const bool hint_well_formed =
        tokens_per_stream_hint > 0 &&
        tokens_per_stream_hint <= n_tokens &&
        n_tokens % tokens_per_stream_hint == 0;
    const int active_streams = hint_well_formed ? n_tokens / tokens_per_stream_hint : 0;
    // The direct split is safe for the common ubatch=256 two-group case only
    // when there are at least three transient tail groups. With fewer tail
    // groups, an unaligned 256-token write can span far enough that the
    // pre-stage flush would read a group that belongs to the current write.
    const bool direct_hint =
        hint_well_formed &&
        tokens_per_stream_hint <= 2 * KVAR_N_DIM &&
        tail_groups >= 3;
    // With few heads the monolithic store has too few blocks to stage a
    // full tile efficiently. Keep the direct split where it is already safe.
    const bool small_head_prefill = head_slices == 1 && n_heads <= 8 &&
        tokens_per_stream_hint >= KVAR_N_DIM && (!direct_hint || eager_records);
    const bool workspace_hint =
        hint_well_formed &&
        (tokens_per_stream_hint >= 3 * KVAR_N_DIM || small_head_prefill) &&
        (!swa || (n_stream == 1 && tokens_per_stream_hint <= groups_per_stream * KVAR_N_DIM));
    const int flush_candidates = workspace_hint ? (tokens_per_stream_hint + KVAR_N_DIM - 1) / KVAR_N_DIM + stage_groups : 0;
    const bool grid_fits = n_tokens <= 65535 &&
        int64_t(active_streams) * flush_candidates <= 65535 &&
        int64_t(active_streams) * KVAR_N_DIM * stage_groups <= 65535;
    const bool use_workspace =
        smpbo >= KVAR_N_SHARED_BYTES &&
        workspace_hint &&
        active_streams > 0 &&
        active_streams <= n_stream &&
        grid_fits;
    const bool use_direct =
        smpbo >= KVAR_N_SHARED_BYTES &&
        head_slices == 1 &&
        direct_hint &&
        active_streams > 0 &&
        active_streams <= n_stream &&
        n_tokens <= 65535 &&
        !eager_records;
    if (head_slices > 1 && use_workspace) {
        g_kvarn_store_headwide_workspace.fetch_add(1, std::memory_order_relaxed);
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipFuncSetAttribute(
            reinterpret_cast<const void *>(&kvarn_store_workspace_flush_kernel),
            hipFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
        CUDA_CHECK(hipFuncSetAttribute(
            reinterpret_cast<const void *>(&kvarn_store_kernel_headwide),
            hipFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
#elif !defined(GGML_USE_MUSA)
        CUDA_CHECK(cudaFuncSetAttribute(
            kvarn_store_workspace_flush_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
        CUDA_CHECK(cudaFuncSetAttribute(
            kvarn_store_kernel_headwide,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
#endif
        ggml_cuda_pool_alloc<half> workspace(ctx.pool(), (size_t) n_tokens * (size_t) n_heads * KVAR_N_DIM);
        ggml_cuda_pool_alloc<int> workspace_valid(ctx.pool(), 1);
        auto prof = kvarn_prof_begin(ctx, stream, kvarn_prof_kind::STORE_HI, value, bits, n_tokens, staged_bytes);
        kvarn_store_workspace_validate_kernel<<<1, 256, 0, stream>>>(
            (const int64_t *) indices->data,
            n_tokens,
            n_stream,
            groups_per_stream,
            tokens_per_stream_hint,
            active_streams,
            swa,
            eager_records,
            true,
            workspace_valid.get());
        dim3 blocks_stage(n_heads / head_slices, (n_tokens + KVAR_N_STAGE_CHUNK - 1) / KVAR_N_STAGE_CHUNK, 1);
        switch (head_slices) {
            case 2:
                kvarn_store_workspace_stage_headwide_kernel<2><<<blocks_stage, KVAR_N_DIM * KVAR_N_STAGE_CHUNK, 0, stream>>>(
                    (const float *) current->data,
                    workspace.get(),
                    n_heads,
                    n_tokens,
                    value);
                break;
            case 4:
                kvarn_store_workspace_stage_headwide_kernel<4><<<blocks_stage, KVAR_N_DIM * KVAR_N_STAGE_CHUNK, 0, stream>>>(
                    (const float *) current->data,
                    workspace.get(),
                    n_heads,
                    n_tokens,
                    value);
                break;
            default:
                GGML_ABORT("unsupported KVarN head_slices");
        }
        dim3 blocks_flush(n_heads, active_streams * flush_candidates, 1);
        kvarn_store_workspace_flush_kernel<<<blocks_flush, 4 * KVAR_N_DIM, KVAR_N_SHARED_BYTES, stream>>>(
            (const int64_t *) indices->data,
            (const half *) stage->data,
            workspace.get(),
            (uint8_t *) records->data,
            workspace_valid.get(),
            n_heads,
            n_tokens,
            n_stream,
            groups_per_stream,
            (int) records->ne[0],
            tokens_per_stream_hint,
            flush_candidates,
            bits,
            iterations,
            value,
            stage_groups,
            tail_groups,
            swa,
            eager_records);
        dim3 blocks_commit(n_heads, active_streams * KVAR_N_DIM * stage_groups, 1);
        kvarn_store_workspace_commit_kernel<<<blocks_commit, KVAR_N_DIM, 0, stream>>>(
            (const int64_t *) indices->data,
            workspace.get(),
            (half *) stage->data,
            workspace_valid.get(),
            n_heads,
            n_tokens,
            n_stream,
            groups_per_stream,
            tokens_per_stream_hint,
            stage_groups,
            tail_groups,
            swa);
        kvarn_store_kernel_headwide<<<n_heads / head_slices, KVAR_N_DIM, KVAR_N_SHARED_BYTES, stream>>>(
            (const float *) current->data,
            (const int64_t *) indices->data,
            (half *) stage->data,
            (uint8_t *) records->data,
            n_heads,
            n_tokens,
            n_stream,
            groups_per_stream,
            (int) records->ne[0],
            bits,
            iterations,
            value,
            swa,
            stage_groups,
            tail_groups,
            head_slices,
            eager_records,
            workspace_valid.get());
        kvarn_prof_end(prof, stream);
        return;
    }
    if (head_slices > 1 && smpbo >= KVAR_N_SHARED_BYTES) {
        g_kvarn_store_headwide_monolithic.fetch_add(1, std::memory_order_relaxed);
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipFuncSetAttribute(
            reinterpret_cast<const void *>(&kvarn_store_kernel_headwide),
            hipFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
#elif !defined(GGML_USE_MUSA)
        CUDA_CHECK(cudaFuncSetAttribute(
            kvarn_store_kernel_headwide,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
#endif
        auto prof = kvarn_prof_begin(ctx, stream, kvarn_prof_kind::STORE_HI, value, bits, (int) current->ne[2], staged_bytes);
        const bool parallel_decode = tokens_per_stream_hint == 1 && n_tokens > 1 &&
            n_tokens <= n_stream && n_tokens <= 65535;
        const dim3 blocks(n_heads / head_slices, parallel_decode ? n_tokens : 1, 1);
        kvarn_store_kernel_headwide<<<blocks, KVAR_N_DIM, KVAR_N_SHARED_BYTES, stream>>>(
            (const float *) current->data,
            (const int64_t *) indices->data,
            (half *) stage->data,
            (uint8_t *) records->data,
            n_heads,
            n_tokens,
            n_stream,
            groups_per_stream,
            (int) records->ne[0],
            bits,
            iterations,
            value,
            swa,
            stage_groups,
            tail_groups,
            head_slices,
            eager_records,
            nullptr,
            parallel_decode);
        kvarn_prof_end(prof, stream);
        return;
    }

    if (use_workspace) {
        g_kvarn_store_single_slice_workspace.fetch_add(1, std::memory_order_relaxed);
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipFuncSetAttribute(
            reinterpret_cast<const void *>(&kvarn_store_workspace_flush_kernel),
            hipFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
        CUDA_CHECK(hipFuncSetAttribute(
            reinterpret_cast<const void *>(&kvarn_store_kernel_hishmem),
            hipFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
#elif !defined(GGML_USE_MUSA)
        CUDA_CHECK(cudaFuncSetAttribute(
            kvarn_store_workspace_flush_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
        CUDA_CHECK(cudaFuncSetAttribute(
            kvarn_store_kernel_hishmem,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
#endif
        ggml_cuda_pool_alloc<half> workspace(ctx.pool(), (size_t) n_tokens * (size_t) n_heads * KVAR_N_DIM);
        ggml_cuda_pool_alloc<int> workspace_valid(ctx.pool(), 1);
        auto prof = kvarn_prof_begin(ctx, stream, kvarn_prof_kind::STORE_HI, value, bits, n_tokens, staged_bytes);
        kvarn_store_workspace_validate_kernel<<<1, 256, 0, stream>>>(
            (const int64_t *) indices->data,
            n_tokens,
            n_stream,
            groups_per_stream,
            tokens_per_stream_hint,
            active_streams,
            swa,
            eager_records,
            true,
            workspace_valid.get());
        dim3 blocks_stage(n_heads, (n_tokens + KVAR_N_STAGE_CHUNK - 1) / KVAR_N_STAGE_CHUNK, 1);
        kvarn_store_workspace_stage_kernel<<<blocks_stage, KVAR_N_DIM * KVAR_N_STAGE_CHUNK, 0, stream>>>(
            (const float *) current->data,
            workspace.get(),
            n_heads,
            n_tokens,
            value);
        dim3 blocks_flush(n_heads, active_streams * flush_candidates, 1);
        kvarn_store_workspace_flush_kernel<<<blocks_flush, 4 * KVAR_N_DIM, KVAR_N_SHARED_BYTES, stream>>>(
            (const int64_t *) indices->data,
            (const half *) stage->data,
            workspace.get(),
            (uint8_t *) records->data,
            workspace_valid.get(),
            n_heads,
            n_tokens,
            n_stream,
            groups_per_stream,
            (int) records->ne[0],
            tokens_per_stream_hint,
            flush_candidates,
            bits,
            iterations,
            value,
            stage_groups,
            tail_groups,
            swa,
            eager_records);
        dim3 blocks_commit(n_heads, active_streams * KVAR_N_DIM * stage_groups, 1);
        kvarn_store_workspace_commit_kernel<<<blocks_commit, KVAR_N_DIM, 0, stream>>>(
            (const int64_t *) indices->data,
            workspace.get(),
            (half *) stage->data,
            workspace_valid.get(),
            n_heads,
            n_tokens,
            n_stream,
            groups_per_stream,
            tokens_per_stream_hint,
            stage_groups,
            tail_groups,
            swa);
        kvarn_store_kernel_hishmem<<<n_heads, KVAR_N_DIM, KVAR_N_SHARED_BYTES, stream>>>(
            (const float *) current->data,
            (const int64_t *) indices->data,
            (half *) stage->data,
            (uint8_t *) records->data,
            n_heads,
            n_tokens,
            n_stream,
            groups_per_stream,
            (int) records->ne[0],
            bits,
            iterations,
            value,
            swa,
            stage_groups,
            tail_groups,
            eager_records,
            workspace_valid.get());
        kvarn_prof_end(prof, stream);
        return;
    }

    if (use_direct) {
        g_kvarn_store_direct_store.fetch_add(1, std::memory_order_relaxed);
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipFuncSetAttribute(
            reinterpret_cast<const void *>(&kvarn_store_direct_flush_kernel),
            hipFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
#elif !defined(GGML_USE_MUSA)
        CUDA_CHECK(cudaFuncSetAttribute(
            kvarn_store_direct_flush_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
#endif
        auto prof = kvarn_prof_begin(ctx, stream, kvarn_prof_kind::STORE_HI, value, bits, n_tokens, staged_bytes);
        dim3 blocks_flush(n_heads, n_tokens, 1);
        kvarn_store_direct_flush_kernel<<<blocks_flush, KVAR_N_DIM, KVAR_N_SHARED_BYTES, stream>>>(
            (const int64_t *) indices->data,
            (const half *) stage->data,
            (uint8_t *) records->data,
            n_heads,
            n_tokens,
            n_stream,
            groups_per_stream,
            (int) records->ne[0],
            bits,
            iterations,
            value,
            swa,
            stage_groups,
            tail_groups);
        dim3 blocks_stage(n_heads, (n_tokens + KVAR_N_STAGE_CHUNK - 1) / KVAR_N_STAGE_CHUNK, 1);
        kvarn_store_direct_stage_kernel<<<blocks_stage, KVAR_N_DIM * KVAR_N_STAGE_CHUNK, 0, stream>>>(
            (const float *) current->data,
            (const int64_t *) indices->data,
            (half *) stage->data,
            n_heads,
            n_tokens,
            n_stream,
            groups_per_stream,
            stage_groups,
            tail_groups,
            value,
            swa);
        kvarn_prof_end(prof, stream);
        return;
    }

    if (smpbo >= KVAR_N_SHARED_BYTES) {
        g_kvarn_store_high_shared_fallback.fetch_add(1, std::memory_order_relaxed);
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipFuncSetAttribute(
            reinterpret_cast<const void *>(&kvarn_store_kernel_hishmem),
            hipFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
#elif !defined(GGML_USE_MUSA)
        CUDA_CHECK(cudaFuncSetAttribute(
            kvarn_store_kernel_hishmem,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            KVAR_N_SHARED_BYTES));
#endif
        // CUDA graph caveat: these host-side event records do not run for graph replays.
        // Use GGML_CUDA_DISABLE_GRAPHS=1 on profiling legs when every launch must be counted.
        auto prof = kvarn_prof_begin(ctx, stream, kvarn_prof_kind::STORE_HI, value, bits, (int) current->ne[2], staged_bytes);
        kvarn_store_kernel_hishmem<<<n_heads, KVAR_N_DIM, KVAR_N_SHARED_BYTES, stream>>>(
            (const float *) current->data,
            (const int64_t *) indices->data,
            (half *) stage->data,
            (uint8_t *) records->data,
            n_heads,
            n_tokens,
            n_stream,
            groups_per_stream,
            (int) records->ne[0],
            bits,
            iterations,
            value,
            swa,
            stage_groups,
            tail_groups,
            eager_records,
            nullptr);
        kvarn_prof_end(prof, stream);
    } else {
        g_kvarn_store_low_shared_store.fetch_add(1, std::memory_order_relaxed);
        GGML_ASSERT(smpbo >= KVAR_N_LOWSHMEM_BYTES);
        auto prof = kvarn_prof_begin(ctx, stream, kvarn_prof_kind::STORE_LOW, value, bits, (int) current->ne[2], staged_bytes);
        kvarn_store_kernel_lowshmem<<<n_heads / head_slices, KVAR_N_DIM, KVAR_N_LOWSHMEM_BYTES, stream>>>(
            (const float *) current->data,
            (const int64_t *) indices->data,
            (half *) stage->data,
            (uint8_t *) records->data,
            n_heads,
            n_tokens,
            n_stream,
            groups_per_stream,
            (int) records->ne[0],
            bits,
            iterations,
            value,
            swa,
            stage_groups,
            tail_groups,
            head_slices,
            eager_records);
        kvarn_prof_end(prof, stream);
    }
}

static __global__ void kvarn_materialize_live_kernel(
        const int64_t * indices,
        int n_indices,
        int64_t * live,
        int stream_start,
        int n_stream,
        int groups_per_stream,
        bool swa,
        bool read_indirect) {
    const int out_stream = blockIdx.x;
    if (out_stream >= n_stream) {
        return;
    }
    __shared__ int64_t maxima[256];
    const int tid = (int) threadIdx.x;
    const int stream = stream_start + out_stream;
    int64_t local_max = 0;
    for (int i = tid; i < n_indices; i += (int) blockDim.x) {
        const int64_t encoded = indices[i];
        if (encoded == -1) {
            continue;
        }
        bool explicitly_staged;
        const int64_t idx = kvarn_read_cell(encoded, read_indirect, swa, explicitly_staged);
        const int64_t group_global = idx / KVAR_N_DIM;
        const int idx_stream = swa ? kvarn_swa_stream(encoded) :
            int(group_global / groups_per_stream);
        if (idx_stream != stream) {
            continue;
        }
        const int64_t group = swa ? group_global :
            group_global - int64_t(stream) * groups_per_stream;
        local_max = max(local_max, group * KVAR_N_DIM + idx % KVAR_N_DIM);
    }
    maxima[tid] = local_max;
    __syncthreads();
    for (int stride = (int) blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            maxima[tid] = max(maxima[tid], maxima[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        live[2*out_stream + 0] = maxima[0] / KVAR_N_DIM;
        live[2*out_stream + 1] = maxima[0] % KVAR_N_DIM;
    }
}

template<int RECORD_DIM>
static __device__ __forceinline__ float kvarn_materialize_record_value(
        const uint8_t * record, int bits, bool value, int token, int dim) {
    const int rows = value ? KVAR_N_DIM : RECORD_DIM;
    const int cols = value ? RECORD_DIM : KVAR_N_DIM;
    const int payload_bytes = RECORD_DIM * KVAR_N_DIM * bits / 8;
    const int row = value ? token : dim;
    const int col = value ? dim : token;
    const size_t bit_offset = size_t(row * cols + col) * size_t(bits);
    const size_t byte_offset = bit_offset >> 3;
    const int shift = int(bit_offset & 7);
    uint16_t packed = record[byte_offset];
    if (shift + bits > 8) {
        packed |= uint16_t(record[byte_offset + 1]) << 8;
    }
    const uint8_t q = uint8_t((packed >> shift) & ((1u << bits) - 1u));
    const half * scale_axis = reinterpret_cast<const half *>(record + payload_bytes);
    const half * zp_axis = scale_axis + rows;
    const half * other_axis = zp_axis + rows;
    return (float(q) * __half2float(scale_axis[row]) + __half2float(zp_axis[row])) *
        __half2float(other_axis[col]);
}

struct kvarn_split_side {
    const uint8_t * records;
    const half * stage;
    kvarn_split_input current;
    int bytes, bits, depth, groups;
    bool bf16;
};

static __device__ float kvarn_split_read(kvarn_split_side side, int heads, int head, int width,
        int p, int first, bool packed, bool value, int64_t source, bool mapped, int d) {
    if (packed) {
        const int slices = (width + 127)/128;
        const auto * record = side.records + ((int64_t((p/128)%side.groups)*heads + head)*slices + d/128)*side.bytes;
        return width == 64 ? kvarn_materialize_record_value<64>(record, side.bits, value, p%128, d) :
                kvarn_materialize_record_value<128>(record, side.bits, value, p%128, d%128);
    }
    const bool old = mapped ? source >= 0 : p < first;
    const int64_t row = mapped ? (old ? source : -1 - source) : old ? p%(side.depth*128) : p - first;
    if (old && row >= side.depth*128) {
        return NAN;
    }
    const int64_t index = (row*heads + head)*width + d;
    return kvarn_ring_decode(old ? side.stage[index] : side.current.read(index, side.bf16), side.bf16);
}

static __device__ float kvarn_split_transform(float * shared, float x) {
    const int d = threadIdx.x;
    shared[d] = x;
    __syncthreads();
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (d < blockDim.x/2) {
            const int i = d + d/stride*stride;
            const float a = shared[i];
            const float b = shared[i + stride];
            shared[i] = a + b;
            shared[i + stride] = a - b;
        }
        __syncthreads();
    }
    const float result = shared[d]*rsqrtf(float(blockDim.x));
    __syncthreads();
    return result;
}

// One reduction and one running maximum for both bases. All threads
// participate in the same butterflies, including on wave64 devices.
static __global__ void kvarn_split_attention(
        const float * q, int64_t qs, int64_t hs, const half * mask, int64_t ms,
        const int64_t * indices, const int64_t * positions, int n_kv, const int32_t * rows, int n_rows,
        bool mapped, kvarn_split_side k, kvarn_split_side v,
        int heads, int tail, bool block, float scale, float softcap, float * out, int stream_start, int64_t q_stride, int64_t m_stride) {
    extern __shared__ float shared[];
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const int width = blockDim.x;
    const int head = h/(gridDim.x/heads);
    // Row-list slices share one cache stream and one contiguous batch of writes.
    const int batch = rows ? 0 : blockIdx.z;
    const int stream = stream_start + batch;
    const int query = rows ? blockIdx.z*gridDim.y + t : t;
    const int count = rows ? gridDim.y*gridDim.z : gridDim.y;
    const int slices = (width + 127)/128;
    indices += batch*gridDim.y;
    q += blockIdx.z*q_stride;
    mask += blockIdx.z*m_stride;
    out += int64_t(blockIdx.z)*gridDim.y*gridDim.x*width;
    k.current.advance(int64_t(batch)*gridDim.y*heads*width);
    v.current.advance(int64_t(batch)*gridDim.y*heads*width);
    k.stage += int64_t(stream)*k.depth*128*heads*width;
    v.stage += int64_t(stream)*v.depth*128*heads*width;
    k.records += int64_t(stream)*k.groups*heads*slices*k.bytes;
    v.records += int64_t(stream)*v.groups*heads*slices*v.bytes;
    if (positions && !mapped) {
        positions += int64_t(stream)*n_kv;
    }
    const int first = uint32_t(indices[0]) - (positions ? 0 : stream*k.groups*128);
    const int anchor = mapped ? int(positions[3*n_kv + (block ? 0 : query)]) : first + (block ? 0 : query);
    const int cutoff = anchor > tail ? (anchor - tail)/128*128 : 0;
    const float raw_q = q[t*qs + h*hs + d];
    const float rot_q = cutoff ? kvarn_split_transform(shared, raw_q) : 0;
    float raw = 0, rot = 0, sum = 0, maximum = -INFINITY;
    const int end = positions ? n_kv : first + (block ? count : query + 1);
    for (int col = 0; col < (rows ? n_rows : end); ++col) {
        const float bias = __half2float(mask[t*ms + col]);
        const int cell = rows ? rows[int64_t(blockIdx.z)*n_rows + col] : col;
        if (bias == -INFINITY || cell < 0 || cell >= end || cell >= n_kv) {
            continue;
        }
        const int p = positions ? int(uint32_t(positions[cell])) : cell;
        if (p < 0 || (!mapped && p >= first + count)) {
            continue;
        }
        const bool packed = (mapped ? positions[n_kv + cell] : p) < cutoff;
        const int64_t source = mapped ? positions[2*n_kv + cell] : 0;
        shared[d] = (packed ? rot_q : raw_q)*kvarn_split_read(k, heads, head, width, p, first, packed, false, source, mapped, d);
        __syncthreads();
        for (int stride = width/2; stride > 0; stride /= 2) {
            if (d < stride) {
                shared[d] += shared[d + stride];
            }
            __syncthreads();
        }
        const float dot = shared[0]*scale;
        const float score = (softcap != 0 ? softcap*tanhf(dot) : dot) + bias;
        __syncthreads();
        const float next = fmaxf(maximum, score);
        const float old = expf(maximum - next);
        const float weight = expf(score - next);
        const float val = kvarn_split_read(v, heads, head, width, p, first, packed, true, source, mapped, d);
        if (packed) {
            rot = rot*old + weight*val;
            if (positions || rows) {
                raw *= old;
            }
        } else {
            raw = raw*old + weight*val;
            rot *= old;
        }
        sum = sum*old + weight;
        maximum = next;
    }
    if (cutoff) {
        raw += kvarn_split_transform(shared, rot);
    }
    out[(int64_t(t)*gridDim.x + h)*width + d] = sum > 0 ? raw/sum : 0;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// CUDA only. One warp owns each query head in a GQA group. Warps
// cooperatively unpack a tile and then consume all of its visible rows.
template<int N>
static __device__ __forceinline__ void kvarn_shared_wht(float (&x)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
#pragma unroll
        for (int bit = 1; bit < 32; bit *= 2) {
            const float y = __shfl_xor_sync(0xffffffffu, x[i], bit);
            x[i] = y + ((threadIdx.x & bit) ? -x[i] : x[i]);
        }
    }
#pragma unroll
    for (int bit = 1; bit < N; bit *= 2) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            if (!(i & bit)) {
                const float a = x[i], b = x[i + bit];
                x[i] = a + b;
                x[i + bit] = a - b;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        x[i] *= rsqrtf(float(32*N));
    }
}

// Eight adjacent codes in a record row occupy exactly bits bytes. The
// final aligned load can extend into the scale array within the same record.
static __device__ __forceinline__ uint64_t kvarn_eight(const uint8_t * ptr, int bits) {
    const int shift = uintptr_t(ptr)%4;
    const auto * words = reinterpret_cast<const uint32_t *>(ptr - shift);
    if (bits == 4) {
        return words[0];
    }
    uint64_t x = words[0];
    if (bits + shift > 4) {
        x |= uint64_t(words[1]) << 32;
    }
    x >>= shift*8;
    if (bits + shift > 8) {
        x |= uint64_t(words[2]) << (64 - shift*8);
    }
    return x;
}

template<bool Value, int Stride = 128>
static __device__ __forceinline__ void kvarn_unpack_tile(
        const kvarn_split_side & side, int heads, int head, int base, float tile[][Stride]) {
    const int i = threadIdx.x%256;
    const int row = Value ? base%128 + i/16 : i%128;
    const int col = Value ? i%16*8 : base%128 + i/128*8;
    const int bits = side.bits;
    const uint8_t * record = side.records + (int64_t((base/128)%side.groups)*heads + head)*side.bytes;
    const half * scales = reinterpret_cast<const half *>(record + 2048*bits);
    const float scale = __half2float(scales[row]), zero = __half2float(scales[128 + row]);
    const uint64_t codes = kvarn_eight(record + (16*row + col/8)*bits, bits);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int code = (codes >> (bits*j)) & ((1 << bits) - 1);
        tile[Value ? i/16 : i/128*8 + j][Value ? col + j : row] =
                (scale*code + zero)*__half2float(scales[256 + col + j]);
    }
}

template<int D>
static __global__ void __launch_bounds__(512) kvarn_shared_split(
        const float * q, int64_t qs, int64_t hs, const half * mask, int64_t ms,
        const int64_t * indices, const int64_t * positions, int n_kv, const int32_t * rows, int n_rows,
        bool mapped, kvarn_split_side k, kvarn_split_side v,
        int heads, int tail, bool block, float scale, float softcap, int stream_start,
        int64_t q_stride, int64_t m_stride, int splits, int offset, int nq, int batches, float * partial, float2 * ml) {
    constexpr int N = D/32;
    constexpr int tile = D == 128 ? 16 : 8;
    __shared__ float keys[tile][D], values[tile][D], biases[tile];
    __shared__ bool packed[tile];
    const int lane = threadIdx.x%32, warp = threadIdx.x/32, gqa = blockDim.x/32;
    const int head = blockIdx.x/splits, split = blockIdx.x%splits;
    const int global = offset + blockIdx.y;
    const int slice = global/nq;
    const int h = head*gqa + warp, t = global%nq;
    const int batch = rows ? 0 : slice;
    const int stream = stream_start + batch;
    const int query = rows ? slice*nq + t : t;
    const int count = rows ? nq*batches : nq;
    const int slices = (D + 127)/128;
    indices += batch*nq;
    q += slice*q_stride + t*qs + h*hs;
    mask += slice*m_stride + t*ms;
    k.current.advance(int64_t(batch)*nq*heads*D);
    v.current.advance(int64_t(batch)*nq*heads*D);
    k.stage += int64_t(stream)*k.depth*128*heads*D;
    v.stage += int64_t(stream)*v.depth*128*heads*D;
    k.records += int64_t(stream)*k.groups*heads*slices*k.bytes;
    v.records += int64_t(stream)*v.groups*heads*slices*v.bytes;
    if (positions && !mapped) {
        positions += int64_t(stream)*n_kv;
    }
    const int first = uint32_t(indices[0]) - (positions ? 0 : stream*k.groups*128);
    const int anchor = mapped ? int(positions[3*n_kv + (block ? 0 : query)]) : first + (block ? 0 : query);
    const int cutoff = anchor > tail ? (anchor - tail)/128*128 : 0;
    const int end = positions ? n_kv : min(n_kv, first + (block ? count : query + 1));
    const int columns = rows ? n_rows : n_kv;
    const int begin = (columns/16*split/splits)*16;
    const int stop = min(rows ? n_rows : end, split+1 == splits ? columns : (columns/16*(split+1)/splits)*16);
    float raw_q[N], rot_q[N], raw[N] = {}, rot[N] = {};
#pragma unroll
    for (int i = 0; i < N; ++i) {
        raw_q[i] = rot_q[i] = q[32*i + lane];
    }
    float maximum = -INFINITY, sum = 0;
    bool have_rot = false;
    for (int base = begin; base < stop; base += tile) {
        const int length = min(tile, stop - base);
        if (D == 128 && gqa == 16 && !positions && !rows && length == 16 && base + 16 <= cutoff) {
            if (!have_rot) {
                kvarn_shared_wht(rot_q);
                have_rot = true;
            }
            if (warp < 8) {
                kvarn_unpack_tile<false>(k, heads, head, base, reinterpret_cast<float (*)[128]>(keys));
            } else {
                kvarn_unpack_tile<true>(v, heads, head, base, reinterpret_cast<float (*)[128]>(values));
            }
            __syncthreads();
            float scores[16], next = maximum;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                float dot = 0;
#pragma unroll
                for (int i = 0; i < N; ++i) {
                    dot += rot_q[i]*keys[r][32*i + lane];
                }
#pragma unroll
                for (int bit = 16; bit; bit /= 2) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, bit);
                }
                dot *= scale;
                scores[r] = (softcap ? softcap*tanhf(dot) : dot) + __half2float(mask[base + r]);
                next = fmaxf(next, scores[r]);
            }
            if (next != -INFINITY) {
                const float old = expf(maximum - next);
                sum *= old;
#pragma unroll
                for (int i = 0; i < N; ++i) {
                    rot[i] *= old;
                }
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const float w = expf(scores[r] - next);
                    sum += w;
#pragma unroll
                    for (int i = 0; i < N; ++i) {
                        rot[i] += w*values[r][32*i + lane];
                    }
                }
                maximum = next;
            }
            __syncthreads();
            continue;
        }
        for (int r = warp; r < length; r += gqa) {
            const int col = base+r;
            const int cell = rows ? rows[int64_t(slice)*n_rows + col] : col;
            const int p = cell < 0 || cell >= end ? -1 : positions ? int(uint32_t(positions[cell])) : cell;
            const float bias = p < 0 || (!mapped && p >= first + count) ? -INFINITY : __half2float(mask[col]);
            if (lane == 0) {
                biases[r] = bias;
            }
            if (bias == -INFINITY) {
                continue;
            }
            const bool pack = (mapped ? positions[n_kv + cell] : p) < cutoff;
            const int64_t source = mapped ? positions[2*n_kv + cell] : 0;
            if (lane == 0) {
                packed[r] = pack;
            }
#pragma unroll
            for (int i = 0; i < N; ++i) {
                const int d = 32*i + lane;
                keys[r][d] = kvarn_split_read(k, heads, head, D, p, first, pack, false, source, mapped, d);
                values[r][d] = kvarn_split_read(v, heads, head, D, p, first, pack, true, source, mapped, d);
            }
        }
        __syncthreads();
#pragma unroll 4
        for (int r = 0; r < length; ++r) {
            const float bias = biases[r];
            if (bias == -INFINITY) {
                continue;
            }
            // Discover homogeneous splits lazily, including reordered SWA and QSA lists.
            const bool pack = packed[r];
            if (pack && !have_rot) {
                kvarn_shared_wht(rot_q);
                have_rot = true;
            }
            // Match the scalar channel tree before the warp reduction.
            float product[N];
#pragma unroll
            for (int i = 0; i < N; ++i) {
                product[i] = __fmul_rn(pack ? rot_q[i] : raw_q[i], keys[r][32*i + lane]);
            }
#pragma unroll
            for (int stride = N/2; stride; stride /= 2) {
#pragma unroll
                for (int i = 0; i < stride; ++i) {
                    product[i] += product[i + stride];
                }
            }
            float dot = product[0];
#pragma unroll
            for (int bit = 16; bit; bit /= 2) {
                dot += __shfl_xor_sync(0xffffffffu, dot, bit);
            }
            dot *= scale;
            const float score = (softcap != 0 ? softcap*tanhf(dot) : dot) + bias;
            const float next = fmaxf(maximum, score);
            const float old = expf(maximum - next), weight = expf(score - next);
#pragma unroll
            for (int i = 0; i < N; ++i) {
                const float val = values[r][32*i + lane];
                if (pack) {
                    rot[i] = __fmaf_rn(rot[i], old, __fmul_rn(weight, val));
                    raw[i] *= old;
                } else {
                    raw[i] = __fmaf_rn(raw[i], old, __fmul_rn(weight, val));
                    rot[i] *= old;
                }
            }
            sum = sum*old + weight;
            maximum = next;
        }
        __syncthreads();
    }
    if (have_rot) {
        kvarn_shared_wht(rot);
    }
    const int64_t idx = (int64_t(blockIdx.y)*heads*gqa + h)*splits + split;
    if (lane == 0 && ml) {
        ml[idx] = make_float2(maximum, sum);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float value = raw[i] + rot[i];
        partial[idx*D + 32*i + lane] = ml ? value : sum > 0 ? value/sum : 0;
    }
}

// FP32 accumulation with two half components per operand. Keep the two
// first-order corrections so the split path retains scalar reference accuracy.
struct kvarn_pair {
    unsigned hi, lo;

    __device__ void set(float x, float y) {
        const half2 a = __floats2half2_rn(x, y);
        const float2 f = __half22float2(a);
        const half2 residual = __floats2half2_rn(x - f.x, y - f.y);
        memcpy(&hi, &a, sizeof(hi));
        memcpy(&lo, &residual, sizeof(lo));
    }
};

template<bool half_a = false>
static __device__ __forceinline__ void kvarn_mma(float * c, const kvarn_pair * a, const kvarn_pair * b) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        if (half_a && i == 1) {
            continue;
        }
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(i == 1 ? a[0].lo : a[0].hi), "r"(i == 1 ? a[1].lo : a[1].hi),
              "r"(i == 1 ? a[2].lo : a[2].hi), "r"(i == 1 ? a[3].lo : a[3].hi),
              "r"(i == 2 ? b[0].lo : b[0].hi), "r"(i == 2 ? b[1].lo : b[1].hi));
    }
#endif
}

// Eight warps share a 16-row tile across eight positions and eight
// grouped heads. KQ and V^T P each stay within one warp. The two passes
// share the same maximum and denominator, including on reordered SWA.
static __global__ void __launch_bounds__(256) kvarn_split_grouped(
        const float * q, int64_t qs, int64_t hs, const half * mask, int64_t ms,
        const int64_t * indices, const int64_t * positions, int n_kv,
        kvarn_split_side k, kvarn_split_side v, int heads, int tail, bool block,
        float scale, float softcap, int stream_start, int64_t q_stride, int64_t m_stride,
        int splits, int offset, int nq, float * partial, float2 * ml, int chunk) {
    const int tid = threadIdx.x, lane = tid%32, warp = tid/32;
    const int a = lane/4, b = 2*(lane%4);
    const int head = blockIdx.x/splits, split = blockIdx.x%splits;
    const int batch = offset/nq, stream = stream_start + batch;
    const int h = head*16 + blockIdx.y%2*8 + warp;
    const int start = blockIdx.y/2*8;
    const int t = offset%nq + start;
    const int valid = min(8, chunk - start);
    const int first = uint32_t(indices[batch*nq]) - (positions ? 0 : stream*k.groups*128);
    const int begin = (n_kv/16*split/splits)*16;
    const int stop = split+1 == splits ? n_kv : (n_kv/16*(split+1)/splits)*16;
    q += batch*q_stride + t*qs + h*hs;
    mask += batch*m_stride + t*ms;
    k.current.advance(int64_t(batch)*nq*heads*128);
    v.current.advance(int64_t(batch)*nq*heads*128);
    k.stage += int64_t(stream)*k.depth*128*heads*128;
    v.stage += int64_t(stream)*v.depth*128*heads*128;
    k.records += int64_t(stream)*k.groups*heads*k.bytes;
    v.records += int64_t(stream)*v.groups*heads*v.bytes;
    if (positions) {
        positions += int64_t(stream)*n_kv;
    }

    __shared__ union {
        float x[8][8][128];
        float kv[2][16][132];
    } s;
    __shared__ int pos[512], mode[32];
    __shared__ float biases[8][16];
    const int lower = max(0, first + (block ? 0 : t) - tail)/128*128;
    const int upper = max(0, first + (block ? 0 : t + valid - 1) - tail)/128*128;
    const int limit = first + (block ? nq : t + valid);
    // Classify a complete split once. A mixed tile can require both bases.
    for (int j = tid; j < 512; j += 256) {
        const int col = begin + j;
        const int p = col >= stop ? -1 : positions ? int(uint32_t(positions[col])) : col;
        pos[j] = p;
        int bits = p >= 0 && p < limit ? (p < lower ? 2 : p >= upper ? 1 : 3) : 0;
        if (p != col || !bits) {
            bits |= 4;
        }
#pragma unroll
        for (int bit = 8; bit; bit /= 2) {
            bits |= __shfl_xor_sync(0xffffffff, bits, bit);
        }
        if (j%16 == 0) {
            mode[j/16] = bits;
        }
    }
    __syncthreads();
    float acc[32] = {}, maximum[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    for (int pack = 1; pack >= 0; --pack) {
        if (!__any_sync(0xffffffff, mode[lane] & (1 << pack))) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j] = i < valid ? q[i*qs + j*32 + lane] : 0;
            }
            if (pack) {
                kvarn_shared_wht(x);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s.x[warp][i][32*j + lane] = x[j];
            }
        }
        __syncwarp();
        kvarn_pair query[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float * x = s.x[warp][a] + 8*j + b;
            query[j].set(x[0], x[1]);
        }
        __syncthreads();
        for (int base = begin; base < stop; base += 16) {
            const int bits = mode[(base-begin)/16];
            if (!(bits & (1 << pack))) {
                continue;
            }
            if (tid < 128) {
                const int i = tid/16, r = tid%16;
                const int p = pos[base-begin+r];
                const int cutoff = max(0, first + (block ? 0 : t+i) - tail)/128*128;
                const bool visible = i < valid && p >= 0 && p < first + (block ? nq : t+i+1) && (p < cutoff) == pack;
                biases[i][r] = visible ? __half2float(mask[i*ms + base+r]) : -INFINITY;
            }
            if (pack && !(bits & 4)) {
                kvarn_unpack_tile<false>(k, heads, head, base, s.kv[0]);
                kvarn_unpack_tile<true>(v, heads, head, base, s.kv[1]);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int r = 2*j + tid/128, d = tid%128;
                    const int p = pos[base-begin+r];
                    const bool live = p >= 0 && p < limit && (pack ? p < upper : p >= lower);
                    s.kv[0][r][d] = live ? kvarn_split_read(k, heads, head, 128, p, first, pack, false, 0, false, d) : 0;
                    s.kv[1][r][d] = live ? kvarn_split_read(v, heads, head, 128, p, first, pack, true, 0, false, d) : 0;
                }
            }
            __syncthreads();
            float score[4] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                kvarn_pair key[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float * x = s.kv[0][a + 8*(i%2)] + j*16 + b + 8*(i/2);
                    key[i].set(x[0], x[1]);
                }
                kvarn_mma(score, key, query + 2*j);
            }
            float old[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float next = maximum[i];
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const float dot = score[2*u+i]*scale;
                    score[2*u+i] = (softcap ? softcap*tanhf(dot) : dot) + biases[b+i][a+8*u];
                    next = fmaxf(next, score[2*u+i]);
                }
#pragma unroll
                for (int bit = 4; bit < 32; bit *= 2) {
                    next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, bit));
                }
                old[i] = sum[i] ? expf(maximum[i] - next) : 0;
                maximum[i] = next;
                score[i] = score[i] == -INFINITY ? 0 : expf(score[i]-next);
                score[2+i] = score[2+i] == -INFINITY ? 0 : expf(score[2+i]-next);
                float total = score[i] + score[i+2];
#pragma unroll
                for (int bit = 4; bit < 32; bit *= 2) {
                    total += __shfl_xor_sync(0xffffffff, total, bit);
                }
                sum[i] = sum[i]*old[i] + total;
            }
            // Transpose the probability fragment from C to B layout.
            kvarn_pair prob[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float x = __shfl_sync(0xffffffff, score[2*i], 4*b + a/2);
                const float y = __shfl_sync(0xffffffff, score[2*i+1], 4*b + a/2);
                const float z = __shfl_sync(0xffffffff, score[2*i], 4*(b+1) + a/2);
                const float w = __shfl_sync(0xffffffff, score[2*i+1], 4*(b+1) + a/2);
                prob[i].set(a%2 ? y : x, a%2 ? w : z);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                kvarn_pair val[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = b + 8*(i/2), d = j*16 + a + 8*(i%2);
                    val[i].set(s.kv[1][r][d], s.kv[1][r+1][d]);
                    acc[j*4+i] *= old[i%2];
                }
                kvarn_mma(acc + 4*j, val, prob);
            }
            __syncthreads();
        }
        if (pack) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                s.x[warp][b+j%2][8*(j/2)+a] = acc[j];
            }
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float x[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    x[j] = s.x[warp][i][32*j+lane];
                }
                kvarn_shared_wht(x);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s.x[warp][i][32*j+lane] = x[j];
                }
            }
            __syncwarp();
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                acc[j] = s.x[warp][b+j%2][8*(j/2)+a];
            }
            __syncwarp();
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (b+i < valid) {
            const int64_t idx = (int64_t(start+b+i)*heads*16+h)*splits+split;
            if (ml && !a) {
                ml[idx] = make_float2(maximum[i], sum[i]);
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                partial[idx*128 + j*8+a] = ml ? acc[2*j+i] : sum[i] ? acc[2*j+i]/sum[i] : 0;
            }
        }
    }
}

// One warp per 32 channels. Each warp owns its output fragments across
// the whole split. Only QK partials and the common softmax cross warps.
template<int D>
static __global__ void __launch_bounds__(D) kvarn_split_mma(
        const float * q, int64_t qs, int64_t hs, const half * mask, int64_t ms,
        const int64_t * indices, const int64_t * positions, int n_kv, const int32_t * rows, int n_rows,
        bool mapped, kvarn_split_side k, kvarn_split_side v,
        int heads, int tail, bool block, float scale, float softcap, int stream_start,
        int64_t q_stride, int64_t m_stride, int splits, int offset, int nq, int batches, float * partial, float2 * ml,
        int gqa, int chunk) {
    constexpr int W = D/32;
    __shared__ union {
        float x[16][D + 2];
        float dots[W][256];
    } s;
    __shared__ float prob[256], factor[16], maximum[16], sum[16];
    __shared__ int cutoff[16], end[16], pos[16], flags[16], modes;
    __shared__ int64_t source[16], logical[16];
    const int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const int a = lane/4, b = 2*(lane%4);
    const int head = blockIdx.x/splits, split = blockIdx.x%splits;
    const int slice = offset/nq, batch = rows ? 0 : slice;
    const int start = offset%nq, stream = stream_start + batch;
    const int first_q = (blockIdx.y/gqa)*16, local_head = blockIdx.y%gqa;
    const int valid = min(16, chunk - first_q);
    const int count = rows ? nq*batches : nq;
    const int first = uint32_t(indices[batch*nq]) - (positions ? 0 : stream*k.groups*128);
    q += slice*q_stride + head*gqa*hs;
    mask += slice*m_stride;
    k.current.advance(int64_t(batch)*nq*heads*D);
    v.current.advance(int64_t(batch)*nq*heads*D);
    k.stage += int64_t(stream)*k.depth*128*heads*D;
    v.stage += int64_t(stream)*v.depth*128*heads*D;
    k.records += int64_t(stream)*k.groups*heads*(D/128)*k.bytes;
    v.records += int64_t(stream)*v.groups*heads*(D/128)*v.bytes;
    if (positions && !mapped) {
        positions += int64_t(stream)*n_kv;
    }
    const int columns = rows ? n_rows : n_kv;
    const int begin = (columns/16*split/splits)*16;
    const int stop = split+1 == splits ? columns : (columns/16*(split+1)/splits)*16;
    if (tid < 16) {
        const int t = start + first_q + tid;
        const int query = block ? 0 : (rows ? slice*nq : 0) + t;
        const int anchor = mapped && tid < valid ? int(positions[3*n_kv + query]) : first + query;
        cutoff[tid] = anchor > tail ? (anchor - tail)/128*128 : 0;
        end[tid] = tid >= valid ? 0 : positions ? n_kv : min(n_kv, first + (block ? count : query + 1));
        maximum[tid] = -INFINITY;
        sum[tid] = 0;
    }
    kvarn_pair query[2][8];
    float acc[2][16] = {};
    bool seen[2] = {};
    for (int base = begin; base < stop; base += 16) {
        __syncthreads();
        if (tid < 16) {
            const int col = base + tid;
            const int cell = col >= stop ? -1 : rows ? rows[int64_t(slice)*n_rows + col] : col;
            const int p = cell < 0 || cell >= n_kv ? -1 : positions ? int(uint32_t(positions[cell])) : cell;
            pos[tid] = p;
            int bits = 0;
            if (p >= 0 && (mapped || p < first + count)) {
                logical[tid] = mapped ? positions[n_kv + cell] : p;
                source[tid] = mapped ? positions[2*n_kv + cell] : 0;
                for (int i = 0; i < valid; ++i) {
                    const int t = start + first_q + i;
                    const float bias = cell < end[i] ? __half2float(mask[t*ms + col]) : -INFINITY;
                    prob[16*i + tid] = bias;
                    if (bias != -INFINITY) {
                        bits |= 1 << (logical[tid] < cutoff[i]);
                    }
                }
            }
            flags[tid] = bits;
            for (int bit = 8; bit; bit /= 2) {
                bits |= __shfl_xor_sync(0xffff, bits, bit);
            }
            if (!tid) {
                modes = bits;
            }
        }
        __syncthreads();
        const int passes = modes;
        // Only a boundary tile needs both passes. Store the original bias
        // locally because prob is reused for the normalized weights.
        float bias[(256+D-1)/D];
#pragma unroll
        for (int j = 0; j < (256+D-1)/D; ++j) {
            const int i = tid + j*D;
            bias[j] = i < valid*16 && flags[i%16] ? prob[i] : -INFINITY;
        }
        __syncthreads();
#pragma unroll
        for (int pack = 1; pack >= 0; --pack) {
            if (!(passes & (1 << pack))) {
                continue;
            }
            if (!seen[pack]) {
                for (int i = warp; i < 16; i += W) {
                    const int t = start + first_q + i, h = local_head;
                    float x[W];
#pragma unroll
                    for (int j = 0; j < W; ++j) {
                        x[j] = i < valid ? q[t*qs + h*hs + 32*j + lane] : 0;
                    }
                    if (pack) {
                        kvarn_shared_wht(x);
                    }
#pragma unroll
                    for (int j = 0; j < W; ++j) {
                        s.x[i][32*j + lane] = x[j];
                    }
                }
                __syncthreads();
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float * x = s.x[a + 8*(j%2)] + warp*32 + 8*(j/2) + b;
                    query[pack][j].set(x[0], x[1]);
                }
                __syncthreads();
                seen[pack] = true;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float dot[4] = {};
                const int r = a + 8*j;
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    kvarn_pair key[2];
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        float x[2] = {};
                        if (flags[r] & (1 << pack)) {
#pragma unroll
                            for (int l = 0; l < 2; ++l) {
                                x[l] = kvarn_split_read(k, heads, head, D, pos[r], first, pack, false,
                                        source[r], mapped, warp*32 + m*16 + u*8 + b + l);
                            }
                        }
                        key[u].set(x[0], x[1]);
                    }
                    kvarn_mma(dot, query[pack] + 4*m, key);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    s.dots[warp][16*(a + 8*(u/2)) + j*8 + b + u%2] = dot[u];
                }
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < (256+D-1)/D; ++j) {
                const int i = tid + j*D;
                if (i < 256) {
                    const int r = i%16, t = i/16;
                    float score = -INFINITY;
                    if (bias[j] != -INFINITY && (logical[r] < cutoff[t]) == pack) {
                        float dot = 0;
#pragma unroll
                        for (int u = 0; u < W; ++u) {
                            dot += s.dots[u][i];
                        }
                        dot *= scale;
                        score = (softcap ? softcap*tanhf(dot) : dot) + bias[j];
                    }
                    float next = fmaxf(score, maximum[t]);
#pragma unroll
                    for (int bit = 8; bit; bit /= 2) {
                        next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, bit));
                    }
                    const float w = score == -INFINITY ? 0 : expf(score - next);
                    prob[i] = w;
                    float total = w;
#pragma unroll
                    for (int bit = 8; bit; bit /= 2) {
                        total += __shfl_xor_sync(0xffffffff, total, bit);
                    }
                    // Finish all reads of the previous shared maximum before
                    // the leader of each half warp publishes its replacement.
                    __syncwarp();
                    if (!r) {
                        const float old = sum[t] ? expf(maximum[t] - next) : 0;
                        factor[t] = old;
                        sum[t] = sum[t]*old + total;
                        maximum[t] = next;
                    }
                }
            }
            __syncthreads();
            kvarn_pair weights[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int i = 16*(a + 8*(u%2)) + b + 8*(u/2);
                weights[u].set(prob[i], prob[i+1]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                kvarn_pair value[2];
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    float x[2] = {};
#pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        const int r = b + 8*u + l;
                        if (flags[r] & (1 << pack)) {
                            x[l] = kvarn_split_read(v, heads, head, D, pos[r], first, pack, true,
                                    source[r], mapped, warp*32 + j*8 + a);
                        }
                    }
                    value[u].set(x[0], x[1]);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float f = factor[a + 8*(u/2)];
                    acc[0][4*j + u] *= f;
                    acc[1][4*j + u] *= f;
                }
                kvarn_mma(acc[pack] + 4*j, weights, value);
            }
            __syncthreads();
        }
    }
    __syncthreads();
    for (int pack = 1; pack >= 0; --pack) {
        if (pack && !seen[1]) {
            continue;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s.x[a + 8*((j/2)%2)][warp*32 + 8*(j/4) + b + j%2] = acc[pack][j];
        }
        __syncthreads();
        for (int i = warp; i < valid; i += W) {
            const int t = first_q + i, h = head*gqa + local_head;
            const int64_t idx = (int64_t(t)*heads*gqa + h)*splits + split;
            float x[W];
#pragma unroll
            for (int j = 0; j < W; ++j) {
                x[j] = s.x[i][32*j + lane];
            }
            if (pack) {
                kvarn_shared_wht(x);
            } else if (ml && !lane) {
                ml[idx] = make_float2(maximum[i], sum[i]);
            }
#pragma unroll
            for (int j = 0; j < W; ++j) {
                float * dst = partial + idx*D + 32*j + lane;
                const float y = x[j] + (!pack && seen[1] ? *dst : 0);
                *dst = pack || ml ? y : sum[i] ? y/sum[i] : 0;
            }
        }
        __syncthreads();
    }
}

// The compiled KVarN MMA body consumes rotated queries and publishes a
// normalized output plus (maximum, sum). Keep the exact window out of its mask.
bool ggml_cuda_kvarn_packed_mma(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

template<int D>
static __global__ void kvarn_body_inputs(const float * q, int64_t qs, int64_t hs, const half * mask,
        int64_t ms, const int64_t * indices, int tail, int base, int columns, int heads,
        float * rotated, half * body_mask, const int64_t * positions) {
    const int t = blockIdx.y;
    const int cutoff = max(0, int(uint32_t(indices[0])) - base + t - tail)/128*128;
    const int lane = threadIdx.x%32;
    const int h = blockIdx.x*8 + threadIdx.x/32;
    if (h < heads) {
        float x[D/32] = {};
        if (cutoff) {
#pragma unroll
            for (int j = 0; j < D/32; ++j) {
                x[j] = q[t*qs+h*hs+j*32+lane];
            }
            kvarn_shared_wht(x);
        }
#pragma unroll
        for (int j = 0; j < D/32; ++j) {
            rotated[(t*heads+h)*D+j*32+lane] = x[j];
        }
    }
    for (int c = blockIdx.x*256 + threadIdx.x; c < columns; c += gridDim.x*256) {
        const int p = positions ? int(uint32_t(positions[c])) : c;
        body_mask[int64_t(t)*columns+c] = p >= 0 && p < cutoff ? mask[t*ms+c] : __float2half(-INFINITY);
    }
}

// SWA columns are physical cells. Gather only the mask for the exact
// positions, leaving ring and current K/V in their original allocation.
static __global__ void kvarn_exact_mask(const int64_t * positions, const int64_t * indices,
        const half * mask, int64_t ms, int columns, int tail, half * compact) {
    const int t = blockIdx.x;
    const int anchor = int(uint32_t(indices[0])) + t;
    const int cutoff = max(0, anchor-tail)/128*128;
    compact += int64_t(t)*(tail+128);
    for (int i = threadIdx.x; i < tail+128; i += blockDim.x) {
        compact[i] = __float2half(-INFINITY);
    }
    __syncthreads();
    for (int c = threadIdx.x; c < columns; c += blockDim.x) {
        const int p = int(uint32_t(positions[c]));
        if (p >= cutoff && p <= anchor && __half2float(mask[t*ms+c]) != -INFINITY) {
            compact[p-cutoff] = mask[t*ms+c];
        }
    }
}

template<int D>
static __device__ __forceinline__ void kvarn_exact_load(half kv[2][16][D+8],
        kvarn_split_side k, kvarn_split_side v, int stream, int first, int base, int stop, int heads, int head) {
    // Eight lanes cooperate on each row, so the ring lookup is done
    // once per lane and reused for all D/8 elements of both operands.
    const int r = threadIdx.x/8;
    const int p = base + r;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
        const auto src = side ? v : k;
        const bool old = p < first;
        const int row = old ? p%(src.depth*128) : p-first;
        const int64_t offset = (int64_t(row)*heads + head)*D;
#pragma unroll
        for (int j = 0; j < D; j += 64) {
            const int d = j + (threadIdx.x%8)*8;
            if (old) {
                memcpy(&kv[side][r][d], src.stage + int64_t(stream)*src.depth*128*heads*D + offset + d, 8*sizeof(half));
            } else if (p < stop) {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    kv[side][r][d+u] = src.current.read(offset+d+u, src.bf16);
                }
            } else {
                memset(&kv[side][r][d], 0, 8*sizeof(half));
            }
        }
    }
    __syncthreads();
}

// Lay out unrotated F16 K and transposed V as m16n8k16 A fragments.
// Every query warp for this KV head then reads four registers per lane.
template<int D>
static __global__ void kvarn_exact_fragments(kvarn_split_side k, kvarn_split_side v,
        const int64_t * indices, int offset, int stream, int tail, int nq, uint4 * dst) {
    const int first = int(uint32_t(indices[0])) - offset;
    const int base = max(0, first-tail)/128*128 + blockIdx.x*16;
    __shared__ half kv[2][16][D+8];
    kvarn_exact_load<D>(kv, k, v, stream, first, base, first+nq, gridDim.y, blockIdx.y);
    constexpr int count = D/16*32;
    dst += (blockIdx.x*gridDim.y + blockIdx.y)*2*count;
    const int a = threadIdx.x%32/4, b = threadIdx.x%4*2;
#pragma unroll
    for (int i = threadIdx.x; i < count; i += 128) {
        unsigned key[4], value[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = a + 8*(u%2), c = b + 8*(u/2), d = i/32*16;
            memcpy(&key[u], &kv[0][r][d+c], sizeof(unsigned));
            const half2 xy = __halves2half2(kv[1][c][d+r], kv[1][c+1][d+r]);
            memcpy(&value[u], &xy, sizeof(unsigned));
        }
        dst[i] = make_uint4(key[0], key[1], key[2], key[3]);
        dst[count+i] = make_uint4(value[0], value[1], value[2], value[3]);
    }
}

static __device__ __forceinline__ void kvarn_exact_fragment(kvarn_pair * dst, uint4 f) {
    dst[0].hi = f.x;
    dst[1].hi = f.y;
    dst[2].hi = f.z;
    dst[3].hi = f.w;
}

// One warp owns eight queries. Stream 16 logical keys at a time, keeping
// FP32 accumulators across the whole window. Only the 16x8 probabilities
// need to change lane layout between K Q^T and V^T P.
template<int D, bool half_kv>
static __global__ void __launch_bounds__(128) kvarn_exact_mma(const float * q, int64_t qs, int64_t hs,
        const half * mask, int64_t ms, const int64_t * indices, bool compact,
        kvarn_split_side k, kvarn_split_side v, int heads, int gqa, int tail, int stream,
        float scale, float softcap, int nq, const uint4 * fragments, float * out, float2 * meta) {
    constexpr int tiles = D/16;
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int a = lane/4, b = 2*(lane%4);
    const int h = blockIdx.x, head = h/gqa;
    const int tile = blockIdx.y*32;
    const int start = tile + warp*8;
    const int first = uint32_t(indices[0]) - (compact ? 0 : stream*k.groups*128);
    const int begin = max(0, first + tile - tail)/128*128;
    const int stop = first + min(nq, tile + 32);
    __shared__ half kv[2][16][D+8];
    __shared__ float prob[4][16][8];
    kvarn_pair query[tiles][2];
#pragma unroll
    for (int j = 0; j < tiles; ++j) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int t = min(start+a, nq-1);
            const float * x = q + t*qs + h*hs + j*16 + u*8 + b;
            query[j][u].set(x[0], x[1]);
        }
    }
    float acc[tiles][4] = {}, maximum[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    for (int base = begin; base < stop; base += 16) {
        const int idx = ((base - max(0, first-tail)/128*128)/16*heads + head)*2*tiles*32 + lane;
        if constexpr (!half_kv) {
            __syncthreads();
            kvarn_exact_load<D>(kv, k, v, stream, first, base, stop, heads, head);
        }
        float dots[4] = {};
#pragma unroll
        for (int j = 0; j < tiles; ++j) {
            kvarn_pair key[4];
            if constexpr (half_kv) {
                kvarn_exact_fragment(key, fragments[idx + j*32]);
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r = a + 8*(u%2), d = j*16 + 8*(u/2) + b;
                    key[u].set(kvarn_ring_decode(kv[0][r][d], k.bf16), kvarn_ring_decode(kv[0][r][d+1], k.bf16));
                }
            }
            kvarn_mma<half_kv>(dots, key, query[j]);
        }
        float factor[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int t = start + b + u;
            const int anchor = first + t, cutoff = max(0, anchor-tail)/128*128;
            float x[2], next = maximum[u];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int p = base + a + 8*i;
                const float bias = t < nq && p >= cutoff && p <= anchor ?
                        __half2float(mask[t*ms + (compact ? p-cutoff : p)]) : -INFINITY;
                const float dot = dots[2*i+u]*scale;
                x[i] = (softcap ? softcap*tanhf(dot) : dot) + bias;
                next = fmaxf(next, x[i]);
            }
#pragma unroll
            for (int bit = 4; bit < 32; bit *= 2) {
                next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, bit));
            }
            float total = 0;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float w = x[i] == -INFINITY ? 0 : expf(x[i]-next);
                prob[warp][a+8*i][b+u] = w;
                total += w;
            }
#pragma unroll
            for (int bit = 4; bit < 32; bit *= 2) {
                total += __shfl_xor_sync(0xffffffff, total, bit);
            }
            factor[u] = sum[u] ? expf(maximum[u]-next) : 0;
            sum[u] = sum[u]*factor[u] + total;
            maximum[u] = next;
        }
        __syncwarp();
        kvarn_pair weights[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            weights[u].set(prob[warp][b+8*u][a], prob[warp][b+8*u+1][a]);
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < tiles; ++j) {
            kvarn_pair value[4];
            if constexpr (half_kv) {
                kvarn_exact_fragment(value, fragments[idx + (tiles+j)*32]);
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r = b + 8*(u/2), d = j*16 + a + 8*(u%2);
                    value[u].set(kvarn_ring_decode(kv[1][r][d], v.bf16), kvarn_ring_decode(kv[1][r+1][d], v.bf16));
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc[j][u] *= factor[u%2];
            }
            kvarn_mma<half_kv>(acc[j], value, weights);
        }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int t = start + b + u;
        if (t < nq) {
            const int64_t row = int64_t(t)*heads*gqa + h;
            if (!a) {
                meta[row] = make_float2(maximum[u], sum[u]);
            }
#pragma unroll
            for (int j = 0; j < tiles; ++j) {
                out[row*D+j*16+a] = acc[j][u];
                out[row*D+j*16+a+8] = acc[j][2+u];
            }
        }
    }
}

template<int D>
static __global__ void kvarn_body_merge(float * out, const float2 * body_meta,
        const float * exact, const float2 * exact_meta, int rows) {
    const int row = blockIdx.x*8 + threadIdx.x/32;
    if (row >= rows) {
        return;
    }
    const int lane = threadIdx.x%32;
    const float2 b = body_meta[row], e = exact_meta[row];
    const bool valid = b.y > 0 && isfinite(b.x) && isfinite(b.y);
    const float m = valid ? fmaxf(b.x, e.x) : e.x;
    const float wb = valid ? b.y*expf(b.x-m) : 0;
    const float we = e.y > 0 ? expf(e.x-m) : 0;
    const float denom = wb + we*e.y;
    const float inv = denom > 0 ? 1.0f/denom : 0;
    float x[D/32] = {};
    if (valid) {
#pragma unroll
        for (int j = 0; j < D/32; ++j) {
            x[j] = out[int64_t(row)*D+j*32+lane];
        }
        kvarn_shared_wht(x);
    }
#pragma unroll
    for (int j = 0; j < D/32; ++j) {
        const int64_t i = int64_t(row)*D+j*32+lane;
        out[i] = (x[j]*wb + exact[i]*we)*inv;
    }
}

static __global__ void kvarn_shared_combine(
        const float * partial, const float2 * ml, int splits, float * out) {
    const int64_t base = int64_t(blockIdx.x)*splits;
    const int d = threadIdx.x;
    float maximum = -INFINITY, sum = 0, result = 0;
    for (int s = 0; s < splits; ++s) {
        maximum = fmaxf(maximum, ml[base + s].x);
    }
    for (int s = 0; s < splits; ++s) {
        const float2 part = ml[base + s];
        const float weight = part.y > 0 ? expf(part.x - maximum) : 0;
        sum += weight*part.y;
        result += weight*partial[(base + s)*blockDim.x + d];
    }
    out[int64_t(blockIdx.x)*blockDim.x + d] = sum > 0 ? result/sum : 0;
}
#endif

int ggml_cuda_kvarn_split_attention(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * k, const ggml_tensor * v, const ggml_tensor * positions, int stream_start, int groups) {
    const auto side = [groups](const ggml_tensor * seal) {
        return kvarn_split_side { (const uint8_t *) seal->src[3]->data, (const half *) seal->data,
                kvarn_split_current(seal->src[0]), int(seal->src[3]->ne[0]), seal->op_params[0], seal->op_params[7], groups, seal->type == GGML_TYPE_BF16 };
    };
    const auto * q = dst->src[0];
    const auto * mask = dst->src[3];
    float scale, softcap;
    memcpy(&scale, dst->op_params, sizeof(scale));
    memcpy(&softcap, dst->op_params + 2, sizeof(softcap));
    if (softcap != 0) {
        scale /= softcap;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int heads = dst->src[1]->ne[2];
    const int gqa = q->ne[2]/heads;
    if ((q->ne[0] == 128 || q->ne[0] == 256 || q->ne[0] == 512) && q->ne[1] >= 64 && q->ne[3] == 1 &&
            !dst->src[5] && !k->op_params[13] && !k->op_params[14] &&
            ggml_cuda_highest_compiled_arch(ggml_cuda_info().devices[ctx.device].cc) >= GGML_CUDA_CC_AMPERE) {
        const int nq = q->ne[1], columns = dst->src[1]->ne[1], nheads = q->ne[2], nr = nq*nheads;
        const int tail = k->op_params[12];
        const auto * indices = (const int64_t *) k->src[1]->data;
        const auto launch = [&](auto width) {
            constexpr int D = decltype(width)::value;
            ggml_cuda_pool_alloc<float> rotated(ctx.pool(), size_t(nr)*D);
            ggml_cuda_pool_alloc<half> masked(ctx.pool(), size_t(nq)*columns);
            ggml_cuda_pool_alloc<float2> meta(ctx.pool(), nr);
            ggml_tensor query = *q, bias = *mask, body = *dst, stats = *dst;
            query.data = rotated.get();
            query.nb[1] = nheads*D*sizeof(float);
            query.nb[2] = D*sizeof(float);
            bias.data = masked.get();
            bias.nb[1] = columns*sizeof(half);
            stats.data = meta.get();
            stats.ne[0] = 2;
            stats.nb[1] = sizeof(float2);
            stats.nb[2] = nheads*sizeof(float2);
            stats.nb[3] = nr*sizeof(float2);
            body.src[0] = &query;
            body.src[3] = &bias;
            body.src[8] = &stats;
            body.op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_DOMAIN] = GGML_FLASH_ATTN_EXT_KVARN_DOMAIN_ROTATED;
            kvarn_body_inputs<D><<<dim3(std::max((nheads+7)/8, (columns+1023)/1024), nq), 256, 0, ctx.stream()>>>(
                    (const float *) q->data, q->nb[1]/4, q->nb[2]/4, (const half *) mask->data, mask->nb[1]/2,
                    indices, tail, positions ? 0 : stream_start*groups*128, columns, nheads, rotated.get(), masked.get(),
                    positions ? (const int64_t *) positions->data + int64_t(stream_start)*columns : nullptr);
            CUDA_CHECK(cudaGetLastError());
            if (!ggml_cuda_kvarn_packed_mma(ctx, &body)) {
                return false;
            }
            ggml_cuda_pool_alloc<float> exact(ctx.pool(), size_t(nr)*D);
            ggml_cuda_pool_alloc<float2> em(ctx.pool(), nr);
            ggml_cuda_pool_alloc<half> compact(ctx.pool());
            if (positions) {
                compact.alloc(size_t(nq)*(tail+128));
                kvarn_exact_mask<<<nq, 256, 0, ctx.stream()>>>(
                        (const int64_t *) positions->data + int64_t(stream_start)*columns, indices,
                        (const half *) mask->data, mask->nb[1]/2, columns, tail, compact.get());
                CUDA_CHECK(cudaGetLastError());
            }
            // The first cutoff rounds down by at most 127 rows. For large
            // windows and BF16, stream tiles directly from the ring instead.
            const int tiles = (tail + 127 + nq + 15)/16;
            const size_t count = size_t(tiles)*heads*2*(D/16)*32;
            ggml_cuda_pool_alloc<uint4> fragments(ctx.pool());
            if (!side(k).bf16 && !side(v).bf16 && count*sizeof(uint4) <= (16u << 20)) {
                fragments.alloc(count);
                kvarn_exact_fragments<D><<<dim3(tiles, heads), 128, 0, ctx.stream()>>>(
                        side(k), side(v), indices, positions ? 0 : stream_start*groups*128, stream_start, tail, nq, fragments.get());
                CUDA_CHECK(cudaGetLastError());
            }
            const auto exact_kernel = fragments.get() ? kvarn_exact_mma<D, true> : kvarn_exact_mma<D, false>;
            exact_kernel<<<dim3(nheads, (nq+31)/32), 128, 0, ctx.stream()>>>(
                    (const float *) q->data, q->nb[1]/4, q->nb[2]/4, positions ? compact.get() : (const half *) mask->data,
                    positions ? tail+128 : mask->nb[1]/2, indices, positions != nullptr,
                    side(k), side(v), heads, gqa, tail, stream_start, scale, softcap, nq, fragments.get(), exact.get(), em.get());
            CUDA_CHECK(cudaGetLastError());
            kvarn_body_merge<D><<<(nr+7)/8, 256, 0, ctx.stream()>>>((float *) dst->data, meta.get(), exact.get(), em.get(), nr);
            CUDA_CHECK(cudaGetLastError());
            return true;
        };
        if (q->ne[0] == 128 ? launch(std::integral_constant<int, 128>{}) :
            q->ne[0] == 256 ? launch(std::integral_constant<int, 256>{}) :
                              launch(std::integral_constant<int, 512>{})) {
            return 2;
        }
    }
    if (ggml_cuda_fattn_kvarn_shared_split(q->ne[0], q->ne[1], gqa)) {
        const int columns = dst->src[5] ? mask->ne[0] : dst->src[1]->ne[1];
        // Keep the reduction order independent of microbatch size. Chunk
        // queries, not splits, to bound the partial workspace to ~64 MiB.
        const int target = 4*ggml_cuda_info().devices[ctx.device].nsm;
        // Selected rows must retain list order through softmax. A split
        // reduction changes the rounded result feeding later QSA selections.
        // Short dense decode needs enough independent blocks to fill the SMs.
        const int span = q->ne[0] == 128 && gqa == 16 && q->ne[1] == 1 && !positions ? 64 : 128;
        const int splits = dst->src[5] ? 1 : std::max(1, std::min((columns + span - 1)/span, (target + heads - 1)/heads));
        const bool mma = q->ne[0] >= 128 && q->ne[1] >= 16 &&
                ggml_cuda_highest_compiled_arch(ggml_cuda_info().devices[ctx.device].cc) >= GGML_CUDA_CC_AMPERE;
        const int queries = q->ne[1]*q->ne[3];
        const int qheads = heads*gqa;
        const size_t bytes = size_t(qheads)*splits*(q->ne[0]*sizeof(float) + sizeof(float2));
        const int chunk = std::min({ queries, 65520, std::max(1, int((64u << 20)/bytes)) });
        ggml_cuda_pool_alloc<float> partial(ctx.pool());
        ggml_cuda_pool_alloc<float2> ml(ctx.pool());
        if (splits > 1) {
            partial.alloc(size_t(chunk)*qheads*splits*q->ne[0]);
            ml.alloc(size_t(chunk)*qheads*splits);
        }
        const auto launch = [&](auto width, int offset, int count) {
            const dim3 grid(heads*splits, count);
            float * output = (float *) dst->data + int64_t(offset)*qheads*q->ne[0];
            if (mma && q->ne[0] == 128 && gqa == 16 && !dst->src[5] && !k->op_params[14] &&
                    (columns + splits - 1)/splits <= 480) {
                kvarn_split_grouped<<<dim3(heads*splits, ((count+7)/8)*2), 256, 0, ctx.stream()>>>(
                    (const float *) q->data, q->nb[1]/sizeof(float), q->nb[2]/sizeof(float),
                    (const half *) mask->data, mask->nb[1]/sizeof(half), (const int64_t *) k->src[1]->data,
                    positions ? (const int64_t *) positions->data : nullptr, dst->src[1]->ne[1],
                    side(k), side(v), heads, k->op_params[12], k->op_params[13], scale, softcap,
                    stream_start, q->nb[3]/sizeof(float), mask->ne[3] == 1 ? 0 : mask->nb[3]/sizeof(half),
                    splits, offset, q->ne[1], splits > 1 ? partial.get() : output, ml.get(), count);
            } else if (mma) {
                constexpr int D = decltype(width)::value < 128 ? 128 : decltype(width)::value;
                kvarn_split_mma<D><<<dim3(heads*splits, ((count+15)/16)*gqa), D, 0, ctx.stream()>>>(
                    (const float *) q->data, q->nb[1]/sizeof(float), q->nb[2]/sizeof(float),
                    (const half *) mask->data, mask->nb[1]/sizeof(half), (const int64_t *) k->src[1]->data,
                    positions ? (const int64_t *) positions->data : nullptr, dst->src[1]->ne[1],
                    dst->src[5] ? (const int32_t *) dst->src[5]->data : nullptr, mask->ne[0], k->op_params[14] != 0,
                    side(k), side(v), heads, k->op_params[12], k->op_params[13], scale, softcap,
                    stream_start, q->nb[3]/sizeof(float), mask->ne[3] == 1 ? 0 : mask->nb[3]/sizeof(half),
                    splits, offset, q->ne[1], q->ne[3], splits > 1 ? partial.get() : output, ml.get(), gqa, count);
            } else {
            kvarn_shared_split<decltype(width)::value><<<grid, 32*gqa, 0, ctx.stream()>>>(
                (const float *) q->data, q->nb[1]/sizeof(float), q->nb[2]/sizeof(float),
                (const half *) mask->data, mask->nb[1]/sizeof(half), (const int64_t *) k->src[1]->data,
                positions ? (const int64_t *) positions->data : nullptr, dst->src[1]->ne[1],
                dst->src[5] ? (const int32_t *) dst->src[5]->data : nullptr, mask->ne[0], k->op_params[14] != 0,
                side(k), side(v), heads, k->op_params[12], k->op_params[13], scale, softcap,
                stream_start, q->nb[3]/sizeof(float), mask->ne[3] == 1 ? 0 : mask->nb[3]/sizeof(half),
                splits, offset, q->ne[1], q->ne[3], splits > 1 ? partial.get() : output, ml.get());
            }
            CUDA_CHECK(cudaGetLastError());
            if (splits > 1) {
                kvarn_shared_combine<<<count*qheads, q->ne[0], 0, ctx.stream()>>>(partial.get(), ml.get(), splits, output);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        for (int offset = 0; offset < queries; ) {
            const int count = std::min(chunk, mma ? int(q->ne[1]) - offset%int(q->ne[1]) : queries - offset);
            switch (q->ne[0]) {
                case 64:  launch(std::integral_constant<int, 64>{},  offset, count); break;
                case 128: launch(std::integral_constant<int, 128>{}, offset, count); break;
                case 256: launch(std::integral_constant<int, 256>{}, offset, count); break;
                case 512: launch(std::integral_constant<int, 512>{}, offset, count); break;
            }
            offset += count;
        }
        return splits;
    }
#endif
    kvarn_split_attention<<<dim3(q->ne[2], q->ne[1], q->ne[3]), q->ne[0], q->ne[0]*sizeof(float), ctx.stream()>>>(
            (const float *) q->data, q->nb[1]/sizeof(float), q->nb[2]/sizeof(float),
            (const half *) mask->data, mask->nb[1]/sizeof(half), (const int64_t *) k->src[1]->data,
            positions ? (const int64_t *) positions->data : nullptr, dst->src[1]->ne[1],
            dst->src[5] ? (const int32_t *) dst->src[5]->data : nullptr, mask->ne[0], k->op_params[14] != 0,
            side(k), side(v), dst->src[1]->ne[2], k->op_params[12], k->op_params[13], scale, softcap, (float *) dst->data,
            stream_start, q->nb[3]/sizeof(float), mask->ne[3] == 1 ? 0 : mask->nb[3]/sizeof(half));
    CUDA_CHECK(cudaGetLastError());
    return 0;
}

template<int BITS, bool VALUE>
static __device__ __forceinline__ float kvarn_d64_materialize_record_value(
        const uint8_t * record, int token, int dim) {
    constexpr int rows = VALUE ? KVAR_N_DIM : 64;
    constexpr int cols = VALUE ? 64 : KVAR_N_DIM;
    constexpr int payload_bytes = 64 * KVAR_N_DIM * BITS / 8;
    const int row = VALUE ? token : dim;
    const int col = VALUE ? dim : token;
    const int index = row * cols + col;
    int q;
    if constexpr (BITS == 8) {
        q = record[index];
    } else if constexpr (BITS == 4) {
        q = (record[index >> 1] >> (4 * (index & 1))) & 0x0f;
    } else if constexpr (BITS == 2) {
        q = (record[index >> 2] >> (2 * (index & 3))) & 0x03;
    } else {
        constexpr int mask = (1 << BITS) - 1;
        const int bit_offset = index * BITS;
        const int byte_offset = bit_offset >> 3;
        const int shift = bit_offset & 7;
        uint16_t packed = record[byte_offset];
        if (shift + BITS > 8) {
            packed |= uint16_t(record[byte_offset + 1]) << 8;
        }
        q = (packed >> shift) & mask;
    }
    const half * scale_axis = (const half *) (record + payload_bytes);
    const half * zp_axis = scale_axis + rows;
    const half * other_axis = zp_axis + rows;
    return (float(q) * __half2float(scale_axis[row]) + __half2float(zp_axis[row])) *
        __half2float(other_axis[col]);
}

static constexpr int KVAR_N_D64_MAX_RECORD_BYTES =
    64 * KVAR_N_DIM + (2 * KVAR_N_DIM + 64) * (int) sizeof(half);

template<int BITS, bool VALUE>
static __global__ void kvarn_d64_materialize_group_kernel(
        const uint8_t * records,
        const half * stage,
        const int64_t * live,
        half * output,
        int n_heads,
        int n_kv,
        int stream_start,
        int n_stream,
        int groups_per_stream,
        int record_bytes,
        bool emit_rotated,
        int stage_groups,
        int tail_groups,
        bool eager_records) {
    const int group = (int) blockIdx.x;
    const int head = (int) blockIdx.y;
    const int out_stream = (int) blockIdx.z;
    if (head >= n_heads || out_stream >= n_stream || group * KVAR_N_DIM >= n_kv) {
        return;
    }

    const int stream = stream_start + out_stream;
    const int64_t live_group = live[2 * out_stream + 0];
    const int64_t live_pos = live[2 * out_stream + 1];
    bool from_stage;
    bool from_record;
    if (eager_records) {
        from_stage = (group == live_group && live_pos < KVAR_N_DIM - 1);
        const bool completed = group < live_group ||
            (group == live_group && live_pos == KVAR_N_DIM - 1);
        from_record = !from_stage && completed && group >= 0 && group < groups_per_stream;
    } else {
        from_stage = group <= live_group &&
            group + (tail_groups - 1) >= live_group;
        from_record = !from_stage && group < live_group && group < groups_per_stream;
    }
    const int64_t stage_base = int64_t(stream) * KVAR_N_DIM * stage_groups;
    const int stage_slot = group % tail_groups;
    const int64_t record_group = int64_t(stream) * groups_per_stream + group;
    const uint8_t * record = records + (record_group * n_heads + head) * record_bytes;

    constexpr int TOKENS_PER_BATCH = 4;
    __shared__ __align__(16) uint8_t record_sh[KVAR_N_D64_MAX_RECORD_BYTES];
    __shared__ float rows[TOKENS_PER_BATCH][64];
    if (from_record) {
        const uint4 * src = (const uint4 *) record;
        uint4 * dst = (uint4 *) record_sh;
        for (int i = (int) threadIdx.x; i < record_bytes / (int) sizeof(uint4);
                i += (int) blockDim.x) {
            dst[i] = src[i];
        }
    }
    __syncthreads();
    const int token_lane = (int) threadIdx.x / 64;
    const int dim = (int) threadIdx.x % 64;
    for (int pos_base = 0; pos_base < KVAR_N_DIM; pos_base += TOKENS_PER_BATCH) {
        const int pos = pos_base + token_lane;
        const int cell = group * KVAR_N_DIM + pos;
        float result = 0.0f;
        if (cell < n_kv) {
            if (from_stage) {
                const int64_t stage_pos = stage_base + stage_slot * KVAR_N_DIM + pos;
                result = __half2float(stage[(stage_pos * n_heads + head) * 64 + dim]);
            } else if (from_record) {
                result = kvarn_d64_materialize_record_value<BITS, VALUE>(record_sh, pos, dim);
            }
        }
        if (!emit_rotated) {
            rows[token_lane][dim] = result;
            __syncthreads();
            kvarn_wht_64_lane(rows[token_lane], dim);
            result = rows[token_lane][dim];
            __syncthreads();
        }
        if (cell < n_kv) {
            output[((int64_t(out_stream) * n_kv + cell) * n_heads + head) * 64 + dim] =
                __float2half_rn(result);
        }
    }
}

template<int RECORD_DIM>
static __global__ void kvarn_materialize_kernel(
        const uint8_t * records,
        const half * stage,
        const int64_t * indices,
        const int64_t * live,
        half * output,
        int n_heads,
        int n_kv,
        int stream_start,
        int n_stream,
        int groups_per_stream,
        int record_bytes,
        int bits,
        bool value,
        bool emit_rotated,
        bool swa,
        int head_slices,
        int stage_groups,
        int tail_groups,
        bool eager_records,
        bool read_indirect) {
    const int cell = blockIdx.x;
    const int logical_head = blockIdx.y;
    const int out_stream = blockIdx.z;
    const int dim = threadIdx.x;
    if (cell >= n_kv || out_stream >= n_stream || dim >= RECORD_DIM) {
        return;
    }
    extern __shared__ float shared_rows[];
    float values[4] = {};
    const int64_t encoded = swa ? indices[int64_t(stream_start + out_stream) * n_kv + cell] :
        (read_indirect ? indices[cell] : cell);
    if (encoded != -1) {
        bool explicitly_staged;
        int assigned_slot = -1;
        const int64_t abs_pos = kvarn_read_cell(
                encoded, read_indirect, swa, explicitly_staged, &assigned_slot);
        const int64_t group = abs_pos / KVAR_N_DIM;
        const int64_t pos = abs_pos % KVAR_N_DIM;
        const int64_t live_group = live[2*out_stream + 0];
        const int64_t live_pos = live[2*out_stream + 1];
        const int stream = stream_start + out_stream;
        const int64_t stage_base = int64_t(stream) * KVAR_N_DIM * stage_groups;
        bool from_stage = false;
        bool from_record = false;
        int64_t stage_pos = 0;
        int64_t record_group = 0;
        if (explicitly_staged) {
            from_stage = true;
            const int64_t stage_slot = assigned_slot >= 0 ? assigned_slot :
                group % tail_groups;
            stage_pos = stage_base + stage_slot*KVAR_N_DIM + pos;
        } else if (read_indirect && !swa) {
            from_stage = explicitly_staged;
            from_record = !from_stage;
            stage_pos = stage_base + (group % tail_groups) * KVAR_N_DIM + pos;
            record_group = int64_t(stream) * groups_per_stream + group;
        } else if (eager_records) {
            from_stage = (group == live_group && live_pos < KVAR_N_DIM - 1);
            const bool completed = group < live_group || (group == live_group && live_pos == KVAR_N_DIM - 1);
            from_record = !from_stage && completed && (swa ?
                (group >= 0 && live_group - group < groups_per_stream) :
                (group >= 0 && group < groups_per_stream));
            stage_pos = stage_base + (swa ? group % stage_groups :
                group % tail_groups) * KVAR_N_DIM + pos;
            record_group = int64_t(stream) * groups_per_stream + (swa ? group % groups_per_stream : group);
        } else if (swa) {
            const int64_t stage_begin = live_group >= tail_groups - 1 ? live_group - (tail_groups - 1) : 0;
            from_stage = group >= stage_begin && group <= live_group;
            from_record = !from_stage && group >= 0 && group < stage_begin &&
                live_group - group < groups_per_stream + tail_groups;
            stage_pos = stage_base + (group % stage_groups) * KVAR_N_DIM + pos;
            record_group = int64_t(stream) * groups_per_stream + group % groups_per_stream;
        } else {
            from_stage = group <= live_group &&
                group + (tail_groups - 1) >= live_group;
            from_record = !from_stage && group < live_group && group < groups_per_stream;
            stage_pos = stage_base + (group % tail_groups) * KVAR_N_DIM + pos;
            record_group = int64_t(stream) * groups_per_stream + group;
        }
        for (int slice = 0; slice < head_slices; ++slice) {
            const int h = logical_head * head_slices + slice;
            if (from_stage) {
                values[slice] = __half2float(stage[(stage_pos * n_heads + h) * RECORD_DIM + dim]);
            } else if (from_record) {
                const uint8_t * record = records + (record_group * n_heads + h) * record_bytes;
                values[slice] = kvarn_materialize_record_value<RECORD_DIM>(record, bits, value, int(pos), dim);
            }
        }
    }
    if (!emit_rotated) {
        for (int slice = 0; slice < head_slices; ++slice) {
            shared_rows[slice * RECORD_DIM + dim] = values[slice];
        }
        __syncthreads();
        for (int slice = 0; slice < head_slices; ++slice) {
            if constexpr (RECORD_DIM == 64) {
                kvarn_wht_64_lane(shared_rows + slice * RECORD_DIM, dim);
            } else {
                kvarn_wht_128_lane(shared_rows + slice * RECORD_DIM, dim);
            }
            values[slice] = shared_rows[slice * RECORD_DIM + dim];
        }
        if constexpr (RECORD_DIM == KVAR_N_DIM) {
            kvarn_wht_cross_slices(values, head_slices);
        }
    }
    for (int slice = 0; slice < head_slices; ++slice) {
        const int h = logical_head * head_slices + slice;
        output[((int64_t(out_stream) * n_kv + cell) * n_heads + h) * RECORD_DIM + dim] =
            __float2half_rn(values[slice]);
    }
}

void ggml_cuda_op_kvarn_materialize(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * records = dst->src[0];
    const ggml_tensor * stage = dst->src[1];
    const ggml_tensor * indices = dst->src[2];
    GGML_ASSERT(ggml_is_contiguous(records) && ggml_is_contiguous(stage) &&
        ggml_is_contiguous(indices) && ggml_is_contiguous(dst));
    const int bits = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_BITS);
    const bool value = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_MAT_VALUE) != 0;
    const int stream_start = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_MAT_STREAM_START);
    const int n_stream = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_MAT_N_STREAM);
    const bool emit_rotated = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_MAT_EMIT_ROTATED) != 0;
    const bool swa = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_MAT_SWA) != 0;
    const int head_slices_param = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_HEAD_SLICES);
    const int head_slices = head_slices_param > 0 ? head_slices_param : 1;
    const int stage_groups = kvarn_resolve_stage_groups(dst);
    const int tail_groups = kvarn_resolve_tail_groups(dst, stage_groups);
    const bool eager_records = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_EAGER_RECORDS) != 0;
    const bool read_indirect = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_READ_INDIRECT) != 0;
    const int record_dim = int(stage->ne[0]);
    GGML_ASSERT(record_dim == 64 || record_dim == KVAR_N_DIM);
    GGML_ASSERT(dst->ne[0] == record_dim);
    GGML_ASSERT((record_dim == 64 && head_slices == 1) || record_dim == KVAR_N_DIM);
    const int record_rows = value ? KVAR_N_DIM : record_dim;
    const int record_cols = value ? record_dim : KVAR_N_DIM;
    const size_t expected_record_bytes = size_t(record_rows * record_cols * bits) / 8 +
        size_t(2 * record_rows + record_cols) * sizeof(half);
    GGML_ASSERT(records->ne[0] == (int64_t) expected_record_bytes);
    const int n_total_stream = int(stage->ne[2] / (KVAR_N_DIM * stage_groups));
    const int groups_per_stream = int(records->ne[2] / n_total_stream);
    const int n_heads = int(dst->ne[1]);
    const int n_kv = int(dst->ne[2]);
    GGML_ASSERT(n_heads % head_slices == 0 && stream_start + n_stream <= n_total_stream);
    ggml_cuda_pool_alloc<int64_t> live(ctx.pool(), size_t(2 * n_stream));
    cudaStream_t stream = ctx.stream();
    kvarn_materialize_live_kernel<<<n_stream, 256, 0, stream>>>(
        (const int64_t *) indices->data, int(indices->ne[0]), live.get(), stream_start,
        n_stream, groups_per_stream, swa, read_indirect);
    if (record_dim == 64 && !swa && !read_indirect) {
        const dim3 blocks((n_kv + KVAR_N_DIM - 1) / KVAR_N_DIM, n_heads, n_stream);
#define GGML_CUDA_KVARN_D64_MATERIALIZE(BITS, VALUE) \
        kvarn_d64_materialize_group_kernel<BITS, VALUE><<<blocks, 256, 0, stream>>>( \
            (const uint8_t *) records->data, (const half *) stage->data, live.get(), \
            (half *) dst->data, n_heads, n_kv, stream_start, n_stream, groups_per_stream, \
            int(records->ne[0]), emit_rotated, stage_groups, tail_groups, eager_records)
        if (value) {
            switch (bits) {
                case 2: GGML_CUDA_KVARN_D64_MATERIALIZE(2, true); break;
                case 3: GGML_CUDA_KVARN_D64_MATERIALIZE(3, true); break;
                case 4: GGML_CUDA_KVARN_D64_MATERIALIZE(4, true); break;
                case 5: GGML_CUDA_KVARN_D64_MATERIALIZE(5, true); break;
                case 6: GGML_CUDA_KVARN_D64_MATERIALIZE(6, true); break;
                case 8: GGML_CUDA_KVARN_D64_MATERIALIZE(8, true); break;
                default: GGML_ABORT("invalid KVarN bit width");
            }
        } else {
            switch (bits) {
                case 2: GGML_CUDA_KVARN_D64_MATERIALIZE(2, false); break;
                case 3: GGML_CUDA_KVARN_D64_MATERIALIZE(3, false); break;
                case 4: GGML_CUDA_KVARN_D64_MATERIALIZE(4, false); break;
                case 5: GGML_CUDA_KVARN_D64_MATERIALIZE(5, false); break;
                case 6: GGML_CUDA_KVARN_D64_MATERIALIZE(6, false); break;
                case 8: GGML_CUDA_KVARN_D64_MATERIALIZE(8, false); break;
                default: GGML_ABORT("invalid KVarN bit width");
            }
        }
#undef GGML_CUDA_KVARN_D64_MATERIALIZE
        return;
    }
    const dim3 blocks(n_kv, n_heads / head_slices, n_stream);
#define GGML_CUDA_KVARN_MATERIALIZE(RECORD_DIM) \
    kvarn_materialize_kernel<RECORD_DIM><<<blocks, RECORD_DIM, \
        size_t(head_slices) * RECORD_DIM * sizeof(float), stream>>>( \
        (const uint8_t *) records->data, (const half *) stage->data, (const int64_t *) indices->data, \
        live.get(), (half *) dst->data, n_heads, n_kv, stream_start, n_stream, \
        groups_per_stream, int(records->ne[0]), bits, value, emit_rotated, swa, \
        head_slices, stage_groups, tail_groups, eager_records, read_indirect)
    if (record_dim == 64) {
        GGML_CUDA_KVARN_MATERIALIZE(64);
    } else {
        GGML_CUDA_KVARN_MATERIALIZE(128);
    }
#undef GGML_CUDA_KVARN_MATERIALIZE
}
