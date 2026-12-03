#pragma once

#include <cstdint>

// Compare concrete kernels in units of warp-level tile passes, not locally
// calibrated microseconds. Occupancy supplies the device-dependent wave count.
// This is a structural heuristic, not a cross-device latency prediction.
inline int64_t ggml_cuda_kvarn_geometry_work(
        int waves, int split_tokens, int head_dim, int nwarps, int /*gqa_blocks*/) {
    const int slices = head_dim == 64 ? 1 : head_dim / 128;
    const int chunks = split_tokens / 16;
    const int k_passes = (chunks * slices + nwarps - 1) / nwarps;
    const int v_passes = ((head_dim + 16 * nwarps - 1) / (16 * nwarps)) * chunks;
    // Query/axis preparation is repeated for every CTA, independent of split
    // length. Count one pass for each of K and V, alongside their tile loops.
    return int64_t(waves) * (k_passes + v_passes + 2);
}

// Upstream stops adding parallel work once wave efficiency is at least 95%.
// Apply that same tolerance to the structural work estimate: near-equivalent
// geometries favor less partial-output/combine traffic, rather than oscillating
// with the rounded last wave. A substantial work difference still wins.
inline bool ggml_cuda_kvarn_geometry_better(
        int64_t work, int64_t best_work, int splits, int best_splits,
        int efficiency, int best_efficiency,
        bool populated = true, bool best_populated = true) {
    // As in the unsplit-grid guard, first retain at least two resident waves
    // of independent work when a candidate can provide them. Fewer CTAs do
    // not help if they remove the parallelism needed to hide memory latency.
    if (populated != best_populated) {
        return populated;
    }
    if (work * 100 < best_work * 95) {
        return true;
    }
    if (best_work * 100 < work * 95) {
        return false;
    }
    if (splits != best_splits) {
        return splits < best_splits;
    }
    return work < best_work || (work == best_work && efficiency > best_efficiency);
}

// Launch bounds are a compiler resource policy, not measured occupancy. Keep
// the sm_86/sm_120 four-block register target on architectures with the same
// 1536-thread SM ceiling and 64K-register budget (CUDA Programming Guide,
// compute-capability tables). Cap it for wider CTAs; other architectures keep
// the upstream MMA configuration's target. See docs/gpu-dispatch.md.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int ggml_cuda_kvarn_min_blocks(int cc, int nthreads, int upstream_target) {
    switch (cc) {
        case 860:
        case 870:
        case 890:
        case 1100:
        case 1200:
        case 1210:
            return 1536 / nthreads < 4 ? 1536 / nthreads : 4;
        default:
            return upstream_target;
    }
}

namespace ggml_cuda_kvarn_split_detail {
template<int Gqa, int SplitTokens, int Warps, int QueryTile = 1>
struct shape {
    static constexpr int gqa = Gqa;
    static constexpr int split_tokens = SplitTokens;
    static constexpr int nwarps = Warps;
    static constexpr int q_tile = QueryTile;
};

template<typename... Shapes, typename Visitor>
inline bool visit(const Visitor & visitor) {
    return (visitor(Shapes{}) || ...);
}
} // namespace ggml_cuda_kvarn_split_detail

// This is the set of split kernels, in selector order. Both occupancy
// selection and launch must use it: a launch-only template reference is
// enough for NVCC to emit a kernel that the selector can never return.
// Return true from a visitor to stop at the first matching shape.
template<int D, typename Visitor>
inline bool ggml_cuda_kvarn_visit_split_shapes(const Visitor & visitor) {
    using namespace ggml_cuda_kvarn_split_detail;
    if constexpr (D == 64) {
        return visit<
            shape<4, 64, 4>,
            shape<4, 128, 8>,
            shape<4, 128, 4>,
            shape<6, 64, 4>,
            shape<8, 64, 4>,
            shape<6, 128, 8>,
            shape<8, 128, 8>,
            shape<6, 128, 4>,
            shape<8, 128, 4>>(visitor);
    } else if constexpr (D == 512) {
        return visit<
            shape<6, 64, 8>,
            shape<8, 64, 8>,
            shape<6, 64, 16>,
            shape<8, 64, 16>>(visitor);
    } else if constexpr (D == 256) {
        return visit<
            shape<6, 64, 8>,
            shape<8, 64, 8>,
            // Сплит на 128 токенов совпадает с группой записи: постоянная цена
            // блока (загрузка Q, осей, последовательный расчёт zq, барьеры)
            // раскладывается на вдвое большее число токенов, а число сплитов —
            // и вместе с ним буфер частичных сумм и работа объединения — вдвое
            // падает. Разделяемой памяти нужно на ~5 КиБ больше, четыре блока на
            // мультипроцессор при этом сохраняются.
            shape<6, 128, 8>,
            shape<8, 128, 8>,
            // Тайл на две строки запроса — ТОЛЬКО со сплитом 128, и вот почему.
            //
            // Буфер частичных сумм имеет размер n_splits * n_q * n_q_heads * D: он
            // пропорционален числу сплитов. Сплит 64 удваивает число сплитов, а
            // значит и запись этого буфера, и его чтение объединяющим ядром. При
            // n_kv=60000, n_q=2, 24 головах и D=256 это 46 МБ против 23 на каждый
            // вызов внимания.
            //
            // ЗАМЕРЕНО. Первая версия правки сажала тайл на сплит 64, потому что там
            // хватало разделяемой памяти. При РАВНОМ числе блоков и равном числе
            // волн (12 против 12, n_q=2, глубина 60000) она дала 27.58 против 46.14
            // tok/s: лишний трафик буфера съел всю экономию на распаковке и добавил
            // сверху. Экономия на распаковке реальна, но она вдвое меньше того, что
            // стоит удвоение частичных сумм.
            //
            // Бюджет разделяемой памяти при сплите 128 (числа из cuobjdump):
            //   MAX_GQA 6, тайл 1: 13632, вторая строка добавляет 9024 -> 22656, влезает
            //   MAX_GQA 8, тайл 1: 16256, вторая строка добавляет 10624 -> 26880, нет
            // Порог четырёх блоков на мультипроцессор — 25344 байта. Поэтому широкий
            // тайл существует только в варианте на шесть голов GQA; при gqa_ratio 6
            // этого ровно достаточно, чтобы обойтись одним блоком по головам.
            shape<6, 128, 8, 2>,
            // Тайл на три строки укладывает типичный шаг MTP (n_q = 3) в один блок
            // вместо двух, но просит 31680 байт разделяемой памяти — это три блока
            // на мультипроцессор вместо четырёх. Размен проверяется замером.
            shape<6, 128, 8, 3>>(visitor);
    } else if constexpr (D == 128) {
        return visit<
            // Small Qwen3 models use GQA2/GQA4. Exact-width CTA shapes avoid
            // reserving score accumulators and registers for six or eight query
            // heads that do not exist, improving occupancy on latency-bound decode.
            shape<2, 64, 4>,
            shape<4, 64, 4>,
            shape<2, 128, 8>,
            shape<4, 128, 8>,
            shape<6, 64, 4>,
            shape<8, 64, 4>>(visitor);
    } else {
        return false;
    }
}
