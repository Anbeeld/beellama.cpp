#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

int main() {
    ggml_backend_load_all();
    const auto dev = ggml_backend_dev_by_name("CUDA0");
    if (!dev) {
        return 77;
    }
    const auto reg = ggml_backend_dev_backend_reg(dev);
    using greedy_ids_async = bool (*)(ggml_backend_t, const ggml_tensor *, void *);
    const auto greedy_ids = reinterpret_cast<greedy_ids_async>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_greedy_ids_async"));
    GGML_ASSERT(greedy_ids != nullptr);
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    GGML_ASSERT(backend);

    constexpr int width = 4103;
    constexpr auto inf = std::numeric_limits<float>::infinity();
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    constexpr std::array<int32_t, 7> expected = { 4100, -1, -1, -1, -1, -1, 2 };

    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
    auto * tensor = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, expected.size());
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    GGML_ASSERT(buffer);

    std::vector<float> logits(width * expected.size(), -inf);
    logits[4100] = 2.0f;                          // finite winner in the second tile
    logits[width + 3] = logits[width + 4100] = 0;  // tie across tiles
    logits[2 * width + 2] = logits[2 * width + 3] = 2.0f;
    logits[3 * width + 2] = nan;
    logits[3 * width + 3] = 3.0f;
    logits[4 * width + 2] = inf;
    logits[6 * width + 2] = -1.0f;                // finite negative winner
    ggml_backend_tensor_set(tensor, logits.data(), 0, ggml_nbytes(tensor));

    std::array<int32_t, expected.size()> ids = {};
    GGML_ASSERT(greedy_ids(backend.get(), tensor, ids.data()));
    ggml_backend_synchronize(backend.get());
    GGML_ASSERT(ids == expected);
}
