#pragma once

#include "common.h"

#include <algorithm>
#include <istream>
#include <limits>

bool perplexity_full_valid_params(const common_params & params);
bool perplexity_full(llama_context * ctx, const common_params & params, uint64_t * scored_predictions = nullptr);

struct perplexity_full_layout {
    uint64_t predictions;
    uint64_t row_bytes;
    uint64_t data_offset;

    bool init(uint64_t tokens, uint32_t vocab) {
        static_assert(sizeof(llama_token) == 4, "_logitF1 uses int32 tokens");
        const uint64_t max_file = std::numeric_limits<std::streamoff>::max();
        if (tokens < 2 || !vocab || tokens > (max_file - 24) / sizeof(llama_token)) {
            return false;
        }
        predictions = tokens - 1;
        row_bytes = 8 + 4 * ((uint64_t(vocab) + 1) / 2);
        data_offset = 24 + tokens * sizeof(llama_token);
        return predictions <= (max_file - data_offset) / row_bytes;
    }

    // init bounds all offsets through the end of the final row.
    std::streamoff offset(uint64_t row) const {
        return std::streamoff(data_offset + row * row_bytes);
    }

    bool seek(std::istream & reference, uint64_t row) const {
        if (row > predictions) { return false; }
        const auto target = offset(row);
        reference.seekg(target, std::ios::beg);
        return reference && reference.tellg() == target && reference.good();
    }

    static uint32_t prefix_length(uint32_t context, uint32_t limit) {
        return limit ? std::min(context, limit) : context;
    }

    uint64_t scored(uint32_t context, uint32_t prefix) const {
        return predictions / context * prefix + std::min<uint64_t>(predictions % context, prefix);
    }

    struct batch {
        int position;
        int count;
        uint64_t next;
    };

    batch next_batch(uint64_t first, uint32_t context, uint32_t prefix, int capacity) const {
        const uint32_t position = uint32_t(first % context);
        const uint64_t remaining = std::min<uint64_t>(context - position, predictions - first);
        const int count = int(std::min<uint64_t>({remaining, prefix - position, uint64_t(capacity)}));
        return {int(position), count, first + (position + count == prefix ? remaining : uint64_t(count))};
    }
};

bool perplexity_full_valid_size(std::istream & reference, const perplexity_full_layout & layout);
bool perplexity_full_valid_metadata(const uint16_t * row);
