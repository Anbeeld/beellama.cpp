// Link with llama-perplexity-impl. No model or backend initialization is needed.
#include "arg.h"
#include "perplexity-full.h"
#include <cstring>
#include <sstream>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <limits>
#include <string>
#include <filesystem>
#include <fstream>

bool perplexity_full_compare_batch(int, const float *, const uint16_t *, const int *, int, int, std::array<double,4> *);
bool perplexity_full_nll_batch(int, const float *, const int *, int, int, double *);
bool perplexity_full_same_file(const std::string &, const std::string &);

int perplexity_full_top1(int n_vocab, const float * logits);
double perplexity_full_encode(int n_vocab, const float * logits, uint16_t * encoded, int target);
std::array<double, 4> perplexity_full_compare(int n_vocab, const float * logits, const uint16_t * encoded, int target);

static void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

static void test_options() {
    auto parse = [](common_params & params, std::vector<std::string> args) {
        args.insert(args.begin() + 1, {"-m", "fixture.gguf"});
        std::vector<char *> argv;
        for (auto & arg : args) { argv.push_back(arg.data()); }
        return common_params_parse(int(argv.size()), argv.data(), params, LLAMA_EXAMPLE_PERPLEXITY);
    };
    for (const char * value : {"-1", "1", "2147483648", "18446744073709551616", "2x", "2.0", " 2", ""}) {
        common_params params;
        require(!parse(params, {"ppl", "--ppl-full-ctx-limit", value}), "invalid limit parsed");
    }
    for (const char * alias : {"--save-all-logits", "--kl-divergence-base"}) {
        common_params params;
        require(parse(params, {"ppl", "--ppl-full", alias, "ref", "--ppl-full-ctx-limit", "2", "--kl-divergence"}),
                "valid comparison failed to parse");
        params.prompt_file = "corpus";
        params.n_ctx = 5;
        require(params.ppl_full_ctx_limit == 2 && params.logits_file == "ref" && perplexity_full_valid_params(params),
                "comparison alias failed");
        params.ppl_full = false;
        require(!perplexity_full(nullptr, params), "limit without full mode");
        params.ppl_full = true;
        params.logits_file.clear();
        require(!perplexity_full(nullptr, params), "missing reference");
        params.logits_file = "ref";
        params.kl_divergence = false;
        require(!perplexity_full(nullptr, params), "partial reference generation");
        params.ppl_full_ctx_limit = 0;
        require(perplexity_full_valid_params(params), "zero limit must allow generation");
        params.kl_divergence = true;
        for (int limit : {-1, 1}) {
            params.ppl_full_ctx_limit = limit;
            require(!perplexity_full(nullptr, params), "invalid resident limit");
        }
    }
}

static void test_windows() {
    perplexity_full_layout layout;
    require(layout.init(100000, 65536) && layout.offset(99999) == 400024LL + 99999LL * 131080,
            "large reference offset truncated");
    const uint64_t max_file = std::numeric_limits<std::streamoff>::max();
    const uint64_t largest = (max_file - 24 + 16) / 20;
    require(layout.init(largest, 3) && !layout.init(largest + 1, 3) && !layout.init(UINT64_MAX, 3),
            "stream size overflow");

    for (uint32_t vocab : {15, 16}) {
        for (int tokens : {2, 6, 7, 11, 14}) {
            require(layout.init(tokens, vocab) && layout.row_bytes == 40, "odd/even row padding");
            // Index-coded rows make every skipped or repeated row observable.
            std::string data(24, 0);
            for (int32_t i = 0; i < tokens; ++i) { data.append(reinterpret_cast<const char *>(&i), 4); }
            for (int i = 0; i < tokens - 1; ++i) {
                const float metadata[] = {float(i), -1.0f};
                data.append(reinterpret_cast<const char *>(metadata), sizeof(metadata));
                data.append(32, 0);
            }
            for (const auto & bad : {data.substr(1), data + "x"}) {
                std::istringstream input(bad);
                require(!perplexity_full_valid_size(input, layout), "wrong reference length accepted");
            }
            std::istringstream short_stream(data.substr(0, 24));
            require(!layout.seek(short_stream, 1), "failed seek accepted");
            for (uint32_t limit : {0, 2, 4, 5, 6}) {
                for (int capacity : {1, 2, 8}) {
                    std::istringstream input(data);
                    require(perplexity_full_valid_size(input, layout), "valid reference rejected");
                    std::vector<int32_t> ids(tokens);
                    input.read(reinterpret_cast<char *>(ids.data()), 4 * tokens);
                    const auto prefix = layout.prefix_length(5, limit);
                    std::vector<int> indices, targets;
                    for (uint64_t first = 0; first < layout.predictions; ) {
                        const auto [position, count, next] = layout.next_batch(first, 5, prefix, capacity);
                        require(count > 0 && count <= capacity && position == int(first % 5) &&
                                position + count <= 5 && next >= first + count, "bad batch boundary");
                        for (int i = 0; i < count; ++i) {
                            uint16_t row[20];
                            input.read(reinterpret_cast<char *>(row), sizeof(row));
                            float scale;
                            std::memcpy(&scale, row, sizeof(scale));
                            require(input && perplexity_full_valid_metadata(row) && scale == float(first + i),
                                    "misaligned reference row");
                            indices.push_back(int(first + i));
                            targets.push_back(ids[first + i + 1]);
                        }
                        if (next > first + count) { require(layout.seek(input, next), "skip failed"); }
                        first = next;
                    }
                    require(input.tellg() == std::streamoff(data.size()), "final suffix not skipped");
                    std::vector<int> expected;
                    for (int i = 0; i < tokens - 1; ++i) {
                        if (!limit || uint32_t(i % 5) < limit) { expected.push_back(i); }
                    }
                    require(indices == expected && indices.size() == layout.scored(5, prefix), "prediction population");
                    if (tokens == 14 && limit == 2) {
                        require(indices == std::vector<int>({0,1,5,6,10,11}) &&
                                targets == std::vector<int>({1,2,6,7,11,12}), "screened indices and targets");
                    }
                }
            }
        }
    }
    for (float invalid : {-1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        uint16_t row[4] = {};
        std::memcpy(row, &invalid, sizeof(invalid));
        require(!perplexity_full_valid_metadata(row), "invalid scale accepted");
    }
}

int main() {
    test_options();
    test_windows();
    require(!perplexity_full_same_file("", ""), "empty output paths must not alias");
    require(perplexity_full_same_file("ppl-path-test.txt", "./ppl-path-test.txt"), "lexical file alias missed");
    require(!perplexity_full_same_file("ppl-path-test.txt", "ppl-other-path.txt"), "distinct paths alias");
#ifdef _WIN32
    require(perplexity_full_same_file("NUL", "nul"), "native null devices must match without canonicalization");
    require(!perplexity_full_same_file("nul", "ppl-path-test.txt"), "native null device aliases regular file");
#endif
    const auto original = std::filesystem::current_path()/"ppl-path-original.fixture";
    const auto linked = std::filesystem::current_path()/"ppl-path-hardlink.fixture";
    require(!std::filesystem::exists(original) && !std::filesystem::exists(linked), "stale alias test fixtures");
    { std::ofstream file(original); file << "preserved input"; require(bool(file), "alias fixture write"); }
    std::filesystem::create_hard_link(original, linked);
    require(perplexity_full_same_file(original.string(),linked.string()), "hard-link alias protection lost");
    std::filesystem::remove(linked); std::filesystem::remove(original);
    std::vector<uint16_t> encoded(8);
    const float uniform[] = {0, 0, 0};
    const float top1_probe[] = {-1, 4, 4};
    require(perplexity_full_top1(3, uniform) == 0, "top1 tie uses first token");
    require(perplexity_full_top1(3, top1_probe) == 1, "candidate top1 token ID");
    require(std::abs(perplexity_full_encode(3, uniform, encoded.data(), 2) - std::log(3.0)) < 1e-6,
            "uniform reference NLL");
    auto result = perplexity_full_compare(3, uniform, encoded.data(), 2);
    require(std::abs(result[0]) < 1e-6 && result[3] == 1, "uniform self KL and top1");
    require(std::abs(result[1] - std::log(3.0)) < 1e-6 && std::abs(result[2] - std::log(3.0)) < 1e-6,
            "uniform base/candidate NLL");

    // Reference tail probabilities below exp(-16) must still contribute to KL.
    const float reference[] = {0, -17, -20};
    const float candidate[] = {0, -30, -40};
    const double z_ref = 1 + std::exp(-17.0) + std::exp(-20.0);
    const double z_candidate = 1 + std::exp(-30.0) + std::exp(-40.0);
    const double expected = std::log(z_candidate / z_ref) +
        (13 * std::exp(-17.0) + 20 * std::exp(-20.0)) / z_ref;
    perplexity_full_encode(3, reference, encoded.data(), 2);
    result = perplexity_full_compare(3, candidate, encoded.data(), 2);
    require(std::abs(result[0] - expected) < 1e-9, "KL must include the full vocabulary tail");
    require(std::abs(result[1] - (20 + std::log(z_ref))) < 1e-5, "no reference clipping at 16");
    result = perplexity_full_compare(3, reference, encoded.data(), 2);
    require(std::abs(result[0]) < 1e-9, "normalized compact-reference self KL floor");

    // Null-output full PPL must retain the exact double-precision NLL without
    // encoding discarded reference rows, and validate every vocabulary entry.
    std::vector<float> nll_logits = {0, -17, -20, 50, 33, 30};
    const int nll_targets[] = {2, 1};
    double nll_values[2];
    for (int threads : {1, 2, 8}) {
        require(perplexity_full_nll_batch(3, nll_logits.data(), nll_targets, 2, threads, nll_values),
                "parallel full NLL rejected finite rows");
        for (int row = 0; row < 2; ++row) {
            require(nll_values[row] == perplexity_full_encode(3, nll_logits.data()+row*3, encoded.data(), nll_targets[row]),
                    "null-output NLL differs from original full reference arithmetic");
        }
        for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
            nll_logits[3] = bad; // Not the target: validation must cover the vocabulary.
            require(!perplexity_full_nll_batch(3, nll_logits.data(), nll_targets, 2, threads, nll_values),
                    "nonfinite nontarget bypassed full NLL validation");
        }
        nll_logits[3] = 50;
    }
    const int invalid_targets[] = {2, 3};
    require(!perplexity_full_nll_batch(3, nll_logits.data(), invalid_targets, 2, 2, nll_values), "invalid full NLL target accepted");
    require(!perplexity_full_nll_batch(0, nll_logits.data(), nll_targets, 2, 2, nll_values), "empty vocabulary accepted");

    {
        const int rows = 257, width = 19;
        std::vector<float> values(rows*width);
        std::vector<int> targets(rows);
        std::vector<double> actual(rows), expected(rows);
        std::vector<uint16_t> scratch(2*((width+1)/2)+4);
        for (int row = 0; row < rows; ++row) {
            targets[row] = (row*7)%width;
            for (int col = 0; col < width; ++col) { values[row*width+col] = float((row*37+col*13)%1000-500)*.125f; }
            expected[row] = perplexity_full_encode(width, values.data()+row*width, scratch.data(), targets[row]);
        }
        for (int threads : {1, 4, 32}) {
            require(perplexity_full_nll_batch(width, values.data(), targets.data(), rows, threads, actual.data()),
                    "multirow full NLL failed");
            require(actual == expected, "parallel NLL row ordering or scalar parity changed");
        }
        for (int index : {0, width+3, rows*width-1}) {
            const float saved = values[index];
            values[index] = std::numeric_limits<float>::quiet_NaN();
            require(!perplexity_full_nll_batch(width, values.data(), targets.data(), rows, 32, actual.data()),
                    "full NLL missed nonfinite first/middle/trailing row");
            values[index] = saved;
        }
    }

    const float shifted[] = {50, 33, 30};
    result = perplexity_full_compare(3, shifted, encoded.data(), 2);
    require(std::abs(result[0]) < 1e-9 && std::abs(result[2] - (20 + std::log(z_ref))) < 1e-6,
            "candidate softmax is shift invariant");
    const float different_top[] = {-2, 0, -1};
    result = perplexity_full_compare(3, different_top, encoded.data(), 1);
    require(result[3] == 0, "top1 disagreement");
    const float even_reference[] = {-4, -3, 0, -2};
    perplexity_full_encode(4, even_reference, encoded.data(), 3);
    result = perplexity_full_compare(4, even_reference, encoded.data(), 3);
    require(std::abs(result[0]) < 1e-8 && result[3] == 1, "even-vocabulary compact row self KL");
    std::vector<float> batch_logits = {0,-30,-40, 50,33,30};
    std::vector<uint16_t> batch_reference(16);
    perplexity_full_encode(3,reference,batch_reference.data(),2);
    perplexity_full_encode(3,reference,batch_reference.data()+8,1);
    const int targets[] = {2,1};
    std::array<double,4> batch_result[2];
    for (int threads : {1,4}) {
        require(perplexity_full_compare_batch(3,batch_logits.data(),batch_reference.data(),targets,2,threads,batch_result),
                "parallel validated comparison rejected finite rows");
        for (int row=0;row<2;++row) {
            require(batch_result[row] == perplexity_full_compare(3,batch_logits.data()+3*row,batch_reference.data()+8*row,targets[row]),
                    "parallel comparison changed any scalar reference result");
        }
    }
    for (int column=0;column<6;++column) {
        const float saved=batch_logits[column];
        batch_logits[column]=std::numeric_limits<float>::quiet_NaN();
        require(!perplexity_full_compare_batch(3,batch_logits.data(),batch_reference.data(),targets,2,4,batch_result),
                "parallel validation missed a NaN in a candidate row");
        batch_logits[column]=std::numeric_limits<float>::infinity();
        require(!perplexity_full_compare_batch(3,batch_logits.data(),batch_reference.data(),targets,2,4,batch_result),
                "parallel validation missed infinity in a candidate row");
        batch_logits[column]=saved;
    }
    std::puts("test-perplexity-full: OK");
}
