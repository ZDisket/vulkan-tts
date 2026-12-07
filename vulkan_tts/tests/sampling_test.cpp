#include "assets.hpp"
#include "sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using moss::Sampling;
using moss::sampling_detail::Candidate;

std::uint32_t comparison_sample(std::vector<float>& logits, const Sampling& options, std::mt19937_64& rng,
                                 std::span<const std::uint8_t> seen) {
    if (options.temperature == 0.0f) {
        return static_cast<std::uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    if (options.repetition_penalty != 1.0f) {
        for (std::size_t i = 0; i < seen.size(); ++i) {
            if (seen[i]) {
                logits[i] = logits[i] < 0.0f ? logits[i] * options.repetition_penalty
                                            : logits[i] / options.repetition_penalty;
            }
        }
    }
    std::vector<Candidate> sorted;
    for (std::uint32_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) sorted.push_back({i, logits[i]});
    }
    std::sort(sorted.begin(), sorted.end(), [](Candidate a, Candidate b) {
        return a.logit == b.logit ? a.id < b.id : a.logit > b.logit;
    });
    if (options.top_k > 0 && options.top_k < sorted.size()) {
        sorted.resize(options.top_k);
    }
    std::vector<double> weights(sorted.size());
    return moss::sampling_detail::sample_sorted(weights, [&](std::size_t i) { return sorted[i]; }, options, rng);
}

void check_sampling(const std::vector<float>& logits, const Sampling& options,
                    std::span<const std::uint8_t> seen = {}) {
    std::mt19937_64 expected_rng(42), actual_rng(42);
    for (unsigned trial = 0; trial < 8; ++trial) {
        auto input = logits;
        auto expected_logits = logits;
        const auto expected = comparison_sample(expected_logits, options, expected_rng, seen);
        const auto actual = moss::sampling_detail::sample_logits(input, options, actual_rng, seen);
        if (actual != expected || actual_rng != expected_rng ||
            std::memcmp(input.data(), expected_logits.data(), input.size() * sizeof(float))) {
            throw std::runtime_error("Sampled token, adjusted logits or RNG state changed");
        }
    }
}

void test_binary16_keys() {
    for (std::uint32_t bits = 0; bits <= 0xffffu; ++bits) {
        const auto value = moss::fp16_to_float(static_cast<std::uint16_t>(bits));
        const auto magnitude = bits & 0x7fffu;
        const auto expected = !std::isfinite(value) ? UINT32_MAX
            : (bits >> 15 ? 0x8000u + magnitude : 0x8000u - magnitude);
        const auto key = moss::sampling_detail::fp16_score_key(std::bit_cast<std::uint32_t>(value));
        if (key != expected) throw std::runtime_error("Wrong binary16 sampling score order");
    }
}

}  // namespace

int main() {
    try {
        test_binary16_keys();
        constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
        constexpr auto infinity = std::numeric_limits<float>::infinity();
        std::vector<float> logits(1025);
        std::mt19937_64 data_rng(1337);
        for (auto& logit : logits) {
            logit = moss::fp16_to_float(static_cast<std::uint16_t>(0x3600u + data_rng() % 128u));
        }
        logits[0] = nan;
        logits[1] = -infinity;
        logits[2] = infinity;
        logits[3] = 0.0f;
        logits[4] = -0.0f;
        logits[5] = 0x1p-24f;
        logits[6] = -0x1p-24f;
        check_sampling(logits, Sampling{});
        check_sampling(logits, {0.0f, 1.0f, 0, 1.0f});
        check_sampling(std::vector<float>(1025, -0.0f), {0.8f, 0.92f, 0, 1.0f});
        check_sampling(logits, {0.8f, 1.0f, 12, 1.0f});
        check_sampling(logits, {0.8f, 1.0f, 1, 1.0f});

        std::vector<std::uint8_t> seen(logits.size(), 0);
        seen[5] = seen[6] = seen[14] = seen[82] = 1;
        check_sampling(logits, {0.8f, 0.92f, 0, 1.17f}, seen);
        check_sampling(logits, {0.8f, 0.92f, 8, 1.17f}, seen);
        std::fill(seen.begin(), seen.end(), 1);
        check_sampling(logits, {0.8f, 0.92f, 32, 1.17f}, seen);
        logits[7] = 0x1.8p-24f;
        check_sampling(logits, Sampling{});
        logits.push_back(0.5f);
        check_sampling(logits, Sampling{});
        check_sampling(logits, {0.8f, 0.92f, 32, 1.17f}, seen);

        check_sampling(logits, {0.8f, 0.92f, 1, 1.17f}, seen);
        std::vector<float> text(151000, -infinity);
        text[0] = nan;
        text[1] = infinity;
        text[1024] = -0.0f;
        text.back() = 0.0f;
        check_sampling(text, {0.4f, 0.7f, 1, 1.0f});

        std::vector<float> vocabulary(32785);
        for (std::size_t id = 0; id < vocabulary.size(); ++id) {
            const auto word = static_cast<std::uint16_t>(data_rng() % 1024 + 0x3800u);
            vocabulary[id] = id % 13 == 0 ? -0.f : moss::fp16_to_float(word);
        }
        vocabulary[0] = nan;
        vocabulary[1] = infinity;
        vocabulary.back() = -infinity;
        for (const auto k : {0u, 2u, 8u, 9u, 64u, 65u, 4096u, 99999u}) {
            check_sampling(vocabulary, {0.8f, 0.92f, k, 1.0f});
        }
        vocabulary[8] = 1.1234567f;
        check_sampling(vocabulary, {0.8f, 0.92f, 0, 1.0f});

        std::array invalid{nan, infinity, -infinity};
        std::mt19937_64 rng(42);
        const auto before = rng;
        const std::array<std::uint8_t, 3> invalid_seen{1, 1, 1};
        for (const auto& options : {Sampling{}, Sampling{0.8f, 1.0f, 1, 1.0f}, Sampling{0.8f, 1.0f, 1, 1.17f}}) {
            try {
                moss::sampling_detail::sample_logits(invalid, options, rng, invalid_seen);
            } catch (const std::runtime_error&) {
                if (rng == before) continue;
            }
            throw std::runtime_error("Empty sampling distribution must fail before drawing RNG");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
