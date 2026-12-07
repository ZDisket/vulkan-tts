#pragma once

#include "assets.hpp"
#include "transformer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace moss::sampling_detail {

struct Candidate {
    std::uint32_t id;
    float logit;
};

inline bool higher_score(Candidate a, Candidate b) {
    return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
}

inline double uniform_draw(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) * 0x1p-53;
}

template <typename Lookup>
std::uint32_t sample_sorted(std::span<double> weights, Lookup candidate_at,
                            const Sampling& opts, std::mt19937_64& rng) {
    const double peak = candidate_at(0).logit;
    double total = 0.0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = std::exp((candidate_at(i).logit - peak) / opts.temperature);
        total += weights[i];
    }
    double cutoff_mass = 0.0;
    std::size_t kept = 0;
    do {
        cutoff_mass += weights[kept++];
    } while (kept < weights.size() && cutoff_mass < opts.top_p * total);
    double selected = uniform_draw(rng) * cutoff_mass;
    for (std::size_t i = 0; i + 1 < kept; ++i) {
        selected -= weights[i];
        if (selected < 0.0) {
            return candidate_at(i).id;
        }
    }
    return candidate_at(kept - 1).id;
}

inline constexpr std::size_t codec_head_limit = 1025;
inline constexpr std::uint32_t codec_partial_sort_limit = 8;
inline constexpr std::size_t codec_merge_history_limit = 192;

inline std::uint32_t fp16_score_key(std::uint32_t bits) {
    const auto magnitude = bits & 0x7fffffffu;
    std::uint32_t code = 0;
    if (magnitude >= 0x38800000u) {
        if (magnitude > 0x477fe000u || (magnitude & 0x1fffu) != 0) return UINT32_MAX;
        code = (magnitude - 0x38000000u) >> 13;
    } else if (magnitude != 0) {
        // A binary16 subnormal is an exact multiple of 2^-24.
        if (magnitude < 0x33800000u) return UINT32_MAX;
        const auto significand = (magnitude & 0x7fffffu) | 0x800000u;
        const auto shift = 126u - (magnitude >> 23);
        code = significand >> shift;
        if ((code << shift) != significand) return UINT32_MAX;
    }
    // Lower keys represent higher scores. Both zeros compare equal.
    return bits >> 31 ? 0x8000u + code : 0x8000u - code;
}

template <unsigned Shift>
void stable_byte_sort(std::span<const std::uint32_t> input, std::span<std::uint32_t> output,
                      std::array<std::uint32_t, 256>& counts) {
    std::uint32_t start = 0;
    for (auto& count : counts) {
        const auto size = count;
        count = start;
        start += size;
    }
    for (const auto rank : input) {
        output[counts[(rank >> Shift) & 255u]++] = rank;
    }
}

template <bool AllowPerturbed = false>
inline std::optional<std::uint32_t> sample_codec_logits(std::span<const float> logits,
                                                       const Sampling& opts, std::mt19937_64& rng) {
    std::array<std::uint32_t, codec_head_limit> ranks;
    std::array<std::uint32_t, 256> low_counts{}, high_counts{};
    std::array<Candidate, AllowPerturbed ? 256 : 0> perturbed;
    std::size_t count = 0;
    std::size_t changed = 0;
    for (std::uint32_t id = 0; id < logits.size(); ++id) {
        if (!std::isfinite(logits[id])) continue;
        const auto key = fp16_score_key(std::bit_cast<std::uint32_t>(logits[id]));
        if (key == UINT32_MAX) {
            if constexpr (AllowPerturbed) {
                if (changed == perturbed.size()) return std::nullopt;
                perturbed[changed++] = {id, logits[id]};
                continue;
            } else {
                return std::nullopt;
            }
        }
        ranks[count++] = (key << 16) | id;
        ++low_counts[key & 255u];
        ++high_counts[key >> 8];
    }
    const auto total = count + changed;
    if (!total) {
        throw std::runtime_error("Transformer produced no valid samples");
    }

    // IDs begin in ascending order. Stable passes maintain that order for ties.
    std::array<std::uint32_t, codec_head_limit> scratch;
    auto order = std::span(ranks).first(count);
    auto temporary = std::span(scratch).first(count);
    stable_byte_sort<16>(order, temporary, low_counts);
    stable_byte_sort<24>(temporary, order, high_counts);
    std::array<double, codec_head_limit> weights;
    auto included = total;
    if constexpr (AllowPerturbed) {
        if (opts.top_k) included = std::min<std::size_t>(included, opts.top_k);
        if (changed) {
            // Keep the binary16 ordering and merge the exact float32 penalty results.
            std::sort(perturbed.begin(), perturbed.begin() + changed, higher_score);
            std::size_t half = 0;
            std::size_t other = 0;
            for (std::size_t i = 0; i < included; ++i) {
                if (half == count) {
                    scratch[i] = perturbed[other++].id;
                } else {
                    const auto id = ranks[half] & 0xffffu;
                    if (other < changed && higher_score(perturbed[other], {id, logits[id]})) {
                        scratch[i] = perturbed[other++].id;
                    } else {
                        scratch[i] = id;
                        ++half;
                    }
                }
            }
            return sample_sorted(std::span(weights).first(included), [&](std::size_t i) {
                const auto id = scratch[i];
                return Candidate{id, logits[id]};
            }, opts, rng);
        }
    }
    return sample_sorted(std::span(weights).first(included), [&](std::size_t i) {
        const auto id = order[i] & 0xffffu;
        return Candidate{id, logits[id]};
    }, opts, rng);
}

inline std::uint32_t sample_small_top_k(std::span<const float> logits, const Sampling& opts,
                                       std::mt19937_64& rng) {
    std::array<Candidate, codec_head_limit> candidates;
    std::size_t count = 0;
    for (std::uint32_t id = 0; id < logits.size(); ++id) {
        if (std::isfinite(logits[id])) candidates[count++] = {id, logits[id]};
    }
    if (!count) throw std::runtime_error("Transformer produced no valid samples");
    const auto included = std::min<std::size_t>(count, opts.top_k);
    std::partial_sort(candidates.begin(), candidates.begin() + included, candidates.begin() + count, higher_score);
    std::array<double, codec_partial_sort_limit> weights;
    return sample_sorted(std::span(weights).first(included), [&](std::size_t i) { return candidates[i]; }, opts, rng);
}

inline constexpr std::uint32_t text_heap_limit = 64;

inline std::uint32_t sample_text_small_k(std::span<const float> logits, const Sampling& options,
                                         std::mt19937_64& rng) {
    std::array<Candidate, text_heap_limit> heap;
    std::size_t size = 0;
    for (std::uint32_t id = 0; id < logits.size(); ++id) {
        const auto score = logits[id];
        if (!std::isfinite(score)) continue;
        if (size < options.top_k) {
            heap[size++] = {id, score};
            std::push_heap(heap.begin(), heap.begin() + size, higher_score);
        } else if (score > heap.front().logit) {
            // Earlier IDs have precedence on tied scores.
            std::pop_heap(heap.begin(), heap.begin() + size, higher_score);
            heap[size - 1] = {id, score};
            std::push_heap(heap.begin(), heap.begin() + size, higher_score);
        }
    }
    if (!size) throw std::runtime_error("Transformer produced no valid samples");
    std::sort_heap(heap.begin(), heap.begin() + size, higher_score);
    std::array<double, text_heap_limit> weights;
    return sample_sorted(std::span(weights).first(size), [&](std::size_t i) { return heap[i]; }, options, rng);
}

// A text head can contain thousands of identical rounded logits. Track their
// counts and compute an exponential once per distinct score.
inline std::optional<std::uint32_t> sample_text_runs(std::span<const float> logits,
                                                     const Sampling& options, std::mt19937_64& rng) {
    struct Run { float score; std::uint32_t length; double weight; };
    std::vector<std::uint32_t> counts(65536, 0);
    std::uint32_t distinct = 0;
    std::uint32_t finite = 0;
    for (float logit : logits) {
        if (!std::isfinite(logit)) continue;
        const auto key = fp16_score_key(std::bit_cast<std::uint32_t>(logit));
        if (key == UINT32_MAX) return std::nullopt;
        if (counts[key] == 0) ++distinct;
        ++counts[key];
        ++finite;
    }
    if (!finite) throw std::runtime_error("Transformer produced no valid samples");

    auto remaining = options.top_k ? std::min(finite, options.top_k) : finite;
    std::vector<Run> runs;
    runs.reserve(std::min(remaining, distinct));
    double total = 0;
    for (std::uint32_t key = 0; remaining; ++key) {
        if (!counts[key]) continue;
        const auto length = std::min(counts[key], remaining);
        // Undo fp16_score_key. Equal positive and negative zeros share a run.
        const auto bits = key > 0x8000u ? key : 0x8000u - key;
        const float score = fp16_to_float(static_cast<std::uint16_t>(bits));
        const double peak = runs.empty() ? score : runs.front().score;
        const auto weight = std::exp((score - peak) / options.temperature);
        runs.push_back({score, length, weight});
        // Adding each occurrence in order preserves the reference FP64 sum.
        for (std::uint32_t i = 0; i < length; ++i) total += weight;
        remaining -= length;
    }
    const double cutoff = options.top_p * total;
    double mass = 0;
    std::uint32_t kept = 0;
    for (const auto& run : runs) {
        for (std::uint32_t i = 0; i < run.length; ++i) {
            mass += run.weight;
            ++kept;
            if (mass >= cutoff) break;
        }
        if (mass >= cutoff) break;
    }
    auto selected = uniform_draw(rng) * mass;
    for (const auto& run : runs) {
        for (std::uint32_t i = 0; i < run.length; ++i) {
            if (--kept == 0 || (selected -= run.weight) < 0) {
                // Resolve ties in ascending token ID without storing a sorted
                // copy of the vocabulary.
                auto offset = i;
                for (std::uint32_t id = 0; id < logits.size(); ++id) {
                    if (logits[id] != run.score) continue;
                    if (offset == 0) return id;
                    --offset;
                }
                throw std::logic_error("Missing ranked text token");
            }
        }
    }
    throw std::logic_error("Missing text sample");
}

inline std::uint32_t sample_logits(std::span<float> logits, const Sampling& opts, std::mt19937_64& rng,
                                  std::span<const std::uint8_t> seen) {
    if (opts.temperature == 0.0f) {
        return static_cast<std::uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    if (logits.size() <= codec_head_limit && !opts.top_k && opts.repetition_penalty == 1.0f) {
        if (const auto choice = sample_codec_logits(logits, opts, rng)) {
            return *choice;
        }
    }
    std::size_t seen_count = 0;
    if (opts.repetition_penalty != 1.0f) {
        for (std::size_t i = 0; i < seen.size(); ++i) {
            if (seen[i]) {
                logits[i] = logits[i] < 0 ? logits[i] * opts.repetition_penalty : logits[i] / opts.repetition_penalty;
                ++seen_count;
            }
        }
    }
    if (opts.top_k == 1) {
        std::uint32_t winner = UINT32_MAX;
        float peak = -std::numeric_limits<float>::infinity();
        for (std::uint32_t i = 0; i < logits.size(); ++i) {
            if (std::isfinite(logits[i]) && logits[i] > peak) {
                peak = logits[i];
                winner = i;
            }
        }
        if (winner == UINT32_MAX) throw std::runtime_error("Transformer produced no valid samples");
        (void)rng();
        return winner;
    }
    if ((opts.top_k || opts.repetition_penalty != 1.0f) && logits.size() <= codec_head_limit) {
        if (opts.top_k && opts.top_k <= codec_partial_sort_limit) {
            return sample_small_top_k(logits, opts, rng);
        }
        if (seen_count <= codec_merge_history_limit) {
            if (const auto choice = sample_codec_logits<true>(logits, opts, rng)) return *choice;
        }
    }
    // The vocabulary head is substantially larger than any codec head.
    if (logits.size() >= 32768) {
        if (opts.top_k && opts.top_k <= text_heap_limit) return sample_text_small_k(logits, opts, rng);
        if (const auto sample = sample_text_runs(logits, opts, rng)) return *sample;
    }
    std::vector<Candidate> candidates;
    candidates.reserve(logits.size());
    for (std::uint32_t id = 0; id < logits.size(); ++id) {
        if (std::isfinite(logits[id])) {
            candidates.push_back({id, logits[id]});
        }
    }
    if (candidates.empty()) {
        throw std::runtime_error("Transformer produced no valid samples");
    }
    if (opts.top_k > 0 && opts.top_k < candidates.size()) {
        std::nth_element(candidates.begin(), candidates.begin() + opts.top_k, candidates.end(), higher_score);
        candidates.resize(opts.top_k);
    }
    std::sort(candidates.begin(), candidates.end(), higher_score);
    std::vector<double> weights(candidates.size());
    return sample_sorted(weights, [&](std::size_t i) { return candidates[i]; }, opts, rng);
}

}  // namespace moss::sampling_detail
