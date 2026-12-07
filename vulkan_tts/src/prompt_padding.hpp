#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <vector>

namespace moss {

inline std::uint32_t leading_positive_zero_pads(std::span<const std::vector<float>> pads) {
    std::uint32_t count = 0;
    for (const auto& pad : pads) {
        if (!std::ranges::all_of(pad, [](float value) { return std::bit_cast<std::uint32_t>(value) == 0; })) {
            break;
        }
        ++count;
    }
    return count;
}

template<class Add>
void for_each_prompt_pad(std::uint32_t codebooks, std::uint32_t zero_prefix, Add add_pad) {
    const auto zero_pads = std::min(codebooks, zero_prefix);
    // The first add rounds the row to FP16. A second handles a negative
    // value that became signed zero. Further positive-zero adds are idempotent.
    for (std::uint32_t i = 0; i < std::min(zero_pads, 2u); ++i) add_pad(i);
    for (std::uint32_t i = zero_pads; i < codebooks; ++i) add_pad(i);
}

}  // namespace moss
