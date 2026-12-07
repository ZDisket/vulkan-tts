#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace moss {

inline void encode_pcm16le(std::span<const float> samples, std::span<std::uint16_t> output, bool nearest) {
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == sizeof(std::uint32_t));
    if (output.size() < samples.size()) throw std::invalid_argument("Insufficient PCM output space");
    std::uint32_t largest = 0;
    for (const auto value : samples) {
        largest = std::max(largest, std::bit_cast<std::uint32_t>(value) & 0x7fffffffu);
    }
    if (largest >= std::bit_cast<std::uint32_t>(std::numeric_limits<float>::infinity())) {
        throw std::runtime_error("Vocoder produced a non-finite sample");
    }
    if (nearest && largest <= std::bit_cast<std::uint32_t>(1.0f)) {
        std::transform(samples.begin(), samples.end(), output.begin(), [](float value) {
            // Keep the original FP32 scale. The double bias preserves the half-integer rounding boundary.
            const double scaled = static_cast<double>(value * 32767.0f);
            return static_cast<std::uint16_t>(static_cast<std::int32_t>(scaled + std::copysign(0.5, scaled)));
        });
    } else {
        std::transform(samples.begin(), samples.end(), output.begin(), [](float value) {
            return static_cast<std::uint16_t>(std::lround(std::clamp(value, -1.0f, 1.0f) * 32767.0f));
        });
    }
    if constexpr (std::endian::native != std::endian::little) {
        for (auto& value : output.first(samples.size())) {
            value = static_cast<std::uint16_t>((value << 8) | (value >> 8));
        }
    }
}

}  // namespace moss
