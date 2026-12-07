#pragma once

#include "assets.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <cpuid.h>
#include <immintrin.h>
#define MOSS_HAS_X86_F16C 1
#else
#define MOSS_HAS_X86_F16C 0
#endif

namespace moss {

// Round to binary16 and widen again. Retain the sign of zeros and NaNs, and
// use the canonical quiet NaN in the rounded representation.
inline float round_to_fp16(float value) noexcept {
    const auto raw = std::bit_cast<std::uint32_t>(value);
    const auto sign = raw & 0x80000000u;
    const auto magnitude = raw & 0x7fffffffu;
    if (magnitude >= 0x477ff000u) {
        const auto result = magnitude > 0x7f800000u ? 0x7fc00000u : 0x7f800000u;
        return std::bit_cast<float>(sign | result);
    }
    if (magnitude >= 0x38800000u) {
        const auto rounded = (raw + 0xfffu + ((raw >> 13) & 1u)) & ~0x1fffu;
        return std::bit_cast<float>(rounded);
    }
    if (magnitude <= 0x33000000u) {
        return std::bit_cast<float>(sign);
    }
    const auto significand = (raw & 0x7fffffu) | 0x800000u;
    const auto exponent = (raw >> 23) & 0xffu;
    const auto shift = 126u - exponent;
    const auto rounding = (1u << (shift - 1u)) - 1u + ((significand >> shift) & 1u);
    const auto subnormal = (significand + rounding) >> shift;
    return fp16_to_float(static_cast<std::uint16_t>((sign >> 16) | subnormal));
}

namespace half_detail {

inline void decode_scalar(std::span<const std::byte> encoded, std::span<float> output) noexcept {
    for (std::size_t i = 0; i < output.size(); ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, encoded.data() + i * sizeof(bits), sizeof(bits));
        output[i] = fp16_to_float(bits);
    }
}

inline void round_scalar(std::span<float> values) noexcept {
    for (float& value : values) {
        value = round_to_fp16(value);
    }
}

#if MOSS_HAS_X86_F16C
inline bool f16c_available() noexcept {
    static const bool supported = [] {
        unsigned eax, ebx, ecx, edx;
        constexpr unsigned required = bit_F16C | bit_AVX | bit_OSXSAVE;
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || (ecx & required) != required) {
            return false;
        }
        unsigned low, high;
        __asm__("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
        return (low & 0x6u) == 0x6u;  // The OS saves XMM and YMM state.
    }();
    return supported;
}

[[gnu::target("avx,f16c")]] inline void decode_x86(std::span<const std::byte> encoded,
                                                  std::span<float> output) noexcept {
    constexpr std::size_t lanes = 8;
    constexpr std::size_t bytes = lanes * sizeof(std::uint16_t);
    const auto abs_mask = _mm_set1_epi16(0x7fff);
    const auto infinity = _mm_set1_epi16(0x7c00);
    std::size_t i = 0;
    for (; output.size() - i >= lanes; i += lanes) {
        __m128i packed;
        std::memcpy(&packed, encoded.data() + i * sizeof(std::uint16_t), bytes);
        const auto magnitude = _mm_and_si128(packed, abs_mask);
        if (_mm_movemask_epi8(_mm_cmpgt_epi16(magnitude, infinity)) != 0) {
            // F16C quiets signaling NaNs. Preserve the original binary16
            // significand in these rare blocks using the integer decoder.
            decode_scalar(encoded.subspan(i * sizeof(std::uint16_t), bytes), output.subspan(i, lanes));
        } else {
            _mm256_storeu_ps(output.data() + i, _mm256_cvtph_ps(packed));
        }
    }
    decode_scalar(encoded.subspan(i * sizeof(std::uint16_t)), output.subspan(i));
}

[[gnu::target("avx,f16c")]] inline void round_x86(std::span<float> values) noexcept {
    // The VEX converter can set floating-point status flags. Preserve the
    // caller's flags, and use integer rounding when the caller enables traps.
    const auto control = _mm_getcsr();
    constexpr unsigned exception_masks = 0x1f80;
    if ((control & exception_masks) != exception_masks) {
        round_scalar(values);
        return;
    }

    const auto abs_mask = _mm_set1_epi32(0x7fffffff);
    const auto infinity = _mm_set1_epi32(0x7f800000);
    constexpr std::size_t lanes = 8;
    std::size_t i = 0;
    for (; values.size() - i >= lanes; i += lanes) {
        const auto values32 = _mm256_loadu_ps(values.data() + i);
        const auto lower = _mm_castps_si128(_mm256_castps256_ps128(values32));
        const auto upper = _mm_castps_si128(_mm256_extractf128_ps(values32, 1));
        const auto lower_nan = _mm_cmpgt_epi32(_mm_and_si128(lower, abs_mask), infinity);
        const auto upper_nan = _mm_cmpgt_epi32(_mm_and_si128(upper, abs_mask), infinity);
        if (_mm_movemask_epi8(_mm_or_si128(lower_nan, upper_nan)) != 0) {
            round_scalar(values.subspan(i, lanes));
        } else {
            const auto packed = _mm256_cvtps_ph(values32, _MM_FROUND_TO_NEAREST_INT);
            _mm256_storeu_ps(values.data() + i, _mm256_cvtph_ps(packed));
        }
    }
    if (_mm_getcsr() != control) {
        _mm_setcsr(control);
    }
    round_scalar(values.subspan(i));
}
#endif

}  // namespace half_detail

inline bool fp16_bulk_available() noexcept {
#if MOSS_HAS_X86_F16C
    return half_detail::f16c_available();
#else
    return false;
#endif
}

// Decode packed little-endian binary16. Unpacking is exact, including signed
// zero, subnormals and each NaN's sign and significand.
inline void decode_fp16(std::span<const std::byte> encoded, std::span<float> output) {
    if (encoded.size() % sizeof(std::uint16_t) != 0 || output.size() != encoded.size() / sizeof(std::uint16_t)) {
        throw std::invalid_argument("Binary16 input and float output have different element counts");
    }
#if MOSS_HAS_X86_F16C
    if (output.size() >= 8 && half_detail::f16c_available()) {
        half_detail::decode_x86(encoded, output);
        return;
    }
#endif
    half_detail::decode_scalar(encoded, output);
}

inline void round_to_fp16(std::span<float> values) noexcept {
#if MOSS_HAS_X86_F16C
    if (values.size() >= 8 && half_detail::f16c_available()) {
        half_detail::round_x86(values);
        return;
    }
#endif
    half_detail::round_scalar(values);
}

// With FP traps masked, accumulate a binary16 row in separate scratch and round before the next codebook.
// A nonfinite sum leaves the destination untouched for the caller's original scalar path.
inline bool try_accumulate_fp16_row(std::span<const std::byte> packed, std::span<float> destination,
                                    std::span<float> scratch) {
    if (destination.size() != scratch.size()) throw std::invalid_argument("Unexpected codec row scratch size");
    decode_fp16(packed, scratch);
    for (std::size_t c = 0; c < scratch.size(); ++c) scratch[c] = destination[c] + scratch[c];
    const auto finite = [](float value) {
        return (std::bit_cast<std::uint32_t>(value) & 0x7fffffffu) < 0x7f800000u;
    };
    if (!std::ranges::all_of(scratch, finite)) return false;
    round_to_fp16(scratch);
    std::ranges::copy(scratch, destination.begin());
    return true;
}

}  // namespace moss

#undef MOSS_HAS_X86_F16C
