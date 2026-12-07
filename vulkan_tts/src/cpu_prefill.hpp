#pragma once

#include "cpu_prefill_workers.hpp"
#include "half_bulk.hpp"
#include "parallel_ranges.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string_view>

#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <cpuid.h>
#include <immintrin.h>
#define MOSS_CPU_PREFILL_X86 1
#define MOSS_CPU_PREFILL_TARGET [[gnu::target("avx2,fma")]]
#define MOSS_CPU_SPLIT_TARGET [[gnu::target("avx2,no-fma")]]
#define MOSS_CPU_INLINE [[gnu::always_inline]] inline
#else
#define MOSS_CPU_PREFILL_TARGET
#define MOSS_CPU_SPLIT_TARGET
#define MOSS_CPU_INLINE inline
#endif

#if defined(MOSS_CPU_PREFILL_X86) && defined(__x86_64__)
#if defined(__clang__)
#if defined(__linux__) && !defined(__apple_build_version__) && __clang_major__ >= 20
#define MOSS_CPU_PREFILL_CLANG_X86_64 1
#define MOSS_CPU_PREFILL_WIDE 1
#define MOSS_CPU_WIDE_SEPARATE [[gnu::target("avx512f")]]
#elif defined(__MINGW64__) && __clang_major__ >= 20
#define MOSS_CPU_PREFILL_CLANG_X86_64 1
#endif
#else
#define MOSS_CPU_PREFILL_WIDE 1
#define MOSS_CPU_WIDE_SEPARATE [[gnu::target("avx512f,avx2,no-fma,prefer-vector-width=512"), gnu::optimize("fp-contract=off")]]
#endif
#endif

namespace moss::cpu_prefill {

#if defined(MOSS_CPU_PREFILL_X86)
[[gnu::target("sse")]] inline unsigned read_control() noexcept { return _mm_getcsr(); }
#endif

inline bool available() noexcept {
#if defined(MOSS_CPU_PREFILL_X86)
    static const bool supported = [] {
        unsigned a, b, c, d;
        return half_detail::f16c_available() && __get_cpuid(1, &a, &b, &c, &d) && (c & bit_FMA) &&
               __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & bit_AVX2);
    }();
    // Match the default Vulkan rounding and preserve denormal operands/results.
    return supported && (read_control() & 0xffc0u) == 0x1f80u;
#else
    return false;
#endif
}

inline unsigned workers() noexcept {
    const auto limit = host_worker_limit(8);
    // Honor a software Vulkan thread cap when the operator supplied one.
    if (const char* setting = std::getenv("LP_NUM_THREADS")) {
        const std::string_view text(setting);
        unsigned count;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), count);
        if (error == std::errc{} && end == text.data() + text.size()) {
            return std::min(limit, std::max(1u, count));
        }
    }
    return limit;
}

inline bool ordinary_values(std::span<const float> values) {
    return std::all_of(values.begin(), values.end(), [](float value) {
        const auto magnitude = std::bit_cast<std::uint32_t>(value) & 0x7fffffffu;
        return magnitude == 0 || (magnitude >= 0x00800000u && magnitude < 0x7f800000u);
    });
}

// For binary16 activations and binary16 or INT8 weights the product is exact
// in FP32. Both fused and separately rounded Vulkan implementations then
// produce the same ordered sum. Some software ICDs use separate rounding.
inline bool exact_product_inputs(std::span<const float> values) {
    return std::all_of(values.begin(), values.end(), [](float value) {
        const auto magnitude = std::bit_cast<std::uint32_t>(value) & 0x7fffffffu;
        if (magnitude < 0x38800000u) {
            return magnitude == 0 || (magnitude >= 0x33800000u && round_to_fp16(value) == value);
        }
        return magnitude <= 0x477fe000u && (magnitude & 0x1fffu) == 0;
    });
}

enum class Arithmetic : std::uint8_t { Unknown, Fused, Separate, ExactOnly, Unavailable };

// These bounds keep products and differences normal even at the smallest
// binary16 weight. INT8 row scales use the same bounds. Exceptional inputs
// are evaluated by the original Vulkan shader.
inline bool safe_inputs(std::span<const float> values) {
    return std::all_of(values.begin(), values.end(), [](float value) {
        const auto magnitude = std::bit_cast<std::uint32_t>(value) & 0x7fffffffu;
        return magnitude == 0 || (magnitude >= 0x26800000u && magnitude <= 0x58800000u);
    });
}

constexpr unsigned min_tail_batch = 8;
constexpr unsigned max_tail_batch = 15;
constexpr unsigned tail_batch_count = max_tail_batch - min_tail_batch + 1;
constexpr unsigned regular_arithmetic_slots = 2 * 4 * 17;
constexpr unsigned arithmetic_slots = regular_arithmetic_slots + 2 * 4 * tail_batch_count;

constexpr bool tail_batch_supported(unsigned batch) {
    return batch >= min_tail_batch && batch <= max_tail_batch;
}

inline unsigned arithmetic_slot(unsigned rows, unsigned columns, bool quantized, unsigned batch) {
    unsigned layout = 0;
    if (columns == 6144) layout = 3;
    else if (rows == 6144) layout = 2;
    else if (rows == 2048) layout = 1;
    const auto geometry = (quantized ? 4u : 0u) + layout;
    if (tail_batch_supported(batch)) {
        return regular_arithmetic_slots + geometry * tail_batch_count + (batch - min_tail_batch);
    }
    return geometry * 17 + (batch - 16);
}

struct Matrix {
    std::span<const std::byte> values;
    std::span<const float> scales;
    float* output;
    unsigned rows;
    unsigned columns;
    Arithmetic arithmetic = Arithmetic::Unknown;
};

// A separate accumulator for each (sample, row) keeps the original dot-product order.
constexpr unsigned max_columns = 6144;

template<unsigned Rows, unsigned Pitch>
using Sums = std::array<std::array<float, Pitch>, Rows>;

template<unsigned Pitch, unsigned Rows, bool Fuse>
MOSS_CPU_INLINE auto dot_rows(const float* transposed, unsigned columns, const auto& decoded, Sums<Rows, Pitch> sums) {
    for (unsigned k = 0; k < columns; ++k) {
        const auto* inputs = transposed + k * Pitch;
        for (unsigned row = 0; row < Rows; ++row) {
            const float weight = decoded[row][k];
            for (unsigned item = 0; item < Pitch; ++item) {
                if constexpr (Fuse) {
                    sums[row][item] = std::fma(inputs[item], weight, sums[row][item]);
                } else {
                    sums[row][item] += inputs[item] * weight;
                }
            }
        }
    }
    return sums;
}

#if defined(MOSS_CPU_PREFILL_CLANG_X86_64)
constexpr bool use_split_four([[maybe_unused]] bool scaled) noexcept {
#if defined(__MINGW64__)
    // The Windows GNU-target compiler benefits consistently on INT8 projections.
    return scaled;
#else
    return true;
#endif
}

template<unsigned Pitch, unsigned First, unsigned Width, bool Fuse>
MOSS_CPU_INLINE void dot_four_block(const float* transposed, unsigned columns, const auto& decoded,
                                  Sums<4, Pitch>& output) {
    Sums<4, Width> sums{};
    for (unsigned column = 0; column < columns; ++column) {
        const auto* input = transposed + column * Pitch + First;
        for (unsigned row = 0; row < 4; ++row) {
            const float weight = decoded[row][column];
            for (unsigned lane = 0; lane < Width; ++lane) {
                if constexpr (Fuse) sums[row][lane] = std::fma(input[lane], weight, sums[row][lane]);
                else sums[row][lane] += input[lane] * weight;
            }
        }
    }
    for (unsigned row = 0; row < 4; ++row) {
        std::copy_n(sums[row].data(), Width, output[row].data() + First);
    }
}

template<unsigned Pitch, bool Fuse>
MOSS_CPU_INLINE auto dot_four_blocks(const float* inputs, unsigned columns, const auto& weights) {
    // Two sample blocks fit their accumulators in AVX2 registers.
    Sums<4, Pitch> output;
    dot_four_block<Pitch, 0, 16, Fuse>(inputs, columns, weights, output);
    dot_four_block<Pitch, 16, Pitch - 16, Fuse>(inputs, columns, weights, output);
    return output;
}
#endif

template<unsigned Pitch>
MOSS_CPU_PREFILL_TARGET auto fused_four(const float* inputs, unsigned columns, const auto& weights,
                                        [[maybe_unused]] bool scaled) {
#if defined(MOSS_CPU_PREFILL_CLANG_X86_64)
    if constexpr (Pitch == 32) {
        if (use_split_four(scaled)) return dot_four_blocks<Pitch, true>(inputs, columns, weights);
    }
#endif
    return dot_rows<Pitch, 4, true>(inputs, columns, weights, {});
}

template<unsigned Pitch>
MOSS_CPU_SPLIT_TARGET auto separate_four(const float* inputs, unsigned columns, const auto& weights,
                                         [[maybe_unused]] bool scaled) {
#if defined(MOSS_CPU_PREFILL_CLANG_X86_64)
    if constexpr (Pitch == 32) {
        if (use_split_four(scaled)) return dot_four_blocks<Pitch, false>(inputs, columns, weights);
    }
#endif
    return dot_rows<Pitch, 4, false>(inputs, columns, weights, {});
}

#if defined(MOSS_CPU_PREFILL_WIDE)
template<unsigned Pitch>
MOSS_CPU_WIDE_SEPARATE auto separate_eight(const float* inputs, unsigned columns, const auto& weights,
                                          Sums<8, Pitch> sums) {
#if defined(__clang__)
    constexpr unsigned lanes = 16;
    constexpr auto rounding = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    constexpr auto tail = static_cast<__mmask16>((1u << (Pitch - lanes)) - 1u);
    __m512 low[8], high[8];
#pragma clang loop unroll(full)
    for (unsigned row = 0; row < 8; ++row) {
        low[row] = _mm512_loadu_ps(sums[row].data());
        high[row] = _mm512_maskz_loadu_ps(tail, sums[row].data() + lanes);
    }

    for (unsigned column = 0; column < columns; ++column) {
        const auto* input = inputs + column * Pitch;
        const auto x_low = _mm512_loadu_ps(input);
        const auto x_high = _mm512_maskz_loadu_ps(tail, input + lanes);
#pragma clang loop unroll(full)
        for (unsigned row = 0; row < 8; ++row) {
            const auto value = _mm512_set1_ps(weights[row][column]);
            // Embedded rounding enforces separate nearest-even operations.
            const auto product_low = _mm512_mul_round_ps(x_low, value, rounding);
            const auto product_high = _mm512_mul_round_ps(x_high, value, rounding);
            low[row] = _mm512_add_round_ps(low[row], product_low, rounding);
            high[row] = _mm512_add_round_ps(high[row], product_high, rounding);
        }
    }

#pragma clang loop unroll(full)
    for (unsigned row = 0; row < 8; ++row) {
        _mm512_storeu_ps(sums[row].data(), low[row]);
        _mm512_mask_storeu_ps(sums[row].data() + lanes, tail, high[row]);
    }
    return sums;
#else
    return dot_rows<Pitch, 8, false>(inputs, columns, weights, sums);
#endif
}
#endif

template<unsigned Pitch, unsigned Rows>
void project_rows(const Matrix& weights, const float* transposed, unsigned batch, unsigned begin, unsigned end) {
    // Eight rows share each input load. The panel bounds decoded scratch to 64 KiB.
    constexpr unsigned panel_columns = Rows == 8 ? 2048 : max_columns;
    std::array<std::array<float, panel_columns>, Rows> decoded;
    for (unsigned tile = begin; tile < end; ++tile) {
        Sums<Rows, Pitch> sums{};
        for (unsigned start = 0; start < weights.columns; start += panel_columns) {
            const unsigned count = std::min(panel_columns, weights.columns - start);
            for (unsigned r = 0; r < Rows; ++r) {
                const std::size_t offset = std::size_t{tile * Rows + r} * weights.columns + start;
                if (weights.scales.empty()) {
                    decode_fp16(weights.values.subspan(offset * 2, count * 2), std::span(decoded[r]).first(count));
                } else {
                    for (unsigned k = 0; k < count; ++k) {
                        decoded[r][k] = std::bit_cast<std::int8_t>(weights.values[offset + k]);
                    }
                }
            }
            const auto* inputs = transposed + start * Pitch;
            if constexpr (Rows == 4) {
                sums = weights.arithmetic == Arithmetic::Separate
                    ? separate_four<Pitch>(inputs, count, decoded, !weights.scales.empty())
                    : fused_four<Pitch>(inputs, count, decoded, !weights.scales.empty());
            } else {
                sums = separate_eight<Pitch>(inputs, count, decoded, sums);
            }
        }
        for (unsigned r = 0; r < Rows; ++r) {
            const auto row = tile * Rows + r;
            for (unsigned b = 0; b < batch; ++b) {
                weights.output[b * weights.rows + row] =
                    weights.scales.empty() ? sums[r][b] : sums[r][b] * weights.scales[row];
            }
        }
    }
}

template<unsigned Pitch, unsigned Rows = 4>
void project(std::span<const Matrix> matrices, const float* transposed, unsigned batch, WorkerTeam* team) {
    unsigned tiles = 0;
    for (const auto& matrix : matrices) tiles += matrix.rows / Rows;
    // One team covers all projections which share the transposed input.
    std::fenv_t environment;
    const bool saved_environment = std::fegetenv(&environment) == 0;
    auto process = [&](unsigned begin, unsigned end) {
        unsigned offset = 0;
        for (const auto& matrix : matrices) {
            const auto next = offset + matrix.rows / Rows;
            if (begin < next && end > offset) {
                const unsigned first = std::max(begin, offset) - offset;
                const unsigned last = std::min(end, next) - offset;
                if (Rows == 8 && matrix.arithmetic == Arithmetic::Separate) {
                    project_rows<Pitch, Rows>(matrix, transposed, batch, first, last);
                } else {
                    // Fused and exact-product kernels keep their four-row schedule.
                    project_rows<Pitch, 4>(matrix, transposed, batch, first * (Rows / 4), last * (Rows / 4));
                }
            }
            offset = next;
        }
    };
    try {
        if (team) team->run(tiles, process);
        else parallel_ranges<8>(tiles, workers(), process);
    } catch (...) {
        if (saved_environment) std::fesetenv(&environment);
        throw;
    }
    if (saved_environment) std::fesetenv(&environment);
}

inline void project(std::span<const Matrix> matrices, const float* transposed, unsigned batch, unsigned pitch,
                    WorkerTeam* team = nullptr) {
#if defined(MOSS_CPU_PREFILL_WIDE)
    if (__builtin_cpu_supports("avx512f") &&
        std::all_of(matrices.begin(), matrices.end(), [](const Matrix& matrix) { return matrix.rows % 8 == 0; })) {
        if (pitch == 24) project<24, 8>(matrices, transposed, batch, team);
        else project<32, 8>(matrices, transposed, batch, team);
        return;
    }
#endif
    if (pitch == 24) {
        project<24>(matrices, transposed, batch, team);
    } else {
        project<32>(matrices, transposed, batch, team);
    }
}

// Compare complete real outputs to the active shader before choosing its contraction behavior.
template<class Project>
Arithmetic qualify(Matrix matrix, unsigned batch, float* scratch, const Project& invoke) {
    const auto bytes = std::size_t{batch} * matrix.rows * sizeof(float);
    const float* reference = matrix.output;
    matrix.output = scratch;
    matrix.arithmetic = Arithmetic::Separate;
    invoke(std::span(&matrix, 1));
    const bool separate = std::memcmp(scratch, reference, bytes) == 0;
    matrix.arithmetic = Arithmetic::Fused;
    invoke(std::span(&matrix, 1));
    const bool fused = std::memcmp(scratch, reference, bytes) == 0;
    if (fused && separate) return Arithmetic::ExactOnly;
    if (fused) return Arithmetic::Fused;
    if (separate) return Arithmetic::Separate;
    return Arithmetic::Unavailable;
}

inline Arithmetic qualify(Matrix matrix, const float* transposed, unsigned batch, unsigned pitch, float* scratch,
                          WorkerTeam* team = nullptr) {
    return qualify(matrix, batch, scratch, [&](std::span<const Matrix> matrices) {
        project(matrices, transposed, batch, pitch, team);
    });
}

}  // namespace moss::cpu_prefill
#undef MOSS_CPU_WIDE_SEPARATE
#undef MOSS_CPU_PREFILL_CLANG_X86_64
#undef MOSS_CPU_PREFILL_WIDE
#undef MOSS_CPU_INLINE
#undef MOSS_CPU_SPLIT_TARGET
#undef MOSS_CPU_PREFILL_TARGET
#undef MOSS_CPU_PREFILL_X86
