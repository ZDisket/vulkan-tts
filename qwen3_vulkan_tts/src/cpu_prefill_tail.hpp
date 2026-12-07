#pragma once

#include "cpu_prefill.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <span>
#include <stdexcept>

#if defined(__x86_64__) && !defined(_MSC_VER)
#if defined(__clang__) && !defined(__apple_build_version__) && __clang_major__ >= 20
#define MOSS_TAIL_AVX512 [[gnu::target("avx512f,avx2,fma")]]
#elif !defined(__clang__) && defined(__GNUC__)
#define MOSS_TAIL_AVX512 [[gnu::target("avx512f,avx2,fma,prefer-vector-width=512"), gnu::optimize("fp-contract=off")]]
#endif
#endif

#if defined(__x86_64__) && !defined(_MSC_VER)
#if defined(__clang__) && !defined(__apple_build_version__) && __clang_major__ >= 20
#define MOSS_TAIL_AVX2_INT8 [[gnu::target("avx2,fma")]]
#elif !defined(__clang__) && defined(__GNUC__)
#define MOSS_TAIL_AVX2_INT8 [[gnu::target("avx2,fma"), gnu::optimize("fp-contract=off")]]
#endif
#endif

namespace moss::cpu_prefill_tail {

constexpr unsigned pitch = 16;
using cpu_prefill::Matrix;
using cpu_prefill::WorkerTeam;

inline bool has_wide() noexcept {
#if defined(MOSS_TAIL_AVX512)
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}

inline constexpr bool narrow_int8_compiled =
#if defined(MOSS_TAIL_AVX2_INT8)
    true;
#else
    false;
#endif

#if defined(MOSS_TAIL_AVX512) || defined(MOSS_TAIL_AVX2_INT8)

constexpr unsigned rows_per_tile = 4;
using Decoded = std::array<std::array<float, cpu_prefill::max_columns>, rows_per_tile>;
using Totals = std::array<std::array<float, pitch>, rows_per_tile>;

template<unsigned Pack>
[[gnu::always_inline]] inline void decode_tile(const Matrix& matrix, unsigned tile, Decoded& decoded) {
    for (unsigned row = 0; row < rows_per_tile; ++row) {
        const auto offset = std::size_t{tile * rows_per_tile + row} * matrix.columns;
        if constexpr (Pack == 2) {
            decode_fp16(matrix.values.subspan(offset * 2, matrix.columns * 2),
                        std::span(decoded[row]).first(matrix.columns));
        } else {
            for (unsigned column = 0; column < matrix.columns; ++column) {
                decoded[row][column] = std::bit_cast<std::int8_t>(matrix.values[offset + column]);
            }
        }
    }
}

#if defined(MOSS_TAIL_AVX512)

template<bool Fused>
MOSS_TAIL_AVX512 [[gnu::always_inline]] inline __m512 add_product(__m512 sum, __m512 input, float weight) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const auto weights = _mm512_set1_ps(weight);
    if constexpr (Fused) return _mm512_fmadd_ps(input, weights, sum);
    return _mm512_add_ps(sum, _mm512_mul_ps(input, weights));
}

template<unsigned Lanes, unsigned Pack, bool Fused>
MOSS_TAIL_AVX512 void project_rows(const Matrix& matrix, const float* input,
                                 unsigned batch, unsigned begin, unsigned end) {
    Decoded decoded;
    for (unsigned tile = begin; tile < end; ++tile) {
        decode_tile<Pack>(matrix, tile, decoded);

        const auto zero = _mm512_setzero_ps();
        __m512 total0 = zero, total1 = zero, total2 = zero, total3 = zero;
        // Keep each software Vulkan lane's packed-word order and the qualified fold order.
        for (unsigned lane = 0; lane < Lanes; ++lane) {
            __m512 sum0 = zero, sum1 = zero, sum2 = zero, sum3 = zero;
            for (unsigned start = lane * Pack; start < matrix.columns; start += Lanes * Pack) {
                for (unsigned component = 0; component < Pack; ++component) {
                    const auto column = start + component;
                    const auto activation = _mm512_loadu_ps(input + column * pitch);
                    sum0 = add_product<Fused>(sum0, activation, decoded[0][column]);
                    sum1 = add_product<Fused>(sum1, activation, decoded[1][column]);
                    sum2 = add_product<Fused>(sum2, activation, decoded[2][column]);
                    sum3 = add_product<Fused>(sum3, activation, decoded[3][column]);
                }
            }
            total0 = _mm512_add_ps(total0, sum0);
            total1 = _mm512_add_ps(total1, sum1);
            total2 = _mm512_add_ps(total2, sum2);
            total3 = _mm512_add_ps(total3, sum3);
        }

        Totals totals;
        _mm512_storeu_ps(totals[0].data(), total0);
        _mm512_storeu_ps(totals[1].data(), total1);
        _mm512_storeu_ps(totals[2].data(), total2);
        _mm512_storeu_ps(totals[3].data(), total3);
        for (unsigned row = 0; row < rows_per_tile; ++row) {
            const auto output_row = tile * rows_per_tile + row;
            for (unsigned sample = 0; sample < batch; ++sample) {
                const auto total = totals[row][sample];
                matrix.output[sample * matrix.rows + output_row] = Pack == 2 ? total : total * matrix.scales[output_row];
            }
        }
    }
}

#endif

#if defined(MOSS_TAIL_AVX2_INT8)

template<bool Fused>
MOSS_TAIL_AVX2_INT8 [[gnu::always_inline]] inline __m256 add_int8_product(__m256 state, __m256 activation, __m256 weight) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if constexpr (Fused) return _mm256_fmadd_ps(activation, weight, state);
    return _mm256_add_ps(state, _mm256_mul_ps(activation, weight));
}

template<unsigned Lanes, bool Fused, bool SecondHalf>
MOSS_TAIL_AVX2_INT8 [[gnu::noinline]] void accumulate_lane(const Decoded& weight, const float* input,
                                                        Totals& totals, unsigned columns, unsigned lane) {
    __m256 low[rows_per_tile], high[rows_per_tile];
#pragma GCC unroll 4
    for (unsigned row = 0; row < rows_per_tile; ++row) {
        low[row] = _mm256_setzero_ps();
        if constexpr (SecondHalf) high[row] = _mm256_setzero_ps();
    }
    for (unsigned start = lane * 4; start < columns; start += Lanes * 4) {
        // Leave room for both sample halves and the separately rounded products.
#pragma GCC unroll 1
        for (unsigned component = 0; component < 4; ++component) {
            const unsigned column = start + component;
            const auto first = _mm256_loadu_ps(input + column * pitch);
            __m256 second{};
            if constexpr (SecondHalf) second = _mm256_loadu_ps(input + column * pitch + 8);
#pragma GCC unroll 4
            for (unsigned row = 0; row < rows_per_tile; ++row) {
                const auto broadcast = _mm256_set1_ps(weight[row][column]);
                low[row] = add_int8_product<Fused>(low[row], first, broadcast);
                if constexpr (SecondHalf) high[row] = add_int8_product<Fused>(high[row], second, broadcast);
            }
        }
    }
#pragma GCC unroll 4
    for (unsigned row = 0; row < rows_per_tile; ++row) {
        auto* destination = totals[row].data();
        _mm256_storeu_ps(destination, _mm256_add_ps(_mm256_loadu_ps(destination), low[row]));
        if constexpr (SecondHalf) {
            _mm256_storeu_ps(destination + 8, _mm256_add_ps(_mm256_loadu_ps(destination + 8), high[row]));
        }
    }
}

template<unsigned Lanes, bool Fused, bool SecondHalf>
MOSS_TAIL_AVX2_INT8 void project_rows_int8(const Matrix& matrix, const float* transposed,
                                      unsigned batch, unsigned first, unsigned last) {
    Decoded decoded;
    for (unsigned tile = first; tile < last; ++tile) {
        decode_tile<4>(matrix, tile, decoded);
        Totals totals{};
        for (unsigned lane = 0; lane < Lanes; ++lane) {
            accumulate_lane<Lanes, Fused, SecondHalf>(decoded, transposed, totals, matrix.columns, lane);
        }
        for (unsigned row = 0; row < rows_per_tile; ++row) {
            const auto target = tile * rows_per_tile + row;
            for (unsigned sample = 0; sample < batch; ++sample) {
                matrix.output[sample * matrix.rows + target] = totals[row][sample] * matrix.scales[target];
            }
        }
    }
}

#endif

using RowKernel = void (*)(const Matrix&, const float*, unsigned, unsigned, unsigned);

template<unsigned Lanes, unsigned Pack>
RowKernel kernel([[maybe_unused]] bool fused, [[maybe_unused]] unsigned batch, [[maybe_unused]] bool narrow) {
#if defined(MOSS_TAIL_AVX2_INT8)
    if constexpr (Pack == 4) {
        if (narrow) {
            if (batch == 8) return fused ? project_rows_int8<Lanes, true, false> : project_rows_int8<Lanes, false, false>;
            return fused ? project_rows_int8<Lanes, true, true> : project_rows_int8<Lanes, false, true>;
        }
    }
#endif
#if defined(MOSS_TAIL_AVX512)
    return fused ? project_rows<Lanes, Pack, true> : project_rows<Lanes, Pack, false>;
#else
    return nullptr;
#endif
}

inline void project(std::span<const Matrix> matrices, const float* transposed,
                    unsigned batch, unsigned lanes, WorkerTeam* team, bool narrow) {
    std::array<RowKernel, 3> kernels{};
    unsigned tiles = 0;
    for (std::size_t i = 0; i < matrices.size(); ++i) {
        const auto& matrix = matrices[i];
        const bool fused = matrix.arithmetic == cpu_prefill::Arithmetic::Fused;
        const bool int8 = !matrix.scales.empty();
        kernels[i] = lanes == 4 ? (int8 ? kernel<4, 4>(fused, batch, narrow) : kernel<4, 2>(fused, batch, narrow)) :
            (int8 ? kernel<8, 4>(fused, batch, narrow) : kernel<8, 2>(fused, batch, narrow));
        if (!kernels[i]) throw std::logic_error("Native prompt tail projection is unavailable");
        tiles += matrix.rows / rows_per_tile;
    }

    std::fenv_t environment;
    const bool saved = std::fegetenv(&environment) == 0;
    auto process = [&](unsigned begin, unsigned end) {
        unsigned offset = 0;
        for (std::size_t i = 0; i < matrices.size(); ++i) {
            const auto& matrix = matrices[i];
            const auto next = offset + matrix.rows / rows_per_tile;
            if (begin < next && end > offset) {
                const auto first = std::max(begin, offset) - offset;
                const auto last = std::min(end, next) - offset;
                kernels[i](matrix, transposed, batch, first, last);
            }
            offset = next;
        }
    };
    try {
        if (team) team->run(tiles, process);
        else parallel_ranges<8>(tiles, cpu_prefill::workers(), process);
    } catch (...) {
        if (saved) std::fesetenv(&environment);
        throw;
    }
    if (saved) std::fesetenv(&environment);
}

#else

inline void project(std::span<const Matrix>, const float*, unsigned, unsigned, WorkerTeam*, bool) {
    throw std::logic_error("Native prompt tail projection is unavailable");
}

#endif

}  // namespace moss::cpu_prefill_tail

#undef MOSS_TAIL_AVX2_INT8
#undef MOSS_TAIL_AVX512
