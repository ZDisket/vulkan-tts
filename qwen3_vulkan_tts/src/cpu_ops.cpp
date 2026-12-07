#include "cpu_ops.hpp"

#include "half_bulk.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <cpuid.h>
#include <immintrin.h>
#define MOSS_CPU_X86_SIMD 1
#else
#define MOSS_CPU_X86_SIMD 0
#endif

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace moss::cpu {

namespace {

std::size_t parse_env_threads() noexcept {
    for (const char* name : {"MOSS_CPU_THREADS", "LP_NUM_THREADS"}) {
        if (const char* value = std::getenv(name); value && *value) {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(value, &end, 10);
            if (end && *end == '\0' && parsed >= 1 && parsed <= 256) {
                return static_cast<std::size_t>(parsed);
            }
        }
    }
    const unsigned hw = std::thread::hardware_concurrency();
    if (!hw) return 4u;
    // On high-core-count machines, leaving 1 core for OS/interrupts prevents
    // spin-wait barrier stalls without hurting memory bandwidth.
    return hw >= 8 ? static_cast<std::size_t>(hw - 1) : static_cast<std::size_t>(hw);
}

inline float fp16(float v) noexcept {
    return round_to_fp16(v);
}

inline std::uint16_t float_to_fp16_scalar(float value) noexcept {
    const auto raw = std::bit_cast<std::uint32_t>(value);
    const auto sign = static_cast<std::uint16_t>((raw >> 16) & 0x8000u);
    const auto mag = raw & 0x7fffffffu;
    if (mag >= 0x477ff000u) {
        return static_cast<std::uint16_t>(sign | (mag > 0x7f800000u ? 0x7e00u : 0x7c00u));
    }
    if (mag >= 0x38800000u) {
        const auto rounded = (raw + 0xfffu + ((raw >> 13) & 1u)) & ~0x1fffu;
        const auto exp = ((rounded >> 23) & 0xffu) - 112u;
        const auto mant = (rounded >> 13) & 0x3ffu;
        return static_cast<std::uint16_t>(sign | (exp << 10) | mant);
    }
    if (mag <= 0x33000000u) return sign;
    const auto sig = (raw & 0x7fffffu) | 0x800000u;
    const auto exp = (raw >> 23) & 0xffu;
    const auto shift = 126u - exp;
    const auto round = (1u << (shift - 1u)) - 1u + ((sig >> shift) & 1u);
    return static_cast<std::uint16_t>(sign | ((sig + round) >> shift));
}

inline void store_output_scalar(float& dst, float val, const float* bias, std::size_t r,
                                bool add_residual, bool round_fp16) noexcept {
    if (bias) val += bias[r];
    if (add_residual) {
        dst = round_fp16 ? fp16(dst + fp16(val)) : (dst + val);
    } else if (round_fp16) {
        dst = fp16(val);
    } else {
        dst = val;
    }
}

inline float swiglu_scalar(float g, float u) noexcept {
    return (g / (1.0f + std::exp(-g))) * u;
}

// ---------- Scalar Kernels ----------

void gemv_f16_scalar(const std::uint16_t* w, const float* x, float* y,
                     std::size_t r0, std::size_t r1, std::size_t cols,
                     const float* bias, bool add_residual, bool round_fp16) noexcept {
    for (std::size_t r = r0; r < r1; ++r) {
        const std::uint16_t* wr = w + r * cols;
        float sum = 0.0f;
        for (std::size_t k = 0; k < cols; ++k) sum += fp16_to_float(wr[k]) * x[k];
        store_output_scalar(y[r], sum, bias, r, add_residual, round_fp16);
    }
}

void gemv_i8_scalar(const std::int8_t* w, const float* scales, const float* x, float* y,
                    std::size_t r0, std::size_t r1, std::size_t cols,
                    const float* bias, bool add_residual, bool round_fp16) noexcept {
    for (std::size_t r = r0; r < r1; ++r) {
        const std::int8_t* wr = w + r * cols;
        float sum = 0.0f;
        for (std::size_t k = 0; k < cols; ++k) sum += static_cast<float>(wr[k]) * x[k];
        sum *= scales[r];
        store_output_scalar(y[r], sum, bias, r, add_residual, round_fp16);
    }
}

void gemv_f32_scalar(const float* w, const float* x, float* y,
                     std::size_t r0, std::size_t r1, std::size_t cols,
                     const float* bias, bool add_residual, bool round_fp16) noexcept {
    for (std::size_t r = r0; r < r1; ++r) {
        const float* wr = w + r * cols;
        float sum = 0.0f;
        for (std::size_t k = 0; k < cols; ++k) sum += wr[k] * x[k];
        store_output_scalar(y[r], sum, bias, r, add_residual, round_fp16);
    }
}

void swiglu_f16_scalar(const std::uint16_t* wg, const std::uint16_t* wu, const float* x, float* out,
                       std::size_t r0, std::size_t r1, std::size_t cols) noexcept {
    for (std::size_t r = r0; r < r1; ++r) {
        const std::uint16_t* gr = wg + r * cols;
        const std::uint16_t* ur = wu + r * cols;
        float sg = 0.0f, su = 0.0f;
        for (std::size_t k = 0; k < cols; ++k) {
            const float xv = x[k];
            sg += fp16_to_float(gr[k]) * xv;
            su += fp16_to_float(ur[k]) * xv;
        }
        out[r] = swiglu_scalar(sg, su);
    }
}

void swiglu_i8_scalar(const std::int8_t* wg, const float* sg_s, const std::int8_t* wu, const float* su_s,
                      const float* x, float* out, std::size_t r0, std::size_t r1, std::size_t cols) noexcept {
    for (std::size_t r = r0; r < r1; ++r) {
        const std::int8_t* gr = wg + r * cols;
        const std::int8_t* ur = wu + r * cols;
        float sg = 0.0f, su = 0.0f;
        for (std::size_t k = 0; k < cols; ++k) {
            const float xv = x[k];
            sg += static_cast<float>(gr[k]) * xv;
            su += static_cast<float>(ur[k]) * xv;
        }
        out[r] = swiglu_scalar(sg * sg_s[r], su * su_s[r]);
    }
}

void swiglu_f32_scalar(const float* wg, const float* wu, const float* x, float* out,
                       std::size_t r0, std::size_t r1, std::size_t cols) noexcept {
    for (std::size_t r = r0; r < r1; ++r) {
        const float* gr = wg + r * cols;
        const float* ur = wu + r * cols;
        float sg = 0.0f, su = 0.0f;
        for (std::size_t k = 0; k < cols; ++k) {
            const float xv = x[k];
            sg += gr[k] * xv;
            su += ur[k] * xv;
        }
        out[r] = swiglu_scalar(sg, su);
    }
}

// Pack B[n0..n0+nr, k0..k1] into contiguous [k_len, NR] (zero-padded for n >= n_total).
// Works for F32, F16, and I8 (multiplying by scales during pack so the GEMM microkernel is pure FP32!).
template <std::size_t NR>
void pack_b_panel_f32(const float* b, float* bp, std::size_t n0, std::size_t n_total,
                      std::size_t k0, std::size_t k_len, std::size_t k_stride) noexcept {
    const std::size_t valid = std::min(NR, n_total - n0);
    // Iterate j outer so each row of B is read sequentially (100% cache-line sequential!).
    for (std::size_t j = 0; j < valid; ++j) {
        const float* src = b + (n0 + j) * k_stride + k0;
        for (std::size_t k = 0; k < k_len; ++k) {
            bp[k * NR + j] = src[k];
        }
    }
    if (valid < NR) {
        for (std::size_t k = 0; k < k_len; ++k) {
            for (std::size_t j = valid; j < NR; ++j) bp[k * NR + j] = 0.0f;
        }
    }
}

#if MOSS_CPU_X86_SIMD

// ---------- AVX2 + FMA + F16C Kernels ----------

[[gnu::target("avx2,fma,f16c")]]
static inline float hsum256(__m256 v) noexcept {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

[[gnu::target("avx2,fma,f16c")]]
void gemv_f16_avx2(const std::uint16_t* w, const float* x, float* y,
                   std::size_t r0, std::size_t r1, std::size_t cols,
                   const float* bias, bool add_residual, bool round_fp16) noexcept {
    std::size_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const std::uint16_t* w0 = w + (r + 0) * cols;
        const std::uint16_t* w1 = w + (r + 1) * cols;
        const std::uint16_t* w2 = w + (r + 2) * cols;
        const std::uint16_t* w3 = w + (r + 3) * cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        std::size_t k = 0;
        for (; k + 8 <= cols; k += 8) {
            const __m256 vx = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + k))), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + k))), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + k))), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + k))), vx, a3);
        }
        float s0 = hsum256(a0), s1 = hsum256(a1), s2 = hsum256(a2), s3 = hsum256(a3);
        for (; k < cols; ++k) {
            const float xv = x[k];
            s0 += fp16_to_float(w0[k]) * xv; s1 += fp16_to_float(w1[k]) * xv;
            s2 += fp16_to_float(w2[k]) * xv; s3 += fp16_to_float(w3[k]) * xv;
        }
        store_output_scalar(y[r + 0], s0, bias, r + 0, add_residual, round_fp16);
        store_output_scalar(y[r + 1], s1, bias, r + 1, add_residual, round_fp16);
        store_output_scalar(y[r + 2], s2, bias, r + 2, add_residual, round_fp16);
        store_output_scalar(y[r + 3], s3, bias, r + 3, add_residual, round_fp16);
    }
    for (; r < r1; ++r) {
        const std::uint16_t* wr = w + r * cols;
        __m256 a0 = _mm256_setzero_ps();
        std::size_t k = 0;
        for (; k + 8 <= cols; k += 8) {
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + k))),
                                 _mm256_loadu_ps(x + k), a0);
        }
        float sum = hsum256(a0);
        for (; k < cols; ++k) sum += fp16_to_float(wr[k]) * x[k];
        store_output_scalar(y[r], sum, bias, r, add_residual, round_fp16);
    }
}

[[gnu::target("avx2,fma,f16c")]]
void gemv_i8_avx2(const std::int8_t* w, const float* scales, const float* x, float* y,
                  std::size_t r0, std::size_t r1, std::size_t cols,
                  const float* bias, bool add_residual, bool round_fp16) noexcept {
    std::size_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const std::int8_t* w0 = w + (r + 0) * cols;
        const std::int8_t* w1 = w + (r + 1) * cols;
        const std::int8_t* w2 = w + (r + 2) * cols;
        const std::int8_t* w3 = w + (r + 3) * cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        std::size_t k = 0;
        for (; k + 8 <= cols; k += 8) {
            const __m256 vx = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w0 + k)))), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w1 + k)))), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w2 + k)))), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w3 + k)))), vx, a3);
        }
        float s0 = hsum256(a0), s1 = hsum256(a1), s2 = hsum256(a2), s3 = hsum256(a3);
        for (; k < cols; ++k) {
            const float xv = x[k];
            s0 += static_cast<float>(w0[k]) * xv; s1 += static_cast<float>(w1[k]) * xv;
            s2 += static_cast<float>(w2[k]) * xv; s3 += static_cast<float>(w3[k]) * xv;
        }
        store_output_scalar(y[r + 0], s0 * scales[r + 0], bias, r + 0, add_residual, round_fp16);
        store_output_scalar(y[r + 1], s1 * scales[r + 1], bias, r + 1, add_residual, round_fp16);
        store_output_scalar(y[r + 2], s2 * scales[r + 2], bias, r + 2, add_residual, round_fp16);
        store_output_scalar(y[r + 3], s3 * scales[r + 3], bias, r + 3, add_residual, round_fp16);
    }
    for (; r < r1; ++r) {
        const std::int8_t* wr = w + r * cols;
        __m256 a0 = _mm256_setzero_ps();
        std::size_t k = 0;
        for (; k + 8 <= cols; k += 8) {
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wr + k)))),
                                 _mm256_loadu_ps(x + k), a0);
        }
        float sum = hsum256(a0);
        for (; k < cols; ++k) sum += static_cast<float>(wr[k]) * x[k];
        store_output_scalar(y[r], sum * scales[r], bias, r, add_residual, round_fp16);
    }
}

[[gnu::target("avx2,fma,f16c")]]
void gemv_f32_avx2(const float* w, const float* x, float* y,
                   std::size_t r0, std::size_t r1, std::size_t cols,
                   const float* bias, bool add_residual, bool round_fp16) noexcept {
    std::size_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const float* w0 = w + (r + 0) * cols;
        const float* w1 = w + (r + 1) * cols;
        const float* w2 = w + (r + 2) * cols;
        const float* w3 = w + (r + 3) * cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        std::size_t k = 0;
        for (; k + 8 <= cols; k += 8) {
            const __m256 vx = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), vx, a3);
        }
        float s0 = hsum256(a0), s1 = hsum256(a1), s2 = hsum256(a2), s3 = hsum256(a3);
        for (; k < cols; ++k) {
            const float xv = x[k];
            s0 += w0[k] * xv; s1 += w1[k] * xv; s2 += w2[k] * xv; s3 += w3[k] * xv;
        }
        store_output_scalar(y[r + 0], s0, bias, r + 0, add_residual, round_fp16);
        store_output_scalar(y[r + 1], s1, bias, r + 1, add_residual, round_fp16);
        store_output_scalar(y[r + 2], s2, bias, r + 2, add_residual, round_fp16);
        store_output_scalar(y[r + 3], s3, bias, r + 3, add_residual, round_fp16);
    }
    for (; r < r1; ++r) {
        const float* wr = w + r * cols;
        __m256 a0 = _mm256_setzero_ps();
        std::size_t k = 0;
        for (; k + 8 <= cols; k += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(x + k), a0);
        float sum = hsum256(a0);
        for (; k < cols; ++k) sum += wr[k] * x[k];
        store_output_scalar(y[r], sum, bias, r, add_residual, round_fp16);
    }
}

[[gnu::target("avx2,fma,f16c")]]
void swiglu_f16_avx2(const std::uint16_t* wg, const std::uint16_t* wu, const float* x, float* out,
                     std::size_t r0, std::size_t r1, std::size_t cols) noexcept {
    std::size_t r = r0;
    for (; r + 2 <= r1; r += 2) {
        const std::uint16_t* g0 = wg + (r + 0) * cols;
        const std::uint16_t* g1 = wg + (r + 1) * cols;
        const std::uint16_t* u0 = wu + (r + 0) * cols;
        const std::uint16_t* u1 = wu + (r + 1) * cols;
        __m256 ag0 = _mm256_setzero_ps(), ag1 = _mm256_setzero_ps();
        __m256 au0 = _mm256_setzero_ps(), au1 = _mm256_setzero_ps();
        std::size_t k = 0;
        for (; k + 8 <= cols; k += 8) {
            const __m256 vx = _mm256_loadu_ps(x + k);
            ag0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g0 + k))), vx, ag0);
            ag1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g1 + k))), vx, ag1);
            au0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u0 + k))), vx, au0);
            au1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u1 + k))), vx, au1);
        }
        float sg0 = hsum256(ag0), sg1 = hsum256(ag1), su0 = hsum256(au0), su1 = hsum256(au1);
        for (; k < cols; ++k) {
            const float xv = x[k];
            sg0 += fp16_to_float(g0[k]) * xv; sg1 += fp16_to_float(g1[k]) * xv;
            su0 += fp16_to_float(u0[k]) * xv; su1 += fp16_to_float(u1[k]) * xv;
        }
        out[r + 0] = swiglu_scalar(sg0, su0);
        out[r + 1] = swiglu_scalar(sg1, su1);
    }
    if (r < r1) swiglu_f16_scalar(wg, wu, x, out, r, r1, cols);
}

[[gnu::target("avx2,fma,f16c")]]
void swiglu_i8_avx2(const std::int8_t* wg, const float* gs, const std::int8_t* wu, const float* us,
                    const float* x, float* out, std::size_t r0, std::size_t r1, std::size_t cols) noexcept {
    std::size_t r = r0;
    for (; r + 2 <= r1; r += 2) {
        const std::int8_t* g0 = wg + (r + 0) * cols;
        const std::int8_t* g1 = wg + (r + 1) * cols;
        const std::int8_t* u0 = wu + (r + 0) * cols;
        const std::int8_t* u1 = wu + (r + 1) * cols;
        __m256 ag0 = _mm256_setzero_ps(), ag1 = _mm256_setzero_ps();
        __m256 au0 = _mm256_setzero_ps(), au1 = _mm256_setzero_ps();
        std::size_t k = 0;
        for (; k + 8 <= cols; k += 8) {
            const __m256 vx = _mm256_loadu_ps(x + k);
            ag0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(g0 + k)))), vx, ag0);
            ag1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(g1 + k)))), vx, ag1);
            au0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(u0 + k)))), vx, au0);
            au1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(u1 + k)))), vx, au1);
        }
        float sg0 = hsum256(ag0), sg1 = hsum256(ag1), su0 = hsum256(au0), su1 = hsum256(au1);
        for (; k < cols; ++k) {
            const float xv = x[k];
            sg0 += static_cast<float>(g0[k]) * xv; sg1 += static_cast<float>(g1[k]) * xv;
            su0 += static_cast<float>(u0[k]) * xv; su1 += static_cast<float>(u1[k]) * xv;
        }
        out[r + 0] = swiglu_scalar(sg0 * gs[r + 0], su0 * us[r + 0]);
        out[r + 1] = swiglu_scalar(sg1 * gs[r + 1], su1 * us[r + 1]);
    }
    if (r < r1) swiglu_i8_scalar(wg, gs, wu, us, x, out, r, r1, cols);
}

[[gnu::target("avx2,fma,f16c")]]
static inline void store_row_avx2(float* dst, __m256 v0, __m256 v1, __m256 vb0, __m256 vb1,
                                  bool has_bias, bool full, std::size_t valid_n,
                                  bool add_to_c, bool round_fp16) noexcept {
    if (has_bias) { v0 = _mm256_add_ps(v0, vb0); v1 = _mm256_add_ps(v1, vb1); }
    if (full && !round_fp16) {
        if (add_to_c) {
            v0 = _mm256_add_ps(_mm256_loadu_ps(dst), v0);
            v1 = _mm256_add_ps(_mm256_loadu_ps(dst + 8), v1);
        }
        _mm256_storeu_ps(dst, v0);
        _mm256_storeu_ps(dst + 8, v1);
    } else {
        alignas(32) float tmp[16];
        _mm256_store_ps(tmp, v0);
        _mm256_store_ps(tmp + 8, v1);
        for (std::size_t j = 0; j < valid_n; ++j) {
            if (add_to_c) dst[j] = round_fp16 ? fp16(dst[j] + fp16(tmp[j])) : (dst[j] + tmp[j]);
            else dst[j] = round_fp16 ? fp16(tmp[j]) : tmp[j];
        }
    }
}

// 4x16 outer-product AVX2 microkernel over packed Bp[k_len, 16]! Zero horizontal reductions!
[[gnu::target("avx2,fma,f16c")]]
void gemm_packed_4x16_avx2(const float* a, const float* bp, float* c,
                           std::size_t m0, std::size_t m1, std::size_t n0, std::size_t valid_n,
                           std::size_t n_stride, std::size_t k_dim,
                           const float* bias, bool add_to_c, bool round_fp16) noexcept {
    alignas(32) float bias_buf[16]{};
    const bool has_bias = (bias != nullptr);
    if (has_bias) {
        for (std::size_t j = 0; j < valid_n; ++j) bias_buf[j] = bias[n0 + j];
    }
    const __m256 vb0 = _mm256_load_ps(bias_buf);
    const __m256 vb1 = _mm256_load_ps(bias_buf + 8);
    const bool full = (valid_n == 16);

    std::size_t m = m0;
    for (; m + 4 <= m1; m += 4) {
        const float* a0 = a + (m + 0) * k_dim;
        const float* a1 = a + (m + 1) * k_dim;
        const float* a2 = a + (m + 2) * k_dim;
        const float* a3 = a + (m + 3) * k_dim;
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
        for (std::size_t k = 0; k < k_dim; ++k) {
            const __m256 b0 = _mm256_loadu_ps(bp + k * 16);
            const __m256 b1 = _mm256_loadu_ps(bp + k * 16 + 8);
            const __m256 va0 = _mm256_broadcast_ss(a0 + k);
            c00 = _mm256_fmadd_ps(va0, b0, c00); c01 = _mm256_fmadd_ps(va0, b1, c01);
            const __m256 va1 = _mm256_broadcast_ss(a1 + k);
            c10 = _mm256_fmadd_ps(va1, b0, c10); c11 = _mm256_fmadd_ps(va1, b1, c11);
            const __m256 va2 = _mm256_broadcast_ss(a2 + k);
            c20 = _mm256_fmadd_ps(va2, b0, c20); c21 = _mm256_fmadd_ps(va2, b1, c21);
            const __m256 va3 = _mm256_broadcast_ss(a3 + k);
            c30 = _mm256_fmadd_ps(va3, b0, c30); c31 = _mm256_fmadd_ps(va3, b1, c31);
        }
        store_row_avx2(c + (m + 0) * n_stride + n0, c00, c01, vb0, vb1, has_bias, full, valid_n, add_to_c, round_fp16);
        store_row_avx2(c + (m + 1) * n_stride + n0, c10, c11, vb0, vb1, has_bias, full, valid_n, add_to_c, round_fp16);
        store_row_avx2(c + (m + 2) * n_stride + n0, c20, c21, vb0, vb1, has_bias, full, valid_n, add_to_c, round_fp16);
        store_row_avx2(c + (m + 3) * n_stride + n0, c30, c31, vb0, vb1, has_bias, full, valid_n, add_to_c, round_fp16);
    }
    for (; m < m1; ++m) {
        const float* am = a + m * k_dim;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        for (std::size_t k = 0; k < k_dim; ++k) {
            const __m256 va = _mm256_broadcast_ss(am + k);
            c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp + k * 16), c0);
            c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp + k * 16 + 8), c1);
        }
        store_row_avx2(c + m * n_stride + n0, c0, c1, vb0, vb1, has_bias, full, valid_n, add_to_c, round_fp16);
    }
}

[[gnu::target("avx2,fma,f16c")]]
float dot_f32_f16_avx2(const float* a, const std::uint16_t* b, std::size_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                               _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i))), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),
                               _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 8))), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                               _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i))), acc0);
    }
    float sum = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * fp16_to_float(b[i]);
    return sum;
}

[[gnu::target("avx2,fma,f16c")]]
void axpy_f32_f16_avx2(float* dst, float scale, const std::uint16_t* v, std::size_t n) noexcept {
    const __m256 vs = _mm256_set1_ps(scale);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vs, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v + i))),
                                                  _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += scale * fp16_to_float(v[i]);
}

[[gnu::target("avx2,fma,f16c")]]
float dot_f32_avx2(const float* a, const float* b, std::size_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    float sum = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

[[gnu::target("avx2,fma,f16c")]]
void axpy_f32_avx2(float* dst, float scale, const float* src, std::size_t n) noexcept {
    const __m256 vs = _mm256_set1_ps(scale);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vs, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += scale * src[i];
}

[[gnu::target("avx2,fma,f16c")]]
void gelu_f32_avx2(float* data, std::size_t n) noexcept {
    const __m256 v_inv_sqrt2 = _mm256_set1_ps(0.7071067811865475244f);
    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v_sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_p = _mm256_set1_ps(0.3275911f);
    const __m256 v_a1 = _mm256_set1_ps(0.254829592f);
    const __m256 v_a2 = _mm256_set1_ps(-0.284496736f);
    const __m256 v_a3 = _mm256_set1_ps(1.421413741f);
    const __m256 v_a4 = _mm256_set1_ps(-1.453152027f);
    const __m256 v_a5 = _mm256_set1_ps(1.061405429f);
    const __m256 v_log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 v_ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 v_ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
    const __m256 v_exp_min = _mm256_set1_ps(-87.0f);
    const __m256 v_c2 = _mm256_set1_ps(0.5f);
    const __m256 v_c3 = _mm256_set1_ps(0.16666667f);
    const __m256 v_c4 = _mm256_set1_ps(0.041666668f);
    const __m256 v_c5 = _mm256_set1_ps(0.008333334f);
    const __m256i v_127 = _mm256_set1_epi32(127);

    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(data + i);
        const __m256 z = _mm256_mul_ps(x, v_inv_sqrt2);
        const __m256 az = _mm256_and_ps(z, v_abs_mask);
        const __m256 t = _mm256_div_ps(v_one, _mm256_fmadd_ps(v_p, az, v_one));
        __m256 poly = _mm256_fmadd_ps(v_a5, t, v_a4);
        poly = _mm256_fmadd_ps(poly, t, v_a3);
        poly = _mm256_fmadd_ps(poly, t, v_a2);
        poly = _mm256_fmadd_ps(poly, t, v_a1);
        poly = _mm256_mul_ps(poly, t);

        const __m256 neg_z2 = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(az, az));
        const __m256 clamped = _mm256_max_ps(neg_z2, v_exp_min);
        const __m256 kf = _mm256_round_ps(_mm256_mul_ps(clamped, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(kf, v_ln2_hi, clamped);
        r = _mm256_fnmadd_ps(kf, v_ln2_lo, r);
        __m256 ep = _mm256_fmadd_ps(v_c5, r, v_c4);
        ep = _mm256_fmadd_ps(ep, r, v_c3);
        ep = _mm256_fmadd_ps(ep, r, v_c2);
        ep = _mm256_fmadd_ps(ep, r, v_one);
        ep = _mm256_fmadd_ps(ep, r, v_one);
        const __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), v_127), 23);
        __m256 ev = _mm256_mul_ps(ep, _mm256_castsi256_ps(ki));
        ev = _mm256_and_ps(ev, _mm256_cmp_ps(neg_z2, v_exp_min, _CMP_GT_OQ));

        const __m256 erf_abs = _mm256_fnmadd_ps(poly, ev, v_one);
        const __m256 erf_z = _mm256_or_ps(erf_abs, _mm256_and_ps(x, v_sign_mask));
        const __m256 res = _mm256_mul_ps(_mm256_mul_ps(v_half, x), _mm256_add_ps(v_one, erf_z));
        _mm256_storeu_ps(data + i, res);
    }
    for (; i < n; ++i) {
        const float x = data[i];
        data[i] = 0.5f * x * std::erfc(-x * 0.7071067811865475244f);
    }
}

[[gnu::target("avx2,fma,f16c")]]
void fma_vec_f32_avx2(float* dst, const float* a, const float* b, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += a[i] * b[i];
}

[[gnu::target("avx2,fma,f16c")]]
void accum_sq_f32_avx2(float* acc, const float* x, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vx, vx, _mm256_loadu_ps(acc + i)));
    }
    for (; i < n; ++i) acc[i] += x[i] * x[i];
}

[[gnu::target("avx2,fma,f16c")]]
void grn_apply_f32_avx2(float* x, const float* scale, const float* beta, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m256 vs = _mm256_loadu_ps(scale + i);
        const __m256 vb = _mm256_loadu_ps(beta + i);
        _mm256_storeu_ps(x + i, _mm256_add_ps(vx, _mm256_fmadd_ps(vs, vx, vb)));
    }
    for (; i < n; ++i) x[i] += scale[i] * x[i] + beta[i];
}

[[gnu::target("avx2,fma,f16c")]]
void layernorm_f32_avx2(const float* x, const float* w, const float* b, float* out,
                        std::size_t cols, float eps) noexcept {
    __m256 vsum = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= cols; i += 8) vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(x + i));
    float sum = hsum256(vsum);
    for (; i < cols; ++i) sum += x[i];
    const float mean = sum / static_cast<float>(cols);
    const __m256 vmean = _mm256_set1_ps(mean);
    __m256 vvar = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= cols; i += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
        vvar = _mm256_fmadd_ps(d, d, vvar);
    }
    float var = hsum256(vvar);
    for (; i < cols; ++i) { const float d = x[i] - mean; var += d * d; }
    const float inv_std = 1.0f / std::sqrt(var / static_cast<float>(cols) + eps);
    const __m256 vinv = _mm256_set1_ps(inv_std);
    i = 0;
    if (w && b) {
        for (; i + 8 <= cols; i += 8) {
            const __m256 n = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmean), vinv);
            _mm256_storeu_ps(out + i, _mm256_fmadd_ps(n, _mm256_loadu_ps(w + i), _mm256_loadu_ps(b + i)));
        }
        for (; i < cols; ++i) out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    } else if (w) {
        for (; i + 8 <= cols; i += 8) {
            const __m256 n = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmean), vinv);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(n, _mm256_loadu_ps(w + i)));
        }
        for (; i < cols; ++i) out[i] = (x[i] - mean) * inv_std * w[i];
    } else {
        for (; i + 8 <= cols; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmean), vinv));
        }
        for (; i < cols; ++i) out[i] = (x[i] - mean) * inv_std;
    }
}

[[gnu::target("avx2,fma,f16c")]]
void pack_fp16_avx2(const float* src, std::uint16_t* dst, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < n; ++i) dst[i] = float_to_fp16_scalar(src[i]);
}

[[gnu::target("avx2,fma,f16c")]]
void unpack_fp16_avx2(const std::uint16_t* src, float* dst, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
    }
    for (; i < n; ++i) dst[i] = fp16_to_float(src[i]);
}

// ---------- AVX-512F + BW + VL + FMA + F16C Kernels ----------

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void gemv_f16_avx512(const std::uint16_t* w, const float* x, float* y,
                     std::size_t r0, std::size_t r1, std::size_t cols,
                     const float* bias, bool add_residual, bool round_fp16) noexcept {
    std::size_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const std::uint16_t* w0 = w + (r + 0) * cols;
        const std::uint16_t* w1 = w + (r + 1) * cols;
        const std::uint16_t* w2 = w + (r + 2) * cols;
        const std::uint16_t* w3 = w + (r + 3) * cols;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
        __m512 b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
        std::size_t k = 0;
        for (; k + 32 <= cols; k += 32) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + k + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + k + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + k + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + k + 128), _MM_HINT_T0);
            const __m512 vx0 = _mm512_loadu_ps(x + k);
            const __m512 vx1 = _mm512_loadu_ps(x + k + 16);
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k))), vx0, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k))), vx0, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + k))), vx0, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + k))), vx0, a3);
            b0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k + 16))), vx1, b0);
            b1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k + 16))), vx1, b1);
            b2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + k + 16))), vx1, b2);
            b3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + k + 16))), vx1, b3);
        }
        for (; k + 16 <= cols; k += 16) {
            const __m512 vx0 = _mm512_loadu_ps(x + k);
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k))), vx0, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k))), vx0, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + k))), vx0, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + k))), vx0, a3);
        }
        float s0 = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
        float s1 = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
        float s2 = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
        float s3 = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
        for (; k < cols; ++k) {
            const float xv = x[k];
            s0 += fp16_to_float(w0[k]) * xv; s1 += fp16_to_float(w1[k]) * xv;
            s2 += fp16_to_float(w2[k]) * xv; s3 += fp16_to_float(w3[k]) * xv;
        }
        store_output_scalar(y[r + 0], s0, bias, r + 0, add_residual, round_fp16);
        store_output_scalar(y[r + 1], s1, bias, r + 1, add_residual, round_fp16);
        store_output_scalar(y[r + 2], s2, bias, r + 2, add_residual, round_fp16);
        store_output_scalar(y[r + 3], s3, bias, r + 3, add_residual, round_fp16);
    }
    for (; r < r1; ++r) {
        const std::uint16_t* wr = w + r * cols;
        __m512 a0 = _mm512_setzero_ps();
        std::size_t k = 0;
        for (; k + 16 <= cols; k += 16) {
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + k))),
                                 _mm512_loadu_ps(x + k), a0);
        }
        float sum = _mm512_reduce_add_ps(a0);
        for (; k < cols; ++k) sum += fp16_to_float(wr[k]) * x[k];
        store_output_scalar(y[r], sum, bias, r, add_residual, round_fp16);
    }
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void gemv_i8_avx512(const std::int8_t* w, const float* scales, const float* x, float* y,
                    std::size_t r0, std::size_t r1, std::size_t cols,
                    const float* bias, bool add_residual, bool round_fp16) noexcept {
    std::size_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const std::int8_t* w0 = w + (r + 0) * cols;
        const std::int8_t* w1 = w + (r + 1) * cols;
        const std::int8_t* w2 = w + (r + 2) * cols;
        const std::int8_t* w3 = w + (r + 3) * cols;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
        __m512 b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
        std::size_t k = 0;
        for (; k + 32 <= cols; k += 32) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + k + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + k + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + k + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + k + 256), _MM_HINT_T0);
            const __m512 vx0 = _mm512_loadu_ps(x + k);
            const __m512 vx1 = _mm512_loadu_ps(x + k + 16);
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + k)))), vx0, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + k)))), vx0, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + k)))), vx0, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + k)))), vx0, a3);
            b0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + k + 16)))), vx1, b0);
            b1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + k + 16)))), vx1, b1);
            b2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + k + 16)))), vx1, b2);
            b3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + k + 16)))), vx1, b3);
        }
        for (; k + 16 <= cols; k += 16) {
            const __m512 vx0 = _mm512_loadu_ps(x + k);
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + k)))), vx0, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + k)))), vx0, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + k)))), vx0, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + k)))), vx0, a3);
        }
        float s0 = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
        float s1 = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
        float s2 = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
        float s3 = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
        for (; k < cols; ++k) {
            const float xv = x[k];
            s0 += static_cast<float>(w0[k]) * xv; s1 += static_cast<float>(w1[k]) * xv;
            s2 += static_cast<float>(w2[k]) * xv; s3 += static_cast<float>(w3[k]) * xv;
        }
        store_output_scalar(y[r + 0], s0 * scales[r + 0], bias, r + 0, add_residual, round_fp16);
        store_output_scalar(y[r + 1], s1 * scales[r + 1], bias, r + 1, add_residual, round_fp16);
        store_output_scalar(y[r + 2], s2 * scales[r + 2], bias, r + 2, add_residual, round_fp16);
        store_output_scalar(y[r + 3], s3 * scales[r + 3], bias, r + 3, add_residual, round_fp16);
    }
    for (; r < r1; ++r) {
        const std::int8_t* wr = w + r * cols;
        __m512 a0 = _mm512_setzero_ps();
        std::size_t k = 0;
        for (; k + 16 <= cols; k += 16) {
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + k)))),
                                 _mm512_loadu_ps(x + k), a0);
        }
        float sum = _mm512_reduce_add_ps(a0);
        for (; k < cols; ++k) sum += static_cast<float>(wr[k]) * x[k];
        store_output_scalar(y[r], sum * scales[r], bias, r, add_residual, round_fp16);
    }
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void gemv_f32_avx512(const float* w, const float* x, float* y,
                     std::size_t r0, std::size_t r1, std::size_t cols,
                     const float* bias, bool add_residual, bool round_fp16) noexcept {
    std::size_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const float* w0 = w + (r + 0) * cols;
        const float* w1 = w + (r + 1) * cols;
        const float* w2 = w + (r + 2) * cols;
        const float* w3 = w + (r + 3) * cols;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        std::size_t k = 0;
        for (; k + 16 <= cols; k += 16) {
            const __m512 vx = _mm512_loadu_ps(x + k);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + k), vx, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + k), vx, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + k), vx, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + k), vx, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        for (; k < cols; ++k) {
            const float xv = x[k];
            s0 += w0[k] * xv; s1 += w1[k] * xv; s2 += w2[k] * xv; s3 += w3[k] * xv;
        }
        store_output_scalar(y[r + 0], s0, bias, r + 0, add_residual, round_fp16);
        store_output_scalar(y[r + 1], s1, bias, r + 1, add_residual, round_fp16);
        store_output_scalar(y[r + 2], s2, bias, r + 2, add_residual, round_fp16);
        store_output_scalar(y[r + 3], s3, bias, r + 3, add_residual, round_fp16);
    }
    for (; r < r1; ++r) {
        const float* wr = w + r * cols;
        __m512 a0 = _mm512_setzero_ps();
        std::size_t k = 0;
        for (; k + 16 <= cols; k += 16) a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k), _mm512_loadu_ps(x + k), a0);
        float sum = _mm512_reduce_add_ps(a0);
        for (; k < cols; ++k) sum += wr[k] * x[k];
        store_output_scalar(y[r], sum, bias, r, add_residual, round_fp16);
    }
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void swiglu_f16_avx512(const std::uint16_t* wg, const std::uint16_t* wu, const float* x, float* out,
                       std::size_t r0, std::size_t r1, std::size_t cols) noexcept {
    std::size_t r = r0;
    for (; r + 2 <= r1; r += 2) {
        const std::uint16_t* g0 = wg + (r + 0) * cols;
        const std::uint16_t* g1 = wg + (r + 1) * cols;
        const std::uint16_t* u0 = wu + (r + 0) * cols;
        const std::uint16_t* u1 = wu + (r + 1) * cols;
        __m512 ag0 = _mm512_setzero_ps(), ag1 = _mm512_setzero_ps();
        __m512 au0 = _mm512_setzero_ps(), au1 = _mm512_setzero_ps();
        __m512 bg0 = _mm512_setzero_ps(), bg1 = _mm512_setzero_ps();
        __m512 bu0 = _mm512_setzero_ps(), bu1 = _mm512_setzero_ps();
        std::size_t k = 0;
        for (; k + 32 <= cols; k += 32) {
            _mm_prefetch(reinterpret_cast<const char*>(g0 + k + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(g1 + k + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(u0 + k + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(u1 + k + 128), _MM_HINT_T0);
            const __m512 vx0 = _mm512_loadu_ps(x + k);
            const __m512 vx1 = _mm512_loadu_ps(x + k + 16);
            ag0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g0 + k))), vx0, ag0);
            ag1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g1 + k))), vx0, ag1);
            au0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + k))), vx0, au0);
            au1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + k))), vx0, au1);
            bg0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g0 + k + 16))), vx1, bg0);
            bg1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g1 + k + 16))), vx1, bg1);
            bu0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + k + 16))), vx1, bu0);
            bu1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + k + 16))), vx1, bu1);
        }
        for (; k + 16 <= cols; k += 16) {
            const __m512 vx0 = _mm512_loadu_ps(x + k);
            ag0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g0 + k))), vx0, ag0);
            ag1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g1 + k))), vx0, ag1);
            au0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + k))), vx0, au0);
            au1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + k))), vx0, au1);
        }
        float sg0 = _mm512_reduce_add_ps(_mm512_add_ps(ag0, bg0));
        float sg1 = _mm512_reduce_add_ps(_mm512_add_ps(ag1, bg1));
        float su0 = _mm512_reduce_add_ps(_mm512_add_ps(au0, bu0));
        float su1 = _mm512_reduce_add_ps(_mm512_add_ps(au1, bu1));
        for (; k < cols; ++k) {
            const float xv = x[k];
            sg0 += fp16_to_float(g0[k]) * xv; sg1 += fp16_to_float(g1[k]) * xv;
            su0 += fp16_to_float(u0[k]) * xv; su1 += fp16_to_float(u1[k]) * xv;
        }
        out[r + 0] = swiglu_scalar(sg0, su0);
        out[r + 1] = swiglu_scalar(sg1, su1);
    }
    if (r < r1) swiglu_f16_scalar(wg, wu, x, out, r, r1, cols);
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void swiglu_i8_avx512(const std::int8_t* wg, const float* gs, const std::int8_t* wu, const float* us,
                      const float* x, float* out, std::size_t r0, std::size_t r1, std::size_t cols) noexcept {
    std::size_t r = r0;
    for (; r + 2 <= r1; r += 2) {
        const std::int8_t* g0 = wg + (r + 0) * cols;
        const std::int8_t* g1 = wg + (r + 1) * cols;
        const std::int8_t* u0 = wu + (r + 0) * cols;
        const std::int8_t* u1 = wu + (r + 1) * cols;
        __m512 ag0 = _mm512_setzero_ps(), ag1 = _mm512_setzero_ps();
        __m512 au0 = _mm512_setzero_ps(), au1 = _mm512_setzero_ps();
        __m512 bg0 = _mm512_setzero_ps(), bg1 = _mm512_setzero_ps();
        __m512 bu0 = _mm512_setzero_ps(), bu1 = _mm512_setzero_ps();
        std::size_t k = 0;
        for (; k + 32 <= cols; k += 32) {
            _mm_prefetch(reinterpret_cast<const char*>(g0 + k + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(g1 + k + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(u0 + k + 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(u1 + k + 256), _MM_HINT_T0);
            const __m512 vx0 = _mm512_loadu_ps(x + k);
            const __m512 vx1 = _mm512_loadu_ps(x + k + 16);
            ag0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g0 + k)))), vx0, ag0);
            ag1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g1 + k)))), vx0, ag1);
            au0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u0 + k)))), vx0, au0);
            au1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u1 + k)))), vx0, au1);
            bg0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g0 + k + 16)))), vx1, bg0);
            bg1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g1 + k + 16)))), vx1, bg1);
            bu0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u0 + k + 16)))), vx1, bu0);
            bu1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u1 + k + 16)))), vx1, bu1);
        }
        for (; k + 16 <= cols; k += 16) {
            const __m512 vx0 = _mm512_loadu_ps(x + k);
            ag0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g0 + k)))), vx0, ag0);
            ag1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g1 + k)))), vx0, ag1);
            au0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u0 + k)))), vx0, au0);
            au1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u1 + k)))), vx0, au1);
        }
        float sg0 = _mm512_reduce_add_ps(_mm512_add_ps(ag0, bg0));
        float sg1 = _mm512_reduce_add_ps(_mm512_add_ps(ag1, bg1));
        float su0 = _mm512_reduce_add_ps(_mm512_add_ps(au0, bu0));
        float su1 = _mm512_reduce_add_ps(_mm512_add_ps(au1, bu1));
        for (; k < cols; ++k) {
            const float xv = x[k];
            sg0 += static_cast<float>(g0[k]) * xv; sg1 += static_cast<float>(g1[k]) * xv;
            su0 += static_cast<float>(u0[k]) * xv; su1 += static_cast<float>(u1[k]) * xv;
        }
        out[r + 0] = swiglu_scalar(sg0 * gs[r + 0], su0 * us[r + 0]);
        out[r + 1] = swiglu_scalar(sg1 * gs[r + 1], su1 * us[r + 1]);
    }
    if (r < r1) swiglu_i8_scalar(wg, gs, wu, us, x, out, r, r1, cols);
}

// 4-token x 4-row register-blocked AVX-512 GEMM for FP16 weights (zero-pack, zero-alloc!).
[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void gemm_f16_avx512(const std::uint16_t* w, const float* x, float* y,
                     std::size_t m0, std::size_t m1, std::size_t r0, std::size_t r1,
                     std::size_t rows, std::size_t cols,
                     const float* bias, bool add_residual, bool round_fp16) noexcept {
    std::size_t m = m0;
    for (; m + 4 <= m1; m += 4) {
        const float* x0 = x + (m + 0) * cols;
        const float* x1 = x + (m + 1) * cols;
        const float* x2 = x + (m + 2) * cols;
        const float* x3 = x + (m + 3) * cols;
        float* y0 = y + (m + 0) * rows;
        float* y1 = y + (m + 1) * rows;
        float* y2 = y + (m + 2) * rows;
        float* y3 = y + (m + 3) * rows;
        std::size_t r = r0;
        for (; r + 4 <= r1; r += 4) {
            const std::uint16_t* w0 = w + (r + 0) * cols;
            const std::uint16_t* w1 = w + (r + 1) * cols;
            const std::uint16_t* w2 = w + (r + 2) * cols;
            const std::uint16_t* w3 = w + (r + 3) * cols;
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
            std::size_t k = 0;
            for (; k + 16 <= cols; k += 16) {
                const __m512 vx0 = _mm512_loadu_ps(x0 + k);
                const __m512 vx1 = _mm512_loadu_ps(x1 + k);
                const __m512 vx2 = _mm512_loadu_ps(x2 + k);
                const __m512 vx3 = _mm512_loadu_ps(x3 + k);
                const __m512 vw0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k)));
                c00 = _mm512_fmadd_ps(vw0, vx0, c00); c10 = _mm512_fmadd_ps(vw0, vx1, c10);
                c20 = _mm512_fmadd_ps(vw0, vx2, c20); c30 = _mm512_fmadd_ps(vw0, vx3, c30);
                const __m512 vw1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k)));
                c01 = _mm512_fmadd_ps(vw1, vx0, c01); c11 = _mm512_fmadd_ps(vw1, vx1, c11);
                c21 = _mm512_fmadd_ps(vw1, vx2, c21); c31 = _mm512_fmadd_ps(vw1, vx3, c31);
                const __m512 vw2 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + k)));
                c02 = _mm512_fmadd_ps(vw2, vx0, c02); c12 = _mm512_fmadd_ps(vw2, vx1, c12);
                c22 = _mm512_fmadd_ps(vw2, vx2, c22); c32 = _mm512_fmadd_ps(vw2, vx3, c32);
                const __m512 vw3 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + k)));
                c03 = _mm512_fmadd_ps(vw3, vx0, c03); c13 = _mm512_fmadd_ps(vw3, vx1, c13);
                c23 = _mm512_fmadd_ps(vw3, vx2, c23); c33 = _mm512_fmadd_ps(vw3, vx3, c33);
            }
            float s[4][4] = {
                {_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)},
                {_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)},
                {_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)},
                {_mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32), _mm512_reduce_add_ps(c33)},
            };
            for (; k < cols; ++k) {
                const float fw[4] = {fp16_to_float(w0[k]), fp16_to_float(w1[k]), fp16_to_float(w2[k]), fp16_to_float(w3[k])};
                for (int j = 0; j < 4; ++j) {
                    s[0][j] += fw[j] * x0[k]; s[1][j] += fw[j] * x1[k];
                    s[2][j] += fw[j] * x2[k]; s[3][j] += fw[j] * x3[k];
                }
            }
            for (std::size_t j = 0; j < 4; ++j) {
                store_output_scalar(y0[r + j], s[0][j], bias, r + j, add_residual, round_fp16);
                store_output_scalar(y1[r + j], s[1][j], bias, r + j, add_residual, round_fp16);
                store_output_scalar(y2[r + j], s[2][j], bias, r + j, add_residual, round_fp16);
                store_output_scalar(y3[r + j], s[3][j], bias, r + j, add_residual, round_fp16);
            }
        }
        if (r < r1) {
            gemv_f16_avx512(w, x0, y0, r, r1, cols, bias, add_residual, round_fp16);
            gemv_f16_avx512(w, x1, y1, r, r1, cols, bias, add_residual, round_fp16);
            gemv_f16_avx512(w, x2, y2, r, r1, cols, bias, add_residual, round_fp16);
            gemv_f16_avx512(w, x3, y3, r, r1, cols, bias, add_residual, round_fp16);
        }
    }
    for (; m + 2 <= m1; m += 2) {
        const float* x0 = x + (m + 0) * cols;
        const float* x1 = x + (m + 1) * cols;
        float* y0 = y + (m + 0) * rows;
        float* y1 = y + (m + 1) * rows;
        std::size_t r = r0;
        for (; r + 4 <= r1; r += 4) {
            const std::uint16_t* w0 = w + (r + 0) * cols;
            const std::uint16_t* w1 = w + (r + 1) * cols;
            const std::uint16_t* w2 = w + (r + 2) * cols;
            const std::uint16_t* w3 = w + (r + 3) * cols;
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
            std::size_t k = 0;
            for (; k + 16 <= cols; k += 16) {
                const __m512 vx0 = _mm512_loadu_ps(x0 + k);
                const __m512 vx1 = _mm512_loadu_ps(x1 + k);
                const __m512 vw0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k)));
                c00 = _mm512_fmadd_ps(vw0, vx0, c00); c10 = _mm512_fmadd_ps(vw0, vx1, c10);
                const __m512 vw1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k)));
                c01 = _mm512_fmadd_ps(vw1, vx0, c01); c11 = _mm512_fmadd_ps(vw1, vx1, c11);
                const __m512 vw2 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + k)));
                c02 = _mm512_fmadd_ps(vw2, vx0, c02); c12 = _mm512_fmadd_ps(vw2, vx1, c12);
                const __m512 vw3 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + k)));
                c03 = _mm512_fmadd_ps(vw3, vx0, c03); c13 = _mm512_fmadd_ps(vw3, vx1, c13);
            }
            float s0[4] = {_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)};
            float s1[4] = {_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)};
            for (; k < cols; ++k) {
                const float fw[4] = {fp16_to_float(w0[k]), fp16_to_float(w1[k]), fp16_to_float(w2[k]), fp16_to_float(w3[k])};
                for (int j = 0; j < 4; ++j) { s0[j] += fw[j] * x0[k]; s1[j] += fw[j] * x1[k]; }
            }
            for (std::size_t j = 0; j < 4; ++j) {
                store_output_scalar(y0[r + j], s0[j], bias, r + j, add_residual, round_fp16);
                store_output_scalar(y1[r + j], s1[j], bias, r + j, add_residual, round_fp16);
            }
        }
        if (r < r1) {
            gemv_f16_avx512(w, x0, y0, r, r1, cols, bias, add_residual, round_fp16);
            gemv_f16_avx512(w, x1, y1, r, r1, cols, bias, add_residual, round_fp16);
        }
    }
    for (; m < m1; ++m) {
        gemv_f16_avx512(w, x + m * cols, y + m * rows, r0, r1, cols, bias, add_residual, round_fp16);
    }
}

// 4-token x 4-row register-blocked AVX-512 GEMM for INT8 weights (zero-pack, zero-alloc!).
[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void gemm_i8_avx512(const std::int8_t* w, const float* scales, const float* x, float* y,
                    std::size_t m0, std::size_t m1, std::size_t r0, std::size_t r1,
                    std::size_t rows, std::size_t cols,
                    const float* bias, bool add_residual, bool round_fp16) noexcept {
    std::size_t m = m0;
    for (; m + 4 <= m1; m += 4) {
        const float* x0 = x + (m + 0) * cols;
        const float* x1 = x + (m + 1) * cols;
        const float* x2 = x + (m + 2) * cols;
        const float* x3 = x + (m + 3) * cols;
        float* y0 = y + (m + 0) * rows;
        float* y1 = y + (m + 1) * rows;
        float* y2 = y + (m + 2) * rows;
        float* y3 = y + (m + 3) * rows;
        std::size_t r = r0;
        for (; r + 4 <= r1; r += 4) {
            const std::int8_t* w0 = w + (r + 0) * cols;
            const std::int8_t* w1 = w + (r + 1) * cols;
            const std::int8_t* w2 = w + (r + 2) * cols;
            const std::int8_t* w3 = w + (r + 3) * cols;
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
            std::size_t k = 0;
            for (; k + 16 <= cols; k += 16) {
                const __m512 vx0 = _mm512_loadu_ps(x0 + k);
                const __m512 vx1 = _mm512_loadu_ps(x1 + k);
                const __m512 vx2 = _mm512_loadu_ps(x2 + k);
                const __m512 vx3 = _mm512_loadu_ps(x3 + k);
                const __m512 vw0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + k))));
                c00 = _mm512_fmadd_ps(vw0, vx0, c00); c10 = _mm512_fmadd_ps(vw0, vx1, c10);
                c20 = _mm512_fmadd_ps(vw0, vx2, c20); c30 = _mm512_fmadd_ps(vw0, vx3, c30);
                const __m512 vw1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + k))));
                c01 = _mm512_fmadd_ps(vw1, vx0, c01); c11 = _mm512_fmadd_ps(vw1, vx1, c11);
                c21 = _mm512_fmadd_ps(vw1, vx2, c21); c31 = _mm512_fmadd_ps(vw1, vx3, c31);
                const __m512 vw2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + k))));
                c02 = _mm512_fmadd_ps(vw2, vx0, c02); c12 = _mm512_fmadd_ps(vw2, vx1, c12);
                c22 = _mm512_fmadd_ps(vw2, vx2, c22); c32 = _mm512_fmadd_ps(vw2, vx3, c32);
                const __m512 vw3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + k))));
                c03 = _mm512_fmadd_ps(vw3, vx0, c03); c13 = _mm512_fmadd_ps(vw3, vx1, c13);
                c23 = _mm512_fmadd_ps(vw3, vx2, c23); c33 = _mm512_fmadd_ps(vw3, vx3, c33);
            }
            float s[4][4] = {
                {_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)},
                {_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)},
                {_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)},
                {_mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32), _mm512_reduce_add_ps(c33)},
            };
            for (; k < cols; ++k) {
                const float fw[4] = {static_cast<float>(w0[k]), static_cast<float>(w1[k]),
                                     static_cast<float>(w2[k]), static_cast<float>(w3[k])};
                for (int j = 0; j < 4; ++j) {
                    s[0][j] += fw[j] * x0[k]; s[1][j] += fw[j] * x1[k];
                    s[2][j] += fw[j] * x2[k]; s[3][j] += fw[j] * x3[k];
                }
            }
            for (std::size_t j = 0; j < 4; ++j) {
                const float sc = scales[r + j];
                store_output_scalar(y0[r + j], s[0][j] * sc, bias, r + j, add_residual, round_fp16);
                store_output_scalar(y1[r + j], s[1][j] * sc, bias, r + j, add_residual, round_fp16);
                store_output_scalar(y2[r + j], s[2][j] * sc, bias, r + j, add_residual, round_fp16);
                store_output_scalar(y3[r + j], s[3][j] * sc, bias, r + j, add_residual, round_fp16);
            }
        }
        if (r < r1) {
            gemv_i8_avx512(w, scales, x0, y0, r, r1, cols, bias, add_residual, round_fp16);
            gemv_i8_avx512(w, scales, x1, y1, r, r1, cols, bias, add_residual, round_fp16);
            gemv_i8_avx512(w, scales, x2, y2, r, r1, cols, bias, add_residual, round_fp16);
            gemv_i8_avx512(w, scales, x3, y3, r, r1, cols, bias, add_residual, round_fp16);
        }
    }
    for (; m + 2 <= m1; m += 2) {
        const float* x0 = x + (m + 0) * cols;
        const float* x1 = x + (m + 1) * cols;
        float* y0 = y + (m + 0) * rows;
        float* y1 = y + (m + 1) * rows;
        std::size_t r = r0;
        for (; r + 4 <= r1; r += 4) {
            const std::int8_t* w0 = w + (r + 0) * cols;
            const std::int8_t* w1 = w + (r + 1) * cols;
            const std::int8_t* w2 = w + (r + 2) * cols;
            const std::int8_t* w3 = w + (r + 3) * cols;
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
            std::size_t k = 0;
            for (; k + 16 <= cols; k += 16) {
                const __m512 vx0 = _mm512_loadu_ps(x0 + k);
                const __m512 vx1 = _mm512_loadu_ps(x1 + k);
                const __m512 vw0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + k))));
                c00 = _mm512_fmadd_ps(vw0, vx0, c00); c10 = _mm512_fmadd_ps(vw0, vx1, c10);
                const __m512 vw1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + k))));
                c01 = _mm512_fmadd_ps(vw1, vx0, c01); c11 = _mm512_fmadd_ps(vw1, vx1, c11);
                const __m512 vw2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + k))));
                c02 = _mm512_fmadd_ps(vw2, vx0, c02); c12 = _mm512_fmadd_ps(vw2, vx1, c12);
                const __m512 vw3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + k))));
                c03 = _mm512_fmadd_ps(vw3, vx0, c03); c13 = _mm512_fmadd_ps(vw3, vx1, c13);
            }
            float s0[4] = {_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)};
            float s1[4] = {_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)};
            for (; k < cols; ++k) {
                const float fw[4] = {static_cast<float>(w0[k]), static_cast<float>(w1[k]),
                                     static_cast<float>(w2[k]), static_cast<float>(w3[k])};
                for (int j = 0; j < 4; ++j) { s0[j] += fw[j] * x0[k]; s1[j] += fw[j] * x1[k]; }
            }
            for (std::size_t j = 0; j < 4; ++j) {
                const float sc = scales[r + j];
                store_output_scalar(y0[r + j], s0[j] * sc, bias, r + j, add_residual, round_fp16);
                store_output_scalar(y1[r + j], s1[j] * sc, bias, r + j, add_residual, round_fp16);
            }
        }
        if (r < r1) {
            gemv_i8_avx512(w, scales, x0, y0, r, r1, cols, bias, add_residual, round_fp16);
            gemv_i8_avx512(w, scales, x1, y1, r, r1, cols, bias, add_residual, round_fp16);
        }
    }
    for (; m < m1; ++m) {
        gemv_i8_avx512(w, scales, x + m * cols, y + m * rows, r0, r1, cols, bias, add_residual, round_fp16);
    }
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
static inline void store_row_avx512(float* dst, __m512 v0, __m512 v1, __m512 vb0, __m512 vb1,
                                    bool has_bias, bool full, std::size_t valid_n,
                                    bool add_to_c, bool round_fp16) noexcept {
    if (has_bias) { v0 = _mm512_add_ps(v0, vb0); v1 = _mm512_add_ps(v1, vb1); }
    if (full && !round_fp16) {
        if (add_to_c) {
            v0 = _mm512_add_ps(_mm512_loadu_ps(dst), v0);
            v1 = _mm512_add_ps(_mm512_loadu_ps(dst + 16), v1);
        }
        _mm512_storeu_ps(dst, v0);
        _mm512_storeu_ps(dst + 16, v1);
    } else if (full && round_fp16) {
        v0 = _mm512_cvtph_ps(_mm512_cvtps_ph(v0, _MM_FROUND_TO_NEAREST_INT));
        v1 = _mm512_cvtph_ps(_mm512_cvtps_ph(v1, _MM_FROUND_TO_NEAREST_INT));
        if (add_to_c) {
            v0 = _mm512_cvtph_ps(_mm512_cvtps_ph(_mm512_add_ps(_mm512_loadu_ps(dst), v0), _MM_FROUND_TO_NEAREST_INT));
            v1 = _mm512_cvtph_ps(_mm512_cvtps_ph(_mm512_add_ps(_mm512_loadu_ps(dst + 16), v1), _MM_FROUND_TO_NEAREST_INT));
        }
        _mm512_storeu_ps(dst, v0);
        _mm512_storeu_ps(dst + 16, v1);
    } else {
        alignas(64) float tmp[32];
        _mm512_store_ps(tmp, v0);
        _mm512_store_ps(tmp + 16, v1);
        for (std::size_t j = 0; j < valid_n; ++j) {
            if (add_to_c) dst[j] = round_fp16 ? fp16(dst[j] + fp16(tmp[j])) : (dst[j] + tmp[j]);
            else dst[j] = round_fp16 ? fp16(tmp[j]) : tmp[j];
        }
    }
}

// 6x32 outer-product AVX-512 microkernel over packed Bp[k_dim, 32]!
// 12 ZMM accumulators (192 FLOPs/k-step), ZERO horizontal reductions, full-width vector stores!
[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void gemm_packed_6x32_avx512(const float* a, const float* bp, float* c,
                             std::size_t m0, std::size_t m1, std::size_t n0, std::size_t valid_n,
                             std::size_t n_stride, std::size_t k_dim,
                             const float* bias, bool add_to_c, bool round_fp16) noexcept {
    alignas(64) float bias_buf[32]{};
    const bool has_bias = (bias != nullptr);
    if (has_bias) {
        for (std::size_t j = 0; j < valid_n; ++j) bias_buf[j] = bias[n0 + j];
    }
    const __m512 vb0 = _mm512_load_ps(bias_buf);
    const __m512 vb1 = _mm512_load_ps(bias_buf + 16);
    const bool full = (valid_n == 32);

    std::size_t m = m0;
    for (; m + 6 <= m1; m += 6) {
        const float* a0 = a + (m + 0) * k_dim;
        const float* a1 = a + (m + 1) * k_dim;
        const float* a2 = a + (m + 2) * k_dim;
        const float* a3 = a + (m + 3) * k_dim;
        const float* a4 = a + (m + 4) * k_dim;
        const float* a5 = a + (m + 5) * k_dim;
        __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
        __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
        __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
        __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
        __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
        __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
        for (std::size_t k = 0; k < k_dim; ++k) {
            const __m512 b0 = _mm512_loadu_ps(bp + k * 32);
            const __m512 b1 = _mm512_loadu_ps(bp + k * 32 + 16);
            const __m512 va0 = _mm512_set1_ps(a0[k]);
            c00 = _mm512_fmadd_ps(va0, b0, c00); c01 = _mm512_fmadd_ps(va0, b1, c01);
            const __m512 va1 = _mm512_set1_ps(a1[k]);
            c10 = _mm512_fmadd_ps(va1, b0, c10); c11 = _mm512_fmadd_ps(va1, b1, c11);
            const __m512 va2 = _mm512_set1_ps(a2[k]);
            c20 = _mm512_fmadd_ps(va2, b0, c20); c21 = _mm512_fmadd_ps(va2, b1, c21);
            const __m512 va3 = _mm512_set1_ps(a3[k]);
            c30 = _mm512_fmadd_ps(va3, b0, c30); c31 = _mm512_fmadd_ps(va3, b1, c31);
            const __m512 va4 = _mm512_set1_ps(a4[k]);
            c40 = _mm512_fmadd_ps(va4, b0, c40); c41 = _mm512_fmadd_ps(va4, b1, c41);
            const __m512 va5 = _mm512_set1_ps(a5[k]);
            c50 = _mm512_fmadd_ps(va5, b0, c50); c51 = _mm512_fmadd_ps(va5, b1, c51);
        }
        store_row_avx512(c + (m + 0) * n_stride + n0, c00, c01, vb0, vb1, has_bias, full, valid_n, add_to_c, round_fp16);
        store_row_avx512(c + (m + 1) * n_stride + n0, c10, c11, vb0, vb1, has_bias, full, valid_n, add_to_c, round_fp16);
        store_row_avx512(c + (m + 2) * n_stride + n0, c20, c21, vb0, vb1, has_bias, full, valid_n, add_to_c, round_fp16);
        store_row_avx512(c + (m + 3) * n_stride + n0, c30, c31, vb0, vb1, has_bias, full, valid_n, add_to_c, round_fp16);
        store_row_avx512(c + (m + 4) * n_stride + n0, c40, c41, vb0, vb1, has_bias, full, valid_n, add_to_c, round_fp16);
        store_row_avx512(c + (m + 5) * n_stride + n0, c50, c51, vb0, vb1, has_bias, full, valid_n, add_to_c, round_fp16);
    }
    for (; m < m1; ++m) {
        const float* am = a + m * k_dim;
        __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
        for (std::size_t k = 0; k < k_dim; ++k) {
            const __m512 va = _mm512_set1_ps(am[k]);
            c0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(bp + k * 32), c0);
            c1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(bp + k * 32 + 16), c1);
        }
        store_row_avx512(c + m * n_stride + n0, c0, c1, vb0, vb1, has_bias, full, valid_n, add_to_c, round_fp16);
    }
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
float dot_f32_f16_avx512(const float* a, const std::uint16_t* b, std::size_t n) noexcept {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),
                               _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16),
                               _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 16))), acc1);
    }
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),
                               _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))), acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * fp16_to_float(b[i]);
    return sum;
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void axpy_f32_f16_avx512(float* dst, float scale, const std::uint16_t* v, std::size_t n) noexcept {
    const __m512 vs = _mm512_set1_ps(scale);
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(vs, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + i))),
                                                  _mm512_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += scale * fp16_to_float(v[i]);
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
float dot_f32_avx512(const float* a, const float* b, std::size_t n) noexcept {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16) acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void axpy_f32_avx512(float* dst, float scale, const float* src, std::size_t n) noexcept {
    const __m512 vs = _mm512_set1_ps(scale);
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(vs, _mm512_loadu_ps(src + i), _mm512_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += scale * src[i];
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void gelu_f32_avx512(float* data, std::size_t n) noexcept {
    const __m512 v_inv_sqrt2 = _mm512_set1_ps(0.7071067811865475244f);
    const __m512i v_abs_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512i v_sign_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_half = _mm512_set1_ps(0.5f);
    const __m512 v_p = _mm512_set1_ps(0.3275911f);
    const __m512 v_a1 = _mm512_set1_ps(0.254829592f);
    const __m512 v_a2 = _mm512_set1_ps(-0.284496736f);
    const __m512 v_a3 = _mm512_set1_ps(1.421413741f);
    const __m512 v_a4 = _mm512_set1_ps(-1.453152027f);
    const __m512 v_a5 = _mm512_set1_ps(1.061405429f);
    const __m512 v_log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 v_ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 v_ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);
    const __m512 v_exp_min = _mm512_set1_ps(-87.0f);
    const __m512 v_c2 = _mm512_set1_ps(0.5f);
    const __m512 v_c3 = _mm512_set1_ps(0.16666667f);
    const __m512 v_c4 = _mm512_set1_ps(0.041666668f);
    const __m512 v_c5 = _mm512_set1_ps(0.008333334f);
    const __m512i v_127 = _mm512_set1_epi32(127);

    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(data + i);
        const __m512 z = _mm512_mul_ps(x, v_inv_sqrt2);
        const __m512 az = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(z), v_abs_mask));
        const __m512 t = _mm512_div_ps(v_one, _mm512_fmadd_ps(v_p, az, v_one));
        __m512 poly = _mm512_fmadd_ps(v_a5, t, v_a4);
        poly = _mm512_fmadd_ps(poly, t, v_a3);
        poly = _mm512_fmadd_ps(poly, t, v_a2);
        poly = _mm512_fmadd_ps(poly, t, v_a1);
        poly = _mm512_mul_ps(poly, t);

        const __m512 neg_z2 = _mm512_sub_ps(_mm512_setzero_ps(), _mm512_mul_ps(az, az));
        const __m512 clamped = _mm512_max_ps(neg_z2, v_exp_min);
        const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(clamped, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 r = _mm512_fnmadd_ps(kf, v_ln2_hi, clamped);
        r = _mm512_fnmadd_ps(kf, v_ln2_lo, r);
        __m512 ep = _mm512_fmadd_ps(v_c5, r, v_c4);
        ep = _mm512_fmadd_ps(ep, r, v_c3);
        ep = _mm512_fmadd_ps(ep, r, v_c2);
        ep = _mm512_fmadd_ps(ep, r, v_one);
        ep = _mm512_fmadd_ps(ep, r, v_one);
        const __m512i ki = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), v_127), 23);
        const __mmask16 alive = _mm512_cmp_ps_mask(neg_z2, v_exp_min, _CMP_GT_OQ);
        const __m512 ev = _mm512_maskz_mul_ps(alive, ep, _mm512_castsi512_ps(ki));

        const __m512 erf_abs = _mm512_fnmadd_ps(poly, ev, v_one);
        const __m512 erf_z = _mm512_castsi512_ps(_mm512_or_epi32(
            _mm512_castps_si512(erf_abs), _mm512_and_epi32(_mm512_castps_si512(x), v_sign_mask)));
        const __m512 res = _mm512_mul_ps(_mm512_mul_ps(v_half, x), _mm512_add_ps(v_one, erf_z));
        _mm512_storeu_ps(data + i, res);
    }
    for (; i < n; ++i) {
        const float x = data[i];
        data[i] = 0.5f * x * std::erfc(-x * 0.7071067811865475244f);
    }
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void fma_vec_f32_avx512(float* dst, const float* a, const float* b, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), _mm512_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += a[i] * b[i];
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void accum_sq_f32_avx512(float* acc, const float* x, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(vx, vx, _mm512_loadu_ps(acc + i)));
    }
    for (; i < n; ++i) acc[i] += x[i] * x[i];
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void grn_apply_f32_avx512(float* x, const float* scale, const float* beta, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        const __m512 vs = _mm512_loadu_ps(scale + i);
        const __m512 vb = _mm512_loadu_ps(beta + i);
        _mm512_storeu_ps(x + i, _mm512_add_ps(vx, _mm512_fmadd_ps(vs, vx, vb)));
    }
    for (; i < n; ++i) x[i] += scale[i] * x[i] + beta[i];
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void layernorm_f32_avx512(const float* x, const float* w, const float* b, float* out,
                          std::size_t cols, float eps) noexcept {
    __m512 vsum = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= cols; i += 16) vsum = _mm512_add_ps(vsum, _mm512_loadu_ps(x + i));
    float sum = _mm512_reduce_add_ps(vsum);
    for (; i < cols; ++i) sum += x[i];
    const float mean = sum / static_cast<float>(cols);
    const __m512 vmean = _mm512_set1_ps(mean);
    __m512 vvar = _mm512_setzero_ps();
    i = 0;
    for (; i + 16 <= cols; i += 16) {
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(x + i), vmean);
        vvar = _mm512_fmadd_ps(d, d, vvar);
    }
    float var = _mm512_reduce_add_ps(vvar);
    for (; i < cols; ++i) { const float d = x[i] - mean; var += d * d; }
    const float inv_std = 1.0f / std::sqrt(var / static_cast<float>(cols) + eps);
    const __m512 vinv = _mm512_set1_ps(inv_std);
    i = 0;
    if (w && b) {
        for (; i + 16 <= cols; i += 16) {
            const __m512 n = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vmean), vinv);
            _mm512_storeu_ps(out + i, _mm512_fmadd_ps(n, _mm512_loadu_ps(w + i), _mm512_loadu_ps(b + i)));
        }
        for (; i < cols; ++i) out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    } else if (w) {
        for (; i + 16 <= cols; i += 16) {
            const __m512 n = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vmean), vinv);
            _mm512_storeu_ps(out + i, _mm512_mul_ps(n, _mm512_loadu_ps(w + i)));
        }
        for (; i < cols; ++i) out[i] = (x[i] - mean) * inv_std * w[i];
    } else {
        for (; i + 16 <= cols; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vmean), vinv));
        }
        for (; i < cols; ++i) out[i] = (x[i] - mean) * inv_std;
    }
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void pack_fp16_avx512(const float* src, std::uint16_t* dst, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm512_cvtps_ph(_mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < n; ++i) dst[i] = float_to_fp16_scalar(src[i]);
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
void unpack_fp16_avx512(const std::uint16_t* src, float* dst, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
    }
    for (; i < n; ++i) dst[i] = fp16_to_float(src[i]);
}

#endif  // MOSS_CPU_X86_SIMD

void gemv_range(Isa isa, const Tensor& w, const float* x, float* y,
                std::size_t r0, std::size_t r1, std::size_t cols,
                const float* bias, bool add_residual, bool round_fp16) noexcept {
    switch (w.dtype) {
    case DType::F16: {
        const auto* ptr = reinterpret_cast<const std::uint16_t*>(w.data.data());
#if MOSS_CPU_X86_SIMD
        if (isa == Isa::Avx512) { gemv_f16_avx512(ptr, x, y, r0, r1, cols, bias, add_residual, round_fp16); return; }
        if (isa == Isa::Avx2) { gemv_f16_avx2(ptr, x, y, r0, r1, cols, bias, add_residual, round_fp16); return; }
#endif
        gemv_f16_scalar(ptr, x, y, r0, r1, cols, bias, add_residual, round_fp16);
        return;
    }
    case DType::I8: {
        const auto* ptr = reinterpret_cast<const std::int8_t*>(w.data.data());
        const float* scales = w.scales.data();
#if MOSS_CPU_X86_SIMD
        if (isa == Isa::Avx512) { gemv_i8_avx512(ptr, scales, x, y, r0, r1, cols, bias, add_residual, round_fp16); return; }
        if (isa == Isa::Avx2) { gemv_i8_avx2(ptr, scales, x, y, r0, r1, cols, bias, add_residual, round_fp16); return; }
#endif
        gemv_i8_scalar(ptr, scales, x, y, r0, r1, cols, bias, add_residual, round_fp16);
        return;
    }
    case DType::F32: {
        const auto* ptr = reinterpret_cast<const float*>(w.data.data());
#if MOSS_CPU_X86_SIMD
        if (isa == Isa::Avx512) { gemv_f32_avx512(ptr, x, y, r0, r1, cols, bias, add_residual, round_fp16); return; }
        if (isa == Isa::Avx2) { gemv_f32_avx2(ptr, x, y, r0, r1, cols, bias, add_residual, round_fp16); return; }
#endif
        gemv_f32_scalar(ptr, x, y, r0, r1, cols, bias, add_residual, round_fp16);
        return;
    }
    }
}

#if MOSS_CPU_X86_SIMD
// Shared outer-product GEMM driver for AVX-512 (NR=32) and AVX2 (NR=16).
// Packs B once in parallel into contiguous [n_blocks][K][NR], then runs L1/L2-resident
// 6x32 / 4x16 microkernels across dynamic (m_tile, n_block) work items!
template <std::size_t NR, class PackFn, class KernelFn>
void run_packed_gemm(ThreadPool& pool, std::size_t m, std::size_t n, std::size_t k,
                     PackFn&& pack_block, KernelFn&& run_tile) {
    const std::size_t n_blocks = (n + NR - 1) / NR;
    const std::size_t block_floats = k * NR;
    std::vector<float> bp(n_blocks * block_floats);
    if (n_blocks >= 4 && n * k >= 65536) {
        pool.parallel_for_dynamic(n_blocks, 1, [&](std::size_t b0, std::size_t b1, std::size_t) {
            for (std::size_t b = b0; b < b1; ++b) {
                pack_block(bp.data() + b * block_floats, b * NR);
            }
        });
    } else {
        for (std::size_t b = 0; b < n_blocks; ++b) {
            pack_block(bp.data() + b * block_floats, b * NR);
        }
    }
    constexpr std::size_t m_tile = (NR == 32) ? 48 : 32;  // Multiple of 6 (AVX-512) / 4 (AVX2)
    const std::size_t m_tiles = (m + m_tile - 1) / m_tile;
    const std::size_t total_tiles = m_tiles * n_blocks;
    if (total_tiles <= 1 || m * n * k < 32768) {
        for (std::size_t b = 0; b < n_blocks; ++b) {
            const std::size_t n0 = b * NR;
            run_tile(bp.data() + b * block_floats, 0, m, n0, std::min(NR, n - n0));
        }
        return;
    }
    pool.parallel_for_dynamic(total_tiles, 1, [&](std::size_t t0, std::size_t t1, std::size_t) {
        for (std::size_t t = t0; t < t1; ++t) {
            const std::size_t mt = t / n_blocks;
            const std::size_t b = t % n_blocks;
            const std::size_t m0 = mt * m_tile;
            const std::size_t m1 = std::min(m0 + m_tile, m);
            const std::size_t n0 = b * NR;
            run_tile(bp.data() + b * block_floats, m0, m1, n0, std::min(NR, n - n0));
        }
    });
}
#endif

}  // namespace

Isa detected_isa() noexcept {
    static const Isa isa = [] {
#if MOSS_CPU_X86_SIMD
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        constexpr unsigned base_req = bit_AVX | bit_FMA | bit_F16C | bit_OSXSAVE;
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || (ecx & base_req) != base_req) {
            return Isa::Scalar;
        }
        unsigned xcr_lo = 0, xcr_hi = 0;
        __asm__("xgetbv" : "=a"(xcr_lo), "=d"(xcr_hi) : "c"(0));
        if ((xcr_lo & 0x6u) != 0x6u) return Isa::Scalar;
        unsigned eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
        if (!__get_cpuid_count(7, 0, &eax7, &ebx7, &ecx7, &edx7)) return Isa::Scalar;
        constexpr unsigned avx512_req = bit_AVX512F | bit_AVX512BW | bit_AVX512VL;
        if ((xcr_lo & 0xE6u) == 0xE6u && (ebx7 & avx512_req) == avx512_req) {
            return Isa::Avx512;
        }
        if ((ebx7 & bit_AVX2) == bit_AVX2) {
            return Isa::Avx2;
        }
#endif
        return Isa::Scalar;
    }();
    return isa;
}

std::string_view isa_name(Isa isa) noexcept {
    switch (isa) {
    case Isa::Avx512: return "AVX-512";
    case Isa::Avx2: return "AVX2+FMA+F16C";
    case Isa::Scalar: return "Scalar";
    }
    return "Scalar";
}

void ThreadPool::spin_pause() noexcept {
#if MOSS_CPU_X86_SIMD
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

ThreadPool::ThreadPool(std::size_t thread_count) {
    const std::size_t count = thread_count ? thread_count : parse_env_threads();
#ifdef __linux__
    // Collect the CPUs allowed by our current affinity mask so threads stay
    // pinned to stable NUMA nodes without violating container/cgroup cpusets.
    std::vector<int> allowed_cpus;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &mask)) allowed_cpus.push_back(c);
        }
    }
    if (allowed_cpus.size() >= count) {
        cpu_set_t self_set;
        CPU_ZERO(&self_set);
        CPU_SET(allowed_cpus[0], &self_set);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(self_set), &self_set);
    }
#endif
    threads_.reserve(count > 1 ? count - 1 : 0);
    for (std::size_t tid = 1; tid < count; ++tid) {
        threads_.emplace_back(&ThreadPool::worker_loop, this, tid);
#ifdef __linux__
        if (allowed_cpus.size() >= count) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(allowed_cpus[tid], &set);
            (void)pthread_setaffinity_np(threads_.back().native_handle(), sizeof(set), &set);
        }
#endif
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard lock(mutex_);
        stop_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& t : threads_) {
        if (t.joinable()) t.join();
    }
}

void ThreadPool::worker_loop(std::size_t tid) {
    std::uint64_t seen_gen = 0;
    constexpr std::size_t spin_limit = 4096;
    for (;;) {
        std::uint64_t gen = generation_.load(std::memory_order_acquire);
        if (gen == seen_gen) {
            for (std::size_t s = 0; s < spin_limit; ++s) {
                spin_pause();
                gen = generation_.load(std::memory_order_acquire);
                if (gen != seen_gen || stop_.load(std::memory_order_relaxed)) break;
            }
        }
        if (gen == seen_gen) {
            std::unique_lock lock(mutex_);
            sleeping_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait(lock, [&] {
                return stop_.load(std::memory_order_acquire) ||
                       generation_.load(std::memory_order_seq_cst) != seen_gen;
            });
            sleeping_.fetch_sub(1, std::memory_order_seq_cst);
            if (stop_.load(std::memory_order_acquire)) return;
            gen = generation_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen_gen = gen;
        if (tid < current_task_.active_threads) {
            current_task_.invoke(current_task_.ctx, tid, current_task_.active_threads);
        }
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

ThreadPool& shared_pool() {
    static ThreadPool pool;
    return pool;
}

void pack_fp16(std::span<const float> src, std::span<std::uint16_t> dst) noexcept {
    const std::size_t n = src.size();
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) { pack_fp16_avx512(src.data(), dst.data(), n); return; }
    if (isa == Isa::Avx2) { pack_fp16_avx2(src.data(), dst.data(), n); return; }
#endif
    for (std::size_t i = 0; i < n; ++i) dst[i] = float_to_fp16_scalar(src[i]);
}

void unpack_fp16(std::span<const std::uint16_t> src, std::span<float> dst) noexcept {
    const std::size_t n = src.size();
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) { unpack_fp16_avx512(src.data(), dst.data(), n); return; }
    if (isa == Isa::Avx2) { unpack_fp16_avx2(src.data(), dst.data(), n); return; }
#endif
    for (std::size_t i = 0; i < n; ++i) dst[i] = fp16_to_float(src[i]);
}

void rmsnorm(const float* x, const float* w, float* out, std::size_t cols,
             bool round_input, bool half_variance) noexcept {
    float sum = 0.0f;
    if (round_input || half_variance) {
        for (std::size_t i = 0; i < cols; ++i) {
            const float v = round_input ? fp16(x[i]) : x[i];
            const float sq = v * v;
            sum += half_variance ? fp16(sq) : sq;
        }
    } else {
        sum = dot_f32(x, x, cols);
    }
    const float mean = sum / static_cast<float>(cols);
    const float scale = half_variance
                            ? fp16(1.0f / std::sqrt(fp16(fp16(mean) + 1e-6f)))
                            : (1.0f / std::sqrt(mean + 1e-6f));
    for (std::size_t i = 0; i < cols; ++i) {
        const float v = round_input ? fp16(x[i]) : x[i];
        out[i] = fp16(fp16(v * scale) * w[i]);
    }
}

void layernorm_f32(const float* x, const float* w, const float* b, float* out,
                   std::size_t cols, float eps) noexcept {
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) { layernorm_f32_avx512(x, w, b, out, cols, eps); return; }
    if (isa == Isa::Avx2) { layernorm_f32_avx2(x, w, b, out, cols, eps); return; }
#endif
    double sum = 0.0;
    for (std::size_t i = 0; i < cols; ++i) sum += x[i];
    const float mean = static_cast<float>(sum / static_cast<double>(cols));
    double var = 0.0;
    for (std::size_t i = 0; i < cols; ++i) {
        const float d = x[i] - mean;
        var += static_cast<double>(d) * static_cast<double>(d);
    }
    const float inv_std = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(cols)) + eps);
    if (w && b) {
        for (std::size_t i = 0; i < cols; ++i) out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    } else if (w) {
        for (std::size_t i = 0; i < cols; ++i) out[i] = (x[i] - mean) * inv_std * w[i];
    } else {
        for (std::size_t i = 0; i < cols; ++i) out[i] = (x[i] - mean) * inv_std;
    }
}

void gemv(ThreadPool& pool, const Tensor& w, const float* x, float* y,
          const float* bias, bool add_residual, bool round_fp16) {
    const std::size_t rows = w.shape[0];
    const std::size_t cols = w.shape[1];
    const Isa isa = detected_isa();
    if (rows * cols < 8192) {
        gemv_range(isa, w, x, y, 0, rows, cols, bias, add_residual, round_fp16);
        return;
    }
    pool.parallel_for(rows, 4, [&](std::size_t r0, std::size_t r1, std::size_t) {
        gemv_range(isa, w, x, y, r0, r1, cols, bias, add_residual, round_fp16);
    });
}

void gemv_qkv(ThreadPool& pool, const Tensor& wq, const Tensor& wk, const Tensor& wv,
              const float* x, float* q, float* k, float* v) {
    const std::size_t qr = wq.shape[0];
    const std::size_t kr = wk.shape[0];
    const std::size_t vr = wv.shape[0];
    const std::size_t cols = wq.shape[1];
    const std::size_t total = qr + kr + vr;
    const Isa isa = detected_isa();
    pool.parallel_for(total, 4, [&](std::size_t r0, std::size_t r1, std::size_t) {
        if (r0 < qr) {
            gemv_range(isa, wq, x, q, r0, std::min(r1, qr), cols, nullptr, false, false);
        }
        if (r1 > qr && r0 < qr + kr) {
            const std::size_t k0 = r0 > qr ? r0 - qr : 0;
            const std::size_t k1 = std::min(r1, qr + kr) - qr;
            gemv_range(isa, wk, x, k, k0, k1, cols, nullptr, false, false);
        }
        if (r1 > qr + kr) {
            const std::size_t v0 = r0 > qr + kr ? r0 - qr - kr : 0;
            const std::size_t v1 = r1 - qr - kr;
            gemv_range(isa, wv, x, v, v0, v1, cols, nullptr, false, false);
        }
    });
}

void gemv_swiglu(ThreadPool& pool, const Tensor& w_gate, const Tensor& w_up,
                 const float* x, float* out) {
    const std::size_t rows = w_gate.shape[0];
    const std::size_t cols = w_gate.shape[1];
    const Isa isa = detected_isa();
    pool.parallel_for(rows, 4, [&](std::size_t r0, std::size_t r1, std::size_t) {
        if (w_gate.dtype == DType::F16 && w_up.dtype == DType::F16) {
            const auto* wg = reinterpret_cast<const std::uint16_t*>(w_gate.data.data());
            const auto* wu = reinterpret_cast<const std::uint16_t*>(w_up.data.data());
#if MOSS_CPU_X86_SIMD
            if (isa == Isa::Avx512) { swiglu_f16_avx512(wg, wu, x, out, r0, r1, cols); return; }
            if (isa == Isa::Avx2) { swiglu_f16_avx2(wg, wu, x, out, r0, r1, cols); return; }
#endif
            swiglu_f16_scalar(wg, wu, x, out, r0, r1, cols);
            return;
        }
        if (w_gate.dtype == DType::I8 && w_up.dtype == DType::I8) {
            const auto* wg = reinterpret_cast<const std::int8_t*>(w_gate.data.data());
            const auto* wu = reinterpret_cast<const std::int8_t*>(w_up.data.data());
#if MOSS_CPU_X86_SIMD
            if (isa == Isa::Avx512) {
                swiglu_i8_avx512(wg, w_gate.scales.data(), wu, w_up.scales.data(), x, out, r0, r1, cols);
                return;
            }
            if (isa == Isa::Avx2) {
                swiglu_i8_avx2(wg, w_gate.scales.data(), wu, w_up.scales.data(), x, out, r0, r1, cols);
                return;
            }
#endif
            swiglu_i8_scalar(wg, w_gate.scales.data(), wu, w_up.scales.data(), x, out, r0, r1, cols);
            return;
        }
        if (w_gate.dtype == DType::F32 && w_up.dtype == DType::F32) {
            swiglu_f32_scalar(reinterpret_cast<const float*>(w_gate.data.data()),
                              reinterpret_cast<const float*>(w_up.data.data()), x, out, r0, r1, cols);
            return;
        }
        std::vector<float> tmp_g(r1 - r0), tmp_u(r1 - r0);
        gemv_range(isa, w_gate, x, tmp_g.data() - r0, r0, r1, cols, nullptr, false, false);
        gemv_range(isa, w_up, x, tmp_u.data() - r0, r0, r1, cols, nullptr, false, false);
        for (std::size_t r = r0; r < r1; ++r) out[r] = swiglu_scalar(tmp_g[r - r0], tmp_u[r - r0]);
    });
}

#if MOSS_CPU_X86_SIMD
static void gemm_f16_avx2(const std::uint16_t* w, const float* x, float* y,
                          std::size_t m0, std::size_t m1, std::size_t r0, std::size_t r1,
                          std::size_t rows, std::size_t cols,
                          const float* bias, bool add_residual, bool round_fp16) noexcept;
static void gemm_i8_avx2(const std::int8_t* w, const float* scales, const float* x, float* y,
                         std::size_t m0, std::size_t m1, std::size_t r0, std::size_t r1,
                         std::size_t rows, std::size_t cols,
                         const float* bias, bool add_residual, bool round_fp16) noexcept;
#endif

void gemm(ThreadPool& pool, const Tensor& w, const float* x, float* y, std::size_t m,
          const float* bias, bool add_residual, bool round_fp16) {
    if (m == 0) return;
    if (m == 1) {
        gemv(pool, w, x, y, bias, add_residual, round_fp16);
        return;
    }
    const std::size_t rows = w.shape[0];
    const std::size_t cols = w.shape[1];
    const Isa isa = detected_isa();
    if (w.dtype == DType::F32 && !round_fp16) {
        gemm_f32(pool, x, reinterpret_cast<const float*>(w.data.data()), y, m, rows, cols, bias, add_residual);
        return;
    }
    if (rows >= pool.size() * 16) {
        pool.parallel_for(rows, 4, [&](std::size_t r0, std::size_t r1, std::size_t) {
#if MOSS_CPU_X86_SIMD
            if (isa == Isa::Avx512 && w.dtype == DType::F16) {
                gemm_f16_avx512(reinterpret_cast<const std::uint16_t*>(w.data.data()), x, y,
                                0, m, r0, r1, rows, cols, bias, add_residual, round_fp16);
                return;
            }
            if (isa == Isa::Avx512 && w.dtype == DType::I8) {
                gemm_i8_avx512(reinterpret_cast<const std::int8_t*>(w.data.data()), w.scales.data(), x, y,
                               0, m, r0, r1, rows, cols, bias, add_residual, round_fp16);
                return;
            }
            if (isa == Isa::Avx2 && w.dtype == DType::F16) {
                gemm_f16_avx2(reinterpret_cast<const std::uint16_t*>(w.data.data()), x, y,
                              0, m, r0, r1, rows, cols, bias, add_residual, round_fp16);
                return;
            }
            if (isa == Isa::Avx2 && w.dtype == DType::I8) {
                gemm_i8_avx2(reinterpret_cast<const std::int8_t*>(w.data.data()), w.scales.data(), x, y,
                             0, m, r0, r1, rows, cols, bias, add_residual, round_fp16);
                return;
            }
#endif
            for (std::size_t mi = 0; mi < m; ++mi) {
                gemv_range(isa, w, x + mi * cols, y + mi * rows, r0, r1, cols, bias, add_residual, round_fp16);
            }
        });
    } else {
        pool.parallel_for(m, 4, [&](std::size_t m0, std::size_t m1, std::size_t) {
#if MOSS_CPU_X86_SIMD
            if (isa == Isa::Avx512 && w.dtype == DType::F16) {
                gemm_f16_avx512(reinterpret_cast<const std::uint16_t*>(w.data.data()), x, y,
                                m0, m1, 0, rows, rows, cols, bias, add_residual, round_fp16);
                return;
            }
            if (isa == Isa::Avx512 && w.dtype == DType::I8) {
                gemm_i8_avx512(reinterpret_cast<const std::int8_t*>(w.data.data()), w.scales.data(), x, y,
                               m0, m1, 0, rows, rows, cols, bias, add_residual, round_fp16);
                return;
            }
            if (isa == Isa::Avx2 && w.dtype == DType::F16) {
                gemm_f16_avx2(reinterpret_cast<const std::uint16_t*>(w.data.data()), x, y,
                              m0, m1, 0, rows, rows, cols, bias, add_residual, round_fp16);
                return;
            }
            if (isa == Isa::Avx2 && w.dtype == DType::I8) {
                gemm_i8_avx2(reinterpret_cast<const std::int8_t*>(w.data.data()), w.scales.data(), x, y,
                             m0, m1, 0, rows, rows, cols, bias, add_residual, round_fp16);
                return;
            }
#endif
            for (std::size_t mi = m0; mi < m1; ++mi) {
                gemv_range(isa, w, x + mi * cols, y + mi * rows, 0, rows, cols, bias, add_residual, round_fp16);
            }
        });
    }
}

void gemm_f32(ThreadPool& pool, const float* a, const float* b, float* c,
              std::size_t m, std::size_t n, std::size_t k,
              const float* bias, bool add_to_c) {
    if (m == 0 || n == 0) return;
    const Isa isa = detected_isa();
    if (m == 1) {
        if (n * k < 8192) {
#if MOSS_CPU_X86_SIMD
            if (isa == Isa::Avx512) { gemv_f32_avx512(b, a, c, 0, n, k, bias, add_to_c, false); return; }
            if (isa == Isa::Avx2) { gemv_f32_avx2(b, a, c, 0, n, k, bias, add_to_c, false); return; }
#endif
            gemv_f32_scalar(b, a, c, 0, n, k, bias, add_to_c, false);
            return;
        }
        pool.parallel_for_dynamic(n, 32, [&](std::size_t n0, std::size_t n1, std::size_t) {
#if MOSS_CPU_X86_SIMD
            if (isa == Isa::Avx512) { gemv_f32_avx512(b, a, c, n0, n1, k, bias, add_to_c, false); return; }
            if (isa == Isa::Avx2) { gemv_f32_avx2(b, a, c, n0, n1, k, bias, add_to_c, false); return; }
#endif
            gemv_f32_scalar(b, a, c, n0, n1, k, bias, add_to_c, false);
        });
        return;
    }
#if MOSS_CPU_X86_SIMD
    if (isa == Isa::Avx512) {
        run_packed_gemm<32>(
            pool, m, n, k,
            [&](float* bp, std::size_t n0) { pack_b_panel_f32<32>(b, bp, n0, n, 0, k, k); },
            [&](const float* bp, std::size_t m0, std::size_t m1, std::size_t n0, std::size_t vn) {
                gemm_packed_6x32_avx512(a, bp, c, m0, m1, n0, vn, n, k, bias, add_to_c, false);
            });
        return;
    }
    if (isa == Isa::Avx2) {
        run_packed_gemm<16>(
            pool, m, n, k,
            [&](float* bp, std::size_t n0) { pack_b_panel_f32<16>(b, bp, n0, n, 0, k, k); },
            [&](const float* bp, std::size_t m0, std::size_t m1, std::size_t n0, std::size_t vn) {
                gemm_packed_4x16_avx2(a, bp, c, m0, m1, n0, vn, n, k, bias, add_to_c, false);
            });
        return;
    }
#endif
    pool.parallel_for_dynamic(m, 8, [&](std::size_t m0, std::size_t m1, std::size_t) {
        for (std::size_t mi = m0; mi < m1; ++mi) {
            gemv_f32_scalar(b, a + mi * k, c + mi * n, 0, n, k, bias, add_to_c, false);
        }
    });
}

float dot_f32_f16(const float* a, const std::uint16_t* b_f16, std::size_t n) noexcept {
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) return dot_f32_f16_avx512(a, b_f16, n);
    if (isa == Isa::Avx2) return dot_f32_f16_avx2(a, b_f16, n);
#endif
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) sum += a[i] * fp16_to_float(b_f16[i]);
    return sum;
}

void axpy_f32_f16(float* dst, float scale, const std::uint16_t* v_f16, std::size_t n) noexcept {
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) { axpy_f32_f16_avx512(dst, scale, v_f16, n); return; }
    if (isa == Isa::Avx2) { axpy_f32_f16_avx2(dst, scale, v_f16, n); return; }
#endif
    for (std::size_t i = 0; i < n; ++i) dst[i] += scale * fp16_to_float(v_f16[i]);
}

float dot_f32(const float* a, const float* b, std::size_t n) noexcept {
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) return dot_f32_avx512(a, b, n);
    if (isa == Isa::Avx2) return dot_f32_avx2(a, b, n);
#endif
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

void axpy_f32(float* dst, float scale, const float* src, std::size_t n) noexcept {
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) { axpy_f32_avx512(dst, scale, src, n); return; }
    if (isa == Isa::Avx2) { axpy_f32_avx2(dst, scale, src, n); return; }
#endif
    for (std::size_t i = 0; i < n; ++i) dst[i] += scale * src[i];
}

void gelu_f32(float* data, std::size_t n) noexcept {
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) { gelu_f32_avx512(data, n); return; }
    if (isa == Isa::Avx2) { gelu_f32_avx2(data, n); return; }
#endif
    for (std::size_t i = 0; i < n; ++i) {
        const float x = data[i];
        data[i] = 0.5f * x * std::erfc(-x * 0.7071067811865475244f);
    }
}

void gemm_f32_fused(ThreadPool& pool, const float* a, const float* b, float* c,
                    std::size_t m, std::size_t n, std::size_t k,
                    const float* bias, bool apply_gelu, float* out_sum_sq,
                    const float* out_scale, float* residual_dst) {
    if (m == 0 || n == 0) return;
    const Isa isa = detected_isa();
    const std::size_t nthreads = pool.size();
    std::vector<std::vector<float>> sq_partials;
    if (out_sum_sq) sq_partials.assign(nthreads, std::vector<float>(n, 0.0f));

#if MOSS_CPU_X86_SIMD
    if (isa == Isa::Avx512 || isa == Isa::Avx2) {
        const std::size_t nr = (isa == Isa::Avx512) ? 32 : 16;
        const std::size_t n_blocks = (n + nr - 1) / nr;
        const std::size_t block_floats = k * nr;
        std::vector<float> bp(n_blocks * block_floats);
        if (n_blocks >= 4 && n * k >= 65536) {
            pool.parallel_for(n_blocks, 1, [&](std::size_t b0, std::size_t b1, std::size_t) {
                for (std::size_t blk = b0; blk < b1; ++blk) {
                    if (isa == Isa::Avx512) pack_b_panel_f32<32>(b, bp.data() + blk * block_floats, blk * 32, n, 0, k, k);
                    else pack_b_panel_f32<16>(b, bp.data() + blk * block_floats, blk * 16, n, 0, k, k);
                }
            });
        } else {
            for (std::size_t blk = 0; blk < n_blocks; ++blk) {
                if (isa == Isa::Avx512) pack_b_panel_f32<32>(b, bp.data() + blk * block_floats, blk * 32, n, 0, k, k);
                else pack_b_panel_f32<16>(b, bp.data() + blk * block_floats, blk * 16, n, 0, k, k);
            }
        }
        // Shard M across threads so every thread computes full output rows in a tiny L2-resident
        // tile (m_tile rows x N), then fuses GELU / sum_sq / residual_scale directly in L2 cache!
        constexpr std::size_t m_tile = 48;
        pool.parallel_for(m, m_tile, [&](std::size_t m0, std::size_t m1, std::size_t tid) {
            std::vector<float> local_tile;
            const bool use_local = (c == nullptr && residual_dst != nullptr);
            if (use_local) local_tile.resize(m_tile * n);
            float* acc = out_sum_sq ? sq_partials[tid].data() : nullptr;
            for (std::size_t mt0 = m0; mt0 < m1; mt0 += m_tile) {
                const std::size_t mt1 = std::min(mt0 + m_tile, m1);
                const std::size_t rows = mt1 - mt0;
                float* dst_base = use_local ? local_tile.data() : (c + mt0 * n);
                for (std::size_t blk = 0; blk < n_blocks; ++blk) {
                    const std::size_t n0 = blk * nr;
                    const std::size_t vn = std::min(nr, n - n0);
                    if (isa == Isa::Avx512) {
                        gemm_packed_6x32_avx512(a + mt0 * k, bp.data() + blk * block_floats, dst_base,
                                                0, rows, n0, vn, n, k, bias, false, false);
                    } else {
                        gemm_packed_4x16_avx2(a + mt0 * k, bp.data() + blk * block_floats, dst_base,
                                              0, rows, n0, vn, n, k, bias, false, false);
                    }
                }
                if (apply_gelu) gelu_f32(dst_base, rows * n);
                if (acc) {
                    for (std::size_t r = 0; r < rows; ++r) accum_sq_f32(acc, dst_base + r * n, n);
                }
                if (residual_dst && out_scale) {
                    for (std::size_t r = 0; r < rows; ++r) {
                        fma_vec_f32(residual_dst + (mt0 + r) * n, dst_base + r * n, out_scale, n);
                    }
                }
            }
        });
        if (out_sum_sq) {
            std::memset(out_sum_sq, 0, n * sizeof(float));
            for (std::size_t t = 0; t < nthreads; ++t) {
                for (std::size_t j = 0; j < n; ++j) out_sum_sq[j] += sq_partials[t][j];
            }
        }
        return;
    }
#endif
    std::vector<float> tmp;
    float* out_ptr = c;
    if (!out_ptr) {
        tmp.resize(m * n);
        out_ptr = tmp.data();
    }
    gemm_f32(pool, a, b, out_ptr, m, n, k, bias, false);
    if (apply_gelu) {
        pool.parallel_for(m * n, 256, [&](std::size_t i0, std::size_t i1, std::size_t) {
            gelu_f32(out_ptr + i0, i1 - i0);
        });
    }
    if (out_sum_sq) {
        std::memset(out_sum_sq, 0, n * sizeof(float));
        for (std::size_t r = 0; r < m; ++r) accum_sq_f32(out_sum_sq, out_ptr + r * n, n);
    }
    if (residual_dst && out_scale) {
        for (std::size_t r = 0; r < m; ++r) fma_vec_f32(residual_dst + r * n, out_ptr + r * n, out_scale, n);
    }
}

void fma_vec_f32(float* dst, const float* a, const float* b, std::size_t n) noexcept {
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) { fma_vec_f32_avx512(dst, a, b, n); return; }
    if (isa == Isa::Avx2) { fma_vec_f32_avx2(dst, a, b, n); return; }
#endif
    for (std::size_t i = 0; i < n; ++i) dst[i] += a[i] * b[i];
}

void accum_sq_f32(float* acc, const float* x, std::size_t n) noexcept {
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) { accum_sq_f32_avx512(acc, x, n); return; }
    if (isa == Isa::Avx2) { accum_sq_f32_avx2(acc, x, n); return; }
#endif
    for (std::size_t i = 0; i < n; ++i) acc[i] += x[i] * x[i];
}

void grn_apply_f32(float* x, const float* scale, const float* beta, std::size_t n) noexcept {
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) { grn_apply_f32_avx512(x, scale, beta, n); return; }
    if (isa == Isa::Avx2) { grn_apply_f32_avx2(x, scale, beta, n); return; }
#endif
    for (std::size_t i = 0; i < n; ++i) x[i] += scale[i] * x[i] + beta[i];
}

#if MOSS_CPU_X86_SIMD
[[gnu::target("avx512f,avx512bw,avx512vl,fma")]]
static void rmsnorm_eps_avx512(const float* x, const float* w, float* out, std::size_t cols, float eps) noexcept {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= cols; i += 32) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        const __m512 v1 = _mm512_loadu_ps(x + i + 16);
        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
        acc1 = _mm512_fmadd_ps(v1, v1, acc1);
    }
    for (; i + 16 <= cols; i += 16) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
    }
    float sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < cols; ++i) sum_sq += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(cols) + eps);
    const __m512 vinv = _mm512_set1_ps(inv);
    i = 0;
    for (; i + 16 <= cols; i += 16) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        const __m512 vw = _mm512_loadu_ps(w + i);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
    }
    for (; i < cols; ++i) out[i] = x[i] * inv * w[i];
}

[[gnu::target("avx2,fma")]]
static void rmsnorm_eps_avx2(const float* x, const float* w, float* out, std::size_t cols, float eps) noexcept {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= cols; i += 16) {
        const __m256 v0 = _mm256_loadu_ps(x + i);
        const __m256 v1 = _mm256_loadu_ps(x + i + 8);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
    }
    for (; i + 8 <= cols; i += 8) {
        const __m256 v0 = _mm256_loadu_ps(x + i);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
    }
    float sum_sq = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < cols; ++i) sum_sq += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(cols) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= cols; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
    for (; i < cols; ++i) out[i] = x[i] * inv * w[i];
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma")]]
static void adaln_rmsnorm_avx512(float* x, const float* adaln_norm, const float* coeffs,
                                 const float* in_norm, float* normed, std::size_t cols, float eps) noexcept {
    const float* gamma = coeffs;
    const float* beta = coeffs + cols;
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= cols; i += 32) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        const __m512 v1 = _mm512_loadu_ps(x + i + 16);
        s0 = _mm512_fmadd_ps(v0, v0, s0);
        s1 = _mm512_fmadd_ps(v1, v1, s1);
    }
    for (; i + 16 <= cols; i += 16) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        s0 = _mm512_fmadd_ps(v0, v0, s0);
    }
    float sum_sq1 = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < cols; ++i) sum_sq1 += x[i] * x[i];
    const float inv1 = 1.0f / std::sqrt(sum_sq1 / static_cast<float>(cols) + eps);
    const __m512 vinv1 = _mm512_set1_ps(inv1);

    __m512 t0 = _mm512_setzero_ps(), t1 = _mm512_setzero_ps();
    i = 0;
    for (; i + 32 <= cols; i += 32) {
        const __m512 vx0 = _mm512_loadu_ps(x + i);
        const __m512 vx1 = _mm512_loadu_ps(x + i + 16);
        const __m512 n0 = _mm512_mul_ps(_mm512_mul_ps(vx0, vinv1), _mm512_loadu_ps(adaln_norm + i));
        const __m512 n1 = _mm512_mul_ps(_mm512_mul_ps(vx1, vinv1), _mm512_loadu_ps(adaln_norm + i + 16));
        const __m512 nx0 = _mm512_add_ps(vx0, _mm512_fmadd_ps(n0, _mm512_loadu_ps(gamma + i), _mm512_loadu_ps(beta + i)));
        const __m512 nx1 = _mm512_add_ps(vx1, _mm512_fmadd_ps(n1, _mm512_loadu_ps(gamma + i + 16), _mm512_loadu_ps(beta + i + 16)));
        _mm512_storeu_ps(x + i, nx0);
        _mm512_storeu_ps(x + i + 16, nx1);
        t0 = _mm512_fmadd_ps(nx0, nx0, t0);
        t1 = _mm512_fmadd_ps(nx1, nx1, t1);
    }
    for (; i + 16 <= cols; i += 16) {
        const __m512 vx0 = _mm512_loadu_ps(x + i);
        const __m512 n0 = _mm512_mul_ps(_mm512_mul_ps(vx0, vinv1), _mm512_loadu_ps(adaln_norm + i));
        const __m512 nx0 = _mm512_add_ps(vx0, _mm512_fmadd_ps(n0, _mm512_loadu_ps(gamma + i), _mm512_loadu_ps(beta + i)));
        _mm512_storeu_ps(x + i, nx0);
        t0 = _mm512_fmadd_ps(nx0, nx0, t0);
    }
    float sum_sq2 = _mm512_reduce_add_ps(_mm512_add_ps(t0, t1));
    for (; i < cols; ++i) {
        const float n = x[i] * inv1 * adaln_norm[i];
        const float nx = x[i] + n * gamma[i] + beta[i];
        x[i] = nx;
        sum_sq2 += nx * nx;
    }
    if (normed && in_norm) {
        const float inv2 = 1.0f / std::sqrt(sum_sq2 / static_cast<float>(cols) + eps);
        const __m512 vinv2 = _mm512_set1_ps(inv2);
        i = 0;
        for (; i + 16 <= cols; i += 16) {
            _mm512_storeu_ps(normed + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinv2), _mm512_loadu_ps(in_norm + i)));
        }
        for (; i < cols; ++i) normed[i] = x[i] * inv2 * in_norm[i];
    }
}

[[gnu::target("avx2,fma")]]
static void adaln_rmsnorm_avx2(float* x, const float* adaln_norm, const float* coeffs,
                               const float* in_norm, float* normed, std::size_t cols, float eps) noexcept {
    const float* gamma = coeffs;
    const float* beta = coeffs + cols;
    const float sum_sq1 = dot_f32_avx2(x, x, cols);
    const float inv1 = 1.0f / std::sqrt(sum_sq1 / static_cast<float>(cols) + eps);
    const __m256 vinv1 = _mm256_set1_ps(inv1);
    __m256 t0 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= cols; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m256 n = _mm256_mul_ps(_mm256_mul_ps(vx, vinv1), _mm256_loadu_ps(adaln_norm + i));
        const __m256 nx = _mm256_add_ps(vx, _mm256_fmadd_ps(n, _mm256_loadu_ps(gamma + i), _mm256_loadu_ps(beta + i)));
        _mm256_storeu_ps(x + i, nx);
        t0 = _mm256_fmadd_ps(nx, nx, t0);
    }
    float sum_sq2 = hsum256(t0);
    for (; i < cols; ++i) {
        const float n = x[i] * inv1 * adaln_norm[i];
        const float nx = x[i] + n * gamma[i] + beta[i];
        x[i] = nx;
        sum_sq2 += nx * nx;
    }
    if (normed && in_norm) {
        const float inv2 = 1.0f / std::sqrt(sum_sq2 / static_cast<float>(cols) + eps);
        const __m256 vinv2 = _mm256_set1_ps(inv2);
        i = 0;
        for (; i + 8 <= cols; i += 8) {
            _mm256_storeu_ps(normed + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv2), _mm256_loadu_ps(in_norm + i)));
        }
        for (; i < cols; ++i) normed[i] = x[i] * inv2 * in_norm[i];
    }
}
#endif

void rmsnorm_eps(const float* x, const float* w, float* out, std::size_t cols, float eps) noexcept {
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) { rmsnorm_eps_avx512(x, w, out, cols, eps); return; }
    if (isa == Isa::Avx2) { rmsnorm_eps_avx2(x, w, out, cols, eps); return; }
#endif
    const float sum_sq = dot_f32(x, x, cols);
    const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(cols) + eps);
    for (std::size_t i = 0; i < cols; ++i) out[i] = x[i] * inv * w[i];
}

void adaln_rmsnorm_f32(float* x, const float* adaln_norm, const float* coeffs,
                       const float* in_norm, float* normed, std::size_t cols, float eps) noexcept {
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) { adaln_rmsnorm_avx512(x, adaln_norm, coeffs, in_norm, normed, cols, eps); return; }
    if (isa == Isa::Avx2) { adaln_rmsnorm_avx2(x, adaln_norm, coeffs, in_norm, normed, cols, eps); return; }
#endif
    const float* gamma = coeffs;
    const float* beta = coeffs + cols;
    const float inv1 = 1.0f / std::sqrt(dot_f32(x, x, cols) / static_cast<float>(cols) + eps);
    float sum_sq2 = 0.0f;
    for (std::size_t i = 0; i < cols; ++i) {
        const float n = x[i] * inv1 * adaln_norm[i];
        const float nx = x[i] + n * gamma[i] + beta[i];
        x[i] = nx;
        sum_sq2 += nx * nx;
    }
    if (normed && in_norm) {
        const float inv2 = 1.0f / std::sqrt(sum_sq2 / static_cast<float>(cols) + eps);
        for (std::size_t i = 0; i < cols; ++i) normed[i] = x[i] * inv2 * in_norm[i];
    }
}

#if MOSS_CPU_X86_SIMD
// 2-token x 4-row register-blocked AVX2 GEMM for FP16 weights (for consumer AVX2 CPUs!).
[[gnu::target("avx2,fma,f16c")]]
static void gemm_f16_avx2(const std::uint16_t* w, const float* x, float* y,
                          std::size_t m0, std::size_t m1, std::size_t r0, std::size_t r1,
                          std::size_t rows, std::size_t cols,
                          const float* bias, bool add_residual, bool round_fp16) noexcept {
    std::size_t m = m0;
    for (; m + 2 <= m1; m += 2) {
        const float* x0 = x + (m + 0) * cols;
        const float* x1 = x + (m + 1) * cols;
        float* y0 = y + (m + 0) * rows;
        float* y1 = y + (m + 1) * rows;
        std::size_t r = r0;
        for (; r + 4 <= r1; r += 4) {
            const std::uint16_t* w0 = w + (r + 0) * cols;
            const std::uint16_t* w1 = w + (r + 1) * cols;
            const std::uint16_t* w2 = w + (r + 2) * cols;
            const std::uint16_t* w3 = w + (r + 3) * cols;
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
            std::size_t k = 0;
            for (; k + 8 <= cols; k += 8) {
                const __m256 vx0 = _mm256_loadu_ps(x0 + k);
                const __m256 vx1 = _mm256_loadu_ps(x1 + k);
                const __m256 vw0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + k)));
                c00 = _mm256_fmadd_ps(vw0, vx0, c00); c10 = _mm256_fmadd_ps(vw0, vx1, c10);
                const __m256 vw1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + k)));
                c01 = _mm256_fmadd_ps(vw1, vx0, c01); c11 = _mm256_fmadd_ps(vw1, vx1, c11);
                const __m256 vw2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + k)));
                c02 = _mm256_fmadd_ps(vw2, vx0, c02); c12 = _mm256_fmadd_ps(vw2, vx1, c12);
                const __m256 vw3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + k)));
                c03 = _mm256_fmadd_ps(vw3, vx0, c03); c13 = _mm256_fmadd_ps(vw3, vx1, c13);
            }
            float s0[4] = {hsum256(c00), hsum256(c01), hsum256(c02), hsum256(c03)};
            float s1[4] = {hsum256(c10), hsum256(c11), hsum256(c12), hsum256(c13)};
            for (; k < cols; ++k) {
                const float fw[4] = {fp16_to_float(w0[k]), fp16_to_float(w1[k]), fp16_to_float(w2[k]), fp16_to_float(w3[k])};
                for (int j = 0; j < 4; ++j) { s0[j] += fw[j] * x0[k]; s1[j] += fw[j] * x1[k]; }
            }
            for (std::size_t j = 0; j < 4; ++j) {
                store_output_scalar(y0[r + j], s0[j], bias, r + j, add_residual, round_fp16);
                store_output_scalar(y1[r + j], s1[j], bias, r + j, add_residual, round_fp16);
            }
        }
        if (r < r1) {
            gemv_f16_avx2(w, x0, y0, r, r1, cols, bias, add_residual, round_fp16);
            gemv_f16_avx2(w, x1, y1, r, r1, cols, bias, add_residual, round_fp16);
        }
    }
    for (; m < m1; ++m) gemv_f16_avx2(w, x + m * cols, y + m * rows, r0, r1, cols, bias, add_residual, round_fp16);
}

[[gnu::target("avx2,fma,f16c")]]
static void gemm_i8_avx2(const std::int8_t* w, const float* scales, const float* x, float* y,
                         std::size_t m0, std::size_t m1, std::size_t r0, std::size_t r1,
                         std::size_t rows, std::size_t cols,
                         const float* bias, bool add_residual, bool round_fp16) noexcept {
    std::size_t m = m0;
    for (; m + 2 <= m1; m += 2) {
        const float* x0 = x + (m + 0) * cols;
        const float* x1 = x + (m + 1) * cols;
        float* y0 = y + (m + 0) * rows;
        float* y1 = y + (m + 1) * rows;
        std::size_t r = r0;
        for (; r + 4 <= r1; r += 4) {
            const std::int8_t* w0 = w + (r + 0) * cols;
            const std::int8_t* w1 = w + (r + 1) * cols;
            const std::int8_t* w2 = w + (r + 2) * cols;
            const std::int8_t* w3 = w + (r + 3) * cols;
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
            std::size_t k = 0;
            for (; k + 8 <= cols; k += 8) {
                const __m256 vx0 = _mm256_loadu_ps(x0 + k);
                const __m256 vx1 = _mm256_loadu_ps(x1 + k);
                const __m256 vw0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w0 + k))));
                c00 = _mm256_fmadd_ps(vw0, vx0, c00); c10 = _mm256_fmadd_ps(vw0, vx1, c10);
                const __m256 vw1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w1 + k))));
                c01 = _mm256_fmadd_ps(vw1, vx0, c01); c11 = _mm256_fmadd_ps(vw1, vx1, c11);
                const __m256 vw2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w2 + k))));
                c02 = _mm256_fmadd_ps(vw2, vx0, c02); c12 = _mm256_fmadd_ps(vw2, vx1, c12);
                const __m256 vw3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w3 + k))));
                c03 = _mm256_fmadd_ps(vw3, vx0, c03); c13 = _mm256_fmadd_ps(vw3, vx1, c13);
            }
            float s0[4] = {hsum256(c00), hsum256(c01), hsum256(c02), hsum256(c03)};
            float s1[4] = {hsum256(c10), hsum256(c11), hsum256(c12), hsum256(c13)};
            for (; k < cols; ++k) {
                const float fw[4] = {static_cast<float>(w0[k]), static_cast<float>(w1[k]),
                                     static_cast<float>(w2[k]), static_cast<float>(w3[k])};
                for (int j = 0; j < 4; ++j) { s0[j] += fw[j] * x0[k]; s1[j] += fw[j] * x1[k]; }
            }
            for (std::size_t j = 0; j < 4; ++j) {
                const float sc = scales[r + j];
                store_output_scalar(y0[r + j], s0[j] * sc, bias, r + j, add_residual, round_fp16);
                store_output_scalar(y1[r + j], s1[j] * sc, bias, r + j, add_residual, round_fp16);
            }
        }
        if (r < r1) {
            gemv_i8_avx2(w, scales, x0, y0, r, r1, cols, bias, add_residual, round_fp16);
            gemv_i8_avx2(w, scales, x1, y1, r, r1, cols, bias, add_residual, round_fp16);
        }
    }
    for (; m < m1; ++m) gemv_i8_avx2(w, scales, x + m * cols, y + m * rows, r0, r1, cols, bias, add_residual, round_fp16);
}
#endif

void gemm_qkv(ThreadPool& pool, const Tensor& wq, const Tensor& wk, const Tensor& wv,
              const float* x, float* q, float* k, float* v, std::size_t m) {
    if (m == 0) return;
    if (m == 1) {
        gemv_qkv(pool, wq, wk, wv, x, q, k, v);
        return;
    }
    const std::size_t qr = wq.shape[0];
    const std::size_t kr = wk.shape[0];
    const std::size_t vr = wv.shape[0];
    const std::size_t cols = wq.shape[1];
    const std::size_t total = qr + kr + vr;
    const Isa isa = detected_isa();
    const auto run_part = [&](const Tensor& w, float* out, std::size_t rows, std::size_t r0, std::size_t r1) {
#if MOSS_CPU_X86_SIMD
        if (isa == Isa::Avx512 && w.dtype == DType::F16) {
            gemm_f16_avx512(reinterpret_cast<const std::uint16_t*>(w.data.data()), x, out,
                            0, m, r0, r1, rows, cols, nullptr, false, false);
            return;
        }
        if (isa == Isa::Avx512 && w.dtype == DType::I8) {
            gemm_i8_avx512(reinterpret_cast<const std::int8_t*>(w.data.data()), w.scales.data(), x, out,
                           0, m, r0, r1, rows, cols, nullptr, false, false);
            return;
        }
        if (isa == Isa::Avx2 && w.dtype == DType::F16) {
            gemm_f16_avx2(reinterpret_cast<const std::uint16_t*>(w.data.data()), x, out,
                          0, m, r0, r1, rows, cols, nullptr, false, false);
            return;
        }
        if (isa == Isa::Avx2 && w.dtype == DType::I8) {
            gemm_i8_avx2(reinterpret_cast<const std::int8_t*>(w.data.data()), w.scales.data(), x, out,
                         0, m, r0, r1, rows, cols, nullptr, false, false);
            return;
        }
#endif
        for (std::size_t mi = 0; mi < m; ++mi) {
            gemv_range(isa, w, x + mi * cols, out + mi * rows, r0, r1, cols, nullptr, false, false);
        }
    };
    pool.parallel_for(total, 4, [&](std::size_t r0, std::size_t r1, std::size_t) {
        if (r0 < qr) {
            run_part(wq, q, qr, r0, std::min(r1, qr));
        }
        if (r1 > qr && r0 < qr + kr) {
            const std::size_t k0 = r0 > qr ? r0 - qr : 0;
            const std::size_t k1 = std::min(r1, qr + kr) - qr;
            run_part(wk, k, kr, k0, k1);
        }
        if (r1 > qr + kr) {
            const std::size_t v0 = r0 > qr + kr ? r0 - qr - kr : 0;
            const std::size_t v1 = r1 - qr - kr;
            run_part(wv, v, vr, v0, v1);
        }
    });
}

#if MOSS_CPU_X86_SIMD
[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
static void swiglu_b2_f16_avx512(const std::uint16_t* wg, const std::uint16_t* wu,
                                 const float* x0, const float* x1,
                                 float* out0, float* out1,
                                 std::size_t r0, std::size_t r1, std::size_t cols) noexcept {
    std::size_t r = r0;
    for (; r + 2 <= r1; r += 2) {
        const std::uint16_t* g0 = wg + (r + 0) * cols;
        const std::uint16_t* g1 = wg + (r + 1) * cols;
        const std::uint16_t* u0 = wu + (r + 0) * cols;
        const std::uint16_t* u1 = wu + (r + 1) * cols;
        __m512 ag00 = _mm512_setzero_ps(), ag01 = _mm512_setzero_ps();
        __m512 au00 = _mm512_setzero_ps(), au01 = _mm512_setzero_ps();
        __m512 ag10 = _mm512_setzero_ps(), ag11 = _mm512_setzero_ps();
        __m512 au10 = _mm512_setzero_ps(), au11 = _mm512_setzero_ps();
        std::size_t k = 0;
        for (; k + 16 <= cols; k += 16) {
            const __m512 vx0 = _mm512_loadu_ps(x0 + k);
            const __m512 vx1 = _mm512_loadu_ps(x1 + k);
            const __m512 vg0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g0 + k)));
            const __m512 vg1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g1 + k)));
            const __m512 vu0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + k)));
            const __m512 vu1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + k)));
            ag00 = _mm512_fmadd_ps(vg0, vx0, ag00); ag10 = _mm512_fmadd_ps(vg0, vx1, ag10);
            ag01 = _mm512_fmadd_ps(vg1, vx0, ag01); ag11 = _mm512_fmadd_ps(vg1, vx1, ag11);
            au00 = _mm512_fmadd_ps(vu0, vx0, au00); au10 = _mm512_fmadd_ps(vu0, vx1, au10);
            au01 = _mm512_fmadd_ps(vu1, vx0, au01); au11 = _mm512_fmadd_ps(vu1, vx1, au11);
        }
        float sg00 = _mm512_reduce_add_ps(ag00), sg01 = _mm512_reduce_add_ps(ag01);
        float su00 = _mm512_reduce_add_ps(au00), su01 = _mm512_reduce_add_ps(au01);
        float sg10 = _mm512_reduce_add_ps(ag10), sg11 = _mm512_reduce_add_ps(ag11);
        float su10 = _mm512_reduce_add_ps(au10), su11 = _mm512_reduce_add_ps(au11);
        for (; k < cols; ++k) {
            const float fg0 = fp16_to_float(g0[k]), fg1 = fp16_to_float(g1[k]);
            const float fu0 = fp16_to_float(u0[k]), fu1 = fp16_to_float(u1[k]);
            sg00 += fg0 * x0[k]; sg01 += fg1 * x0[k]; su00 += fu0 * x0[k]; su01 += fu1 * x0[k];
            sg10 += fg0 * x1[k]; sg11 += fg1 * x1[k]; su10 += fu0 * x1[k]; su11 += fu1 * x1[k];
        }
        out0[r + 0] = swiglu_scalar(sg00, su00); out0[r + 1] = swiglu_scalar(sg01, su01);
        out1[r + 0] = swiglu_scalar(sg10, su10); out1[r + 1] = swiglu_scalar(sg11, su11);
    }
    if (r < r1) {
        swiglu_f16_scalar(wg, wu, x0, out0, r, r1, cols);
        swiglu_f16_scalar(wg, wu, x1, out1, r, r1, cols);
    }
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
static void swiglu_b2_i8_avx512(const std::int8_t* wg, const float* gs,
                                const std::int8_t* wu, const float* us,
                                const float* x0, const float* x1,
                                float* out0, float* out1,
                                std::size_t r0, std::size_t r1, std::size_t cols) noexcept {
    std::size_t r = r0;
    for (; r + 2 <= r1; r += 2) {
        const std::int8_t* g0 = wg + (r + 0) * cols;
        const std::int8_t* g1 = wg + (r + 1) * cols;
        const std::int8_t* u0 = wu + (r + 0) * cols;
        const std::int8_t* u1 = wu + (r + 1) * cols;
        __m512 ag00 = _mm512_setzero_ps(), ag01 = _mm512_setzero_ps();
        __m512 au00 = _mm512_setzero_ps(), au01 = _mm512_setzero_ps();
        __m512 ag10 = _mm512_setzero_ps(), ag11 = _mm512_setzero_ps();
        __m512 au10 = _mm512_setzero_ps(), au11 = _mm512_setzero_ps();
        std::size_t k = 0;
        for (; k + 16 <= cols; k += 16) {
            const __m512 vx0 = _mm512_loadu_ps(x0 + k);
            const __m512 vx1 = _mm512_loadu_ps(x1 + k);
            const __m512 vg0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g0 + k))));
            const __m512 vg1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g1 + k))));
            const __m512 vu0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u0 + k))));
            const __m512 vu1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u1 + k))));
            ag00 = _mm512_fmadd_ps(vg0, vx0, ag00); ag10 = _mm512_fmadd_ps(vg0, vx1, ag10);
            ag01 = _mm512_fmadd_ps(vg1, vx0, ag01); ag11 = _mm512_fmadd_ps(vg1, vx1, ag11);
            au00 = _mm512_fmadd_ps(vu0, vx0, au00); au10 = _mm512_fmadd_ps(vu0, vx1, au10);
            au01 = _mm512_fmadd_ps(vu1, vx0, au01); au11 = _mm512_fmadd_ps(vu1, vx1, au11);
        }
        float sg00 = _mm512_reduce_add_ps(ag00), sg01 = _mm512_reduce_add_ps(ag01);
        float su00 = _mm512_reduce_add_ps(au00), su01 = _mm512_reduce_add_ps(au01);
        float sg10 = _mm512_reduce_add_ps(ag10), sg11 = _mm512_reduce_add_ps(ag11);
        float su10 = _mm512_reduce_add_ps(au10), su11 = _mm512_reduce_add_ps(au11);
        for (; k < cols; ++k) {
            const float fg0 = static_cast<float>(g0[k]), fg1 = static_cast<float>(g1[k]);
            const float fu0 = static_cast<float>(u0[k]), fu1 = static_cast<float>(u1[k]);
            sg00 += fg0 * x0[k]; sg01 += fg1 * x0[k]; su00 += fu0 * x0[k]; su01 += fu1 * x0[k];
            sg10 += fg0 * x1[k]; sg11 += fg1 * x1[k]; su10 += fu0 * x1[k]; su11 += fu1 * x1[k];
        }
        out0[r + 0] = swiglu_scalar(sg00 * gs[r + 0], su00 * us[r + 0]);
        out0[r + 1] = swiglu_scalar(sg01 * gs[r + 1], su01 * us[r + 1]);
        out1[r + 0] = swiglu_scalar(sg10 * gs[r + 0], su10 * us[r + 0]);
        out1[r + 1] = swiglu_scalar(sg11 * gs[r + 1], su11 * us[r + 1]);
    }
    if (r < r1) {
        swiglu_i8_scalar(wg, gs, wu, us, x0, out0, r, r1, cols);
        swiglu_i8_scalar(wg, gs, wu, us, x1, out1, r, r1, cols);
    }
}

[[gnu::target("avx512f,avx512bw,avx512vl,fma")]]
static void snake_beta_row_avx512(const float* x, const float* alpha, const float* inv_beta,
                                  float* y, std::size_t ch) noexcept {
    const __m512 inv_pi = _mm512_set1_ps(0.31830988618379067154f);
    const __m512 pi_hi = _mm512_set1_ps(3.141592502593994140625f);
    const __m512 pi_lo = _mm512_set1_ps(1.5099579909783764e-7f);
    const __m512 c1 = _mm512_set1_ps(-1.6666666666666666e-1f);
    const __m512 c2 = _mm512_set1_ps( 8.3333333333333332e-3f);
    const __m512 c3 = _mm512_set1_ps(-1.9841269841269841e-4f);
    const __m512 c4 = _mm512_set1_ps( 2.7557319223985893e-6f);
    const __m512 c5 = _mm512_set1_ps(-2.5052108385441719e-8f);
    const __m512 one = _mm512_set1_ps(1.0f);
    std::size_t c = 0;
    for (; c + 16 <= ch; c += 16) {
        const __m512 vx = _mm512_loadu_ps(x + c);
        const __m512 va = _mm512_loadu_ps(alpha + c);
        const __m512 vb = _mm512_loadu_ps(inv_beta + c);
        const __m512 z = _mm512_mul_ps(vx, va);
        // Reduce mod pi (since sin^2 has period pi, sign doesn't matter!)
        const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(z, inv_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m512 r = _mm512_fnmadd_ps(k, pi_lo, _mm512_fnmadd_ps(k, pi_hi, z));
        const __m512 r2 = _mm512_mul_ps(r, r);
        __m512 p = _mm512_fmadd_ps(r2, c5, c4);
        p = _mm512_fmadd_ps(r2, p, c3);
        p = _mm512_fmadd_ps(r2, p, c2);
        p = _mm512_fmadd_ps(r2, p, c1);
        p = _mm512_fmadd_ps(r2, p, one);
        const __m512 s = _mm512_mul_ps(r, p);
        const __m512 s2 = _mm512_mul_ps(s, s);
        _mm512_storeu_ps(y + c, _mm512_fmadd_ps(s2, vb, vx));
    }
    for (; c < ch; ++c) {
        const float s = std::sin(x[c] * alpha[c]);
        y[c] = x[c] + s * s * inv_beta[c];
    }
}

[[gnu::target("avx2,fma")]]
static void snake_beta_row_avx2(const float* x, const float* alpha, const float* inv_beta,
                                float* y, std::size_t ch) noexcept {
    const __m256 inv_pi = _mm256_set1_ps(0.31830988618379067154f);
    const __m256 pi_hi = _mm256_set1_ps(3.141592502593994140625f);
    const __m256 pi_lo = _mm256_set1_ps(1.5099579909783764e-7f);
    const __m256 c1 = _mm256_set1_ps(-1.6666666666666666e-1f);
    const __m256 c2 = _mm256_set1_ps( 8.3333333333333332e-3f);
    const __m256 c3 = _mm256_set1_ps(-1.9841269841269841e-4f);
    const __m256 c4 = _mm256_set1_ps( 2.7557319223985893e-6f);
    const __m256 c5 = _mm256_set1_ps(-2.5052108385441719e-8f);
    const __m256 one = _mm256_set1_ps(1.0f);
    std::size_t c = 0;
    for (; c + 8 <= ch; c += 8) {
        const __m256 vx = _mm256_loadu_ps(x + c);
        const __m256 va = _mm256_loadu_ps(alpha + c);
        const __m256 vb = _mm256_loadu_ps(inv_beta + c);
        const __m256 z = _mm256_mul_ps(vx, va);
        const __m256 k = _mm256_round_ps(_mm256_mul_ps(z, inv_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 r = _mm256_fnmadd_ps(k, pi_lo, _mm256_fnmadd_ps(k, pi_hi, z));
        const __m256 r2 = _mm256_mul_ps(r, r);
        __m256 p = _mm256_fmadd_ps(r2, c5, c4);
        p = _mm256_fmadd_ps(r2, p, c3);
        p = _mm256_fmadd_ps(r2, p, c2);
        p = _mm256_fmadd_ps(r2, p, c1);
        p = _mm256_fmadd_ps(r2, p, one);
        const __m256 s = _mm256_mul_ps(r, p);
        const __m256 s2 = _mm256_mul_ps(s, s);
        _mm256_storeu_ps(y + c, _mm256_fmadd_ps(s2, vb, vx));
    }
    for (; c < ch; ++c) {
        const float s = std::sin(x[c] * alpha[c]);
        y[c] = x[c] + s * s * inv_beta[c];
    }
}
#endif

void gemm_swiglu(ThreadPool& pool, const Tensor& w_gate, const Tensor& w_up,
                 const float* x, float* out, std::size_t m) {
    if (m == 0) return;
    if (m == 1) {
        gemv_swiglu(pool, w_gate, w_up, x, out);
        return;
    }
    const std::size_t rows = w_gate.shape[0];
    const std::size_t cols = w_gate.shape[1];
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512 && m == 2 && w_gate.dtype == w_up.dtype &&
        (w_gate.dtype == DType::F16 || w_gate.dtype == DType::I8)) {
        pool.parallel_for(rows, 4, [&](std::size_t r0, std::size_t r1, std::size_t) {
            if (w_gate.dtype == DType::F16) {
                swiglu_b2_f16_avx512(reinterpret_cast<const std::uint16_t*>(w_gate.data.data()),
                                     reinterpret_cast<const std::uint16_t*>(w_up.data.data()),
                                     x, x + cols, out, out + rows, r0, r1, cols);
            } else {
                swiglu_b2_i8_avx512(reinterpret_cast<const std::int8_t*>(w_gate.data.data()), w_gate.scales.data(),
                                    reinterpret_cast<const std::int8_t*>(w_up.data.data()), w_up.scales.data(),
                                    x, x + cols, out, out + rows, r0, r1, cols);
            }
        });
        return;
    }
#endif
    std::vector<float> up_buf(m * rows);
    gemm(pool, w_gate, x, out, m, nullptr, false, false);
    gemm(pool, w_up, x, up_buf.data(), m, nullptr, false, false);
    pool.parallel_for(m * rows, 256, [&](std::size_t i0, std::size_t i1, std::size_t) {
        for (std::size_t i = i0; i < i1; ++i) {
            out[i] = swiglu_scalar(out[i], up_buf[i]);
        }
    });
}

void snake_beta_f32(ThreadPool& pool, const float* x, const float* alpha_exp, const float* inv_beta,
                    float* y, std::size_t T, std::size_t ch) {
    const Isa isa = detected_isa();
    const std::size_t chunk = std::max<std::size_t>(1, 4096 / std::max<std::size_t>(ch, 1));
    pool.parallel_for(T, chunk, [&](std::size_t t0, std::size_t t1, std::size_t) {
        for (std::size_t t = t0; t < t1; ++t) {
            const float* xr = x + t * ch;
            float* yr = y + t * ch;
#if MOSS_CPU_X86_SIMD
            if (isa == Isa::Avx512) { snake_beta_row_avx512(xr, alpha_exp, inv_beta, yr, ch); continue; }
            if (isa == Isa::Avx2) { snake_beta_row_avx2(xr, alpha_exp, inv_beta, yr, ch); continue; }
#endif
            for (std::size_t c = 0; c < ch; ++c) {
                const float s = std::sin(xr[c] * alpha_exp[c]);
                yr[c] = xr[c] + s * s * inv_beta[c];
            }
        }
    });
}

PackedMatF32 pack_mat_f32(const float* src_nk, std::size_t n, std::size_t k) {
    PackedMatF32 pm;
    pm.n = n;
    pm.k = k;
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512) {
        pm.nr = 32;
        pm.n_blocks = (n + 31) / 32;
        pm.data.resize(pm.n_blocks * k * 32);
        for (std::size_t b = 0; b < pm.n_blocks; ++b) {
            pack_b_panel_f32<32>(src_nk, pm.data.data() + b * k * 32, b * 32, n, 0, k, k);
        }
        return pm;
    }
    if (isa == Isa::Avx2) {
        pm.nr = 16;
        pm.n_blocks = (n + 15) / 16;
        pm.data.resize(pm.n_blocks * k * 16);
        for (std::size_t b = 0; b < pm.n_blocks; ++b) {
            pack_b_panel_f32<16>(src_nk, pm.data.data() + b * k * 16, b * 16, n, 0, k, k);
        }
        return pm;
    }
#endif
    pm.nr = 1;
    pm.n_blocks = 1;
    pm.data.assign(src_nk, src_nk + n * k);
    return pm;
}

#if MOSS_CPU_X86_SIMD
// L1d-resident K-blocked (kc=128) + M-tiled (m_tile<=48) x N=32 multi-tap AVX-512 convolution microkernel!
// Keeps acc_tile[48*32] (6 KB) + bp[kc*32] (16 KB) 100% hot in L1d across all 6-row micro-panels,
// reusing every packed weight cache line up to 8x before moving to the next tap/k-block!
[[gnu::target("avx512f,avx512bw,avx512vl,fma,f16c")]]
static void conv_taps_packed_6x32_avx512(const float* x,
                                         const PackedMatF32* taps,
                                         const std::size_t* shifts,
                                         std::size_t num_taps,
                                         float* y,
                                         std::size_t m0, std::size_t m1,
                                         std::size_t b, std::size_t n0, std::size_t valid_n,
                                         std::size_t n_stride, std::size_t k_dim,
                                         const float* bias, bool add_to_c) noexcept {
    alignas(64) float bias_buf[32]{};
    const bool has_bias = (bias != nullptr);
    if (has_bias) {
        for (std::size_t j = 0; j < valid_n; ++j) bias_buf[j] = bias[n0 + j];
    }
    const __m512 vb0 = _mm512_load_ps(bias_buf);
    const __m512 vb1 = _mm512_load_ps(bias_buf + 16);
    const bool full = (valid_n == 32);

    // Fast path for tiny K (<= 128) & single tap: direct register accumulation with zero scratch tile!
    if (num_taps == 1 && k_dim <= 128) {
        const std::size_t sh = shifts[0];
        const float* bp = taps[0].block(b);
        std::size_t m = m0;
        for (; m + 6 <= m1; m += 6) {
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
            __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
            __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
            if (m >= sh) {
                const float* a0 = x + (m + 0 - sh) * k_dim;
                const float* a1 = x + (m + 1 - sh) * k_dim;
                const float* a2 = x + (m + 2 - sh) * k_dim;
                const float* a3 = x + (m + 3 - sh) * k_dim;
                const float* a4 = x + (m + 4 - sh) * k_dim;
                const float* a5 = x + (m + 5 - sh) * k_dim;
                for (std::size_t k = 0; k < k_dim; ++k) {
                    const __m512 b0 = _mm512_loadu_ps(bp + k * 32);
                    const __m512 b1 = _mm512_loadu_ps(bp + k * 32 + 16);
                    const __m512 va0 = _mm512_set1_ps(a0[k]);
                    c00 = _mm512_fmadd_ps(va0, b0, c00); c01 = _mm512_fmadd_ps(va0, b1, c01);
                    const __m512 va1 = _mm512_set1_ps(a1[k]);
                    c10 = _mm512_fmadd_ps(va1, b0, c10); c11 = _mm512_fmadd_ps(va1, b1, c11);
                    const __m512 va2 = _mm512_set1_ps(a2[k]);
                    c20 = _mm512_fmadd_ps(va2, b0, c20); c21 = _mm512_fmadd_ps(va2, b1, c21);
                    const __m512 va3 = _mm512_set1_ps(a3[k]);
                    c30 = _mm512_fmadd_ps(va3, b0, c30); c31 = _mm512_fmadd_ps(va3, b1, c31);
                    const __m512 va4 = _mm512_set1_ps(a4[k]);
                    c40 = _mm512_fmadd_ps(va4, b0, c40); c41 = _mm512_fmadd_ps(va4, b1, c41);
                    const __m512 va5 = _mm512_set1_ps(a5[k]);
                    c50 = _mm512_fmadd_ps(va5, b0, c50); c51 = _mm512_fmadd_ps(va5, b1, c51);
                }
            } else if (m + 6 > sh) {
                for (std::size_t k = 0; k < k_dim; ++k) {
                    const __m512 b0 = _mm512_loadu_ps(bp + k * 32);
                    const __m512 b1 = _mm512_loadu_ps(bp + k * 32 + 16);
                    if (m + 0 >= sh) { const __m512 v = _mm512_set1_ps(x[(m + 0 - sh) * k_dim + k]); c00 = _mm512_fmadd_ps(v, b0, c00); c01 = _mm512_fmadd_ps(v, b1, c01); }
                    if (m + 1 >= sh) { const __m512 v = _mm512_set1_ps(x[(m + 1 - sh) * k_dim + k]); c10 = _mm512_fmadd_ps(v, b0, c10); c11 = _mm512_fmadd_ps(v, b1, c11); }
                    if (m + 2 >= sh) { const __m512 v = _mm512_set1_ps(x[(m + 2 - sh) * k_dim + k]); c20 = _mm512_fmadd_ps(v, b0, c20); c21 = _mm512_fmadd_ps(v, b1, c21); }
                    if (m + 3 >= sh) { const __m512 v = _mm512_set1_ps(x[(m + 3 - sh) * k_dim + k]); c30 = _mm512_fmadd_ps(v, b0, c30); c31 = _mm512_fmadd_ps(v, b1, c31); }
                    if (m + 4 >= sh) { const __m512 v = _mm512_set1_ps(x[(m + 4 - sh) * k_dim + k]); c40 = _mm512_fmadd_ps(v, b0, c40); c41 = _mm512_fmadd_ps(v, b1, c41); }
                    if (m + 5 >= sh) { const __m512 v = _mm512_set1_ps(x[(m + 5 - sh) * k_dim + k]); c50 = _mm512_fmadd_ps(v, b0, c50); c51 = _mm512_fmadd_ps(v, b1, c51); }
                }
            }
            store_row_avx512(y + (m + 0) * n_stride + n0, c00, c01, vb0, vb1, has_bias, full, valid_n, add_to_c, false);
            store_row_avx512(y + (m + 1) * n_stride + n0, c10, c11, vb0, vb1, has_bias, full, valid_n, add_to_c, false);
            store_row_avx512(y + (m + 2) * n_stride + n0, c20, c21, vb0, vb1, has_bias, full, valid_n, add_to_c, false);
            store_row_avx512(y + (m + 3) * n_stride + n0, c30, c31, vb0, vb1, has_bias, full, valid_n, add_to_c, false);
            store_row_avx512(y + (m + 4) * n_stride + n0, c40, c41, vb0, vb1, has_bias, full, valid_n, add_to_c, false);
            store_row_avx512(y + (m + 5) * n_stride + n0, c50, c51, vb0, vb1, has_bias, full, valid_n, add_to_c, false);
        }
        for (; m < m1; ++m) {
            __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
            if (m >= sh) {
                const float* am = x + (m - sh) * k_dim;
                for (std::size_t k = 0; k < k_dim; ++k) {
                    const __m512 va = _mm512_set1_ps(am[k]);
                    c0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(bp + k * 32), c0);
                    c1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(bp + k * 32 + 16), c1);
                }
            }
            store_row_avx512(y + m * n_stride + n0, c0, c1, vb0, vb1, has_bias, full, valid_n, add_to_c, false);
        }
        return;
    }

    // L1d-blocked multi-tap path: process 48 rows at a time in a 6 KB stack accumulator tile,
    // looping outer over (tap, kc=128) so each 16 KB bp slice stays 100% L1d-resident across all 48 rows!
    constexpr std::size_t kc = 128;
    constexpr std::size_t max_mt = 48;
    alignas(64) float acc[max_mt * 32];

    for (std::size_t mb = m0; mb < m1; mb += max_mt) {
        const std::size_t me = std::min(mb + max_mt, m1);
        const std::size_t rows = me - mb;
        std::memset(acc, 0, rows * 32 * sizeof(float));

        for (std::size_t tp = 0; tp < num_taps; ++tp) {
            const std::size_t sh = shifts[tp];
            if (me <= sh) continue;
            const float* bp_all = taps[tp].block(b);
            for (std::size_t k0 = 0; k0 < k_dim; k0 += kc) {
                const std::size_t k1 = std::min(k0 + kc, k_dim);
                const float* bp = bp_all + k0 * 32;
                const std::size_t klen = k1 - k0;

                std::size_t r = 0;
                for (; r + 6 <= rows; r += 6) {
                    const std::size_t m = mb + r;
                    if (m + 6 <= sh) continue;
                    float* ar = acc + r * 32;
                    __m512 c00 = _mm512_load_ps(ar + 0 * 32), c01 = _mm512_load_ps(ar + 0 * 32 + 16);
                    __m512 c10 = _mm512_load_ps(ar + 1 * 32), c11 = _mm512_load_ps(ar + 1 * 32 + 16);
                    __m512 c20 = _mm512_load_ps(ar + 2 * 32), c21 = _mm512_load_ps(ar + 2 * 32 + 16);
                    __m512 c30 = _mm512_load_ps(ar + 3 * 32), c31 = _mm512_load_ps(ar + 3 * 32 + 16);
                    __m512 c40 = _mm512_load_ps(ar + 4 * 32), c41 = _mm512_load_ps(ar + 4 * 32 + 16);
                    __m512 c50 = _mm512_load_ps(ar + 5 * 32), c51 = _mm512_load_ps(ar + 5 * 32 + 16);
                    if (m >= sh) {
                        const float* a0 = x + (m + 0 - sh) * k_dim + k0;
                        const float* a1 = x + (m + 1 - sh) * k_dim + k0;
                        const float* a2 = x + (m + 2 - sh) * k_dim + k0;
                        const float* a3 = x + (m + 3 - sh) * k_dim + k0;
                        const float* a4 = x + (m + 4 - sh) * k_dim + k0;
                        const float* a5 = x + (m + 5 - sh) * k_dim + k0;
                        for (std::size_t k = 0; k < klen; ++k) {
                            const __m512 b0 = _mm512_loadu_ps(bp + k * 32);
                            const __m512 b1 = _mm512_loadu_ps(bp + k * 32 + 16);
                            const __m512 va0 = _mm512_set1_ps(a0[k]);
                            c00 = _mm512_fmadd_ps(va0, b0, c00); c01 = _mm512_fmadd_ps(va0, b1, c01);
                            const __m512 va1 = _mm512_set1_ps(a1[k]);
                            c10 = _mm512_fmadd_ps(va1, b0, c10); c11 = _mm512_fmadd_ps(va1, b1, c11);
                            const __m512 va2 = _mm512_set1_ps(a2[k]);
                            c20 = _mm512_fmadd_ps(va2, b0, c20); c21 = _mm512_fmadd_ps(va2, b1, c21);
                            const __m512 va3 = _mm512_set1_ps(a3[k]);
                            c30 = _mm512_fmadd_ps(va3, b0, c30); c31 = _mm512_fmadd_ps(va3, b1, c31);
                            const __m512 va4 = _mm512_set1_ps(a4[k]);
                            c40 = _mm512_fmadd_ps(va4, b0, c40); c41 = _mm512_fmadd_ps(va4, b1, c41);
                            const __m512 va5 = _mm512_set1_ps(a5[k]);
                            c50 = _mm512_fmadd_ps(va5, b0, c50); c51 = _mm512_fmadd_ps(va5, b1, c51);
                        }
                    } else {
                        for (std::size_t k = 0; k < klen; ++k) {
                            const __m512 b0 = _mm512_loadu_ps(bp + k * 32);
                            const __m512 b1 = _mm512_loadu_ps(bp + k * 32 + 16);
                            if (m + 0 >= sh) { const __m512 v = _mm512_set1_ps(x[(m + 0 - sh) * k_dim + k0 + k]); c00 = _mm512_fmadd_ps(v, b0, c00); c01 = _mm512_fmadd_ps(v, b1, c01); }
                            if (m + 1 >= sh) { const __m512 v = _mm512_set1_ps(x[(m + 1 - sh) * k_dim + k0 + k]); c10 = _mm512_fmadd_ps(v, b0, c10); c11 = _mm512_fmadd_ps(v, b1, c11); }
                            if (m + 2 >= sh) { const __m512 v = _mm512_set1_ps(x[(m + 2 - sh) * k_dim + k0 + k]); c20 = _mm512_fmadd_ps(v, b0, c20); c21 = _mm512_fmadd_ps(v, b1, c21); }
                            if (m + 3 >= sh) { const __m512 v = _mm512_set1_ps(x[(m + 3 - sh) * k_dim + k0 + k]); c30 = _mm512_fmadd_ps(v, b0, c30); c31 = _mm512_fmadd_ps(v, b1, c31); }
                            if (m + 4 >= sh) { const __m512 v = _mm512_set1_ps(x[(m + 4 - sh) * k_dim + k0 + k]); c40 = _mm512_fmadd_ps(v, b0, c40); c41 = _mm512_fmadd_ps(v, b1, c41); }
                            if (m + 5 >= sh) { const __m512 v = _mm512_set1_ps(x[(m + 5 - sh) * k_dim + k0 + k]); c50 = _mm512_fmadd_ps(v, b0, c50); c51 = _mm512_fmadd_ps(v, b1, c51); }
                        }
                    }
                    _mm512_store_ps(ar + 0 * 32, c00); _mm512_store_ps(ar + 0 * 32 + 16, c01);
                    _mm512_store_ps(ar + 1 * 32, c10); _mm512_store_ps(ar + 1 * 32 + 16, c11);
                    _mm512_store_ps(ar + 2 * 32, c20); _mm512_store_ps(ar + 2 * 32 + 16, c21);
                    _mm512_store_ps(ar + 3 * 32, c30); _mm512_store_ps(ar + 3 * 32 + 16, c31);
                    _mm512_store_ps(ar + 4 * 32, c40); _mm512_store_ps(ar + 4 * 32 + 16, c41);
                    _mm512_store_ps(ar + 5 * 32, c50); _mm512_store_ps(ar + 5 * 32 + 16, c51);
                }
                for (; r < rows; ++r) {
                    const std::size_t m = mb + r;
                    if (m < sh) continue;
                    float* ar = acc + r * 32;
                    __m512 c0 = _mm512_load_ps(ar), c1 = _mm512_load_ps(ar + 16);
                    const float* am = x + (m - sh) * k_dim + k0;
                    for (std::size_t k = 0; k < klen; ++k) {
                        const __m512 va = _mm512_set1_ps(am[k]);
                        c0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(bp + k * 32), c0);
                        c1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(bp + k * 32 + 16), c1);
                    }
                    _mm512_store_ps(ar, c0);
                    _mm512_store_ps(ar + 16, c1);
                }
            }
        }
        for (std::size_t r = 0; r < rows; ++r) {
            const float* ar = acc + r * 32;
            store_row_avx512(y + (mb + r) * n_stride + n0,
                             _mm512_load_ps(ar), _mm512_load_ps(ar + 16),
                             vb0, vb1, has_bias, full, valid_n, add_to_c, false);
        }
    }
}

[[gnu::target("avx2,fma,f16c")]]
static void conv_taps_packed_4x16_avx2(const float* x,
                                       const PackedMatF32* taps,
                                       const std::size_t* shifts,
                                       std::size_t num_taps,
                                       float* y,
                                       std::size_t m0, std::size_t m1,
                                       std::size_t b, std::size_t n0, std::size_t valid_n,
                                       std::size_t n_stride, std::size_t k_dim,
                                       const float* bias, bool add_to_c) noexcept {
    alignas(32) float bias_buf[16]{};
    const bool has_bias = (bias != nullptr);
    if (has_bias) {
        for (std::size_t j = 0; j < valid_n; ++j) bias_buf[j] = bias[n0 + j];
    }
    const __m256 vb0 = _mm256_load_ps(bias_buf);
    const __m256 vb1 = _mm256_load_ps(bias_buf + 8);
    const bool full = (valid_n == 16);

    std::size_t m = m0;
    for (; m + 4 <= m1; m += 4) {
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

        for (std::size_t tp = 0; tp < num_taps; ++tp) {
            const std::size_t sh = shifts[tp];
            const float* bp = taps[tp].block(b);
            if (m >= sh) {
                const float* a0 = x + (m + 0 - sh) * k_dim;
                const float* a1 = x + (m + 1 - sh) * k_dim;
                const float* a2 = x + (m + 2 - sh) * k_dim;
                const float* a3 = x + (m + 3 - sh) * k_dim;
                for (std::size_t k = 0; k < k_dim; ++k) {
                    const __m256 b0 = _mm256_loadu_ps(bp + k * 16);
                    const __m256 b1 = _mm256_loadu_ps(bp + k * 16 + 8);
                    const __m256 va0 = _mm256_broadcast_ss(a0 + k);
                    c00 = _mm256_fmadd_ps(va0, b0, c00); c01 = _mm256_fmadd_ps(va0, b1, c01);
                    const __m256 va1 = _mm256_broadcast_ss(a1 + k);
                    c10 = _mm256_fmadd_ps(va1, b0, c10); c11 = _mm256_fmadd_ps(va1, b1, c11);
                    const __m256 va2 = _mm256_broadcast_ss(a2 + k);
                    c20 = _mm256_fmadd_ps(va2, b0, c20); c21 = _mm256_fmadd_ps(va2, b1, c21);
                    const __m256 va3 = _mm256_broadcast_ss(a3 + k);
                    c30 = _mm256_fmadd_ps(va3, b0, c30); c31 = _mm256_fmadd_ps(va3, b1, c31);
                }
            } else if (m + 4 > sh) {
                for (std::size_t k = 0; k < k_dim; ++k) {
                    const __m256 b0 = _mm256_loadu_ps(bp + k * 16);
                    const __m256 b1 = _mm256_loadu_ps(bp + k * 16 + 8);
                    if (m + 0 >= sh) { const __m256 v = _mm256_broadcast_ss(x + (m + 0 - sh) * k_dim + k); c00 = _mm256_fmadd_ps(v, b0, c00); c01 = _mm256_fmadd_ps(v, b1, c01); }
                    if (m + 1 >= sh) { const __m256 v = _mm256_broadcast_ss(x + (m + 1 - sh) * k_dim + k); c10 = _mm256_fmadd_ps(v, b0, c10); c11 = _mm256_fmadd_ps(v, b1, c11); }
                    if (m + 2 >= sh) { const __m256 v = _mm256_broadcast_ss(x + (m + 2 - sh) * k_dim + k); c20 = _mm256_fmadd_ps(v, b0, c20); c21 = _mm256_fmadd_ps(v, b1, c21); }
                    if (m + 3 >= sh) { const __m256 v = _mm256_broadcast_ss(x + (m + 3 - sh) * k_dim + k); c30 = _mm256_fmadd_ps(v, b0, c30); c31 = _mm256_fmadd_ps(v, b1, c31); }
                }
            }
        }
        store_row_avx2(y + (m + 0) * n_stride + n0, c00, c01, vb0, vb1, has_bias, full, valid_n, add_to_c, false);
        store_row_avx2(y + (m + 1) * n_stride + n0, c10, c11, vb0, vb1, has_bias, full, valid_n, add_to_c, false);
        store_row_avx2(y + (m + 2) * n_stride + n0, c20, c21, vb0, vb1, has_bias, full, valid_n, add_to_c, false);
        store_row_avx2(y + (m + 3) * n_stride + n0, c30, c31, vb0, vb1, has_bias, full, valid_n, add_to_c, false);
    }
    for (; m < m1; ++m) {
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        for (std::size_t tp = 0; tp < num_taps; ++tp) {
            const std::size_t sh = shifts[tp];
            if (m < sh) continue;
            const float* am = x + (m - sh) * k_dim;
            const float* bp = taps[tp].block(b);
            for (std::size_t k = 0; k < k_dim; ++k) {
                const __m256 va = _mm256_broadcast_ss(am + k);
                c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp + k * 16), c0);
                c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp + k * 16 + 8), c1);
            }
        }
        store_row_avx2(y + m * n_stride + n0, c0, c1, vb0, vb1, has_bias, full, valid_n, add_to_c, false);
    }
}
#endif

void conv_taps_packed_f32(ThreadPool& pool, const float* x,
                          std::span<const PackedMatF32> taps,
                          std::span<const std::size_t> shifts,
                          float* y, std::size_t T,
                          const float* bias, bool add_to_c) {
    if (T == 0 || taps.empty()) return;
    const std::size_t n = taps[0].n;
    const std::size_t k = taps[0].k;
    const std::size_t num_taps = taps.size();
#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if (isa == Isa::Avx512 && taps[0].nr == 32) {
        const std::size_t n_blocks = taps[0].n_blocks;
        constexpr std::size_t m_tile = 48;
        const std::size_t m_tiles = (T + m_tile - 1) / m_tile;
        const std::size_t total_tiles = m_tiles * n_blocks;
        if (total_tiles <= 1 || T * n * k * num_taps < 32768) {
            for (std::size_t b = 0; b < n_blocks; ++b) {
                const std::size_t n0 = b * 32;
                conv_taps_packed_6x32_avx512(x, taps.data(), shifts.data(), num_taps, y,
                                             0, T, b, n0, std::min<std::size_t>(32, n - n0), n, k, bias, add_to_c);
            }
            return;
        }
        pool.parallel_for_dynamic(total_tiles, 1, [&](std::size_t t0, std::size_t t1, std::size_t) {
            for (std::size_t t = t0; t < t1; ++t) {
                const std::size_t mt = t / n_blocks;
                const std::size_t b = t % n_blocks;
                const std::size_t m0 = mt * m_tile;
                const std::size_t m1 = std::min(m0 + m_tile, T);
                const std::size_t n0 = b * 32;
                conv_taps_packed_6x32_avx512(x, taps.data(), shifts.data(), num_taps, y,
                                             m0, m1, b, n0, std::min<std::size_t>(32, n - n0), n, k, bias, add_to_c);
            }
        });
        return;
    }
    if (isa == Isa::Avx2 && taps[0].nr == 16) {
        const std::size_t n_blocks = taps[0].n_blocks;
        constexpr std::size_t m_tile = 32;
        const std::size_t m_tiles = (T + m_tile - 1) / m_tile;
        const std::size_t total_tiles = m_tiles * n_blocks;
        if (total_tiles <= 1 || T * n * k * num_taps < 32768) {
            for (std::size_t b = 0; b < n_blocks; ++b) {
                const std::size_t n0 = b * 16;
                conv_taps_packed_4x16_avx2(x, taps.data(), shifts.data(), num_taps, y,
                                           0, T, b, n0, std::min<std::size_t>(16, n - n0), n, k, bias, add_to_c);
            }
            return;
        }
        pool.parallel_for_dynamic(total_tiles, 1, [&](std::size_t t0, std::size_t t1, std::size_t) {
            for (std::size_t t = t0; t < t1; ++t) {
                const std::size_t mt = t / n_blocks;
                const std::size_t b = t % n_blocks;
                const std::size_t m0 = mt * m_tile;
                const std::size_t m1 = std::min(m0 + m_tile, T);
                const std::size_t n0 = b * 16;
                conv_taps_packed_4x16_avx2(x, taps.data(), shifts.data(), num_taps, y,
                                           m0, m1, b, n0, std::min<std::size_t>(16, n - n0), n, k, bias, add_to_c);
            }
        });
        return;
    }
#endif
    pool.parallel_for_dynamic(T, 8, [&](std::size_t m0, std::size_t m1, std::size_t) {
        for (std::size_t m = m0; m < m1; ++m) {
            float* dst = y + m * n;
            for (std::size_t j = 0; j < n; ++j) {
                float acc = (add_to_c ? dst[j] : 0.0f) + (bias ? bias[j] : 0.0f);
                for (std::size_t tp = 0; tp < num_taps; ++tp) {
                    if (m < shifts[tp]) continue;
                    const float* xr = x + (m - shifts[tp]) * k;
                    const float* wr = taps[tp].data.data() + j * k;
                    for (std::size_t c = 0; c < k; ++c) acc += xr[c] * wr[c];
                }
                dst[j] = acc;
            }
        }
    });
}

void gemm_packed_f32_fused(ThreadPool& pool, const float* a, const PackedMatF32& bp, float* c,
                           std::size_t m, const float* bias, bool apply_gelu,
                           float* out_sum_sq, const float* out_scale, float* residual_dst) {
    if (m == 0 || bp.n == 0) return;
    const std::size_t n = bp.n;
    const std::size_t k = bp.k;
    const std::size_t nthreads = pool.size();
    std::vector<std::vector<float>> sq_partials;
    if (out_sum_sq) sq_partials.assign(nthreads, std::vector<float>(n, 0.0f));

#if MOSS_CPU_X86_SIMD
    const Isa isa = detected_isa();
    if ((isa == Isa::Avx512 && bp.nr == 32) || (isa == Isa::Avx2 && bp.nr == 16)) {
        const std::size_t nr = bp.nr;
        const std::size_t n_blocks = bp.n_blocks;
        constexpr std::size_t m_tile = 48;
        pool.parallel_for(m, m_tile, [&](std::size_t m0, std::size_t m1, std::size_t tid) {
            std::vector<float> local_tile;
            const bool use_local = (c == nullptr && residual_dst != nullptr);
            if (use_local) local_tile.resize(m_tile * n);
            float* acc = out_sum_sq ? sq_partials[tid].data() : nullptr;
            for (std::size_t mt0 = m0; mt0 < m1; mt0 += m_tile) {
                const std::size_t mt1 = std::min(mt0 + m_tile, m1);
                const std::size_t rows = mt1 - mt0;
                float* dst_base = use_local ? local_tile.data() : (c + mt0 * n);
                for (std::size_t blk = 0; blk < n_blocks; ++blk) {
                    const std::size_t n0 = blk * nr;
                    const std::size_t vn = std::min(nr, n - n0);
                    if (isa == Isa::Avx512) {
                        gemm_packed_6x32_avx512(a + mt0 * k, bp.block(blk), dst_base,
                                                0, rows, n0, vn, n, k, bias, false, false);
                    } else {
                        gemm_packed_4x16_avx2(a + mt0 * k, bp.block(blk), dst_base,
                                              0, rows, n0, vn, n, k, bias, false, false);
                    }
                }
                if (apply_gelu) gelu_f32(dst_base, rows * n);
                if (acc) {
                    for (std::size_t r = 0; r < rows; ++r) accum_sq_f32(acc, dst_base + r * n, n);
                }
                if (residual_dst && out_scale) {
                    for (std::size_t r = 0; r < rows; ++r) {
                        fma_vec_f32(residual_dst + (mt0 + r) * n, dst_base + r * n, out_scale, n);
                    }
                }
            }
        });
        if (out_sum_sq) {
            std::memset(out_sum_sq, 0, n * sizeof(float));
            for (std::size_t t = 0; t < nthreads; ++t) {
                for (std::size_t j = 0; j < n; ++j) out_sum_sq[j] += sq_partials[t][j];
            }
        }
        return;
    }
#endif
    gemm_f32_fused(pool, a, bp.data.data(), c, m, n, k, bias, apply_gelu, out_sum_sq, out_scale, residual_dst);
}

}  // namespace moss::cpu
