#include "cpu_ops.hpp"
#include "half_bulk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

float ref_gelu(float x) {
    return 0.5f * x * std::erfc(-x * std::numbers::sqrt2_v<float> / 2.0f);
}

float ref_swiglu(float g, float u) {
    g = moss::round_to_fp16(g);
    const float s = moss::round_to_fp16(g / (1.0f + std::exp(-g)));
    return moss::round_to_fp16(s * moss::round_to_fp16(u));
}

moss::Tensor make_f32_tensor(const std::vector<float>& data, std::uint32_t rows, std::uint32_t cols) {
    return {moss::DType::F32, {rows, cols}, std::as_bytes(std::span(data)), {}};
}

moss::Tensor make_f16_tensor(const std::vector<std::uint16_t>& data, std::uint32_t rows, std::uint32_t cols) {
    return {moss::DType::F16, {rows, cols}, std::as_bytes(std::span(data)), {}};
}

moss::Tensor make_i8_tensor(const std::vector<std::int8_t>& data, const std::vector<float>& scales,
                            std::uint32_t rows, std::uint32_t cols) {
    return {moss::DType::I8, {rows, cols}, std::as_bytes(std::span(data)), scales};
}

void test_gelu_accuracy() {
    std::vector<float> vals;
    for (int i = -2500; i <= 2500; ++i) vals.push_back(static_cast<float>(i) * 0.01f);
    vals.push_back(0.0f);
    vals.push_back(-0.0f);
    vals.push_back(1e-6f);
    vals.push_back(-1e-6f);
    std::vector<float> got = vals;
    moss::cpu::gelu_f32(got.data(), got.size());
    float max_err = 0.0f;
    for (std::size_t i = 0; i < vals.size(); ++i) {
        const float expected = ref_gelu(vals[i]);
        const float err = std::abs(got[i] - expected);
        if (err > max_err) max_err = err;
        require(err < 5e-6f, "gelu_f32 exceeded 5e-6 error tolerance");
    }
    std::cout << "gelu_f32 max_err=" << max_err << '\n';
}

void test_gemv_and_swiglu(moss::cpu::ThreadPool& pool) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> idist(-128, 127);

    constexpr std::uint32_t rows = 131;
    constexpr std::uint32_t cols = 263;
    std::vector<float> x(cols), bias(rows), scales(rows);
    for (float& v : x) v = moss::round_to_fp16(dist(rng));
    for (float& v : bias) v = dist(rng) * 0.1f;
    for (float& v : scales) v = 0.005f + std::abs(dist(rng)) * 0.01f;

    // FP16 GEMV (including residual + round)
    std::vector<float> w_f32(rows * cols);
    for (float& v : w_f32) v = moss::round_to_fp16(dist(rng) * 0.25f);
    std::vector<std::uint16_t> w_f16(rows * cols);
    moss::cpu::pack_fp16(w_f32, w_f16);
    const auto tf16 = make_f16_tensor(w_f16, rows, cols);

    std::vector<float> y(rows), y_res(rows, 0.25f);
    moss::cpu::gemv(pool, tf16, x.data(), y.data(), bias.data(), false, false);
    moss::cpu::gemv(pool, tf16, x.data(), y_res.data(), nullptr, true, true);
    for (std::size_t r = 0; r < rows; ++r) {
        double ref = 0.0;
        for (std::size_t c = 0; c < cols; ++c) ref += static_cast<double>(moss::fp16_to_float(w_f16[r * cols + c])) * x[c];
        require(std::abs(y[r] - static_cast<float>(ref + bias[r])) < 1e-4f, "FP16 gemv mismatch");
        const float exp_res = moss::round_to_fp16(0.25f + moss::round_to_fp16(static_cast<float>(ref)));
        require(std::abs(y_res[r] - exp_res) < 1e-2f, "FP16 residual gemv mismatch");
    }

    // INT8 GEMV (explicitly testing -128 edge weight!)
    std::vector<std::int8_t> w_i8(rows * cols);
    for (auto& v : w_i8) v = static_cast<std::int8_t>(idist(rng));
    w_i8[0] = -128;
    w_i8[cols - 1] = 127;
    const auto ti8 = make_i8_tensor(w_i8, scales, rows, cols);
    moss::cpu::gemv(pool, ti8, x.data(), y.data());
    for (std::size_t r = 0; r < rows; ++r) {
        double ref = 0.0;
        for (std::size_t c = 0; c < cols; ++c) ref += static_cast<double>(w_i8[r * cols + c]) * x[c];
        require(std::abs(y[r] - static_cast<float>(ref * scales[r])) < 1e-4f, "INT8 gemv mismatch");
    }

    // Fused SwiGLU (FP16 & INT8)
    std::vector<std::int8_t> wu_i8(rows * cols);
    for (auto& v : wu_i8) v = static_cast<std::int8_t>(idist(rng));
    const auto ti8_u = make_i8_tensor(wu_i8, scales, rows, cols);
    std::vector<float> sw_out(rows);
    moss::cpu::gemv_swiglu(pool, ti8, ti8_u, x.data(), sw_out.data());
    for (std::size_t r = 0; r < rows; ++r) {
        double rg = 0.0, ru = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
            rg += static_cast<double>(w_i8[r * cols + c]) * x[c];
            ru += static_cast<double>(wu_i8[r * cols + c]) * x[c];
        }
        const float expected = ref_swiglu(static_cast<float>(rg * scales[r]), static_cast<float>(ru * scales[r]));
        require(std::abs(sw_out[r] - expected) < 5e-3f, "INT8 swiglu mismatch");
    }
}

void test_gemm_and_fused(moss::cpu::ThreadPool& pool) {
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    for (std::size_t m : {1u, 3u, 6u, 13u, 53u}) {
        constexpr std::size_t n = 73;
        constexpr std::size_t k = 67;
        std::vector<float> a(m * k), b(n * k), bias(n), scale(n), c(m * n), res(m * n, 0.5f), sq(n, 0.0f);
        for (float& v : a) v = dist(rng);
        for (float& v : b) v = dist(rng);
        for (float& v : bias) v = dist(rng);
        for (float& v : scale) v = 0.25f + std::abs(dist(rng));

        moss::cpu::gemm_f32_fused(pool, a.data(), b.data(), c.data(), m, n, k, bias.data(), true, sq.data());
        std::vector<float> ref_sq(n, 0.0f);
        for (std::size_t mi = 0; mi < m; ++mi) {
            for (std::size_t ni = 0; ni < n; ++ni) {
                double sum = bias[ni];
                for (std::size_t ki = 0; ki < k; ++ki) sum += static_cast<double>(a[mi * k + ki]) * b[ni * k + ki];
                const float g = ref_gelu(static_cast<float>(sum));
                require(std::abs(c[mi * n + ni] - g) < 5e-5f, "gemm_f32_fused gelu mismatch");
                ref_sq[ni] += g * g;
            }
        }
        for (std::size_t ni = 0; ni < n; ++ni) {
            require(std::abs(sq[ni] - ref_sq[ni]) < 1e-3f, "gemm_f32_fused sum_sq mismatch");
        }

        // Residual fused mode (c == nullptr)
        moss::cpu::gemm_f32_fused(pool, a.data(), b.data(), nullptr, m, n, k, bias.data(), false, nullptr,
                                  scale.data(), res.data());
        for (std::size_t mi = 0; mi < m; ++mi) {
            for (std::size_t ni = 0; ni < n; ++ni) {
                double sum = bias[ni];
                for (std::size_t ki = 0; ki < k; ++ki) sum += static_cast<double>(a[mi * k + ki]) * b[ni * k + ki];
                const float expected = 0.5f + static_cast<float>(sum) * scale[ni];
                require(std::abs(res[mi * n + ni] - expected) < 5e-5f, "gemm_f32_fused residual mismatch");
            }
        }
    }
}

void test_pool_stress(moss::cpu::ThreadPool& pool) {
    for (int iter = 0; iter < 500; ++iter) {
        const std::size_t n = static_cast<std::size_t>((iter % 37) + 1);
        std::vector<int> seen(n, 0);
        pool.parallel_for(n, 1, [&](std::size_t i0, std::size_t i1, std::size_t) {
            for (std::size_t i = i0; i < i1; ++i) seen[i] += 1;
        });
        for (std::size_t i = 0; i < n; ++i) require(seen[i] == 1, "ThreadPool missed or duplicated work item");
    }
}

void test_vector_helpers() {
    constexpr std::size_t n = 135;
    std::vector<float> a(n), b(n), dst(n, 1.0f), ln_out(n);
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = static_cast<float>(static_cast<int>(i) - 64) * 0.03f;
        b[i] = 0.5f + static_cast<float>(i % 7) * 0.1f;
    }
    std::vector<std::uint16_t> b_f16(n);
    moss::cpu::pack_fp16(b, b_f16);
    const float got_dot = moss::cpu::dot_f32_f16(a.data(), b_f16.data(), n);
    float ref_dot = 0.0f;
    for (std::size_t i = 0; i < n; ++i) ref_dot += a[i] * moss::fp16_to_float(b_f16[i]);
    require(std::abs(got_dot - ref_dot) < 1e-4f, "dot_f32_f16 mismatch");

    moss::cpu::axpy_f32_f16(dst.data(), 0.25f, b_f16.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
        require(std::abs(dst[i] - (1.0f + 0.25f * moss::fp16_to_float(b_f16[i]))) < 1e-5f, "axpy_f32_f16 mismatch");
    }

    moss::cpu::layernorm_f32(a.data(), b.data(), a.data(), ln_out.data(), n, 1e-5f);
    double mean = 0.0;
    for (float v : a) mean += v;
    mean /= static_cast<double>(n);
    double var = 0.0;
    for (float v : a) { const double d = v - mean; var += d * d; }
    const double inv = 1.0 / std::sqrt(var / static_cast<double>(n) + 1e-5);
    for (std::size_t i = 0; i < n; ++i) {
        const float exp_v = static_cast<float>((a[i] - mean) * inv * b[i] + a[i]);
        require(std::abs(ln_out[i] - exp_v) < 1e-4f, "layernorm_f32 mismatch");
    }
}

}  // namespace

int main() {
    auto& pool = moss::cpu::shared_pool();
    std::cout << "Testing native CPU ISA=" << moss::cpu::isa_name(moss::cpu::detected_isa())
              << " threads=" << pool.size() << '\n';
    test_gelu_accuracy();
    test_gemv_and_swiglu(pool);
    test_gemm_and_fused(pool);
    test_pool_stress(pool);
    test_vector_helpers();
    std::cout << "All native CPU SIMD tests passed!\n";
    return 0;
}
