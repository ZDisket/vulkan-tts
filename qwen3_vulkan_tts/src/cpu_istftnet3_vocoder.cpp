#include "cpu_istftnet3_vocoder.hpp"

#include "assets.hpp"
#include "cpu_ops.hpp"
#include "half_bulk.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace moss {
namespace {

using FloatArray = std::vector<float>;

struct Signal {
    std::uint32_t time = 0;
    std::uint32_t freq = 1;
    std::uint32_t channels = 0;
    FloatArray data;

    std::uint32_t rows() const noexcept { return time * freq; }
};

struct SpatialPair {
    int y;
    int x;
};

inline float as_half(float v) noexcept { return round_to_fp16(v); }
inline float gelu(float x) noexcept { return 0.5f * x * std::erfc(-x * std::numbers::sqrt2_v<float> / 2.0f); }
inline float sigmoid(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

std::uint32_t convolution_length(int input, int kernel, int stride, int padding, int dilation, bool transpose) {
    const int effective = (kernel - 1) * dilation + 1;
    const int output = transpose ? (input - 1) * stride - 2 * padding + effective
                                 : (input + 2 * padding - effective) / stride + 1;
    if (output <= 0) throw std::runtime_error("Vocoder convolution has an empty output");
    return static_cast<std::uint32_t>(output);
}

FloatArray tensor_values(const Tensor& tensor) {
    const std::size_t n = std::accumulate(tensor.shape.begin(), tensor.shape.end(), std::size_t{1}, std::multiplies<>());
    FloatArray values(n);
    if (tensor.dtype == DType::F32) {
        std::memcpy(values.data(), tensor.data.data(), n * sizeof(float));
    } else if (tensor.dtype == DType::F16) {
        decode_fp16(tensor.data, values);
    } else {
        throw std::runtime_error("Unexpected quantized audio tensor");
    }
    return values;
}

float tensor_value(const Tensor& tensor, std::size_t at) {
    if (tensor.dtype == DType::F16) {
        std::uint16_t bits;
        std::memcpy(&bits, tensor.data.data() + at * sizeof(bits), sizeof(bits));
        return fp16_to_float(bits);
    }
    if (tensor.dtype == DType::F32) {
        float val;
        std::memcpy(&val, tensor.data.data() + at * sizeof(val), sizeof(val));
        return val;
    }
    throw std::runtime_error("Unexpected quantized audio tensor");
}

void add_scaled_parallel(cpu::ThreadPool& pool, FloatArray& target, std::span<const float> update,
                         std::span<const float> scale, bool half) {
    if (scale.empty() || update.size() != target.size()) throw std::invalid_argument("Invalid scaled residual shape");
    if (scale.size() == 1) {
        const float factor = scale[0];
        pool.parallel_for(target.size(), 256, [&](std::size_t i0, std::size_t i1, std::size_t) {
            if (half) {
                for (std::size_t i = i0; i < i1; ++i) target[i] = as_half(target[i] + as_half(update[i] * factor));
            } else {
                cpu::axpy_f32(target.data() + i0, factor, update.data() + i0, i1 - i0);
            }
        });
        return;
    }
    const std::size_t width = scale.size();
    const std::size_t rows = target.size() / width;
    pool.parallel_for(rows, 1, [&](std::size_t r0, std::size_t r1, std::size_t) {
        for (std::size_t r = r0; r < r1; ++r) {
            float* dst = target.data() + r * width;
            const float* src = update.data() + r * width;
            if (half) {
                for (std::size_t c = 0; c < width; ++c) dst[c] = as_half(dst[c] + as_half(src[c] * scale[c]));
            } else {
                cpu::fma_vec_f32(dst, src, scale.data(), width);
            }
        }
    });
}

// Fast parallel multi-head attention on CPU (supports both causal sliding-window codec and bidirectional conformer).
FloatArray cpu_audio_attention(cpu::ThreadPool& pool, const FloatArray& qkv, std::uint32_t frames,
                               std::uint32_t width, std::uint32_t heads, std::uint32_t context, bool half_out) {
    const std::uint32_t dim = width / heads;
    const std::size_t stride = std::size_t{width} * 3;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(dim));
    FloatArray out(std::size_t{frames} * width);

    // Transpose K and V to head-major [head][frame][dim] for contiguous L1/L2 scans.
    FloatArray k_hm(std::size_t{heads} * frames * dim);
    FloatArray v_hm(std::size_t{heads} * frames * dim);
    pool.parallel_for(frames, 1, [&](std::size_t t0, std::size_t t1, std::size_t) {
        for (std::size_t t = t0; t < t1; ++t) {
            const float* k_row = qkv.data() + t * stride + width;
            const float* v_row = qkv.data() + t * stride + 2 * width;
            for (std::uint32_t h = 0; h < heads; ++h) {
                std::memcpy(k_hm.data() + (std::size_t{h} * frames + t) * dim, k_row + h * dim, dim * sizeof(float));
                std::memcpy(v_hm.data() + (std::size_t{h} * frames + t) * dim, v_row + h * dim, dim * sizeof(float));
            }
        }
    });

    const std::size_t total = std::size_t{heads} * frames;
    pool.parallel_for(total, 1, [&](std::size_t idx0, std::size_t idx1, std::size_t) {
        std::vector<float> scores(frames);
        std::vector<float> acc(dim);
        for (std::size_t idx = idx0; idx < idx1; ++idx) {
            const std::uint32_t h = static_cast<std::uint32_t>(idx / frames);
            const std::uint32_t f = static_cast<std::uint32_t>(idx % frames);
            const std::uint32_t begin = (context > 0 && f + 1 > context) ? (f + 1 - context) : 0u;
            const std::uint32_t end = (context > 0) ? (f + 1) : frames;
            const float* q = qkv.data() + f * stride + h * dim;
            const float* kh = k_hm.data() + std::size_t{h} * frames * dim;
            const float* vh = v_hm.data() + std::size_t{h} * frames * dim;
            float peak = -std::numeric_limits<float>::infinity();
            for (std::uint32_t j = begin; j < end; ++j) {
                const float s = cpu::dot_f32(q, kh + std::size_t{j} * dim, dim) * inv_sqrt_d;
                scores[j] = s;
                if (s > peak) peak = s;
            }
            float denom = 0.0f;
            for (std::uint32_t j = begin; j < end; ++j) {
                const float p = std::exp(scores[j] - peak);
                scores[j] = p;
                denom += p;
            }
            const float inv_denom = 1.0f / denom;
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (std::uint32_t j = begin; j < end; ++j) {
                cpu::axpy_f32(acc.data(), scores[j] * inv_denom, vh + std::size_t{j} * dim, dim);
            }
            if (half_out) round_to_fp16(acc);
            std::memcpy(out.data() + std::size_t{f} * width + h * dim, acc.data(), dim * sizeof(float));
        }
    });
    return out;
}

// Fast 12-thread iSTFT using cpu::ThreadPool (identical math to AudioDecoder::inverse_spectrum).
FloatArray inverse_spectrum_cpu(cpu::ThreadPool& pool, const Signal& spectrogram,
                                std::span<const float> window, std::size_t samples) {
    constexpr int size = 320;
    constexpr int radix = 5;
    constexpr int short_size = size / radix;
    constexpr int hop = 80;
    using Complex = std::complex<float>;
    struct IstftTables {
        std::array<unsigned, short_size> reversed_index{};
        std::array<Complex, short_size - 1> stage_weights;
        std::array<std::array<Complex, radix>, size> output_weights;
        IstftTables() {
            const Complex imaginary(0.0f, 1.0f);
            const float tau = std::numbers::pi_v<float> * 2.0f;
            std::array<Complex, size> twiddle;
            for (int i = 0; i < size; ++i) twiddle[i] = std::exp(imaginary * (tau * i / size));
            for (unsigned i = 0; i < short_size; ++i) {
                for (unsigned bit = 1; bit < short_size; bit *= 2) {
                    reversed_index[i] = reversed_index[i] * 2 + ((i & bit) != 0);
                }
            }
            for (int span = 2; span <= short_size; span *= 2) {
                for (int j = 0; j < span / 2; ++j) stage_weights[span / 2 - 1 + j] = twiddle[size * j / span];
            }
            for (int t = 0; t < size; ++t) {
                for (int r = 0; r < radix; ++r) output_weights[t][r] = twiddle[(r * t) % size];
            }
        }
    };
    static const IstftTables tables;
    const auto& reversed_index = tables.reversed_index;
    const auto& stage_weights = tables.stage_weights;
    const auto& output_weights = tables.output_weights;
    const std::size_t padded = std::size_t{hop} * (spectrogram.time - 1) + size;
    constexpr unsigned overlap_frames = size / hop;
    const auto window_count = std::min(spectrogram.time, overlap_frames);
    std::array<float, (2 * overlap_frames - 1) * hop> overlap{};
    for (unsigned frame = 0; frame < window_count; ++frame) {
        for (int t = 0; t < size; ++t) overlap[frame * hop + t] += window[t] * window[t];
    }

    FloatArray contributions(std::size_t{spectrogram.time} * size);
    pool.parallel_for(spectrogram.time, 1, [&](std::size_t f0, std::size_t f1, std::size_t) {
        std::array<Complex, size> spectrum;
        std::array<std::array<Complex, short_size>, radix> parts;
        for (std::size_t frame = f0; frame < f1; ++frame) {
            const float* frame_base = spectrogram.data.data() + frame * spectrogram.freq * 2;
            for (int f = 0; f <= size / 2; ++f) {
                float magnitude = frame_base[2 * f];
                magnitude = magnitude > 20.0f ? magnitude : std::log1p(std::exp(magnitude));
                spectrum[f] = std::polar(magnitude, frame_base[2 * f + 1]);
                if (f > 0 && f < size / 2) spectrum[size - f] = std::conj(spectrum[f]);
            }
            spectrum[0].imag(0.0f);
            spectrum[size / 2].imag(0.0f);
            for (int r = 0; r < radix; ++r) {
                auto& part = parts[r];
                for (int i = 0; i < short_size; ++i) part[reversed_index[i]] = spectrum[radix * i + r];
                for (int span = 2; span <= short_size; span *= 2) {
                    for (int block = 0; block < short_size; block += span) {
                        for (int j = 0; j < span / 2; ++j) {
                            const auto left = part[block + j];
                            const auto right = part[block + j + span / 2] * stage_weights[span / 2 - 1 + j];
                            part[block + j] = left + right;
                            part[block + j + span / 2] = left - right;
                        }
                    }
                }
            }
            float* out_frame = contributions.data() + frame * size;
            for (int t = 0; t < size; ++t) {
                Complex sum{};
                for (int r = 0; r < radix; ++r) sum += parts[r][t % short_size] * output_weights[t][r];
                out_frame[t] = sum.real() * window[t] / size;
            }
        }
    });

    FloatArray audio(padded, 0.0f);
    for (std::uint32_t frame = 0; frame < spectrogram.time; ++frame) {
        const float* c = contributions.data() + std::size_t{frame} * size;
        float* dst = audio.data() + std::size_t{frame} * hop;
        for (int t = 0; t < size; ++t) dst[t] += c[t];
    }

    if (samples + size / 2 > padded - size / 2) {
        throw std::runtime_error("Vocoder output shorter than expected");
    }
    constexpr std::size_t crop = size / 2;
    FloatArray result(samples);
    pool.parallel_for(samples, 1024, [&](std::size_t i0, std::size_t i1, std::size_t) {
        for (std::size_t i = i0; i < i1; ++i) {
            const std::size_t at = i + crop;
            const std::size_t frame = at / hop;
            const std::size_t block = frame < spectrogram.time ? std::min<std::size_t>(frame, overlap_frames - 1)
                                                               : window_count + (frame - spectrogram.time);
            result[i] = std::tanh(audio[at] / overlap[block * hop + at % hop]);
        }
    });
    return result;
}

}  // namespace

struct CpuIstftNet3Vocoder::Impl {
    TensorStore vocoder;
    std::uint32_t width = 0;
    FloatArray istft_window;
    mutable FloatArray spec_dw_buf;
    mutable FloatArray spec_wide_buf;

    explicit Impl(const std::filesystem::path& asset_dir)
        : vocoder(asset_dir / "vocoder") {
        const auto& norm_w = vocoder.at("vocoder.conv_pre.input_norm.norm.weight");
        if (norm_w.shape.empty() || norm_w.shape[0] == 0) {
            throw std::runtime_error("Invalid iSTFTNet3 vocoder input_norm shape");
        }
        width = norm_w.shape[0];
        istft_window = tensor_values(vocoder.at("vocoder.istft_window"));
    }

    FloatArray linear(cpu::ThreadPool& pool, const TensorStore& bank, const std::string& prefix,
                      std::span<const float> input, std::uint32_t rows,
                      bool half = false, bool explicit_qkv = false) const {
        const auto& weights = bank.at(prefix + (explicit_qkv ? "_weight" : ".weight"));
        const auto bias_name = prefix + (explicit_qkv ? "_bias" : ".bias");
        FloatArray bias;
        if (bank.contains(bias_name)) bias = tensor_values(bank.at(bias_name));
        FloatArray out(std::size_t{rows} * weights.shape[0]);
        cpu::gemm(pool, weights, input.data(), out.data(), rows,
                  bias.empty() ? nullptr : bias.data(), false, half);
        return out;
    }

    void normalize_into(cpu::ThreadPool& pool, const TensorStore& bank, const std::string& prefix,
                        std::span<const float> input, FloatArray& out, bool half = false) const {
        const auto weight = tensor_values(bank.at(prefix + ".weight"));
        const auto bias = tensor_values(bank.at(prefix + ".bias"));
        const std::size_t width = weight.size();
        const std::size_t rows = input.size() / width;
        out.resize(input.size());
        pool.parallel_for(rows, 1, [&](std::size_t r0, std::size_t r1, std::size_t) {
            for (std::size_t r = r0; r < r1; ++r) {
                const float* src = input.data() + r * width;
                float* dst = out.data() + r * width;
                cpu::layernorm_f32(src, weight.data(), bias.data(), dst, width, 1e-5f);
                if (half) round_to_fp16(std::span(dst, width));
            }
        });
    }

    FloatArray norm(cpu::ThreadPool& pool, const TensorStore& bank, const std::string& prefix,
                    std::span<const float> input, bool half = false) const {
        FloatArray out;
        normalize_into(pool, bank, prefix, input, out, half);
        return out;
    }

    // Fast native CPU convolution supporting pointwise (GEMM), depthwise (SIMD channel-last),
    // standard spatial (im2col + GEMM), and transposed conv (phase-grouped im2col + GEMM).
    Signal conv(cpu::ThreadPool& pool, const Signal& in, const std::string& name,
                SpatialPair pad = {0, 0}, SpatialPair stride = {1, 1}, SpatialPair dil = {1, 1},
                bool transpose = false, bool depthwise = false, bool use_gelu = false) const {
        const auto& weight_t = vocoder.at(name + ".weight");
        const auto& bias_t = vocoder.at(name + ".bias");
        if (weight_t.dtype != DType::F32 || bias_t.dtype != DType::F32 || weight_t.shape.size() != 4) {
            throw std::runtime_error("Unsupported vocoder convolution tensor: " + name);
        }
        const auto* w = reinterpret_cast<const float*>(weight_t.data.data());
        const auto* b = reinterpret_cast<const float*>(bias_t.data.data());
        const std::uint32_t oc = weight_t.shape[0];
        const int ky = static_cast<int>(weight_t.shape[1]);
        const int kx = static_cast<int>(weight_t.shape[2]);
        const std::uint32_t ic = in.channels;
        const std::uint32_t out_h = convolution_length(static_cast<int>(in.time), ky, stride.y, pad.y, dil.y, transpose);
        const std::uint32_t out_w = convolution_length(static_cast<int>(in.freq), kx, stride.x, pad.x, dil.x, transpose);
        Signal out{out_h, out_w, oc, FloatArray(std::size_t{out_h} * out_w * oc)};

        auto apply_gelu_if = [&] {
            if (!use_gelu) return;
            pool.parallel_for(out.data.size(), 256, [&](std::size_t i0, std::size_t i1, std::size_t) {
                cpu::gelu_f32(out.data.data() + i0, i1 - i0);
            });
        };

        // Case 1: Pointwise 1x1 conv -> direct AVX-512/AVX2 FP32 GEMM!
        if (!transpose && !depthwise && ky == 1 && kx == 1 && stride.y == 1 && stride.x == 1 &&
            pad.y == 0 && pad.x == 0) {
            cpu::gemm_f32(pool, in.data.data(), w, out.data.data(), out.rows(), oc, ic, b, false);
            apply_gelu_if();
            return out;
        }

        // Case 2: Depthwise conv -> transpose tiny kernel [ky, kx, C] and vectorize across C!
        if (depthwise && !transpose) {
            FloatArray wt(std::size_t{static_cast<std::size_t>(ky)} * kx * oc);
            for (std::uint32_t c = 0; c < oc; ++c) {
                for (int dy = 0; dy < ky; ++dy) {
                    for (int dx = 0; dx < kx; ++dx) {
                        wt[(std::size_t{static_cast<std::size_t>(dy)} * kx + dx) * oc + c] =
                            w[(c * ky + dy) * kx + dx];
                    }
                }
            }
            const int in_h = static_cast<int>(in.time);
            const int in_w = static_cast<int>(in.freq);
            pool.parallel_for(out_h, 1, [&](std::size_t y0, std::size_t y1, std::size_t) {
                for (std::size_t oy = y0; oy < y1; ++oy) {
                    for (std::uint32_t ox = 0; ox < out_w; ++ox) {
                        float* dst = out.data.data() + (oy * out_w + ox) * oc;
                        std::memcpy(dst, b, oc * sizeof(float));
                        for (int dy = 0; dy < ky; ++dy) {
                            const int iy = static_cast<int>(oy) * stride.y - pad.y + dy * dil.y;
                            if (iy < 0 || iy >= in_h) continue;
                            for (int dx = 0; dx < kx; ++dx) {
                                const int ix = static_cast<int>(ox) * stride.x - pad.x + dx * dil.x;
                                if (ix < 0 || ix >= in_w) continue;
                                const float* src = in.data.data() + (std::size_t{static_cast<std::size_t>(iy)} * in_w + ix) * oc;
                                const float* wk = wt.data() + (std::size_t{static_cast<std::size_t>(dy)} * kx + dx) * oc;
                                cpu::fma_vec_f32(dst, src, wk, oc);
                            }
                        }
                        if (use_gelu) {
                            for (std::uint32_t c = 0; c < oc; ++c) dst[c] = gelu(dst[c]);
                        }
                    }
                }
            });
            return out;
        }

        // Case 3: Standard spatial conv -> tiled im2col + AVX-512/AVX2 FP32 GEMM!
        if (!transpose) {
            const std::size_t k_dim = std::size_t{static_cast<std::size_t>(ky)} * kx * ic;
            const int in_h = static_cast<int>(in.time);
            const int in_w = static_cast<int>(in.freq);
            const std::size_t total_pixels = std::size_t{out_h} * out_w;
            constexpr std::size_t tile_pixels = 2048;
            FloatArray col(std::min(total_pixels, tile_pixels) * k_dim);
            for (std::size_t p0 = 0; p0 < total_pixels; p0 += tile_pixels) {
                const std::size_t count = std::min(tile_pixels, total_pixels - p0);
                pool.parallel_for(count, 1, [&](std::size_t i0, std::size_t i1, std::size_t) {
                    for (std::size_t i = i0; i < i1; ++i) {
                        const std::size_t pix = p0 + i;
                        const int oy = static_cast<int>(pix / out_w);
                        const int ox = static_cast<int>(pix % out_w);
                        float* dst = col.data() + i * k_dim;
                        for (int dy = 0; dy < ky; ++dy) {
                            const int iy = oy * stride.y - pad.y + dy * dil.y;
                            for (int dx = 0; dx < kx; ++dx) {
                                const int ix = ox * stride.x - pad.x + dx * dil.x;
                                float* slot = dst + (static_cast<std::size_t>(dy) * kx + dx) * ic;
                                if (iy >= 0 && iy < in_h && ix >= 0 && ix < in_w) {
                                    std::memcpy(slot, in.data.data() + (static_cast<std::size_t>(iy) * in_w + ix) * ic,
                                                ic * sizeof(float));
                                } else {
                                    std::memset(slot, 0, ic * sizeof(float));
                                }
                            }
                        }
                    }
                });
                cpu::gemm_f32(pool, col.data(), w, out.data.data() + p0 * oc, count, oc, k_dim, b, false);
            }
            apply_gelu_if();
            return out;
        }

        // Case 4: Transposed spatial conv -> phase-grouped im2col + AVX-512/AVX2 FP32 GEMM!
        const int in_h = static_cast<int>(in.time);
        const int in_w = static_cast<int>(in.freq);
        for (int py = 0; py < stride.y; ++py) {
            const int tap_y0 = (py + pad.y) % stride.y;
            const int taps_y = (ky - tap_y0 + stride.y - 1) / stride.y;
            const std::uint32_t ny = (static_cast<int>(out_h) > py) ? ((out_h - 1 - py) / stride.y + 1) : 0u;
            if (ny == 0 || taps_y <= 0) continue;
            for (int px = 0; px < stride.x; ++px) {
                const int tap_x0 = (px + pad.x) % stride.x;
                const int taps_x = (kx - tap_x0 + stride.x - 1) / stride.x;
                const std::uint32_t nx = (static_cast<int>(out_w) > px) ? ((out_w - 1 - px) / stride.x + 1) : 0u;
                if (nx == 0 || taps_x <= 0) continue;

                const std::size_t k_dim = std::size_t{static_cast<std::size_t>(taps_y)} * taps_x * ic;
                FloatArray w_phase(std::size_t{oc} * k_dim);
                for (std::uint32_t c = 0; c < oc; ++c) {
                    float* wd = w_phase.data() + c * k_dim;
                    for (int ty = 0; ty < taps_y; ++ty) {
                        const int dy = tap_y0 + ty * stride.y;
                        for (int tx = 0; tx < taps_x; ++tx) {
                            const int dx = tap_x0 + tx * stride.x;
                            std::memcpy(wd + (static_cast<std::size_t>(ty) * taps_x + tx) * ic,
                                        w + ((c * ky + dy) * kx + dx) * ic, ic * sizeof(float));
                        }
                    }
                }

                const std::size_t total_phase = std::size_t{ny} * nx;
                constexpr std::size_t tile_pixels = 2048;
                FloatArray col(std::min(total_phase, tile_pixels) * k_dim);
                FloatArray out_tile(std::min(total_phase, tile_pixels) * oc);
                for (std::size_t p0 = 0; p0 < total_phase; p0 += tile_pixels) {
                    const std::size_t count = std::min(tile_pixels, total_phase - p0);
                    pool.parallel_for(count, 1, [&](std::size_t i0, std::size_t i1, std::size_t) {
                        for (std::size_t i = i0; i < i1; ++i) {
                            const std::size_t idx = p0 + i;
                            const int oy = static_cast<int>(idx / nx) * stride.y + py;
                            const int ox = static_cast<int>(idx % nx) * stride.x + px;
                            float* dst = col.data() + i * k_dim;
                            for (int ty = 0; ty < taps_y; ++ty) {
                                const int dy = tap_y0 + ty * stride.y;
                                const int iy = (oy + pad.y - dy) / stride.y;
                                for (int tx = 0; tx < taps_x; ++tx) {
                                    const int dx = tap_x0 + tx * stride.x;
                                    const int ix = (ox + pad.x - dx) / stride.x;
                                    float* slot = dst + (static_cast<std::size_t>(ty) * taps_x + tx) * ic;
                                    if (iy >= 0 && iy < in_h && ix >= 0 && ix < in_w) {
                                        std::memcpy(slot,
                                                    in.data.data() + (static_cast<std::size_t>(iy) * in_w + ix) * ic,
                                                    ic * sizeof(float));
                                    } else {
                                        std::memset(slot, 0, ic * sizeof(float));
                                    }
                                }
                            }
                        }
                    });
                    cpu::gemm_f32(pool, col.data(), w_phase.data(), out_tile.data(), count, oc, k_dim, b, false);
                    pool.parallel_for(count, 1, [&](std::size_t i0, std::size_t i1, std::size_t) {
                        for (std::size_t i = i0; i < i1; ++i) {
                            const std::size_t idx = p0 + i;
                            const std::size_t oy = (idx / nx) * stride.y + py;
                            const std::size_t ox = (idx % nx) * stride.x + px;
                            float* dst = out.data.data() + (oy * out_w + ox) * oc;
                            const float* src = out_tile.data() + i * oc;
                            if (use_gelu) {
                                std::memcpy(dst, src, oc * sizeof(float));
                                cpu::gelu_f32(dst, oc);
                            } else {
                                std::memcpy(dst, src, oc * sizeof(float));
                            }
                        }
                    });
                }
            }
        }
        return out;
    }

    void snake(cpu::ThreadPool& pool, Signal& x, const std::string& name) const {
        const auto alpha = tensor_values(vocoder.at(name + ".alpha"));
        const std::size_t ch = x.channels;
        const std::size_t rows = x.rows();
        pool.parallel_for(rows, 1, [&](std::size_t r0, std::size_t r1, std::size_t) {
            for (std::size_t r = r0; r < r1; ++r) {
                float* row = x.data.data() + r * ch;
                for (std::size_t c = 0; c < ch; ++c) {
                    const float a = alpha[c];
                    const float s = std::sin(a * row[c]);
                    row[c] += (s * s) / (a + 1e-9f);
                }
            }
        });
    }

    Signal convnext(cpu::ThreadPool& pool, Signal&& x, const std::string& prefix, bool two_d) const {
        auto update = conv(pool, x, prefix + ".dwconv", two_d ? SpatialPair{2, 2} : SpatialPair{7, 0},
                           {1, 1}, {1, 1}, false, true);
        normalize_into(pool, vocoder, prefix + ".norm.norm", update.data, update.data);
        update = conv(pool, update, prefix + ".pwconv1", {0, 0}, {1, 1}, {1, 1}, false, false, true);
        if (two_d) {
            const auto gamma = tensor_values(vocoder.at(prefix + ".grn.gamma"));
            const auto beta = tensor_values(vocoder.at(prefix + ".grn.beta"));
            const std::size_t ch = update.channels;
            const std::size_t rows = update.rows();
            const std::size_t nthreads = pool.size();
            std::vector<FloatArray> partials(nthreads, FloatArray(ch, 0.0f));
            pool.parallel_for(rows, 1, [&](std::size_t r0, std::size_t r1, std::size_t tid) {
                float* acc = partials[tid].data();
                for (std::size_t r = r0; r < r1; ++r) {
                    cpu::accum_sq_f32(acc, update.data.data() + r * ch, ch);
                }
            });
            FloatArray response(ch, 0.0f);
            for (std::size_t t = 0; t < nthreads; ++t) {
                for (std::size_t c = 0; c < ch; ++c) response[c] += partials[t][c];
            }
            float mean = 0.0f;
            for (std::size_t c = 0; c < ch; ++c) {
                response[c] = std::sqrt(response[c]);
                mean += response[c];
            }
            mean /= static_cast<float>(ch);
            for (std::size_t c = 0; c < ch; ++c) response[c] = gamma[c] * response[c] / (mean + 1e-6f);
            pool.parallel_for(rows, 1, [&](std::size_t r0, std::size_t r1, std::size_t) {
                for (std::size_t r = r0; r < r1; ++r) {
                    cpu::grn_apply_f32(update.data.data() + r * ch, response.data(), beta.data(), ch);
                }
            });
        }
        update = conv(pool, update, prefix + ".pwconv2");
        add_scaled_parallel(pool, x.data, update.data, tensor_values(vocoder.at(prefix + ".layer_scale")), false);
        return x;
    }

    void spectral_convnext_2d(cpu::ThreadPool& pool, Signal& x, const std::string& prefix) const {
        const std::size_t rows = x.rows();
        const std::uint32_t ch = x.channels;
        const auto& dw_w_t = vocoder.at(prefix + ".dwconv.weight");
        const auto& dw_b_t = vocoder.at(prefix + ".dwconv.bias");
        const auto* dw_w = reinterpret_cast<const float*>(dw_w_t.data.data());
        const auto* dw_b = reinterpret_cast<const float*>(dw_b_t.data.data());
        const auto& pw1_w_t = vocoder.at(prefix + ".pwconv1.weight");
        const auto& pw1_b_t = vocoder.at(prefix + ".pwconv1.bias");
        const auto& pw2_w_t = vocoder.at(prefix + ".pwconv2.weight");
        const auto& pw2_b_t = vocoder.at(prefix + ".pwconv2.bias");
        const std::uint32_t exp_ch = pw1_w_t.shape[0];
        const auto norm_w = tensor_values(vocoder.at(prefix + ".norm.norm.weight"));
        const auto norm_b = tensor_values(vocoder.at(prefix + ".norm.norm.bias"));
        const auto gamma = tensor_values(vocoder.at(prefix + ".grn.gamma"));
        const auto beta = tensor_values(vocoder.at(prefix + ".grn.beta"));
        const auto layer_scale = tensor_values(vocoder.at(prefix + ".layer_scale"));

        if (spec_dw_buf.size() < rows * ch) spec_dw_buf.resize(rows * ch);
        if (spec_wide_buf.size() < rows * exp_ch) spec_wide_buf.resize(rows * exp_ch);

        // 1. 5x5 depthwise conv + LayerNorm fused per output row into spec_dw_buf!
        FloatArray wt(25u * ch);
        for (std::uint32_t c = 0; c < ch; ++c) {
            for (int dy = 0; dy < 5; ++dy) {
                for (int dx = 0; dx < 5; ++dx) {
                    wt[(std::size_t{static_cast<std::size_t>(dy)} * 5 + dx) * ch + c] =
                        dw_w[(c * 5 + dy) * 5 + dx];
                }
            }
        }
        const int h = static_cast<int>(x.time);
        const int w = static_cast<int>(x.freq);
        pool.parallel_for(x.time, 1, [&](std::size_t y0, std::size_t y1, std::size_t) {
            for (std::size_t oy = y0; oy < y1; ++oy) {
                for (int ox = 0; ox < w; ++ox) {
                    float* dst = spec_dw_buf.data() + (oy * w + ox) * ch;
                    std::memcpy(dst, dw_b, ch * sizeof(float));
                    for (int dy = 0; dy < 5; ++dy) {
                        const int iy = static_cast<int>(oy) - 2 + dy;
                        if (iy < 0 || iy >= h) continue;
                        for (int dx = 0; dx < 5; ++dx) {
                            const int ix = ox - 2 + dx;
                            if (ix < 0 || ix >= w) continue;
                            const float* src = x.data.data() + (std::size_t{static_cast<std::size_t>(iy)} * w + ix) * ch;
                            const float* wk = wt.data() + (std::size_t{static_cast<std::size_t>(dy)} * 5 + dx) * ch;
                            cpu::fma_vec_f32(dst, src, wk, ch);
                        }
                    }
                    // Fuse LayerNorm immediately while dst[0..ch-1] is hot in L1 cache!
                    cpu::layernorm_f32(dst, norm_w.data(), norm_b.data(), dst, ch, 1e-5f);
                }
            }
        });

        // 2. Fused pwconv1 + AVX-512 GELU + GRN sum-of-squares in L2 tiles!
        FloatArray response(exp_ch, 0.0f);
        cpu::gemm_f32_fused(pool, spec_dw_buf.data(),
                            reinterpret_cast<const float*>(pw1_w_t.data.data()),
                            spec_wide_buf.data(), rows, exp_ch, ch,
                            reinterpret_cast<const float*>(pw1_b_t.data.data()),
                            /*apply_gelu=*/true, response.data());

        // 3. GRN scale + apply in parallel.
        float mean = 0.0f;
        for (std::size_t c = 0; c < exp_ch; ++c) {
            response[c] = std::sqrt(response[c]);
            mean += response[c];
        }
        mean /= static_cast<float>(exp_ch);
        for (std::size_t c = 0; c < exp_ch; ++c) response[c] = gamma[c] * response[c] / (mean + 1e-6f);
        pool.parallel_for(rows, 1, [&](std::size_t r0, std::size_t r1, std::size_t) {
            for (std::size_t r = r0; r < r1; ++r) {
                cpu::grn_apply_f32(spec_wide_buf.data() + r * exp_ch, response.data(), beta.data(), exp_ch);
            }
        });

        // 4. Fused pwconv2 + layer_scale residual add directly into x.data!
        cpu::gemm_f32_fused(pool, spec_wide_buf.data(),
                            reinterpret_cast<const float*>(pw2_w_t.data.data()),
                            nullptr, rows, ch, exp_ch,
                            reinterpret_cast<const float*>(pw2_b_t.data.data()),
                            /*apply_gelu=*/false, nullptr, layer_scale.data(), x.data.data());
    }

    FloatArray feedforward(cpu::ThreadPool& pool, std::span<const float> input, std::uint32_t rows,
                           const std::string& prefix) const {
        auto n = norm(pool, vocoder, prefix + ".norm", input);
        auto hidden = linear(pool, vocoder, prefix + ".net.0", n, rows);
        pool.parallel_for(hidden.size(), 256, [&](std::size_t i0, std::size_t i1, std::size_t) {
            cpu::gelu_f32(hidden.data() + i0, i1 - i0);
        });
        return linear(pool, vocoder, prefix + ".net.3", hidden, rows);
    }

    Signal conformer(cpu::ThreadPool& pool, Signal&& x, const std::string& prefix) const {
        {
            auto upd = feedforward(pool, x.data, x.rows(), prefix + ".ff1");
            add_scaled_parallel(pool, x.data, upd, tensor_values(vocoder.at(prefix + ".ff1_scale")), false);
        }
        {
            auto n = norm(pool, vocoder, prefix + ".attn_norm", x.data);
            auto qkv = linear(pool, vocoder, prefix + ".attn.in_proj", n, x.rows(), false, true);
            auto ctx = cpu_audio_attention(pool, qkv, x.rows(), x.channels, 8, 0, false);
            auto upd = linear(pool, vocoder, prefix + ".attn.out_proj", ctx, x.rows());
            add_scaled_parallel(pool, x.data, upd, tensor_values(vocoder.at(prefix + ".attn_scale")), false);
        }
        {
            const auto base = prefix + ".conv";
            Signal normalized{x.time, x.freq, x.channels, norm(pool, vocoder, base + ".norm.norm", x.data)};
            auto gate = conv(pool, normalized, base + ".pointwise_in");
            pool.parallel_for(x.rows(), 1, [&](std::size_t r0, std::size_t r1, std::size_t) {
                for (std::size_t row = r0; row < r1; ++row) {
                    const float* g = gate.data.data() + row * gate.channels;
                    float* dst = normalized.data.data() + row * x.channels;
                    for (std::uint32_t c = 0; c < x.channels; ++c) dst[c] = g[c] * sigmoid(g[c + x.channels]);
                }
            });
            auto dw = conv(pool, normalized, base + ".depthwise", {7, 0}, {1, 1}, {1, 1}, false, true, true);
            auto pw = conv(pool, dw, base + ".pointwise_out");
            add_scaled_parallel(pool, x.data, pw.data, tensor_values(vocoder.at(prefix + ".conv_scale")), false);
        }
        {
            auto upd = feedforward(pool, x.data, x.rows(), prefix + ".ff2");
            add_scaled_parallel(pool, x.data, upd, tensor_values(vocoder.at(prefix + ".ff2_scale")), false);
        }
        normalize_into(pool, vocoder, prefix + ".final_norm", x.data, x.data);
        return x;
    }

    Signal resblock(cpu::ThreadPool& pool, const Signal& input, const std::string& prefix, int kernel) const {
        Signal x = input;
        const std::array one{1.0f};
        for (int index = 0; index < 3; ++index) {
            const auto suffix = "." + std::to_string(index);
            const int dilation = 1 + 2 * index;
            Signal update = x;
            snake(pool, update, prefix + ".snakes1" + suffix);
            update = conv(pool, update, prefix + ".convs1" + suffix, {dilation * (kernel - 1) / 2, 0},
                          {1, 1}, {dilation, 1});
            snake(pool, update, prefix + ".snakes2" + suffix);
            update = conv(pool, update, prefix + ".convs2" + suffix, {(kernel - 1) / 2, 0});
            add_scaled_parallel(pool, x.data, update.data, one, false);
        }
        FloatArray mean(x.channels, 0.0f);
        for (std::uint32_t t = 0; t < x.time; ++t) {
            const float* row = x.data.data() + std::size_t{t} * x.channels;
            for (std::uint32_t c = 0; c < x.channels; ++c) mean[c] += row[c];
        }
        for (float& v : mean) v /= static_cast<float>(x.time);
        auto hidden = linear(pool, vocoder, prefix + ".se_block.fc.0", mean, 1);
        for (float& v : hidden) v = std::max(v, 0.0f);
        auto scale = linear(pool, vocoder, prefix + ".se_block.fc.2", hidden, 1);
        for (float& v : scale) v = sigmoid(v);
        pool.parallel_for(x.time, 1, [&](std::size_t t0, std::size_t t1, std::size_t) {
            for (std::size_t t = t0; t < t1; ++t) {
                float* row = x.data.data() + t * x.channels;
                for (std::uint32_t c = 0; c < x.channels; ++c) row[c] *= scale[c];
            }
        });
        return x;
    }

    FloatArray vocode(std::span<const float> features) const {
        auto& pool = cpu::shared_pool();
        const std::uint32_t width = this->width;
        const auto input_frames = static_cast<std::uint32_t>(features.size() / width);

        const bool profile = std::getenv("MOSS_PROFILE") != nullptr;
        using Clock = std::chrono::steady_clock;
        const auto now = [&] { return profile ? Clock::now() : Clock::time_point{}; };
        const auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };

        const auto t0 = now();
        Signal x{input_frames, 1, width, norm(pool, vocoder, "vocoder.conv_pre.input_norm.norm", features)};
        x = conv(pool, x, "vocoder.conv_pre.input_proj");
        for (int layer = 0; layer < 3; ++layer) {
            x = convnext(pool, std::move(x), "vocoder.conv_pre.local_frontend.blocks." + std::to_string(layer), false);
        }
        const auto t1 = now();

        for (int layer = 0; layer < 4; ++layer) {
            x = conformer(pool, std::move(x), "vocoder.conv_pre.blocks." + std::to_string(layer));
        }
        normalize_into(pool, vocoder, "vocoder.conv_pre.output_norm.norm", x.data, x.data);
        x = conv(pool, x, "vocoder.conv_pre.output_proj");
        const auto t2 = now();

        snake(pool, x, "vocoder.ups_snakes.0");
        x = conv(pool, x, "vocoder.ups.0", {1, 0}, {3, 1}, {1, 1}, true);
        {
            Signal concatenated{x.time, 1, x.channels * 3, FloatArray(x.data.size() * 3)};
            for (int index = 0; index < 3; ++index) {
                auto block = resblock(pool, x, "vocoder.resblocks." + std::to_string(index), 3 + 4 * index);
                for (std::uint32_t t = 0; t < x.time; ++t) {
                    const std::size_t off = std::size_t{t} * x.channels;
                    const std::size_t dst = std::size_t{t} * concatenated.channels + index * x.channels;
                    std::copy_n(block.data.data() + off, x.channels, concatenated.data.data() + dst);
                }
            }
            x = conv(pool, concatenated, "vocoder.mrf_concat_projs.0");
        }
        snake(pool, x, "vocoder.pre_2d_snake");
        const auto t3 = now();

        // 1D -> 2D spectral projection: [T, 128, 21] -> [T, 21, 128]
        const auto ts0 = now();
        {
            auto folded = conv(pool, x, "vocoder.proj_1d_to_2d");
            constexpr std::uint32_t channels = 128;
            constexpr std::uint32_t frequencies = 21;
            Signal unfolded{folded.time, frequencies, channels, FloatArray(folded.data.size())};
            pool.parallel_for(folded.time, 1, [&](std::size_t t0, std::size_t t1, std::size_t) {
                for (std::size_t t = t0; t < t1; ++t) {
                    const std::size_t at = t * channels * frequencies;
                    for (std::uint32_t f = 0; f < frequencies; ++f) {
                        for (std::uint32_t c = 0; c < channels; ++c) {
                            unfolded.data[at + f * channels + c] = folded.data[at + c * frequencies + f];
                        }
                    }
                }
            });
            x = std::move(unfolded);
        }
        const auto ts1 = now();
        x = conv(pool, x, "vocoder.conv2d_in", {1, 1}, {1, 1}, {1, 1}, false, false, true);
        const auto ts2 = now();
        x = conv(pool, x, "vocoder.time_up", {2, 1}, {4, 2}, {1, 1}, true, false, true);
        const auto ts3 = now();
        for (const auto* stack : {"vocoder.time_refine_2d.blocks.", "vocoder.blocks_2d.blocks."}) {
            for (int layer = 0; layer < 4; ++layer) {
                spectral_convnext_2d(pool, x, std::string(stack) + std::to_string(layer));
            }
        }
        const auto ts4 = now();
        x = conv(pool, x, "vocoder.freq_ups.0", {1, 1}, {1, 2}, {1, 1}, true, false, true);
        const auto ts5 = now();
        x = conv(pool, x, "vocoder.freq_ups.1", {1, 1}, {1, 2}, {1, 1}, true);
        const auto t4 = now();
        if (profile) {
            std::cerr << "[PROFILE:cpu_spec] proj=" << ms(ts0, ts1) << "ms"
                      << " c2d=" << ms(ts1, ts2) << "ms"
                      << " tup=" << ms(ts2, ts3) << "ms"
                      << " blks=" << ms(ts3, ts4) << "ms"
                      << " fup0=" << ms(ts4, ts5) << "ms"
                      << " fup1=" << ms(ts5, t4) << "ms\n";
        }

        auto waveform = inverse_spectrum_cpu(pool, x, istft_window,
                                             std::size_t{input_frames} * 960);
        const auto t5 = now();
        if (profile) {
            std::cerr << "[PROFILE:cpu_vocoder] rows=" << input_frames
                      << " front=" << ms(t0, t1) << "ms"
                      << " conf=" << ms(t1, t2) << "ms"
                      << " mrf=" << ms(t2, t3) << "ms"
                      << " spec=" << ms(t3, t4) << "ms"
                      << " istft=" << ms(t4, t5) << "ms\n";
        }
        return waveform;
    }
};

CpuIstftNet3Vocoder::CpuIstftNet3Vocoder(const std::filesystem::path& asset_dir)
    : impl_(std::make_unique<Impl>(asset_dir)) {}
CpuIstftNet3Vocoder::~CpuIstftNet3Vocoder() = default;

std::uint32_t CpuIstftNet3Vocoder::feature_width() const noexcept {
    return impl_->width;
}

std::vector<float> CpuIstftNet3Vocoder::vocode(std::span<const float> features) const {
    const auto width = impl_->width;
    if (features.empty() || features.size() % width != 0 ||
        features.size() / width > max_feature_frames) {
        throw std::invalid_argument("iSTFTNet3 vocoder received invalid feature dimensions");
    }
    return impl_->vocode(features);
}

}  // namespace moss
