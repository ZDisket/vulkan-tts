#include "audio.hpp"

#include "assets.hpp"
#include "codec_stage.hpp"
#include "codec_math.hpp"
#include "gpu.hpp"
#include "half_bulk.hpp"
#include "parallel_ranges.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace moss {
namespace {

using FloatArray = std::vector<float>;

bool frontend_float32_environment() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    // MXCSR can be changed independently of the x87 mode from fegetround.
    constexpr unsigned control_mask = 0xffc0;
    constexpr unsigned default_controls = 0x1f80;
    return std::fegetround() == FE_TONEAREST && (_mm_getcsr() & control_mask) == default_controls;
#else
    return false;
#endif
}

// Tensors use channel-last [time, frequency, channels], with frequency=1 for 1-D audio.
struct Signal {
    std::uint32_t time;
    std::uint32_t freq;
    std::uint32_t channels;
    FloatArray data;

    std::uint32_t rows() const { return time * freq; }
};

struct DeviceSignal {
    std::uint32_t time;
    std::uint32_t freq;
    std::uint32_t channels;
    GpuBuffer buffer;

    std::uint32_t rows() const { return time * freq; }
    std::size_t elements() const { return std::size_t{rows()} * channels; }
};

struct SpatialPair {
    int y;
    int x;
};

struct ConvParameters {
    int input_first_y;
    int input_height;
    int input_width;
    int input_channels;
    int output_first_y;
    int output_height;
    int output_width;
    int output_channels;
    int kernel_y;
    int kernel_x;
    int stride_y;
    int stride_x;
    int pad_y;
    int pad_x;
    int dilation_y;
    int dilation_x;
    int transpose;
    int depthwise;
    int activation;
};

std::uint32_t ceil_div(std::uint32_t x, std::uint32_t y) { return x / y + (x % y != 0); }

std::uint32_t convolution_length(int input, int kernel, int stride, int padding, int dilation, bool transpose) {
    int effective = (kernel - 1) * dilation + 1;
    int output = transpose ? (input - 1) * stride - 2 * padding + effective
                           : (input + 2 * padding - effective) / stride + 1;
    if (output <= 0) throw std::runtime_error("Vocoder convolution has an empty output");
    return static_cast<std::uint32_t>(output);
}

float gelu(float x) { return 0.5f * x * std::erfc(-x * std::numbers::sqrt2_v<float> / 2.0f); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float as_half(float value) {
    return round_to_fp16(value);
}

float tensor_value(const Tensor& tensor, std::size_t at) {
    if (tensor.dtype == DType::F16) {
        std::uint16_t value;
        std::memcpy(&value, tensor.data.data() + at * sizeof(value), sizeof(value));
        return fp16_to_float(value);
    }
    if (tensor.dtype == DType::F32) {
        float value;
        std::memcpy(&value, tensor.data.data() + at * sizeof(value), sizeof(value));
        return value;
    }
    throw std::runtime_error("Unexpected quantized audio tensor");
}

FloatArray tensor_values(const Tensor& tensor) {
    auto n = std::accumulate(tensor.shape.begin(), tensor.shape.end(), std::size_t{1}, std::multiplies<>());
    FloatArray values(n);
    if (tensor.dtype == DType::F32) {
        std::memcpy(values.data(), tensor.data.data(), values.size() * sizeof(float));
    } else if (tensor.dtype == DType::F16) {
        decode_fp16(tensor.data, values);
    } else {
        throw std::runtime_error("Unexpected quantized audio tensor");
    }
    return values;
}

void half_in_place(FloatArray& values) {
    round_to_fp16(values);
}

void activate(FloatArray& values, float (*function)(float)) {
    std::transform(values.begin(), values.end(), values.begin(), function);
}

void add_scaled(FloatArray& target, std::span<const float> update, std::span<const float> scale, bool half) {
    if (scale.empty() || update.size() != target.size()) throw std::invalid_argument("Invalid scaled residual shape");
    const auto add = [half](float current, float value, float factor) {
        float term = value * factor;
        return half ? as_half(current + as_half(term)) : current + term;
    };
    if (scale.size() == 1) {
        for (std::size_t i = 0; i < target.size(); ++i) target[i] = add(target[i], update[i], scale.front());
        return;
    }
    for (std::size_t row = 0; row < target.size(); row += scale.size()) {
        const auto count = std::min(scale.size(), target.size() - row);
        for (std::size_t c = 0; c < count; ++c) {
            target[row + c] = add(target[row + c], update[row + c], scale[c]);
        }
    }
}

// Split the 320-point inverse transform into five radix-2 transforms of size 64.
// The vocoder uses a centered, unnormalized Hann-window iSTFT with an 80-sample hop.
FloatArray inverse_spectrum(const Signal& spectrogram, std::span<const float> window, std::size_t samples) {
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
    const auto padded = std::size_t{hop} * (spectrogram.time - 1) + size;
    FloatArray audio(padded, 0.0f);
    // Four adjacent frame windows cover a sample. Their overlap repeats
    // every hop between the leading and trailing partial windows.
    constexpr unsigned overlap_frames = size / hop;
    const auto window_count = std::min(spectrogram.time, overlap_frames);
    std::array<float, (2 * overlap_frames - 1) * hop> overlap{};
    for (unsigned frame = 0; frame < window_count; ++frame) {
        for (int t = 0; t < size; ++t) overlap[frame * hop + t] += window[t] * window[t];
    }
    const auto inverse_frame = [&](std::uint32_t frame, std::span<float> contribution) {
        std::array<Complex, size> spectrum;
        auto frame_base = spectrogram.data.data() + std::size_t{frame} * spectrogram.freq * 2;
        for (int f = 0; f <= size / 2; ++f) {
            auto magnitude = frame_base[2 * f];
            magnitude = magnitude > 20.0f ? magnitude : std::log1p(std::exp(magnitude));
            spectrum[f] = std::polar(magnitude, frame_base[2 * f + 1]);
            if (f > 0 && f < size / 2) spectrum[size - f] = std::conj(spectrum[f]);
        }
        spectrum[0].imag(0.0f);
        spectrum[size / 2].imag(0.0f);
        std::array<std::array<Complex, short_size>, radix> parts;
        for (int r = 0; r < radix; ++r) {
            auto& part = parts[r];
            for (int i = 0; i < short_size; ++i) part[reversed_index[i]] = spectrum[radix * i + r];
            for (int span = 2; span <= short_size; span *= 2) {
                for (int block = 0; block < short_size; block += span) {
                    for (int j = 0; j < span / 2; ++j) {
                        auto left = part[block + j];
                        auto right = part[block + j + span / 2] * stage_weights[span / 2 - 1 + j];
                        part[block + j] = left + right;
                        part[block + j + span / 2] = left - right;
                    }
                }
            }
        }
        for (int t = 0; t < size; ++t) {
            Complex sum{};
            for (int r = 0; r < radix; ++r) sum += parts[r][t % short_size] * output_weights[t][r];
            contribution[t] = sum.real() * window[t] / size;
        }
    };
    const auto overlap_add = [&](std::uint32_t frame, std::span<const float> contribution) {
        const auto base = std::size_t{frame} * hop;
        for (int t = 0; t < size; ++t) {
            audio[base + t] += contribution[t];
        }
    };

    constexpr std::uint32_t block_frames = 1024;
    const auto max_workers = host_worker_limit(12);
    FloatArray contributions;
    if (spectrogram.time >= 128 && max_workers >= 2) {
        try {
            contributions.resize(std::size_t{std::min(block_frames, spectrogram.time)} * size);
        } catch (const std::bad_alloc&) {
            // The serial transform needs only one frame of scratch.
        }
    }
    if (contributions.empty()) {
        std::array<float, size> contribution;
        for (std::uint32_t frame = 0; frame < spectrogram.time; ++frame) {
            inverse_frame(frame, contribution);
            overlap_add(frame, contribution);
        }
    } else {
        // Frames have independent inverse transforms. Keep a bounded group of
        // results and retain original frame order for every overlap-add sum.
        const auto frame_data = [&](std::uint32_t offset) {
            return std::span(contributions).subspan(std::size_t{offset} * size, size);
        };
        for (std::uint32_t first = 0; first < spectrogram.time; first += block_frames) {
            const auto frames = std::min(block_frames, spectrogram.time - first);
            const auto calculate = [&](std::uint32_t begin, std::uint32_t end) {
                for (auto offset = begin; offset < end; ++offset) inverse_frame(first + offset, frame_data(offset));
            };
            const auto workers = std::max(1u, std::min(max_workers, frames / 32));
            parallel_ranges<12>(frames, workers, calculate);
            for (std::uint32_t offset = 0; offset < frames; ++offset) overlap_add(first + offset, frame_data(offset));
        }
    }
    if (samples + size / 2 > padded - size / 2)
        throw std::runtime_error("Vocoder output shorter than expected");
    constexpr std::size_t crop = size / 2;
    constexpr std::size_t max_output_workers = 12;
    const auto workers = std::min<std::size_t>(host_worker_limit(max_output_workers), samples / 32768);
    const auto normalize = [&](float value, std::size_t i) {
        const auto at = i + crop;
        const auto frame = at / hop;
        const auto block = frame < spectrogram.time ? std::min<std::size_t>(frame, overlap_frames - 1)
                                                     : window_count + (frame - spectrogram.time);
        return std::tanh(value / overlap[block * hop + at % hop]);
    };
    // Preserve the original partitions and bound the spare capacity retained
    // by the returned PCM. Forward writes leave later source samples untouched.
    if (workers >= 2 && audio.capacity() - samples <= 2 * size) {
        const auto slice_size = samples / workers;
        std::array<std::array<float, crop>, max_output_workers - 1> halos;
        for (std::size_t i = 1; i < workers; ++i) {
            std::memcpy(halos[i - 1].data(), audio.data() + i * slice_size, crop * sizeof(float));
        }
        parallel_ranges<max_output_workers>(workers, workers, [&](std::size_t first, std::size_t last) {
            for (auto slice = first; slice < last; ++slice) {
                const auto begin = slice * slice_size;
                const bool final = slice + 1 == workers;
                const auto end = final ? samples : begin + slice_size;
                const auto own_end = final ? end : end - crop;
                for (auto i = begin; i < own_end; ++i) audio[i] = normalize(audio[i + crop], i);
                // The next slice may already have overwritten these samples.
                for (auto i = own_end; i < end; ++i) audio[i] = normalize(halos[slice][i - own_end], i);
            }
        });
        audio.resize(samples);
        return audio;
    }
    FloatArray result(samples);
    parallel_ranges<max_output_workers>(samples, workers, [&](std::size_t begin, std::size_t end) {
        for (auto i = begin; i < end; ++i) result[i] = normalize(audio[i + crop], i);
    });
    return result;
}

}  // namespace

struct AudioDecoder::Impl {
    TensorStore codec;
    TensorStore vocoder;
    Gpu& gpu;
    std::uint32_t current_vocoder_rows = 0;

    GpuBuffer rounded_gelu_table;

    // Each entry belongs to this decoder’s immutable codec weights.
    std::array<std::optional<bool>, 2> later_codec_weight_validity;

    const GpuBuffer& gelu_table() {
        if (!rounded_gelu_table) {
            // The codec rounds the dense result to binary16 before GELU, then
            // rounds again. All possible activation results fit in this table.
            FloatArray table(1u << 16);
            for (std::size_t i = 0; i < table.size(); ++i) {
                table[i] = as_half(gelu(fp16_to_float(static_cast<std::uint16_t>(i))));
            }
            rounded_gelu_table = gpu.upload(std::as_bytes(std::span(table)));
        }
        return rounded_gelu_table;
    }

    Impl(const std::filesystem::path& asset_dir, Gpu& gpu)
        : codec(asset_dir / "codec"), vocoder(asset_dir / "vocoder"), gpu(gpu) {}

    void prewarm_codec_projection() {
        constexpr auto final_projection = "decoder.4.input_proj.weight";
        constexpr std::size_t device_reserve = 128u << 20;
        if (!gpu.supports_packed_matrix_tiles() || !codec.contains(final_projection)) {
            return;
        }
        static_assert(AudioDecoder::projection_warmup_frames * 4 == Gpu::tiled_projection_min_batch);
        const auto shader = gpu.prefill_projection_shader(codec.at(final_projection), Gpu::tiled_projection_min_batch);
        if (shader != "matmul_nvidia_f16.comp" || gpu.device_local_headroom() < device_reserve) return;
        constexpr auto word = sizeof(std::uint32_t);
        const std::array request{PipelineRequest{shader, 4, 4 * word}};
        try {
            if (!gpu.prepare_cached_pipelines(request)) {
                gpu.start_pipeline_prewarm(request, PipelinePrewarmUse::CodecProjection);
            }
        } catch (const GpuResourceUnavailable&) {
        } catch (const GpuAllocationLimit&) {
        } catch (const std::bad_alloc&) {
        }
    }

    template<class Record>
    void submit_recording(Record record) {
        try {
            record();
            gpu.submit();
        } catch (...) {
            gpu.cancel();
            throw;
        }
    }

    template<class Record>
    void dispatch_and_wait(Record record) {
        gpu.begin();
        submit_recording(std::move(record));
    }

    FloatArray linear(const TensorStore& bank, const std::string& prefix, std::span<const float> input,
                      std::uint32_t rows, bool half = false, bool explicit_qkv = false) {
        const auto& weights = bank.at(prefix + (explicit_qkv ? "_weight" : ".weight"));
        const auto bias_name = prefix + (explicit_qkv ? "_bias" : ".bias");
        auto result = gpu.project(weights, input, rows);
        if (bank.contains(bias_name)) {
            auto bias = tensor_values(bank.at(bias_name));
            if (bias.empty()) throw std::invalid_argument("Empty audio projection bias");
            for (std::size_t row = 0; row < result.size(); row += bias.size()) {
                const auto count = std::min(bias.size(), result.size() - row);
                for (std::size_t c = 0; c < count; ++c) result[row + c] += bias[c];
            }
        }
        if (half) half_in_place(result);
        return result;
    }

    void normalize_into(const TensorStore& bank, const std::string& prefix, std::span<const float> input,
                        FloatArray& result, bool half = false) {
        auto weight = tensor_values(bank.at(prefix + ".weight"));
        auto bias = tensor_values(bank.at(prefix + ".bias"));
        auto width = weight.size();
        if (width == 0 || bias.size() != width || input.size() % width != 0) {
            throw std::invalid_argument("Invalid audio normalization shape");
        }
        // A complete aliased input already has the requested size. Every worker
        // finishes its row statistics before replacing values in that row.
        result.resize(input.size());
        const auto workers = std::min<std::size_t>(host_worker_limit(), input.size() / 65536);
        parallel_ranges(input.size() / width, workers, [&](std::size_t first, std::size_t end) {
            for (std::size_t offset = first * width; offset < end * width; offset += width) {
                const auto row = input.subspan(offset, width);
                float mean = std::accumulate(row.begin(), row.end(), 0.0f) / width;
                float var = 0.0f;
                for (auto value : row) { auto delta = value - mean; var += delta * delta; }
                auto inverse = 1.0f / std::sqrt(var / width + 1e-5f);
                for (std::size_t i = 0; i < width; ++i) {
                    auto value = (row[i] - mean) * inverse * weight[i] + bias[i];
                    result[offset + i] = half ? as_half(value) : value;
                }
            }
        });
    }

    FloatArray norm(const TensorStore& bank, const std::string& prefix, std::span<const float> input, bool half = false) {
        FloatArray result;
        normalize_into(bank, prefix, input, result, half);
        return result;
    }

    FloatArray codec_attention(FloatArray&& qkv, std::uint32_t frames, std::uint32_t width, std::uint32_t heads,
                               std::uint32_t context, std::span<const float> sin, std::span<const float> cos) {
        constexpr std::uint32_t head_width = 64;
        for (std::uint32_t t = 0; t < frames; ++t) {
            for (std::uint32_t s = 0; s < 2; ++s) {
                auto* row = qkv.data() + (std::size_t{t} * 3 + s) * width;
                for (std::uint32_t head = 0; head < heads; ++head) {
                    auto* p = row + head * head_width;
                    for (std::uint32_t j = 0; j < head_width; j += 2) {
                        auto at = std::size_t{t} * (head_width / 2) + j / 2;
                        auto r = p[j] * cos[at] - p[j + 1] * sin[at];
                        auto i = p[j] * sin[at] + p[j + 1] * cos[at];
                        p[j] = as_half(r);
                        p[j + 1] = as_half(i);
                    }
                }
            }
        }
        FloatArray out(std::size_t{frames} * width);
        auto input = gpu.upload(std::as_bytes(std::span(qkv)));
        auto output = gpu.allocate(out.size() * sizeof(float), true);
        const std::array buffers{input, output};
        const std::array<std::uint32_t, 4> push{frames, width, heads, context};
        dispatch_and_wait([&] {
            gpu.dispatch("audio_attention.comp", buffers, std::as_bytes(std::span(push)), heads, frames);
        });
        gpu.read(output, std::as_writable_bytes(std::span(out)));
        half_in_place(out);
        return out;
    }

    Signal codec_transformer(Signal&& x, std::uint32_t stage, std::uint32_t layers,
                             std::uint32_t width, std::uint32_t heads, std::uint32_t context) {
        const auto base = "decoder." + std::to_string(stage);
        const auto frames = x.time;
        x.data = linear(codec, base + ".input_proj", x.data, frames, true);
        x.channels = width;
        static const std::array<float, 32> freq = [] {
            std::array<float, 32> f{};
            for (std::uint32_t d = 0; d < 32; ++d) {
                f[d] = std::exp(-std::log(10000.0f) * d * 2.0f / 64.0f);
            }
            return f;
        }();
        FloatArray sin(std::size_t{frames} * 32), cos(sin.size());
        for (std::uint32_t d = 0; d < 32; ++d) {
            const float fd = freq[d];
            for (std::uint32_t t = 0; t < frames; ++t) {
                sin[std::size_t{t} * 32 + d] = std::sin(fd * t);
                cos[std::size_t{t} * 32 + d] = std::cos(fd * t);
            }
        }
        if (reference_separate_mul_add) {
            try {
                auto* native_weights = stage == 2 || stage == 4 ? &later_codec_weight_validity[stage / 2 - 1] : nullptr;
                if (run_codec_stage(gpu, codec, base, {frames, layers, width, heads, context},
                                    x.data, sin, cos, gelu_table(), native_weights)) {
                    return x;
                }
            } catch (const GpuOutOfMemory&) {
                // All intermediate buffers are scoped to run_codec_stage.
                // Retry with the original layer-by-layer host working set.
            } catch (const std::bad_alloc&) {
                // Working-set availability may have changed since model load.
            }
        }
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            const auto prefix = base + ".transformer.layers." + std::to_string(layer);
            auto n = norm(codec, prefix + ".norm1", x.data, true);
            auto qkv = linear(codec, prefix + ".self_attn.in_projs.0", n, frames, true);
            auto ctx = codec_attention(std::move(qkv), frames, width, heads, context, sin, cos);
            auto update = linear(codec, prefix + ".self_attn.out_projs.0", ctx, frames, true);
            add_scaled(x.data, update, tensor_values(codec.at(prefix + ".layer_scale_1.scale")), true);
            auto n2 = norm(codec, prefix + ".norm2", x.data, true);
            auto hidden = linear(codec, prefix + ".linear1", n2, frames, true);
            activate(hidden, gelu);
            half_in_place(hidden);
            update = linear(codec, prefix + ".linear2", hidden, frames, true);
            add_scaled(x.data, update, tensor_values(codec.at(prefix + ".layer_scale_2.scale")), true);
        }
        return x;
    }

    static void patch_upsample(Signal& x) {
        // The patch transform maps channel j*2+r at t onto channel j at 2*t+r.
        FloatArray rearranged(x.data.size());
        auto half_channels = x.channels / 2;
        for (std::uint32_t t = 0; t < x.time; ++t) {
            auto offset = std::size_t{t} * x.channels;
            for (std::uint32_t j = 0; j < half_channels; ++j) {
                rearranged[offset + j] = x.data[offset + 2 * j];
                rearranged[offset + half_channels + j] = x.data[offset + 2 * j + 1];
            }
        }
        x.data = std::move(rearranged);
        x.channels = half_channels;
        x.time *= 2;
    }

    FloatArray features(std::span<const std::int32_t> codes, std::uint32_t frames, std::uint32_t codebooks) {
        constexpr std::uint32_t rvq_dim = 512;
        constexpr std::size_t row_bytes = rvq_dim * sizeof(std::uint16_t);
        constexpr std::size_t entries_per_table = 1024;
        const bool bulk_half = fp16_bulk_available() && frontend_float32_environment();
        std::array<float, rvq_dim> row_sum;
        FloatArray emb(std::size_t{frames} * rvq_dim, 0.0f);
        for (std::uint32_t k = 0; k < codebooks; ++k) {
            auto name = "quantizer.quantizers." + std::to_string(k) + ".projected";
            const auto& projected = codec.at(name);
            const bool use_bulk = bulk_half && projected.dtype == DType::F16 &&
                                  projected.data.size() == entries_per_table * row_bytes;
            for (std::uint32_t t = 0; t < frames; ++t) {
                auto code = codes[std::size_t{t} * codebooks + k];
                if (code < 0 || code >= 1024) throw std::runtime_error("Invalid MOSS audio code");
                if (use_bulk) {
                    const auto packed = projected.data.subspan(static_cast<std::size_t>(code) * row_bytes, row_bytes);
                    const auto sum = std::span(emb).subspan(std::size_t{t} * rvq_dim, rvq_dim);
                    if (try_accumulate_fp16_row(packed, sum, row_sum)) continue;
                }
                for (std::uint32_t c = 0; c < rvq_dim; ++c) {
                    float& dest = emb[std::size_t{t} * rvq_dim + c];
                    dest = as_half(dest + tensor_value(projected, static_cast<std::size_t>(code) * rvq_dim + c));
                }
            }
        }
        const bool profile = std::getenv("MOSS_PROFILE") != nullptr;
        using PClock = std::chrono::steady_clock;
        const auto pnow = [&] { return profile ? PClock::now() : PClock::time_point{}; };
        const auto pms = [](PClock::time_point a, PClock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto t0 = pnow();
        Signal x{frames, 1, 768, linear(codec, "quantizer.output_proj", emb, frames, true)};
        const auto t1 = pnow();
        x = codec_transformer(std::move(x), 0, 32, 1280, 20, 125);
        const auto t2 = pnow();
        patch_upsample(x);
        x = codec_transformer(std::move(x), 2, 12, 768, 12, 250);
        const auto t3 = pnow();
        patch_upsample(x);
        x = codec_transformer(std::move(x), 4, 12, 768, 12, 500);
        const auto t4 = pnow();
        if (profile) {
            std::cerr << "[PROFILE:codec] frames=" << frames
                      << " qproj=" << pms(t0, t1) << "ms"
                      << " d0=" << pms(t1, t2) << "ms"
                      << " d2=" << pms(t2, t3) << "ms"
                      << " d4=" << pms(t3, t4) << "ms\n";
        }
        return std::move(x.data);
    }

    void record_conv(const std::array<GpuBuffer, 4>& buffers, const ConvParameters& p,
                     bool resident_spectral = false) {
        if (!p.transpose && !p.depthwise && p.kernel_x == 1 && p.kernel_y == 1 &&
            p.stride_x == 1 && p.stride_y == 1 && !p.pad_x && !p.pad_y) {
            const std::array push{static_cast<std::uint32_t>(p.output_height * p.output_width),
                                  static_cast<std::uint32_t>(p.input_channels),
                                  static_cast<std::uint32_t>(p.output_channels),
                                  static_cast<std::uint32_t>(p.activation)};
            const bool cpu_tile = gpu.is_cpu() && push[0] >= 512 &&
                                  p.input_channels % 16 == 0 && p.output_channels % 32 == 0;
            const bool spectral_projection = (p.input_channels == 128 && p.output_channels == 512) ||
                                             (p.input_channels == 512 && p.output_channels == 128);
            if (cpu_tile && spectral_projection && push[0] >= 16384 &&
                ceil_div(push[0], 32) <= 65535 && gpu.supports_compute_group(16, 4)) {
                gpu.dispatch("audio_spectral_pointwise_cpu.comp", buffers, std::as_bytes(std::span(push)),
                             ceil_div(push[2], 64), ceil_div(push[0], 32));
                return;
            }
            gpu.dispatch(cpu_tile ? "audio_pointwise_cpu.comp" : "audio_pointwise.comp",
                         buffers, std::as_bytes(std::span(push)),
                         ceil_div(push[2], cpu_tile ? 32 : 16), ceil_div(push[0], 16));
            return;
        }
        const auto phase_x = p.transpose ? static_cast<std::uint32_t>(p.stride_x) : 1u;
        const auto phase_y = p.transpose ? static_cast<std::uint32_t>(p.stride_y) : 1u;
        const auto sites = ceil_div(p.output_width, phase_x) * ceil_div(p.output_height, phase_y);
        // The residual and spectral variants have full 32-channel output tiles.
        const bool residual_shape =
            !p.transpose && !p.activation && p.input_width == 1 && p.output_width == 1 &&
            p.input_channels == 256 && p.output_channels == 256 && p.kernel_x == 1 &&
            p.stride_y == 1 && p.stride_x == 1 && (p.kernel_y == 3 || p.kernel_y == 7 || p.kernel_y == 11);
        const bool spectral_shape =
            p.input_channels == 128 && p.dilation_y == 1 &&
            ((p.output_channels == 128 && !p.transpose && p.kernel_x == 3 && p.kernel_y == 3) ||
             (p.transpose && p.stride_x == 2 &&
              ((p.output_channels == 64 && p.stride_y == 1) || (p.output_channels == 128 && p.stride_y == 4))));
        if (gpu.is_cpu() && !p.depthwise && p.dilation_x == 1 && (residual_shape || spectral_shape) &&
            gpu.supports_compute_group(8, 4)) {
            gpu.dispatch("audio_spatial_cpu.comp", buffers, std::as_bytes(std::span(&p, 1)),
                         ceil_div(sites, 16), p.output_channels / 32, phase_x * phase_y);
            return;
        }
        if (p.depthwise && !p.transpose && !p.activation && p.kernel_y == 5 && p.kernel_x == 5 &&
            p.stride_y == 1 && p.stride_x == 1 && p.pad_y == 2 && p.pad_x == 2 &&
            p.dilation_y == 1 && p.dilation_x == 1 && p.input_width == p.output_width &&
            p.input_channels == p.output_channels && p.input_channels % 4 == 0 &&
            sites >= 512 && ceil_div(sites, 8) <= 65535 && gpu.is_cpu()) {
            const std::array push{p.input_first_y, p.input_height, p.input_width, p.input_channels,
                                  p.output_first_y, p.output_height, p.output_width};
            gpu.dispatch("audio_depthwise5_cpu.comp", buffers, std::as_bytes(std::span(push)),
                         ceil_div(sites, 8), ceil_div(p.output_channels, 32));
            return;
        }
        // The final frequency upsample has only two outputs. A CPU invocation
        // can accumulate both using each input value, in the original tap order.
        if (gpu.is_cpu() && p.transpose && !p.depthwise && p.output_channels == 2 &&
            p.input_channels % 16 == 0 && p.dilation_x == 1 && p.dilation_y == 1) {
            gpu.dispatch("audio_frequency_cpu.comp", buffers, std::as_bytes(std::span(&p, 1)),
                         ceil_div(sites, 64), 1, phase_x * phase_y);
            return;
        }
        const auto push = std::as_bytes(std::span(&p, 1));
        const auto x = ceil_div(sites, 16);
        const auto y = ceil_div(p.output_channels, 16);
        const auto z = phase_x * phase_y;
        const bool full_group = gpu.supports_compute_group(16, 16);
        if (full_group && resident_spectral && !p.depthwise && p.input_channels % 4 == 0 &&
            !buffers.back().host_visible() && gpu.supports_packed_matrix_tiles()) {
            gpu.dispatch_resident_audio_convolution(buffers, push, x, y, z, current_vocoder_rows);
        } else {
            gpu.dispatch(full_group ? "audio_conv.comp" : "audio_conv_128.comp", buffers, push, x, y, z);
        }
    }

    void require_conv(const Tensor& weight, const Tensor& bias, std::uint32_t input_channels,
                      SpatialPair dilation, bool transpose, bool depthwise, const std::string& name) {
        if (weight.dtype != DType::F32 || weight.shape.size() != 4 || bias.dtype != DType::F32 ||
            weight.shape[3] != (depthwise ? 1 : input_channels) || (depthwise && weight.shape[0] != input_channels) ||
            bias.shape != std::vector<std::uint32_t>{weight.shape[0]} ||
            (transpose && (dilation.y != 1 || dilation.x != 1 || depthwise))) {
            throw std::runtime_error("Unsupported vocoder convolution tensor: " + name);
        }
    }

    Signal conv(const Signal& x, const std::string& name,
                SpatialPair padding = {0, 0}, SpatialPair stride = {1, 1}, SpatialPair dilation = {1, 1},
                bool transpose = false, bool depthwise = false, bool use_gelu = false) {
        const auto& weight = vocoder.at(name + ".weight");
        const auto& bias = vocoder.at(name + ".bias");
        require_conv(weight, bias, x.channels, dilation, transpose, depthwise, name);
        int ky = static_cast<int>(weight.shape[1]);
        int kx = static_cast<int>(weight.shape[2]);
        Signal out{convolution_length(x.time, ky, stride.y, padding.y, dilation.y, transpose),
                   convolution_length(x.freq, kx, stride.x, padding.x, dilation.x, transpose), weight.shape[0], {}};
        const auto in_row = std::size_t{x.freq} * x.channels;
        const auto out_row = std::size_t{out.freq} * out.channels;
        out.data.resize(std::size_t{out.time} * out_row);
        auto weight_buffer = gpu.resident(weight);
        auto bias_buffer = gpu.resident(bias);
        constexpr std::size_t maximum_slice_bytes = 48 * 1024 * 1024;
        const auto max_buffer_floats = std::min(maximum_slice_bytes, gpu.max_storage_bytes()) / sizeof(float);
        auto max_out_rows = max_buffer_floats / out_row;
        max_out_rows = std::min<std::size_t>(max_out_rows, (65535 * 16) / out.freq);
        const auto max_in_rows = static_cast<int>(max_buffer_floats / in_row);
        const auto kernel_span = (ky - 1) * dilation.y + 1;
        if (max_in_rows <= kernel_span) throw std::runtime_error("Vocoder convolution cannot fit an input tile");
        auto input_limited = transpose ? static_cast<std::size_t>(max_in_rows - kernel_span) * stride.y
                                       : static_cast<std::size_t>((max_in_rows - kernel_span) / stride.y + 1);
        max_out_rows = std::min(max_out_rows, input_limited);
        if (!max_out_rows) throw std::runtime_error("Vocoder convolution cannot fit a row in a Vulkan buffer");
        for (std::uint32_t row = 0; row < out.time;) {
            const auto last = std::min<std::size_t>(out.time, row + max_out_rows);
            const auto height = static_cast<int>(last - row);
            const auto start = static_cast<int>(row);
            const auto stop = static_cast<int>(last) - 1;
            const auto input_start = std::clamp(transpose ? (start + padding.y - kernel_span + 1) / stride.y
                                                          : start * stride.y - padding.y,
                                                0, static_cast<int>(x.time) - 1);
            const auto input_stop = std::clamp(transpose ? (stop + padding.y) / stride.y
                                                         : stop * stride.y - padding.y + kernel_span - 1,
                                               input_start, static_cast<int>(x.time) - 1);
            const auto input_slice = std::span(x.data).subspan(in_row * input_start, in_row * (input_stop - input_start + 1));
            auto output_slice = std::span(out.data).subspan(out_row * row, out_row * height);
            auto input_buffer = gpu.upload(std::as_bytes(input_slice));
            auto output_buffer = gpu.allocate(output_slice.size_bytes(), true);
            const std::array buffers{input_buffer, weight_buffer, bias_buffer, output_buffer};
            const ConvParameters push{input_start, input_stop - input_start + 1, static_cast<int>(x.freq),
                                      static_cast<int>(x.channels), start, height, static_cast<int>(out.freq),
                                      static_cast<int>(out.channels), ky, kx, stride.y, stride.x, padding.y, padding.x,
                                      dilation.y, dilation.x, transpose, depthwise, use_gelu};
            dispatch_and_wait([&] { record_conv(buffers, push); });
            gpu.read(output_buffer, std::as_writable_bytes(output_slice));
            row = static_cast<std::uint32_t>(last);
        }
        return out;
    }

    struct ConvKernel {
        GpuBuffer weight;
        GpuBuffer bias;
        std::uint32_t channels;
        int ky;
        int kx;
    };

    ConvKernel prepare_conv(const std::string& name, std::uint32_t channels,
                            bool transpose, bool depthwise) {
        const auto& weight = vocoder.at(name + ".weight");
        const auto& bias = vocoder.at(name + ".bias");
        require_conv(weight, bias, channels, {1, 1}, transpose, depthwise, name);
        return {gpu.resident(weight), gpu.resident(bias), weight.shape[0],
                static_cast<int>(weight.shape[1]), static_cast<int>(weight.shape[2])};
    }

    void record_device_conv(const DeviceSignal& in, const DeviceSignal& out, const ConvKernel& kernel,
                            SpatialPair pad = {0, 0}, SpatialPair stride = {1, 1},
                            bool transpose = false, bool depthwise = false, bool use_gelu = false,
                            bool resident_spectral = false) {
        const std::array buffers{in.buffer, kernel.weight, kernel.bias, out.buffer};
        const ConvParameters push{0, static_cast<int>(in.time), static_cast<int>(in.freq), static_cast<int>(in.channels),
                                  0, static_cast<int>(out.time), static_cast<int>(out.freq), static_cast<int>(out.channels),
                                  kernel.ky, kernel.kx, stride.y, stride.x, pad.y, pad.x,
                                  1, 1, transpose, depthwise, use_gelu};
        record_conv(buffers, push, resident_spectral);
    }

    DeviceSignal conv_device(const DeviceSignal& in, const std::string& name,
                             SpatialPair pad = {0, 0}, SpatialPair stride = {1, 1},
                             bool transpose = false, bool depthwise = false, bool use_gelu = false,
                             bool host_output = false, bool resident_spectral = false) {
        const auto kernel = prepare_conv(name, in.channels, transpose, depthwise);
        DeviceSignal out{convolution_length(in.time, kernel.ky, stride.y, pad.y, 1, transpose),
                         convolution_length(in.freq, kernel.kx, stride.x, pad.x, 1, transpose),
                         kernel.channels, {}};
        out.buffer = gpu.allocate(out.elements() * sizeof(float), host_output);
        dispatch_and_wait([&] {
            record_device_conv(in, out, kernel, pad, stride, transpose, depthwise, use_gelu, resident_spectral);
        });
        return out;
    }

    void record_affine(const DeviceSignal& update, const DeviceSignal& residual,
                       const GpuBuffer& scale, const GpuBuffer& bias, bool add_bias, bool scalar_order = false) {
        const auto groups = ceil_div(static_cast<std::uint32_t>(update.elements()), 128);
        const auto groups_x = std::min(groups, 32768u);
        const std::array push{static_cast<std::uint32_t>(update.elements()), update.channels, groups_x, add_bias ? 1u : 0u};
        const std::array buffers{update.buffer, residual.buffer, scale, bias, residual.buffer};
        gpu.dispatch(scalar_order ? "audio_compat_affine.comp" : "audio_affine.comp", buffers,
                     std::as_bytes(std::span(push)), groups_x, ceil_div(groups, groups_x));
    }

    struct SpectralBlock {
        ConvKernel depthwise;
        ConvKernel expand;
        ConvKernel reduce;
        GpuBuffer norm_weight;
        GpuBuffer norm_bias;
        GpuBuffer response_gamma;
        GpuBuffer response_beta;
        GpuBuffer layer_scale;
    };

    void record_scalar_response_sum(const DeviceSignal& expanded, const GpuBuffer& sums, bool reset,
                                    bool resident_tiles = false) {
        const std::array buffers{expanded.buffer, sums};
        constexpr std::uint32_t tile_rows = 16384;
        constexpr std::uint32_t prefetch_channels = 4;
        const bool can_prefetch = !gpu.is_cpu() && expanded.channels % prefetch_channels == 0;
        const auto* shader = resident_tiles && can_prefetch && expanded.channels == 512
            ? "audio_compat_grn_sum_vec.comp" : "audio_compat_grn_sum.comp";
        for (std::uint32_t first = 0; first < expanded.rows(); first += tile_rows) {
            const auto last = std::min(first + tile_rows, expanded.rows());
            const bool prefetch = can_prefetch && last - first >= 128;
            const std::array push{expanded.channels, first, last, reset && first == 0 ? 1u : 0u,
                                  prefetch ? 1u : 0u};
            gpu.dispatch(shader, buffers, std::as_bytes(std::span(push)),
                         ceil_div(expanded.channels, prefetch ? prefetch_channels : 64u));
        }
    }

    void record_scalar_response_scale(std::uint32_t channels, const SpectralBlock& block,
                                      const GpuBuffer& sums, const GpuBuffer& scale) {
        const std::array buffers{sums, block.response_gamma, scale};
        const std::array push{channels};
        gpu.dispatch("audio_compat_grn_scale.comp", buffers, std::as_bytes(std::span(push)), 1);
    }

    std::vector<SpectralBlock> prepare_spectral_blocks(std::uint32_t channels, bool batch_weights = false) {
        std::vector<SpectralBlock> blocks;
        constexpr std::uint32_t expanded_channels = 512;
        const auto load = [&] {
            for (auto stack : {"vocoder.time_refine_2d.blocks.", "vocoder.blocks_2d.blocks."}) {
                for (int layer = 0; layer < 4; ++layer) {
                    const auto prefix = stack + std::to_string(layer);
                    auto depthwise = prepare_conv(prefix + ".dwconv", channels, false, true);
                    auto expand = prepare_conv(prefix + ".pwconv1", channels, false, false);
                    auto reduce = prepare_conv(prefix + ".pwconv2", expanded_channels, false, false);
                    if (depthwise.channels != channels || depthwise.ky != 5 || depthwise.kx != 5 ||
                        expand.channels != expanded_channels || expand.ky != 1 || expand.kx != 1 ||
                        reduce.channels != channels || reduce.ky != 1 || reduce.kx != 1) {
                        throw std::runtime_error("Unsupported spectral ConvNeXt shape: " + prefix);
                    }
                    blocks.push_back({std::move(depthwise), std::move(expand), std::move(reduce),
                                      gpu.resident(vocoder.at(prefix + ".norm.norm.weight")),
                                      gpu.resident(vocoder.at(prefix + ".norm.norm.bias")),
                                      gpu.resident(vocoder.at(prefix + ".grn.gamma")),
                                      gpu.resident(vocoder.at(prefix + ".grn.beta")),
                                      gpu.resident(vocoder.at(prefix + ".layer_scale"))});
                }
            }
        };
        if (batch_weights && !gpu.is_cpu()) {
            try {
                if (gpu.upload_batch_existing_staging(load)) return blocks;
            } catch (const GpuResourceUnavailable&) {
                blocks.clear();
            } catch (const GpuAllocationLimit&) {
                blocks.clear();
            } catch (const std::bad_alloc&) {
                blocks.clear();
            }
        }
        load();
        return blocks;
    }

    void record_spectral_projection(const DeviceSignal& input, const DeviceSignal& output, const ConvKernel& kernel,
                                    bool use_gelu, bool large_spectrum) {
        constexpr std::uint32_t tile = 32;
        const auto groups = ceil_div(input.rows(), tile);
        const bool model_projection = (input.channels == 128 && output.channels == 512) ||
                                      (input.channels == 512 && output.channels == 128);
        if (large_spectrum && model_projection && groups <= 65535 && !gpu.is_cpu() &&
            gpu.supports_compute_group(8, 8) && input.buffer.size() <= gpu.max_storage_bytes() &&
            output.buffer.size() <= gpu.max_storage_bytes()) {
            const std::array buffers{input.buffer, kernel.weight, kernel.bias, output.buffer};
            const std::array push{input.rows(), input.channels, output.channels, use_gelu ? 1u : 0u};
            gpu.dispatch("audio_spectral_pointwise.comp", buffers, std::as_bytes(std::span(push)),
                         ceil_div(output.channels, tile), groups);
            return;
        }
        record_device_conv(input, output, kernel, {0, 0}, {1, 1}, false, false, use_gelu);
    }

    bool try_record_spectral_dispatch(std::string_view shader, std::span<const GpuBuffer> buffers,
                                      std::span<const std::byte> push, std::uint32_t x, std::uint32_t y,
                                      std::uint32_t z = 1) {
        // Dispatch completes fallible setup before recording the shader command.
        // Submit stays outside this retry so in-place outputs are never replayed.
        try {
            gpu.dispatch(shader, buffers, push, x, y, z);
            return true;
        } catch (const GpuResourceUnavailable&) {
            return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    void record_spectral_depthwise(const DeviceSignal& input, std::uint32_t input_first,
                                   const DeviceSignal& output, std::uint32_t output_first,
                                   const ConvKernel& kernel, bool fast_tiled) {
        const std::array buffers{input.buffer, kernel.weight, kernel.bias, output.buffer};
        constexpr std::uint32_t tile_columns = 8;
        constexpr std::uint32_t tile_rows = 8;
        constexpr std::uint32_t tile_channels = 16;
        const auto groups_x = ceil_div(output.freq, tile_columns);
        const auto groups_y = ceil_div(output.time, tile_rows);
        if (fast_tiled && output.rows() >= 4096 && input.freq == output.freq &&
            input.channels == 128 && output.channels == 128 && kernel.ky == 5 && kernel.kx == 5 &&
            groups_x <= 65535 && groups_y <= 65535 && !gpu.is_cpu() &&
            gpu.supports_compute_group(tile_channels, tile_columns)) {
            const std::array push{input_first, input.time, input.freq, input.channels,
                                  output_first, output.time, output.freq};
            if (try_record_spectral_dispatch("audio_spectral_depthwise.comp", buffers, std::as_bytes(std::span(push)),
                                             groups_x, groups_y, output.channels / tile_channels)) return;
        }
        const ConvParameters shape{static_cast<int>(input_first), static_cast<int>(input.time),
                                   static_cast<int>(input.freq), static_cast<int>(input.channels),
                                   static_cast<int>(output_first), static_cast<int>(output.time),
                                   static_cast<int>(output.freq), static_cast<int>(output.channels),
                                   kernel.ky, kernel.kx, 1, 1, 2, 2, 1, 1, 0, 1, 0};
        record_conv(buffers, shape);
    }

    void record_spectral_norm(const DeviceSignal& x, const SpectralBlock& block, bool scalar_order) {
        const auto rows = x.rows();
        if (!scalar_order && !gpu.is_cpu() && x.channels == 128 && gpu.supports_packed_matrix_tiles() &&
            gpu.supports_compute_group(128)) {
            const auto groups = ceil_div(rows, 4u);
            const auto groups_x = std::min(groups, 32768u);
            const std::array norm_bufs{x.buffer, block.norm_weight, block.norm_bias};
            const std::array push{rows, x.channels, groups_x};
            if (try_record_spectral_dispatch("audio_norm_nvidia.comp", norm_bufs, std::as_bytes(std::span(push)),
                                             groups_x, ceil_div(groups, groups_x))) return;
        }
        const std::array buffers{x.buffer, block.norm_weight, block.norm_bias, x.buffer};
        if (scalar_order && rows >= 4096 && x.channels == 128 && !gpu.is_cpu() && gpu.supports_compute_group(128)) {
            const auto groups = ceil_div(rows, 16);
            const auto groups_x = std::min(groups, 32768u);
            const std::array push{rows, x.channels, groups_x};
            if (try_record_spectral_dispatch("audio_compat_norm_tiled.comp", buffers, std::as_bytes(std::span(push)),
                                             groups_x, ceil_div(groups, groups_x))) return;
        }
        const auto groups = scalar_order ? ceil_div(rows, 32) : rows;
        const auto groups_x = std::min(groups, 32768u);
        const std::array push{rows, x.channels, groups_x};
        gpu.dispatch(scalar_order ? "audio_compat_norm.comp" : "audio_norm.comp", buffers,
                     std::as_bytes(std::span(push)), groups_x, ceil_div(groups, groups_x));
    }

    void record_spectral_reduction(const DeviceSignal& expanded, const DeviceSignal& output,
                                   const SpectralBlock& block, const GpuBuffer& scale, bool scalar_order,
                                   bool fast_tiled = false) {
        constexpr std::uint32_t tile = 32;
        const auto groups = ceil_div(expanded.rows(), tile);
        if ((scalar_order || fast_tiled) && expanded.channels == 512 && output.channels == 128 && expanded.rows() >= 4096 &&
            expanded.rows() == output.rows() && groups <= 65535 && !gpu.is_cpu() &&
            gpu.supports_compute_group(8, 8) && gpu.supports_storage_bindings(6) &&
            expanded.buffer.size() <= gpu.max_storage_bytes() && output.buffer.size() <= gpu.max_storage_bytes()) {
            const std::array buffers{expanded.buffer, block.reduce.weight, block.reduce.bias, output.buffer,
                                     scale, block.response_beta};
            const std::array push{expanded.rows(), expanded.channels, output.channels, 0u};
            if (try_record_spectral_dispatch("audio_spectral_grn_reduce.comp", buffers, std::as_bytes(std::span(push)),
                                             ceil_div(output.channels, tile), groups)) return;
        }
        record_affine(expanded, expanded, scale, block.response_beta, true, scalar_order);
        record_spectral_projection(expanded, output, block.reduce, false, scalar_order || fast_tiled);
    }

    void device_spectral_blocks(const DeviceSignal& x, bool scalar_order) {
        constexpr std::uint32_t short_spectrum_sites = 65536;
        const auto blocks = prepare_spectral_blocks(x.channels, !scalar_order && x.rows() <= short_spectrum_sites);
        constexpr std::uint32_t expanded_channels = 512;
        const auto y = DeviceSignal{x.time, x.freq, x.channels, gpu.allocate(x.elements() * sizeof(float))};
        const auto expanded = DeviceSignal{x.time, x.freq, expanded_channels,
                                           gpu.allocate(std::size_t{x.rows()} * expanded_channels * sizeof(float))};
        const auto response_groups = ceil_div(x.rows(), 128);
        const auto partial = gpu.allocate(std::size_t{scalar_order ? 1u : response_groups} * expanded_channels * sizeof(float));
        const auto scale = gpu.allocate(expanded_channels * sizeof(float));
        const std::array partial_push{x.rows(), expanded_channels};
        const std::array scale_push{response_groups, expanded_channels};
        const auto* partial_shader = gpu.supports_compute_group(32, 8) ? "audio_grn_partial.comp"
                                                                       : "audio_grn_partial_128.comp";
        bool use_wide_scale = !scalar_order && !gpu.is_cpu() && expanded_channels == 512 &&
                              response_groups >= 512 && gpu.supports_compute_group(512) &&
                              gpu.supports_storage_bindings(3);
        const bool fast_tiled = !gpu.is_cpu() && x.rows() >= 4096;
        const bool fast_64 = !scalar_order && fast_tiled && gpu.supports_packed_matrix_tiles() &&
                             gpu.supports_compute_group(16, 8) && gpu.supports_storage_bindings(8) &&
                             x.channels == 128 && expanded_channels == 512 && ceil_div(x.rows(), 64u) <= 65535 &&
                             expanded.buffer.size() <= gpu.max_storage_bytes() && x.buffer.size() <= gpu.max_storage_bytes();
        dispatch_and_wait([&] {
            for (const auto& block : blocks) {
                record_spectral_depthwise(x, 0, y, 0, block.depthwise, scalar_order || fast_tiled);
                record_spectral_norm(y, block, scalar_order);
                if (fast_64) {
                    const std::array exp_bufs{y.buffer, block.expand.weight, block.expand.bias, expanded.buffer};
                    const std::array exp_push{y.rows(), y.channels, expanded.channels, 1u};
                    const bool expanded_ok =
                        (gpu.supports_coop_mat_f16() &&
                         try_record_spectral_dispatch("audio_spectral_pointwise_coop.comp", exp_bufs,
                                                      std::as_bytes(std::span(exp_push)),
                                                      expanded.channels / 64u, ceil_div(y.rows(), 64u))) ||
                        try_record_spectral_dispatch("audio_spectral_pointwise_64.comp", exp_bufs,
                                                     std::as_bytes(std::span(exp_push)),
                                                     expanded.channels / 64u, ceil_div(y.rows(), 64u));
                    if (!expanded_ok) {
                        record_spectral_projection(y, expanded, block.expand, true, true);
                    }
                } else {
                    record_spectral_projection(y, expanded, block.expand, true, scalar_order || fast_tiled);
                }
                if (scalar_order) {
                    record_scalar_response_sum(expanded, partial, true);
                    record_scalar_response_scale(expanded.channels, block, partial, scale);
                } else {
                    const std::array partial_buffers{expanded.buffer, partial};
                    gpu.dispatch(partial_shader, partial_buffers, std::as_bytes(std::span(partial_push)),
                                 ceil_div(expanded_channels, 32), response_groups);
                    const std::array scale_buffers{partial, block.response_gamma, scale};
                    const auto parameters = std::as_bytes(std::span(scale_push));
                    if (use_wide_scale) {
                        use_wide_scale = try_record_spectral_dispatch("audio_grn_scale_wide.comp", scale_buffers,
                                                                       parameters, 1, 1, 1);
                    }
                    if (!use_wide_scale) gpu.dispatch("audio_grn_scale.comp", scale_buffers, parameters, 1);
                }
                if (fast_64) {
                    const std::array res_bufs{expanded.buffer, block.reduce.weight, block.reduce.bias, y.buffer,
                                              scale, block.response_beta, block.layer_scale, x.buffer};
                    const std::array res_push{expanded.rows(), expanded.channels, x.channels, 0u};
                    if ((gpu.supports_coop_mat_f16() &&
                         try_record_spectral_dispatch("audio_spectral_grn_reduce_res_coop.comp", res_bufs,
                                                      std::as_bytes(std::span(res_push)),
                                                      x.channels / 64u, ceil_div(expanded.rows(), 64u))) ||
                        try_record_spectral_dispatch("audio_spectral_grn_reduce_64_res.comp", res_bufs,
                                                     std::as_bytes(std::span(res_push)),
                                                     x.channels / 64u, ceil_div(expanded.rows(), 64u))) {
                        continue;
                    }
                }
                if (!scalar_order && fast_tiled && x.channels == 128 && expanded.channels == 512 &&
                    ceil_div(expanded.rows(), 32u) <= 65535 && gpu.supports_packed_matrix_tiles() &&
                    gpu.supports_compute_group(8, 8) && gpu.supports_storage_bindings(8) &&
                    expanded.buffer.size() <= gpu.max_storage_bytes() && x.buffer.size() <= gpu.max_storage_bytes()) {
                    const std::array res_bufs{expanded.buffer, block.reduce.weight, block.reduce.bias, y.buffer,
                                              scale, block.response_beta, block.layer_scale, x.buffer};
                    const std::array res_push{expanded.rows(), expanded.channels, x.channels, 0u};
                    if (try_record_spectral_dispatch("audio_spectral_grn_reduce_vec_res.comp", res_bufs,
                                                     std::as_bytes(std::span(res_push)),
                                                     ceil_div(x.channels, 32u), ceil_div(expanded.rows(), 32u))) {
                        continue;
                    }
                }
                record_spectral_reduction(expanded, y, block, scale, scalar_order, fast_tiled);
                record_affine(y, x, block.layer_scale, block.layer_scale, false, scalar_order);
            }
        });
    }

    void record_spectral_tile(const DeviceSignal& input, std::uint32_t input_first,
                              std::uint32_t first, const DeviceSignal& base,
                              const DeviceSignal& expanded, const SpectralBlock& block) {
        record_spectral_depthwise(input, input_first, base, first, block.depthwise, true);
        record_spectral_norm(base, block, true);
        record_spectral_projection(base, expanded, block.expand, true, true);
    }

    void record_spectral_tile_residual(const DeviceSignal& base, const DeviceSignal& expanded,
                                       const SpectralBlock& block, const GpuBuffer& scale,
                                       const GpuBuffer& input, const GpuBuffer& output,
                                       std::uint32_t input_offset, std::uint32_t output_offset) {
        record_spectral_reduction(expanded, base, block, scale, true);
        const std::array residual{base.buffer, input, block.layer_scale, output};
        const auto count = static_cast<std::uint32_t>(base.elements());
        const std::array push{count, base.channels, input_offset, output_offset};
        gpu.dispatch("audio_compat_residual_tile.comp", residual, std::as_bytes(std::span(push)),
                     ceil_div(count, 128));
    }

    struct SpectralTileSource {
        GpuBuffer storage;

        GpuBuffer begin(Gpu& gpu, std::span<const std::byte> bytes) {
            if (storage) {
                try {
                    gpu.begin_with_storage_write(storage, bytes);
                    return storage;
                } catch (const GpuResourceUnavailable&) {
                    storage = {};
                } catch (const std::bad_alloc&) {
                    storage = {};
                }
            }
            auto uploaded = gpu.upload(bytes);
            gpu.begin();
            return uploaded;
        }
    };

    void tiled_spectral_blocks(Signal& x, std::uint32_t tile_rows, SpectralTileSource& tile_source) {
        constexpr std::uint32_t expanded_channels = 512;
        constexpr std::uint32_t halo = 2;
        if (tile_rows < halo) throw std::logic_error("Spectral tile is shorter than its depthwise halo");
        const auto blocks = prepare_spectral_blocks(x.channels);
        const auto tile_cells = std::size_t{tile_rows} * x.freq;
        const auto row_width = std::size_t{x.freq} * x.channels;
        const auto narrow = gpu.allocate(tile_cells * x.channels * sizeof(float));
        const auto wide = gpu.allocate(tile_cells * expanded_channels * sizeof(float));
        const auto output = gpu.allocate(tile_cells * x.channels * sizeof(float), true);
        const auto sums = gpu.allocate(expanded_channels * sizeof(float));
        const auto scale = gpu.allocate(expanded_channels * sizeof(float));
        FloatArray original_left_halo(halo * row_width);
        for (const auto& block : blocks) {
            const auto process_tile = [&](std::uint32_t first, bool accumulate) {
                const auto end = std::min(x.time, first + tile_rows);
                const auto source_first = first > halo ? first - halo : 0u;
                const auto source_end = std::min(x.time, end + halo);
                const auto source_rows = source_end - source_first;
                const auto rows = end - first;
                const auto source = std::span(x.data).subspan(source_first * row_width, source_rows * row_width);
                GpuBuffer input;
                if (accumulate || source_first == first) {
                    input = tile_source.begin(gpu, std::as_bytes(source));
                } else {
                    // Stage the original left halo, then restore finalized output.
                    const auto left = source.first((first - source_first) * row_width);
                    const auto exchange_halo = [&] {
                        std::swap_ranges(left.begin(), left.end(), original_left_halo.begin());
                    };
                    exchange_halo();
                    try {
                        input = tile_source.begin(gpu, std::as_bytes(source));
                    } catch (...) {
                        exchange_halo();
                        throw;
                    }
                    exchange_halo();
                }
                const DeviceSignal base{rows, x.freq, x.channels, narrow};
                const DeviceSignal expanded{rows, x.freq, expanded_channels, wide};
                submit_recording([&] {
                    if (!accumulate && end < x.time) {
                        // Only these original rows are needed by the following tile.
                        std::copy_n(x.data.data() + (end - halo) * row_width,
                                    original_left_halo.size(), original_left_halo.begin());
                    }
                    record_spectral_tile({source_rows, x.freq, x.channels, input}, source_first,
                                         first, base, expanded, block);
                    if (accumulate) {
                        record_scalar_response_sum(expanded, sums, first == 0);
                    } else {
                        const auto offset = static_cast<std::uint32_t>((first - source_first) * row_width);
                        record_spectral_tile_residual(base, expanded, block, scale, input, output, offset, 0);
                    }
                });
                if (!accumulate) {
                    auto destination = std::span(x.data).subspan(first * row_width, rows * row_width);
                    gpu.read(output, std::as_writable_bytes(destination));
                }
            };
            // Keep additions in exact source order. The second pass recomputes each tile
            // after the whole-layer response is known, so expanded activations never spill.
            for (std::uint32_t row = 0; row < x.time; row += tile_rows) process_tile(row, true);
            dispatch_and_wait([&] { record_scalar_response_scale(expanded_channels, block, sums, scale); });
            for (std::uint32_t row = 0; row < x.time; row += tile_rows) process_tile(row, false);
        }
    }

    struct SpectralSegment {
        std::uint32_t first, end, source_first, source_end;
        GpuBuffer current;
    };

    struct SegmentedSpectralSignal {
        std::uint32_t time, freq, channels;
        std::vector<SpectralSegment> segments;
    };

    template <class Input>
    Signal tiled_frequency_upsampling(const Input& input, std::uint32_t tile_rows,
                                      SpectralTileSource* tile_source = nullptr) {
        const auto up1 = prepare_conv("vocoder.freq_ups.0", input.channels, true, false);
        const auto up2 = prepare_conv("vocoder.freq_ups.1", up1.channels, true, false);
        if (up1.ky != 3 || up2.ky != 3) {
            if constexpr (std::is_same_v<Input, Signal>) {
                const auto middle = conv(input, "vocoder.freq_ups.0", {1, 1}, {1, 2}, {1, 1}, true, false, true);
                return conv(middle, "vocoder.freq_ups.1", {1, 1}, {1, 2}, {1, 1}, true);
            } else {
                throw std::logic_error("Tiled device frequency convolutions require a one-row halo");
            }
        }
        const auto middle_freq = convolution_length(input.freq, up1.kx, 2, 1, 1, true);
        const auto final_freq = convolution_length(middle_freq, up2.kx, 2, 1, 1, true);
        const auto input_row = std::size_t{input.freq} * input.channels;
        const auto final_row = std::size_t{final_freq} * up2.channels;
        const auto middle = gpu.allocate(std::size_t{tile_rows + 2} * middle_freq * up1.channels * sizeof(float));
        const auto result = gpu.allocate(tile_rows * final_row * sizeof(float), true);
        Signal out{input.time, final_freq, up2.channels, FloatArray(input.time * final_row)};
        const auto record_frequency = [&](const GpuBuffer& src, const GpuBuffer& dst, const ConvKernel& kernel,
                                          std::uint32_t first, std::uint32_t end, std::uint32_t freq,
                                          std::uint32_t channels, std::uint32_t target_first,
                                          std::uint32_t target_end, std::uint32_t target_freq, bool gelu) {
            const std::array buffers{src, kernel.weight, kernel.bias, dst};
            const ConvParameters p{static_cast<int>(first), static_cast<int>(end - first), static_cast<int>(freq),
                                   static_cast<int>(channels), static_cast<int>(target_first),
                                   static_cast<int>(target_end - target_first), static_cast<int>(target_freq),
                                   static_cast<int>(kernel.channels), kernel.ky, kernel.kx, 1, 2, 1, 1, 1, 1, 1, 0, gelu};
            record_conv(buffers, p, std::is_same_v<Input, DeviceSignal>);
        };
        for (std::uint32_t first = 0; first < input.time; first += tile_rows) {
            const auto end = std::min(input.time, first + tile_rows);
            const auto middle_first = first ? first - 1 : 0u;
            const auto middle_end = std::min(input.time, end + 1);
            auto source_first = middle_first ? middle_first - 1 : 0u;
            auto source_end = std::min(input.time, middle_end + 1);
            GpuBuffer uploaded;
            if constexpr (std::is_same_v<Input, DeviceSignal>) {
                source_first = 0;
                source_end = input.time;
                uploaded = input.buffer;
                gpu.begin();
            } else if constexpr (std::is_same_v<Input, SegmentedSpectralSignal>) {
                const auto& segment = input.segments[first / tile_rows];
                source_first = segment.source_first;
                source_end = segment.source_end;
                uploaded = segment.current;
                gpu.begin();
            } else {
                const auto source = std::span(input.data).subspan(source_first * input_row,
                                                                 (source_end - source_first) * input_row);
                if (tile_source) {
                    uploaded = tile_source->begin(gpu, std::as_bytes(source));
                } else {
                    uploaded = gpu.upload(std::as_bytes(source));
                    gpu.begin();
                }
            }
            submit_recording([&] {
                record_frequency(uploaded, middle, up1, source_first, source_end, input.freq, input.channels,
                                 middle_first, middle_end, middle_freq, true);
                record_frequency(middle, result, up2, middle_first, middle_end, middle_freq, up1.channels,
                                 first, end, final_freq, false);
            });
            auto destination = std::span(out.data).subspan(first * final_row, (end - first) * final_row);
            gpu.read(result, std::as_writable_bytes(destination));
        }
        return out;
    }

    Signal tiled_spectral_convnet(const Signal& unfolded, std::size_t budget) {
        // This working copy may be partially updated on failure. Keep unfolded
        // intact so the sliced implementation can start over if memory runs out.
        auto x = conv(unfolded, "vocoder.conv2d_in", {1, 1}, {1, 1}, {1, 1}, false, false, true);
        x = conv(x, "vocoder.time_up", {2, 1}, {4, 2}, {1, 1}, true, false, true);
        const auto tile_rows = static_cast<std::uint32_t>(budget / (std::size_t{x.freq} * 512 * sizeof(float)));
        SpectralTileSource tile_source;
        const auto source_bytes = std::size_t{std::min(x.time, tile_rows + 4)} * x.freq * x.channels * sizeof(float);
        if (source_bytes <= Gpu::storage_write_capacity && source_bytes <= gpu.max_storage_bytes()) {
            try {
                tile_source.storage = gpu.allocate(source_bytes);
            } catch (const GpuResourceUnavailable&) {
                // The original per-tile uploads still fit smaller input ranges.
            } catch (const std::bad_alloc&) {
            }
        }
        tiled_spectral_blocks(x, tile_rows, tile_source);
        return tiled_frequency_upsampling(x, tile_rows, &tile_source);
    }

    struct SegmentIngressWindow {
        std::uint32_t projection_first, projection_end, middle_first, middle_end;
    };

    static SegmentIngressWindow segment_ingress_window(const SpectralSegment& segment, std::uint32_t input_time) {
        constexpr int stride = 4, kernel = 8, padding = 2;
        const auto first = static_cast<int>(segment.source_first);
        const auto stop = static_cast<int>(segment.source_end - 1);
        // These are the same original-row bounds as the full transposed convolution.
        const auto middle_first = static_cast<std::uint32_t>(std::clamp((first + padding - kernel + 1) / stride,
                                                                       0, static_cast<int>(input_time) - 1));
        const auto middle_end = static_cast<std::uint32_t>(std::clamp((stop + padding) / stride,
                                                                    static_cast<int>(middle_first),
                                                                    static_cast<int>(input_time) - 1)) + 1;
        return {middle_first ? middle_first - 1 : 0u, std::min(middle_end + 1, input_time), middle_first, middle_end};
    }

    bool segmented_ingress_shape(const Signal& input) {
        if (gpu.is_cpu() || input.freq != 1 || input.channels != 256 || !gpu.supports_compute_group(8, 8)) return false;
        const auto matches = [&](std::string_view name, const std::array<std::uint32_t, 4>& expected) {
            const auto& shape = vocoder.at(name).shape;
            return std::equal(shape.begin(), shape.end(), expected.begin(), expected.end());
        };
        return matches("vocoder.proj_1d_to_2d.weight", {2688, 1, 1, 256}) &&
               matches("vocoder.conv2d_in.weight", {128, 3, 3, 128}) &&
               matches("vocoder.time_up.weight", {128, 8, 4, 128});
    }

    void populate_device_segments(const Signal& input, SegmentedSpectralSignal& device,
                                  std::span<const SegmentIngressWindow> windows,
                                  std::size_t projection_bytes, std::size_t middle_bytes) {
        constexpr std::uint32_t projected_frequencies = 21;
        constexpr std::uint32_t channels = 128;
        constexpr std::uint32_t projected_width = projected_frequencies * channels;
        constexpr std::size_t batch_segments = 16;
        const auto raw = gpu.upload(std::as_bytes(std::span(input.data)));
        const auto projected = gpu.allocate(projection_bytes);
        const auto middle = gpu.allocate(middle_bytes);
        const auto projection = prepare_conv("vocoder.proj_1d_to_2d", input.channels, false, false);
        const auto convolution = prepare_conv("vocoder.conv2d_in", channels, false, false);
        const auto upsample = prepare_conv("vocoder.time_up", channels, true, false);
        const std::array divide_channels{raw, projection.weight, projection.bias, projected};
        const std::array prepare_spectrum{projected, convolution.weight, convolution.bias, middle};
        for (std::size_t first = 0; first < device.segments.size(); first += batch_segments) {
            const auto end = std::min(device.segments.size(), first + batch_segments);
            for (std::size_t index = first; index < end; ++index) {
                auto& segment = device.segments[index];
                const auto count = std::size_t{segment.source_end - segment.source_first} * device.freq * device.channels;
                segment.current = gpu.allocate(count * sizeof(float));
            }
            dispatch_and_wait([&] {
                for (std::size_t index = first; index < end; ++index) {
                    const auto& segment = device.segments[index];
                    const auto& window = windows[index];
                    const auto projection_rows = window.projection_end - window.projection_first;
                    const auto middle_rows = window.middle_end - window.middle_first;
                    const auto output_rows = segment.source_end - segment.source_first;
                    const std::array push{projection_rows, input.channels, projected_width, window.projection_first};
                    gpu.dispatch("audio_spectral_ingress_rows.comp", divide_channels, std::as_bytes(std::span(push)),
                                 ceil_div(projected_width, 16), ceil_div(projection_rows, 16));
                    const ConvParameters conv_shape{static_cast<int>(window.projection_first), static_cast<int>(projection_rows),
                                                    projected_frequencies, channels, static_cast<int>(window.middle_first),
                                                    static_cast<int>(middle_rows), projected_frequencies, channels,
                                                    3, 3, 1, 1, 1, 1, 1, 1, 0, 0, 1};
                    record_conv(prepare_spectrum, conv_shape);
                    const std::array grow{middle, upsample.weight, upsample.bias, segment.current};
                    const ConvParameters up_shape{static_cast<int>(window.middle_first), static_cast<int>(middle_rows),
                                                  projected_frequencies, channels, static_cast<int>(segment.source_first),
                                                  static_cast<int>(output_rows), static_cast<int>(device.freq), channels,
                                                  8, 4, 4, 2, 2, 1, 1, 1, 1, 0, 1};
                    record_conv(grow, up_shape);
                }
            });
        }
    }

    enum class SegmentIngress { Host, Device };

    std::optional<Signal> segmented_spectral_convnet(const Signal& input, std::size_t budget,
                                                     std::size_t heap_margin, SegmentIngress ingress) {
        const bool stream = ingress == SegmentIngress::Device;
        constexpr std::uint32_t halo = 2;
        constexpr std::uint32_t expanded_channels = 512;
        constexpr std::uint32_t batch_segments = 16;
        constexpr std::size_t mib = 1024 * 1024;
        constexpr std::uint64_t allocation_padding = 64 * 1024;
        const auto& first_frequency = vocoder.at("vocoder.freq_ups.0.weight").shape;
        const auto& final_frequency = vocoder.at("vocoder.freq_ups.1.weight").shape;
        if (first_frequency.size() != 4 || first_frequency[1] != 3 ||
            final_frequency.size() != 4 || final_frequency[1] != 3 || !gpu.supports_compute_group(128)) {
            return std::nullopt;
        }
        Signal x{};
        if (stream) {
            if (!segmented_ingress_shape(input)) return std::nullopt;
            x = Signal{convolution_length(input.time, 8, 4, 2, 1, true), 42, 128, {}};
        } else {
            x = conv(input, "vocoder.conv2d_in", {1, 1}, {1, 1}, {1, 1}, false, false, true);
            x = conv(x, "vocoder.time_up", {2, 1}, {4, 2}, {1, 1}, true, false, true);
        }
        const auto tile_rows = static_cast<std::uint32_t>(budget / (std::size_t{x.freq} * expanded_channels * sizeof(float)));
        const auto row_width = x.freq * x.channels;
        if (tile_rows < halo || row_width % 4 != 0) return std::nullopt;
        const auto segment_count = ceil_div(x.time, tile_rows);
        const auto largest_source = std::uint64_t{std::min(x.time, tile_rows + 2 * halo)} * row_width * sizeof(float);
        const auto duplicate_halos = std::uint64_t{segment_count - 1u} * 2 * halo * row_width * sizeof(float);
        const auto narrow_bytes = std::uint64_t{x.time} * row_width * sizeof(float);
        const auto scratch_narrow = std::uint64_t{tile_rows} * row_width * sizeof(float);
        const auto scratch_wide = std::uint64_t{tile_rows} * x.freq * expanded_channels * sizeof(float);
        const auto middle_freq = convolution_length(x.freq, first_frequency[2], 2, 1, 1, true);
        const auto final_freq = convolution_length(middle_freq, final_frequency[2], 2, 1, 1, true);
        const auto frequency_middle = std::uint64_t{tile_rows + 2} * middle_freq * first_frequency[0] * sizeof(float);
        const auto frequency_result = std::uint64_t{tile_rows} * final_freq * final_frequency[0] * sizeof(float);
        const auto block_scratch = scratch_narrow + scratch_wide + 2 * expanded_channels * sizeof(float);
        if (segment_count > 256) return std::nullopt;
        SegmentedSpectralSignal device{x.time, x.freq, x.channels, {}};
        device.segments.reserve(segment_count);
        for (std::uint32_t first = 0; first < x.time; first += tile_rows) {
            const auto end = std::min(x.time, first + tile_rows);
            const auto source_first = first > halo ? first - halo : 0u;
            const auto source_end = std::min(x.time, end + halo);
            device.segments.push_back({first, end, source_first, source_end, {}});
        }
        std::vector<SegmentIngressWindow> windows;
        std::uint64_t projection_bytes = 0, middle_bytes = 0, raw_bytes = 0;
        if (stream) {
            windows.reserve(segment_count);
            constexpr std::uint64_t projected_row = 21 * 128 * sizeof(float);
            raw_bytes = input.data.size() * sizeof(float);
            for (const auto& segment : device.segments) {
                const auto w = segment_ingress_window(segment, input.time);
                windows.push_back(w);
                projection_bytes = std::max(projection_bytes, projected_row * (w.projection_end - w.projection_first));
                middle_bytes = std::max(middle_bytes, projected_row * (w.middle_end - w.middle_first));
            }
        }
        const auto ingress_scratch = projection_bytes + middle_bytes + raw_bytes;
        const auto working_bytes = narrow_bytes + duplicate_halos +
                                   std::max({block_scratch, frequency_middle + frequency_result, ingress_scratch});
        const auto largest_buffer = std::max({largest_source, scratch_narrow, scratch_wide, frequency_middle,
                                              frequency_result, projection_bytes, middle_bytes, raw_bytes});
        if (largest_buffer > gpu.max_storage_bytes() ||
            largest_buffer + allocation_padding > gpu.max_allocation_bytes() || working_bytes > 1440 * mib ||
            working_bytes + heap_margin > gpu.device_local_headroom()) {
            return std::nullopt;
        }

        if (stream) {
            populate_device_segments(input, device, windows, projection_bytes, middle_bytes);
        } else {
            gpu.upload_batch([&] {
                for (auto& segment : device.segments) {
                    const auto data = std::span(x.data).subspan(std::size_t{segment.source_first} * row_width,
                                                               std::size_t{segment.source_end - segment.source_first} * row_width);
                    segment.current = gpu.upload(std::as_bytes(data));
                }
            });
        }
        FloatArray{}.swap(x.data);
        {
            const auto blocks = prepare_spectral_blocks(x.channels);
            const auto narrow = gpu.allocate(scratch_narrow);
            const auto wide = gpu.allocate(scratch_wide);
            const auto sums = gpu.allocate(expanded_channels * sizeof(float));
            const auto scale = gpu.allocate(expanded_channels * sizeof(float));
            const auto copy_halo = [&](const SpectralSegment& source, const SpectralSegment& destination,
                                       std::uint32_t first, std::uint32_t end) {
                const std::array buffers{source.current, destination.current};
                const auto vectors_per_row = row_width / 4;
                const std::array push{(first - source.source_first) * vectors_per_row,
                                      (first - destination.source_first) * vectors_per_row,
                                      (end - first) * vectors_per_row};
                gpu.dispatch("audio_spectral_halo_copy.comp", buffers, std::as_bytes(std::span(push)), ceil_div(push[2], 128));
            };

            for (const auto& block : blocks) {
                for (bool accumulate : {true, false}) {
                    for (std::size_t first = 0; first < device.segments.size(); first += batch_segments) {
                        const auto end = std::min(device.segments.size(), first + batch_segments);
                        dispatch_and_wait([&] {
                            if (!accumulate && first == 0) record_scalar_response_scale(expanded_channels, block, sums, scale);
                            for (std::size_t index = first; index < end; ++index) {
                                auto& segment = device.segments[index];
                                const auto rows = segment.end - segment.first;
                                const DeviceSignal input{segment.source_end - segment.source_first, x.freq, x.channels, segment.current};
                                const DeviceSignal base{rows, x.freq, x.channels, narrow};
                                const DeviceSignal expanded{rows, x.freq, expanded_channels, wide};
                                record_spectral_tile(input, segment.source_first, segment.first, base, expanded, block);
                                if (accumulate) {
                                    record_scalar_response_sum(expanded, sums, index == 0);
                                } else {
                                    const auto offset = (segment.first - segment.source_first) * row_width;
                                    // Other segments still hold private copies of the old neighboring rows.
                                    record_spectral_tile_residual(base, expanded, block, scale, segment.current,
                                                                  segment.current, offset, offset);
                                }
                            }
                        });
                    }
                }
                if (device.segments.size() > 1) {
                    dispatch_and_wait([&] {
                        for (std::size_t index = 1; index < device.segments.size(); ++index) {
                            const auto& left = device.segments[index - 1];
                            const auto& right = device.segments[index];
                            copy_halo(left, right, right.source_first, right.first);
                            copy_halo(right, left, left.end, left.source_end);
                        }
                    });
                }
            }
        }
        return tiled_frequency_upsampling(device, tile_rows);
    }

    void resident_tiled_spectral_blocks(DeviceSignal& x, std::uint32_t tile_rows, bool scalar_order) {
        constexpr std::uint32_t expanded_channels = 512;
        const auto blocks = prepare_spectral_blocks(x.channels);
        const auto tile_cells = std::size_t{tile_rows} * x.freq;
        const auto row_width = x.freq * x.channels;
        const auto narrow_bytes = tile_cells * x.channels * sizeof(float);
        const bool lookahead = tile_rows >= 2;
        const std::array narrow{gpu.allocate(narrow_bytes), lookahead ? gpu.allocate(narrow_bytes) : GpuBuffer{}};
        const auto wide = gpu.allocate(tile_cells * expanded_channels * sizeof(float));
        auto output = lookahead ? GpuBuffer{} : gpu.allocate(x.elements() * sizeof(float));
        const auto sums = gpu.allocate(expanded_channels * sizeof(float));
        const auto scale = gpu.allocate(expanded_channels * sizeof(float));
        const bool fast_64 = !scalar_order && lookahead && !gpu.is_cpu() && gpu.supports_packed_matrix_tiles() &&
                             gpu.supports_compute_group(16, 8) && gpu.supports_storage_bindings(8) &&
                             x.channels == 128 && expanded_channels == 512 &&
                             ceil_div(static_cast<std::uint32_t>(tile_cells), 64u) <= 65535 &&
                             wide.size() <= gpu.max_storage_bytes() && x.buffer.size() <= gpu.max_storage_bytes();
        const auto max_tile_groups = ceil_div(static_cast<std::uint32_t>(tile_cells), 128u);
        const auto partial = fast_64 ? gpu.allocate(std::size_t{max_tile_groups} * expanded_channels * sizeof(float))
                                     : GpuBuffer{};
        const auto* partial_shader = gpu.supports_compute_group(32, 8) ? "audio_grn_partial.comp"
                                                                       : "audio_grn_partial_128.comp";
        const auto tile = [&](std::uint32_t first, std::uint32_t slot) {
            return DeviceSignal{std::min(x.time - first, tile_rows), x.freq, x.channels, narrow[slot]};
        };
        const auto record_fast_expand = [&](const DeviceSignal& base, const DeviceSignal& expanded,
                                            const SpectralBlock& block) {
            const std::array exp_bufs{base.buffer, block.expand.weight, block.expand.bias, expanded.buffer};
            const std::array exp_push{base.rows(), base.channels, expanded.channels, 1u};
            const bool expanded_ok =
                (gpu.supports_coop_mat_f16() &&
                 try_record_spectral_dispatch("audio_spectral_pointwise_coop.comp", exp_bufs,
                                              std::as_bytes(std::span(exp_push)),
                                              expanded.channels / 64u, ceil_div(base.rows(), 64u))) ||
                try_record_spectral_dispatch("audio_spectral_pointwise_64.comp", exp_bufs,
                                             std::as_bytes(std::span(exp_push)),
                                             expanded.channels / 64u, ceil_div(base.rows(), 64u));
            if (!expanded_ok) {
                record_spectral_projection(base, expanded, block.expand, true, true);
            }
        };
        // The resident size cap keeps a block within one recording.
        for (const auto& block : blocks) {
            dispatch_and_wait([&] {
                for (std::uint32_t row = 0; row < x.time; row += tile_rows) {
                    const auto base = tile(row, 0);
                    const DeviceSignal expanded{base.time, x.freq, expanded_channels, wide};
                    if (fast_64) {
                        record_spectral_depthwise(x, 0, base, row, block.depthwise, true);
                        record_spectral_norm(base, block, false);
                        record_fast_expand(base, expanded, block);
                        const auto tile_groups = ceil_div(expanded.rows(), 128u);
                        const std::array p_bufs{expanded.buffer, partial};
                        const std::array p_push{expanded.rows(), expanded_channels};
                        gpu.dispatch(partial_shader, p_bufs, std::as_bytes(std::span(p_push)),
                                     ceil_div(expanded_channels, 32u), tile_groups);
                        const std::array a_bufs{partial, sums};
                        const std::array a_push{tile_groups, expanded_channels, row == 0u ? 1u : 0u};
                        gpu.dispatch("audio_grn_tile_accum.comp", a_bufs, std::as_bytes(std::span(a_push)),
                                     ceil_div(expanded_channels, 64u));
                    } else {
                        record_spectral_tile(x, 0, row, base, expanded, block);
                        record_scalar_response_sum(expanded, sums, row == 0, true);
                    }
                }
                record_scalar_response_scale(expanded_channels, block, sums, scale);
                if (lookahead) record_spectral_depthwise(x, 0, tile(0, 0), 0, block.depthwise, true);
                for (std::uint32_t row = 0, slot = 0; row < x.time; row += tile_rows, slot ^= std::uint32_t{lookahead}) {
                    const auto base = tile(row, slot);
                    const auto next = row + tile_rows;
                    // The next tile is the last to read these original rows. Preserve
                    // its two-row halo by computing depthwise before updating this tile.
                    if (lookahead && next < x.time) {
                        record_spectral_depthwise(x, 0, tile(next, slot ^ 1u), next, block.depthwise, true);
                    } else if (!lookahead) {
                        record_spectral_depthwise(x, 0, base, row, block.depthwise, true);
                    }
                    const DeviceSignal expanded{base.time, x.freq, expanded_channels, wide};
                    const auto offset = row * row_width;
                    if (fast_64) {
                        record_spectral_norm(base, block, false);
                        record_fast_expand(base, expanded, block);
                        const std::array res_bufs{expanded.buffer, block.reduce.weight, block.reduce.bias, base.buffer,
                                                  scale, block.response_beta, block.layer_scale, x.buffer};
                        const std::array res_push{expanded.rows(), expanded.channels, x.channels, offset};
                        const bool reduced_ok =
                            (gpu.supports_coop_mat_f16() &&
                             try_record_spectral_dispatch("audio_spectral_grn_reduce_res_coop.comp", res_bufs,
                                                          std::as_bytes(std::span(res_push)),
                                                          x.channels / 64u, ceil_div(expanded.rows(), 64u))) ||
                            try_record_spectral_dispatch("audio_spectral_grn_reduce_64_res.comp", res_bufs,
                                                         std::as_bytes(std::span(res_push)),
                                                         x.channels / 64u, ceil_div(expanded.rows(), 64u));
                        if (!reduced_ok) {
                            record_spectral_tile_residual(base, expanded, block, scale, x.buffer, x.buffer, offset, offset);
                        }
                    } else {
                        record_spectral_norm(base, block, true);
                        record_spectral_projection(base, expanded, block.expand, true, true);
                        record_spectral_tile_residual(base, expanded, block, scale, x.buffer,
                                                      lookahead ? x.buffer : output, offset, offset);
                    }
                }
            });
            if (!lookahead) std::swap(x.buffer, output);
        }
    }

    Signal host_spectral_input(const Signal& input) {
        const auto folded = conv(input, "vocoder.proj_1d_to_2d");
        constexpr std::uint32_t channels = 128;
        constexpr std::uint32_t frequencies = 21;
        Signal unfolded{folded.time, frequencies, channels, FloatArray(folded.data.size())};
        for (std::uint32_t t = 0; t < folded.time; ++t) {
            for (std::uint32_t f = 0; f < frequencies; ++f) {
                for (std::uint32_t c = 0; c < channels; ++c) {
                    const auto at = std::size_t{t} * channels * frequencies;
                    unfolded.data[at + f * channels + c] = folded.data[at + c * frequencies + f];
                }
            }
        }
        return unfolded;
    }

    DeviceSignal device_spectral_input(const Signal& input) {
        constexpr std::uint32_t channels = 128;
        constexpr std::uint32_t frequencies = 21;
        const auto projection = prepare_conv("vocoder.proj_1d_to_2d", input.channels, false, false);
        const auto activation = gpu.upload(std::as_bytes(std::span(input.data)));
        DeviceSignal projected{input.time, frequencies, channels, {}};
        projected.buffer = gpu.allocate(projected.elements() * sizeof(float));
        const std::array buffers{activation, projection.weight, projection.bias, projected.buffer};
        const std::array push{input.time, input.channels, channels * frequencies, 0u};
        dispatch_and_wait([&] {
            gpu.dispatch("audio_spectral_ingress.comp", buffers, std::as_bytes(std::span(push)),
                         ceil_div(channels * frequencies, 16), ceil_div(input.time, 16));
        });
        return projected;
    }

    Signal resident_spectral_convnet(DeviceSignal x, bool scalar_order, std::size_t tile_budget = 0) {
        x = conv_device(x, "vocoder.conv2d_in", {1, 1}, {1, 1}, false, false, true,
                        /*host_output=*/false, /*resident_spectral=*/true);
        x = conv_device(x, "vocoder.time_up", {2, 1}, {4, 2}, true, false, true,
                        /*host_output=*/false, /*resident_spectral=*/true);
        if (tile_budget) {
            const auto tile_rows = static_cast<std::uint32_t>(tile_budget / (std::size_t{x.freq} * 512 * sizeof(float)));
            resident_tiled_spectral_blocks(x, tile_rows, scalar_order);
            return tiled_frequency_upsampling(x, tile_rows);
        }
        device_spectral_blocks(x, scalar_order);
        x = conv_device(x, "vocoder.freq_ups.0", {1, 1}, {1, 2}, true, false, true,
                        /*host_output=*/false, /*resident_spectral=*/true);
        x = conv_device(x, "vocoder.freq_ups.1", {1, 1}, {1, 2}, true, false, false, true);
        Signal decoded{x.time, x.freq, x.channels, FloatArray(x.elements())};
        gpu.read(x.buffer, std::as_writable_bytes(std::span(decoded.data)));
        return decoded;
    }

    Signal spectral_convnet(const Signal& input) {
        // This peak also selects the original reduction order. The nominal
        // projection keeps the input time. Other shapes use the host sizing.
        constexpr std::size_t mib = 1024 * 1024;
        constexpr std::size_t margin = 64 * mib;
        constexpr std::uint32_t folded_width = 128 * 21;
        const auto peak_bytes = [](std::uint32_t time) {
            return std::uint64_t{time} * 4 * 42 * 512 * sizeof(float);
        };
        const auto estimated_peak = peak_bytes(input.time);
        std::optional<Signal> staged;
        const auto host_input = [&]() -> const Signal& {
            if (!staged) staged = host_spectral_input(input);
            return *staged;
        };
        const auto storage = gpu.max_storage_bytes();
        bool fused_input = false;
        if (!gpu.is_cpu() && input.freq == 1 &&
            gpu.supports_compute_group(8, 8) && ceil_div(input.time, 16) <= 65535 &&
            std::uint64_t{input.time} * folded_width * sizeof(float) <= storage &&
            input.data.size() <= storage / sizeof(float)) {
            const auto& shape = vocoder.at("vocoder.proj_1d_to_2d.weight").shape;
            fused_input = shape.size() == 4 && shape[0] == folded_width && shape[1] == 1 &&
                          shape[2] == 1 && shape[3] == input.channels;
        }
        const bool stream_ingress = estimated_peak > 512 * mib && estimated_peak / 4 > storage &&
                                    input.data.size() <= storage / sizeof(float) && segmented_ingress_shape(input);
        const auto peak = fused_input || stream_ingress ? estimated_peak : peak_bytes(host_input().time);
        const auto resident = [&](bool scalar_order, std::size_t tile_budget = 0) {
            if (fused_input) {
                try {
                    return resident_spectral_convnet(device_spectral_input(input), scalar_order, tile_budget);
                } catch (const GpuOutOfMemory&) {
                    // The original input is intact for the host projection.
                    fused_input = false;
                } catch (const std::bad_alloc&) {
                    fused_input = false;
                }
            }
            const auto& host = host_input();
            return resident_spectral_convnet({host.time, host.freq, host.channels,
                                             gpu.upload(std::as_bytes(std::span(host.data)))}, scalar_order, tile_budget);
        };
        if (peak <= std::min(96 * mib, storage)) return resident(false);
        if (reference_separate_mul_add) {
            const auto tile_budget = std::min(32 * mib, storage);
            const auto narrow_bytes = peak / 4;
            constexpr std::size_t reductions = 2 * 512 * sizeof(float);
            const auto shape_bytes = 2 * narrow_bytes + tile_budget + tile_budget / 4 + reductions;
            const auto working_bytes = narrow_bytes + tile_budget + tile_budget / 2 + reductions;
            if (tile_budget >= 16 * mib && narrow_bytes <= storage &&
                shape_bytes <= 1440 * mib && gpu.device_local_headroom() >= working_bytes + margin) {
                const auto& first = vocoder.at("vocoder.freq_ups.0.weight").shape;
                const auto& last = vocoder.at("vocoder.freq_ups.1.weight").shape;
                if (first.size() == 4 && first[1] == 3 && last.size() == 4 && last[1] == 3) {
                    try {
                        return resident(!gpu.supports_packed_matrix_tiles() || gpu.is_cpu(), tile_budget);
                    } catch (const GpuOutOfMemory&) {
                        // Retry with host tiles below.
                    } catch (const std::bad_alloc&) {
                        // The original unfolded input remains available for the retry.
                    }
                }
            }
            // Fall back to full non-tiled resident path only if tiled frequency shapes don't match.
            const auto resident_working_bytes = peak + peak / 2 + margin;
            if (peak <= std::min(512 * mib, storage) && gpu.device_local_headroom() >= resident_working_bytes) {
                try {
                    return resident(false);
                } catch (const GpuOutOfMemory&) {
                } catch (const std::bad_alloc&) {
                }
            }
            // A tile holds an expanded activation, three narrow buffers and four halo rows.
            const auto tile_working_bytes = tile_budget + 3 * (tile_budget / 4) + 4 * 42 * 128 * sizeof(float) + margin;
            const auto available = gpu.device_local_headroom();
            if (tile_budget >= 16 * mib && available >= tile_working_bytes) {
                constexpr std::size_t segment_margin = 128 * mib;
                if (!gpu.is_cpu() && narrow_bytes > storage) {
                    const auto attempt = [&](SegmentIngress ingress, std::size_t budget) -> std::optional<Signal> {
                        const auto minimum_working = narrow_bytes + budget + budget / 4;
                        if (available < minimum_working + segment_margin) return std::nullopt;
                        try {
                            const auto& source = ingress == SegmentIngress::Device ? input : host_input();
                            return segmented_spectral_convnet(source, budget, segment_margin, ingress);
                        } catch (const GpuResourceUnavailable&) {
                            // The original input remains available for the lower-memory paths.
                        } catch (const GpuAllocationLimit&) {
                        } catch (const std::bad_alloc&) {
                        }
                        return std::nullopt;
                    };
                    if (stream_ingress) {
                        const auto preferred = std::min(tile_budget, 48 * mib);
                        if (auto streamed = attempt(SegmentIngress::Device, preferred)) return std::move(*streamed);
                        const auto reduced = std::min(preferred, 24 * mib);
                        if (reduced < preferred) {
                            if (auto streamed = attempt(SegmentIngress::Device, reduced)) return std::move(*streamed);
                        }
                    }
                    if (auto segmented = attempt(SegmentIngress::Host, tile_budget)) return std::move(*segmented);
                }
                try {
                    return tiled_spectral_convnet(host_input(), tile_budget);
                } catch (const GpuOutOfMemory&) {
                    // Retain the original sliced fallback when a tile cannot be allocated.
                } catch (const std::bad_alloc&) {
                    // The caller retains the untouched input for that fallback.
                }
            }
        }
        auto x = conv(host_input(), "vocoder.conv2d_in", {1, 1}, {1, 1}, {1, 1}, false, false, true);
        x = conv(x, "vocoder.time_up", {2, 1}, {4, 2}, {1, 1}, true, false, true);
        for (auto stack : {"vocoder.time_refine_2d.blocks.", "vocoder.blocks_2d.blocks."}) {
            for (int layer = 0; layer < 4; ++layer) x = convnext(std::move(x), stack + std::to_string(layer), true);
        }
        x = conv(x, "vocoder.freq_ups.0", {1, 1}, {1, 2}, {1, 1}, true, false, true);
        return conv(x, "vocoder.freq_ups.1", {1, 1}, {1, 2}, {1, 1}, true);
    }

    void snake(Signal& x, const std::string& name) {
        const auto alpha = tensor_values(vocoder.at(name + ".alpha"));
        const auto rows = x.data.size() / x.channels;
        const auto transform_rows = [&](std::size_t first, std::size_t end) {
            for (auto row = first; row < end; ++row) {
                auto* values = x.data.data() + row * x.channels;
                for (std::size_t channel = 0; channel < x.channels; ++channel) {
                    const auto a = alpha[channel];
                    const auto wave = std::sin(a * values[channel]);
                    values[channel] += wave * wave / (a + 1e-9f);
                }
            }
        };

        // Keep the scalar sine and arithmetic for each value. Large inputs
        // spread independent rows across a bounded set of host workers.
        constexpr std::size_t min_per_worker = 65536;
        const auto workers = std::min<std::size_t>(host_worker_limit(), x.data.size() / min_per_worker);
        parallel_ranges(rows, workers, transform_rows);
    }

    Signal convnext(Signal&& x, const std::string& prefix, bool two_dimensional) {
        auto update = conv(x, prefix + ".dwconv", two_dimensional ? SpatialPair{2, 2} : SpatialPair{7, 0},
                           {1, 1}, {1, 1}, false, true);
        normalize_into(vocoder, prefix + ".norm.norm", update.data, update.data);
        update = conv(update, prefix + ".pwconv1", {0, 0}, {1, 1}, {1, 1}, false, false, true);
        if (two_dimensional) {
            auto gamma = tensor_values(vocoder.at(prefix + ".grn.gamma"));
            auto beta = tensor_values(vocoder.at(prefix + ".grn.beta"));
            FloatArray response(update.channels, 0.0f);
            for (std::size_t at = 0; at < update.data.size(); at += update.channels) {
                for (std::uint32_t c = 0; c < update.channels; ++c)
                    response[c] += update.data[at + c] * update.data[at + c];
            }
            for (auto& value : response) value = std::sqrt(value);
            auto mean = std::accumulate(response.begin(), response.end(), 0.0f) / update.channels;
            for (std::uint32_t c = 0; c < update.channels; ++c) response[c] = gamma[c] * response[c] / (mean + 1e-6f);
            for (std::size_t at = 0; at < update.data.size(); at += update.channels) {
                for (std::uint32_t c = 0; c < update.channels; ++c)
                    update.data[at + c] += response[c] * update.data[at + c] + beta[c];
            }
        }
        update = conv(update, prefix + ".pwconv2");
        add_scaled(x.data, update.data, tensor_values(vocoder.at(prefix + ".layer_scale")), false);
        return x;
    }

    FloatArray feedforward(std::span<const float> input, std::uint32_t rows, const std::string& prefix) {
        auto hidden = linear(vocoder, prefix + ".net.0", norm(vocoder, prefix + ".norm", input), rows);
        // GELU is pointwise. Use the same scalar libm operation on disjoint
        // ranges so large Conformer layers need not serialize host math.
        constexpr std::size_t min_per_worker = 65536;
        constexpr unsigned max_workers = 8;
        const auto full_slices = hidden.size() / min_per_worker;
        const auto workers = std::min<std::size_t>(host_worker_limit(full_slices >= max_workers ? max_workers : 4),
                                                  full_slices);
        const auto transform = [&](std::size_t first, std::size_t last) {
            std::transform(hidden.begin() + first, hidden.begin() + last, hidden.begin() + first, gelu);
        };
        if (workers > 4) {
            parallel_ranges<max_workers>(hidden.size(), workers, transform);
        } else {
            parallel_ranges(hidden.size(), workers, transform);
        }
        return linear(vocoder, prefix + ".net.3", hidden, rows);
    }

    FloatArray conformer_attention(FloatArray&& qkv, std::uint32_t rows, std::uint32_t width) {
        // The Conformer is bidirectional. Compute attention in tiled query blocks on Vulkan.
        constexpr std::uint32_t heads = 8;
        FloatArray out(std::size_t{rows} * width);
        auto input = gpu.upload(std::as_bytes(std::span(qkv)));
        auto output = gpu.allocate(out.size() * sizeof(float), true);
        const std::array buffers{input, output};
        const std::array<std::uint32_t, 4> push{rows, width, heads, 0};
        dispatch_and_wait([&] {
            gpu.dispatch("audio_attention.comp", buffers, std::as_bytes(std::span(push)), heads, rows);
        });
        gpu.read(output, std::as_writable_bytes(std::span(out)));
        return out;
    }

    Signal conformer_conv_output(const Signal& input, const std::string& prefix) {
        const auto source = std::as_bytes(std::span(input.data));
        constexpr std::uint32_t minimum_time = 512;
        if (!gpu.is_cpu() && input.freq == 1 && input.channels == 512 &&
            input.time >= minimum_time && source.size() <= gpu.max_storage_bytes()) {
            // Keep resource fallback within setup and command recording.
            bool ready_to_submit = false;
            try {
                auto mapped = gpu.try_allocate_device_mapped_scratch(source.size());
                if (mapped) {
                    const auto depthwise = prepare_conv(prefix + ".depthwise", input.channels, false, true);
                    const auto pointwise = prepare_conv(prefix + ".pointwise_out", input.channels, false, false);
                    if (depthwise.ky == 15 && depthwise.kx == 1 && depthwise.channels == input.channels &&
                        pointwise.ky == 1 && pointwise.kx == 1 && pointwise.channels == input.channels) {
                        gpu.write(mapped, source);
                        const DeviceSignal device_input{input.time, input.freq, input.channels, std::move(mapped)};
                        const DeviceSignal hidden{input.time, input.freq, input.channels, gpu.allocate(source.size())};
                        const DeviceSignal output{input.time, input.freq, input.channels, gpu.allocate(source.size(), true)};
                        Signal result{output.time, output.freq, output.channels, FloatArray(output.elements())};
                        dispatch_and_wait([&] {
                            record_device_conv(device_input, hidden, depthwise, {7, 0}, {1, 1}, false, true, true);
                            record_device_conv(hidden, output, pointwise);
                            ready_to_submit = true;
                        });
                        gpu.read(output.buffer, std::as_writable_bytes(std::span(result.data)));
                        return result;
                    }
                }
            } catch (const GpuResourceUnavailable&) {
                if (ready_to_submit) throw;
            } catch (const std::bad_alloc&) {
                if (ready_to_submit) throw;
            }
        }
        auto result = conv(input, prefix + ".depthwise", {7, 0}, {1, 1}, {1, 1}, false, true, true);
        return conv(result, prefix + ".pointwise_out");
    }

    Signal conformer(Signal&& x, const std::string& prefix) {
        {
            auto update = feedforward(x.data, x.rows(), prefix + ".ff1");
            add_scaled(x.data, update, tensor_values(vocoder.at(prefix + ".ff1_scale")), false);
        }
        {
            auto n = norm(vocoder, prefix + ".attn_norm", x.data);
            auto qkv = linear(vocoder, prefix + ".attn.in_proj", n, x.rows(), false, true);
            auto ctx = conformer_attention(std::move(qkv), x.rows(), x.channels);
            auto update = linear(vocoder, prefix + ".attn.out_proj", ctx, x.rows());
            add_scaled(x.data, update, tensor_values(vocoder.at(prefix + ".attn_scale")), false);
        }
        {
            auto base = prefix + ".conv";
            Signal normalized{x.time, x.freq, x.channels, norm(vocoder, base + ".norm.norm", x.data)};
            {
                auto gate = conv(normalized, base + ".pointwise_in");
                for (std::uint32_t row = 0; row < x.rows(); ++row) {
                    for (std::uint32_t c = 0; c < x.channels; ++c) {
                        auto in = std::size_t{row} * gate.channels + c;
                        normalized.data[std::size_t{row} * x.channels + c] = gate.data[in] * sigmoid(gate.data[in + x.channels]);
                    }
                }
            }
            auto conv_update = conformer_conv_output(normalized, base);
            add_scaled(x.data, conv_update.data, tensor_values(vocoder.at(prefix + ".conv_scale")), false);
        }
        {
            auto update = feedforward(x.data, x.rows(), prefix + ".ff2");
            add_scaled(x.data, update, tensor_values(vocoder.at(prefix + ".ff2_scale")), false);
        }
        normalize_into(vocoder, prefix + ".final_norm", x.data, x.data);
        return x;
    }

    struct ResidualScratch {
        GpuBuffer input;
        GpuBuffer output;
    };

    ResidualScratch prepare_residual_scratch(const Signal& signal) {
        if (signal.freq != 1 || signal.channels != 256) return {};
        const auto bytes = signal.data.size() * sizeof(float);
        if (!bytes || bytes > gpu.max_storage_bytes()) return {};
        try {
            auto input = gpu.try_allocate_device_mapped_scratch(bytes);
            if (input) return {std::move(input), gpu.allocate(bytes, true)};
        } catch (const GpuResourceUnavailable&) {
            // Use the ordinary convolution buffers if either allocation fails.
        } catch (const std::bad_alloc&) {
            // No scratch is required by the ordinary route.
        }
        return {};
    }

    Signal residual_conv(const Signal& input, const std::string& name, int kernel, int dilation,
                         ResidualScratch& scratch) {
        const int padding = dilation * (kernel - 1) / 2;
        const auto source = std::as_bytes(std::span(input.data));
        if (scratch.input && input.freq == 1 && input.channels == 256 &&
            source.size() <= scratch.input.size() && source.size() <= scratch.output.size()) {
            const auto& weight = vocoder.at(name + ".weight");
            const auto& bias = vocoder.at(name + ".bias");
            const auto& shape = weight.shape;
            if (shape.size() == 4 && shape[0] == input.channels && shape[1] == static_cast<unsigned>(kernel) &&
                shape[2] == 1 && shape[3] == input.channels) {
                try {
                    require_conv(weight, bias, input.channels, {dilation, 1}, false, false, name);
                    const std::array buffers{scratch.input, gpu.resident(weight), gpu.resident(bias), scratch.output};
                    Signal output{input.time, 1, input.channels, FloatArray(input.data.size())};
                    gpu.write(scratch.input, source);
                    const ConvParameters p{0, static_cast<int>(input.time), 1, static_cast<int>(input.channels),
                                           0, static_cast<int>(input.time), 1, static_cast<int>(input.channels),
                                           kernel, 1, 1, 1, padding, 0, dilation, 1, 0, 0, 0};
                    dispatch_and_wait([&] { record_conv(buffers, p); });
                    gpu.read(scratch.output, std::as_writable_bytes(std::span(output.data)));
                    return output;
                } catch (const GpuResourceUnavailable&) {
                    scratch = {};
                } catch (const std::bad_alloc&) {
                    scratch = {};
                }
            }
        }
        return conv(input, name, {padding, 0}, {1, 1}, {dilation, 1});
    }

    Signal resblock(const Signal& input, const std::string& prefix, int kernel, ResidualScratch& scratch) {
        Signal x = input;
        Signal update = input;
        for (int index = 0; index < 3; ++index) {
            auto suffix = "." + std::to_string(index);
            auto dilation = 1 + 2 * index;
            update = x;
            snake(update, prefix + ".snakes1" + suffix);
            update = residual_conv(update, prefix + ".convs1" + suffix, kernel, dilation, scratch);
            snake(update, prefix + ".snakes2" + suffix);
            update = residual_conv(update, prefix + ".convs2" + suffix, kernel, 1, scratch);
            const std::array one{1.0f};
            add_scaled(x.data, update.data, one, false);
        }
        FloatArray mean(x.channels, 0.0f);
        for (std::uint32_t t = 0; t < x.time; ++t) {
            for (std::uint32_t c = 0; c < x.channels; ++c) mean[c] += x.data[std::size_t{t} * x.channels + c];
        }
        for (auto& v : mean) v /= x.time;
        auto hidden = linear(vocoder, prefix + ".se_block.fc.0", mean, 1);
        for (auto& v : hidden) v = std::max(v, 0.0f);
        auto scale = linear(vocoder, prefix + ".se_block.fc.2", hidden, 1);
        activate(scale, sigmoid);
        for (std::size_t i = 0; i < x.data.size(); ++i) x.data[i] *= scale[i % x.channels];
        return x;
    }

    Signal host_vocoder_frontend(const Signal& input) {
        auto x = conv(input, "vocoder.conv_pre.input_proj");
        for (int layer = 0; layer < 3; ++layer) {
            x = convnext(std::move(x), "vocoder.conv_pre.local_frontend.blocks." + std::to_string(layer), false);
        }
        return x;
    }

    static constexpr std::uint32_t frontend_channels = 512;
    static constexpr std::uint32_t frontend_expanded = 1024;

    static constexpr std::array frontend_pipelines{
        PipelineRequest{"audio_frontend_norm.comp", 4, sizeof(std::uint32_t) * 6},
        PipelineRequest{"audio_frontend_residual.comp", 5, sizeof(std::uint32_t)},
    };

    bool supports_device_frontend(std::uint32_t rows) const {
        constexpr std::size_t mib = 1024 * 1024;
        constexpr std::size_t row_values = AudioDecoder::feature_width + 3 * frontend_channels + frontend_expanded;
        const auto working_bytes = std::size_t{rows} * row_values * sizeof(float) + sizeof(std::uint32_t);
        const auto largest = std::size_t{rows} * frontend_expanded * sizeof(float);
        return rows && !gpu.is_cpu() && reference_separate_mul_add && frontend_float32_environment() &&
               gpu.supports_compute_group(128) && gpu.supports_storage_bindings(5) && working_bytes <= 32 * mib &&
               largest <= gpu.max_storage_bytes() && largest + 64 * 1024 <= gpu.max_allocation_bytes() &&
               working_bytes + 64 * mib <= gpu.device_local_headroom();
    }

    void prepare_frontend_during_codec(std::uint32_t rows) {
        if (!supports_device_frontend(rows)) return;
        try {
            if (!gpu.prepare_cached_pipelines(frontend_pipelines)) gpu.start_pipeline_prewarm(frontend_pipelines);
        } catch (const GpuResourceUnavailable&) {
        } catch (const GpuAllocationLimit&) {
        } catch (const std::bad_alloc&) {
        }
    }

    std::optional<Signal> device_vocoder_frontend(const Signal& input) {
        if (input.freq != 1 || input.channels != AudioDecoder::feature_width || !supports_device_frontend(input.time)) {
            return std::nullopt;
        }
        constexpr auto channels = frontend_channels;
        constexpr auto expanded_channels = frontend_expanded;
        const auto narrow_bytes = std::size_t{input.time} * channels * sizeof(float);
        const auto expanded_bytes = std::size_t{input.time} * expanded_channels * sizeof(float);
        bool ready_to_submit = false;
        try {
            if (!gpu.poll_pipeline_prewarm() || !gpu.prepare_cached_pipelines(frontend_pipelines)) return std::nullopt;
            const auto project = prepare_conv("vocoder.conv_pre.input_proj", input.channels, false, false);
            if (project.channels != channels || project.ky != 1 || project.kx != 1) return std::nullopt;
            struct FrontendBlock {
                ConvKernel depthwise, expand, reduce;
                GpuBuffer norm_weight, norm_bias, scale;
            };
            std::vector<FrontendBlock> blocks;
            blocks.reserve(3);
            for (int layer = 0; layer < 3; ++layer) {
                const auto prefix = "vocoder.conv_pre.local_frontend.blocks." + std::to_string(layer);
                auto depthwise = prepare_conv(prefix + ".dwconv", channels, false, true);
                auto expand = prepare_conv(prefix + ".pwconv1", channels, false, false);
                auto reduce = prepare_conv(prefix + ".pwconv2", expanded_channels, false, false);
                const auto& norm_weight = vocoder.at(prefix + ".norm.norm.weight");
                const auto& norm_bias = vocoder.at(prefix + ".norm.norm.bias");
                const auto& scale = vocoder.at(prefix + ".layer_scale");
                // The norm and affine bounds assume finite parameters.
                const auto channel_values = [](const Tensor& tensor) {
                    if (tensor.dtype != DType::F32 || tensor.data.size() != channels * sizeof(float)) return false;
                    for (std::size_t i = 0; i < tensor.data.size(); i += sizeof(std::uint32_t)) {
                        std::uint32_t bits;
                        std::memcpy(&bits, tensor.data.data() + i, sizeof(bits));
                        const auto magnitude = bits & 0x7fffffff;
                        if (magnitude && (magnitude < 0x2d800000 || magnitude >= 0x52000000)) return false;
                    }
                    return true;
                };
                if (depthwise.ky != 15 || depthwise.kx != 1 || depthwise.channels != channels ||
                    expand.ky != 1 || expand.kx != 1 || expand.channels != expanded_channels ||
                    reduce.ky != 1 || reduce.kx != 1 || reduce.channels != channels ||
                    !channel_values(norm_weight) || !channel_values(norm_bias) || !channel_values(scale)) {
                    return std::nullopt;
                }
                blocks.push_back({std::move(depthwise), std::move(expand), std::move(reduce), gpu.resident(norm_weight),
                                  gpu.resident(norm_bias), gpu.resident(scale)});
            }
            const DeviceSignal source{input.time, 1, input.channels, gpu.upload(std::as_bytes(std::span(input.data)))};
            const DeviceSignal x{input.time, 1, channels, gpu.allocate(narrow_bytes)};
            const DeviceSignal y{input.time, 1, channels, gpu.allocate(narrow_bytes)};
            const DeviceSignal wide{input.time, 1, expanded_channels, gpu.allocate(expanded_bytes)};
            const auto output = gpu.allocate(narrow_bytes, true);
            const auto guard = gpu.allocate(sizeof(std::uint32_t), true);
            std::uint32_t guard_flags{};
            gpu.write(guard, std::as_bytes(std::span(&guard_flags, 1)));
            Signal result{input.time, 1, channels, FloatArray(x.elements())};
            dispatch_and_wait([&] {
                record_device_conv(source, x, project);
                const auto groups = ceil_div(x.rows(), 32);
                const std::array norm_push{x.rows(), 0x3f800000u, 0x3f800001u, 0x33800000u, 0x3fc00000u, 0x80000000u};
                for (std::size_t i = 0; i < blocks.size(); ++i) {
                    const auto& block = blocks[i];
                    record_device_conv(x, y, block.depthwise, {7, 0}, {1, 1}, false, true);
                    const std::array norm{y.buffer, block.norm_weight, block.norm_bias, guard};
                    gpu.dispatch("audio_frontend_norm.comp", norm, std::as_bytes(std::span(norm_push)), groups);
                    record_device_conv(y, wide, block.expand, {0, 0}, {1, 1}, false, false, true);
                    record_device_conv(wide, y, block.reduce);
                    const auto& destination = i + 1 == blocks.size() ? output : x.buffer;
                    const auto count = static_cast<std::uint32_t>(x.elements());
                    const auto affine_groups = ceil_div(count, 128);
                    const std::array affine{y.buffer, x.buffer, block.scale, destination, guard};
                    const std::array affine_push{count};
                    gpu.dispatch("audio_frontend_residual.comp", affine, std::as_bytes(std::span(affine_push)), affine_groups);
                }
                ready_to_submit = true;
            });
            // All speculative writes are private until the confirmed host read.
            gpu.read(guard, std::as_writable_bytes(std::span(&guard_flags, 1)));
            if (guard_flags) return std::nullopt;
            gpu.read(output, std::as_writable_bytes(std::span(result.data)));
            return result;
        } catch (const GpuResourceUnavailable&) {
            if (ready_to_submit) throw;
        } catch (const GpuAllocationLimit&) {
            if (ready_to_submit) throw;
        } catch (const std::bad_alloc&) {
            if (ready_to_submit) throw;
        }
        return std::nullopt;
    }

    std::optional<Signal> try_device_conformer_and_mrf(const Signal& input) {
        if (gpu.is_cpu() || !gpu.supports_packed_matrix_tiles() || !frontend_float32_environment() ||
            input.freq != 1 || input.channels != 512 || input.time == 0 ||
            !gpu.supports_compute_group(256) || !gpu.supports_compute_group(8, 8) ||
            !gpu.supports_storage_bindings(4)) {
            return std::nullopt;
        }
        const std::uint32_t T = input.time;
        const std::uint32_t T3 = convolution_length(T, 6, 3, 1, 1, true);
        const std::size_t bytes_t512 = std::size_t{T} * 512 * sizeof(float);
        const std::size_t bytes_t1536 = std::size_t{T} * 1536 * sizeof(float);
        const std::size_t bytes_t3_256 = std::size_t{T3} * 256 * sizeof(float);
        const std::size_t bytes_t3_768 = std::size_t{T3} * 768 * sizeof(float);
        const std::size_t largest = std::max({bytes_t1536, bytes_t3_768});
        const std::size_t working = 3 * bytes_t512 + bytes_t1536 + 4 * bytes_t3_256 + bytes_t3_768;
        constexpr std::size_t mib = 1024 * 1024;
        if (largest > gpu.max_storage_bytes() || largest + 64 * 1024 > gpu.max_allocation_bytes() ||
            working + 64 * mib > gpu.device_local_headroom() ||
            ceil_div(T3 * 768, 128) > 65535 || ceil_div(T3, 32) > 65535) {
            return std::nullopt;
        }
        bool ready_to_submit = false;
        try {
            struct LinearW { GpuBuffer w, b; };
            struct NormW { GpuBuffer w, b; };
            auto get_linear = [&](const std::string& pfx, bool explicit_qkv = false) -> LinearW {
                return {gpu.resident(vocoder.at(pfx + (explicit_qkv ? "_weight" : ".weight"))),
                        gpu.resident(vocoder.at(pfx + (explicit_qkv ? "_bias" : ".bias")))};
            };
            auto get_norm = [&](const std::string& pfx) -> NormW {
                return {gpu.resident(vocoder.at(pfx + ".weight")), gpu.resident(vocoder.at(pfx + ".bias"))};
            };
            struct ConfLayer {
                NormW ff1_norm, attn_norm, conv_norm, ff2_norm, final_norm;
                LinearW ff1_0, ff1_3, attn_in, attn_out, conv_in, conv_out, ff2_0, ff2_3;
                ConvKernel conv_dw;
                GpuBuffer ff1_scale, attn_scale, conv_scale, ff2_scale;
            };
            struct ResBlockW {
                int kernel;
                std::array<GpuBuffer, 3> s1, s2;
                std::array<ConvKernel, 3> c1, c2;
                GpuBuffer se0, se2;
            };
            std::vector<ConfLayer> conf_layers;
            conf_layers.reserve(4);
            std::vector<ResBlockW> res_blocks;
            res_blocks.reserve(3);
            NormW out_norm;
            LinearW out_proj, mrf_proj;
            GpuBuffer ups_snake, pre2d_snake;
            ConvKernel ups0;
            const auto load_weights = [&] {
                for (int i = 0; i < 4; ++i) {
                    const auto pfx = "vocoder.conv_pre.blocks." + std::to_string(i);
                    conf_layers.push_back({
                        get_norm(pfx + ".ff1.norm"), get_norm(pfx + ".attn_norm"),
                        get_norm(pfx + ".conv.norm.norm"), get_norm(pfx + ".ff2.norm"),
                        get_norm(pfx + ".final_norm"),
                        get_linear(pfx + ".ff1.net.0"), get_linear(pfx + ".ff1.net.3"),
                        get_linear(pfx + ".attn.in_proj", true), get_linear(pfx + ".attn.out_proj"),
                        get_linear(pfx + ".conv.pointwise_in"), get_linear(pfx + ".conv.pointwise_out"),
                        get_linear(pfx + ".ff2.net.0"), get_linear(pfx + ".ff2.net.3"),
                        prepare_conv(pfx + ".conv.depthwise", 512, false, true),
                        gpu.resident(vocoder.at(pfx + ".ff1_scale")),
                        gpu.resident(vocoder.at(pfx + ".attn_scale")),
                        gpu.resident(vocoder.at(pfx + ".conv_scale")),
                        gpu.resident(vocoder.at(pfx + ".ff2_scale")),
                    });
                }
                out_norm = get_norm("vocoder.conv_pre.output_norm.norm");
                out_proj = get_linear("vocoder.conv_pre.output_proj");
                ups_snake = gpu.resident(vocoder.at("vocoder.ups_snakes.0.alpha"));
                ups0 = prepare_conv("vocoder.ups.0", 512, true, false);
                for (int idx = 0; idx < 3; ++idx) {
                    const auto pfx = "vocoder.resblocks." + std::to_string(idx);
                    const int k = 3 + 4 * idx;
                    ResBlockW rb{};
                    rb.kernel = k;
                    for (int s = 0; s < 3; ++s) {
                        const auto suf = "." + std::to_string(s);
                        rb.s1[s] = gpu.resident(vocoder.at(pfx + ".snakes1" + suf + ".alpha"));
                        rb.s2[s] = gpu.resident(vocoder.at(pfx + ".snakes2" + suf + ".alpha"));
                        const auto& w1 = vocoder.at(pfx + ".convs1" + suf + ".weight");
                        const auto& b1 = vocoder.at(pfx + ".convs1" + suf + ".bias");
                        require_conv(w1, b1, 256, {1 + 2 * s, 1}, false, false, pfx + ".convs1" + suf);
                        rb.c1[s] = {gpu.resident(w1), gpu.resident(b1), w1.shape[0],
                                    static_cast<int>(w1.shape[1]), static_cast<int>(w1.shape[2])};
                        const auto& w2 = vocoder.at(pfx + ".convs2" + suf + ".weight");
                        const auto& b2 = vocoder.at(pfx + ".convs2" + suf + ".bias");
                        require_conv(w2, b2, 256, {1, 1}, false, false, pfx + ".convs2" + suf);
                        rb.c2[s] = {gpu.resident(w2), gpu.resident(b2), w2.shape[0],
                                    static_cast<int>(w2.shape[1]), static_cast<int>(w2.shape[2])};
                    }
                    rb.se0 = gpu.resident(vocoder.at(pfx + ".se_block.fc.0.weight"));
                    rb.se2 = gpu.resident(vocoder.at(pfx + ".se_block.fc.2.weight"));
                    res_blocks.push_back(std::move(rb));
                }
                mrf_proj = get_linear("vocoder.mrf_concat_projs.0");
                pre2d_snake = gpu.resident(vocoder.at("vocoder.pre_2d_snake.alpha"));
            };
            gpu.upload_batch(load_weights);

            auto d_x = gpu.upload(std::as_bytes(std::span(input.data)));
            auto d_n = gpu.allocate(bytes_t512);
            auto d_upd = gpu.allocate(bytes_t512);
            auto d_wide = gpu.allocate(bytes_t1536);
            auto d_up = gpu.allocate(bytes_t3_256);
            auto d_rb_x = gpu.allocate(bytes_t3_256);
            auto d_rb_u = gpu.allocate(bytes_t3_256);
            auto d_rb_v = gpu.allocate(bytes_t3_256);
            auto d_concat = gpu.allocate(bytes_t3_768);
            auto d_se_scale = gpu.allocate(256 * sizeof(float));
            auto d_out = gpu.allocate(bytes_t3_256, true);

            const auto rec_ln = [&](const GpuBuffer& in, const NormW& nw, const GpuBuffer& out, std::uint32_t rows, std::uint32_t width) {
                const std::array bufs{in, nw.w, nw.b, out};
                const std::array push{width};
                gpu.dispatch("audio_layernorm_f32.comp", bufs, std::as_bytes(std::span(push)), rows);
            };
            const auto rec_pw = [&](const GpuBuffer& in, const LinearW& lw, const GpuBuffer& out,
                                    std::uint32_t rows, std::uint32_t in_c, std::uint32_t out_c, std::uint32_t act) {
                const std::array bufs{in, lw.w, lw.b, out};
                const std::array push{rows, in_c, out_c, act};
                gpu.dispatch("audio_spectral_pointwise_vec.comp", bufs, std::as_bytes(std::span(push)),
                             out_c / 32u, ceil_div(rows, 32u));
            };
            const auto rec_add = [&](const GpuBuffer& a, const GpuBuffer& b, const GpuBuffer& scale,
                                     const GpuBuffer& out, std::uint32_t count, std::uint32_t use_scale) {
                const std::array bufs{a, b, scale, out};
                const std::array push{count, use_scale};
                gpu.dispatch("audio_scale_add.comp", bufs, std::as_bytes(std::span(push)), ceil_div(count, 128u));
            };
            const auto rec_snake = [&](const GpuBuffer& in, const GpuBuffer& alpha, const GpuBuffer& out,
                                       std::uint32_t count, std::uint32_t ch) {
                const std::array bufs{in, alpha, out};
                const std::array push{count, ch};
                gpu.dispatch("audio_snake.comp", bufs, std::as_bytes(std::span(push)), ceil_div(count, 128u));
            };

            Signal result{T3, 1, 256, FloatArray(std::size_t{T3} * 256)};
            dispatch_and_wait([&] {
                for (const auto& layer : conf_layers) {
                    // FF1
                    rec_ln(d_x, layer.ff1_norm, d_n, T, 512);
                    rec_pw(d_n, layer.ff1_0, d_wide, T, 512, 1024, 1);
                    rec_pw(d_wide, layer.ff1_3, d_upd, T, 1024, 512, 0);
                    rec_add(d_x, d_upd, layer.ff1_scale, d_x, T * 512, 1);
                    // Attention
                    rec_ln(d_x, layer.attn_norm, d_n, T, 512);
                    rec_pw(d_n, layer.attn_in, d_wide, T, 512, 1536, 0);
                    {
                        const std::array abufs{d_wide, d_n};
                        const std::array<std::uint32_t, 4> apush{T, 512, 8, 0};
                        gpu.dispatch("audio_attention.comp", abufs, std::as_bytes(std::span(apush)), 8, T);
                    }
                    rec_pw(d_n, layer.attn_out, d_upd, T, 512, 512, 0);
                    rec_add(d_x, d_upd, layer.attn_scale, d_x, T * 512, 1);
                    // Conv
                    rec_ln(d_x, layer.conv_norm, d_n, T, 512);
                    rec_pw(d_n, layer.conv_in, d_wide, T, 512, 1024, 0);
                    {
                        const std::array gbufs{d_wide, d_n};
                        const std::array<std::uint32_t, 2> gpush{T, 512};
                        gpu.dispatch("audio_glu.comp", gbufs, std::as_bytes(std::span(gpush)), ceil_div(T * 512, 128u));
                    }
                    record_device_conv({T, 1, 512, d_n}, {T, 1, 512, d_upd}, layer.conv_dw, {7, 0}, {1, 1}, false, true, true);
                    rec_pw(d_upd, layer.conv_out, d_n, T, 512, 512, 0);
                    rec_add(d_x, d_n, layer.conv_scale, d_x, T * 512, 1);
                    // FF2
                    rec_ln(d_x, layer.ff2_norm, d_n, T, 512);
                    rec_pw(d_n, layer.ff2_0, d_wide, T, 512, 1024, 1);
                    rec_pw(d_wide, layer.ff2_3, d_upd, T, 1024, 512, 0);
                    rec_add(d_x, d_upd, layer.ff2_scale, d_x, T * 512, 1);
                    // Final norm
                    rec_ln(d_x, layer.final_norm, d_n, T, 512);
                    std::swap(d_x, d_n);
                }
                // Output norm + proj + ups_snake + ups.0
                rec_ln(d_x, out_norm, d_n, T, 512);
                rec_pw(d_n, out_proj, d_x, T, 512, 512, 0);
                rec_snake(d_x, ups_snake, d_n, T * 512, 512);
                record_device_conv({T, 1, 512, d_n}, {T3, 1, 256, d_up}, ups0, {1, 0}, {3, 1}, true, false, false, true);
                // 3 ResBlocks + SE + Concat
                for (std::uint32_t idx = 0; idx < 3; ++idx) {
                    const auto& rb = res_blocks[idx];
                    for (int s = 0; s < 3; ++s) {
                        const int dil = 1 + 2 * s;
                        const int pad1 = dil * (rb.kernel - 1) / 2;
                        const int pad2 = (rb.kernel - 1) / 2;
                        const auto& src_x = (s == 0) ? d_up : d_rb_x;
                        rec_snake(src_x, rb.s1[s], d_rb_u, T3 * 256, 256);
                        {
                            const std::array cbufs{d_rb_u, rb.c1[s].weight, rb.c1[s].bias, d_rb_v};
                            const ConvParameters p{0, static_cast<int>(T3), 1, 256, 0, static_cast<int>(T3), 1, 256,
                                                   rb.kernel, 1, 1, 1, pad1, 0, dil, 1, 0, 0, 0};
                            record_conv(cbufs, p);
                        }
                        rec_snake(d_rb_v, rb.s2[s], d_rb_u, T3 * 256, 256);
                        {
                            const std::array cbufs{d_rb_u, rb.c2[s].weight, rb.c2[s].bias, d_rb_v};
                            const ConvParameters p{0, static_cast<int>(T3), 1, 256, 0, static_cast<int>(T3), 1, 256,
                                                   rb.kernel, 1, 1, 1, pad2, 0, 1, 1, 0, 0, 0};
                            record_conv(cbufs, p);
                        }
                        rec_add(src_x, d_rb_v, rb.se0, d_rb_x, T3 * 256, 0);
                    }
                    {
                        const std::array sebufs{d_rb_x, rb.se0, rb.se2, d_se_scale};
                        const std::array<std::uint32_t, 3> sepush{T3, 256, 16};
                        gpu.dispatch("audio_se_scale.comp", sebufs, std::as_bytes(std::span(sepush)), 1);
                    }
                    {
                        const std::array catbufs{d_rb_x, d_se_scale, d_concat};
                        const std::array<std::uint32_t, 4> catpush{T3, 256, idx, 768};
                        gpu.dispatch("audio_se_concat.comp", catbufs, std::as_bytes(std::span(catpush)),
                                     ceil_div(T3 * 256, 128u));
                    }
                }
                rec_pw(d_concat, mrf_proj, d_rb_u, T3, 768, 256, 0);
                rec_snake(d_rb_u, pre2d_snake, d_out, T3 * 256, 256);
                ready_to_submit = true;
            });
            gpu.read(d_out, std::as_writable_bytes(std::span(result.data)));
            return result;
        } catch (const GpuResourceUnavailable&) {
            if (ready_to_submit) throw;
        } catch (const GpuAllocationLimit&) {
            if (ready_to_submit) throw;
        } catch (const std::bad_alloc&) {
            if (ready_to_submit) throw;
        }
        return std::nullopt;
    }

    FloatArray vocode(std::span<const float> features) {
        constexpr int width = AudioDecoder::feature_width;
        auto input_frames = static_cast<std::uint32_t>(features.size() / width);
        current_vocoder_rows = input_frames;
        const bool profile = std::getenv("MOSS_PROFILE") != nullptr;
        using PClock = std::chrono::steady_clock;
        const auto pnow = [&] { return profile ? PClock::now() : PClock::time_point{}; };
        const auto pms = [](PClock::time_point a, PClock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto t0 = pnow();
        Signal x{input_frames, 1, width, norm(vocoder, "vocoder.conv_pre.input_norm.norm", features)};
        auto frontend = device_vocoder_frontend(x);
        x = frontend ? std::move(*frontend) : host_vocoder_frontend(x);
        const auto t1 = pnow();
        auto t2 = t1;
        if (auto device_mrf = try_device_conformer_and_mrf(x)) {
            x = std::move(*device_mrf);
            t2 = pnow();
        } else {
            for (int layer = 0; layer < 4; ++layer)
                x = conformer(std::move(x), "vocoder.conv_pre.blocks." + std::to_string(layer));
            normalize_into(vocoder, "vocoder.conv_pre.output_norm.norm", x.data, x.data);
            x = conv(x, "vocoder.conv_pre.output_proj");
            t2 = pnow();
            snake(x, "vocoder.ups_snakes.0");
            x = conv(x, "vocoder.ups.0", {1, 0}, {3, 1}, {1, 1}, true);
            {
                Signal concatenated{x.time, 1, x.channels * 3, FloatArray(x.data.size() * 3)};
                {
                    auto scratch = prepare_residual_scratch(x);
                    for (int index = 0; index < 3; ++index) {
                        auto block = resblock(x, "vocoder.resblocks." + std::to_string(index), 3 + 4 * index, scratch);
                        for (std::uint32_t t = 0; t < x.time; ++t) {
                            auto offset = std::size_t{t} * x.channels;
                            auto target = std::size_t{t} * concatenated.channels + index * x.channels;
                            std::copy_n(block.data.data() + offset, x.channels, concatenated.data.data() + target);
                        }
                    }
                }
                x = conv(concatenated, "vocoder.mrf_concat_projs.0");
            }
            snake(x, "vocoder.pre_2d_snake");
        }
        const auto t3 = pnow();
        x = spectral_convnet(x);
        const auto t4 = pnow();
        auto waveform = inverse_spectrum(x, tensor_values(vocoder.at("vocoder.istft_window")), std::size_t{input_frames} * 960);
        const auto t5 = pnow();
        gpu.finish_pipeline_prewarm();
        if (profile) {
            std::cerr << "[PROFILE:vocoder] rows=" << input_frames
                      << " front=" << pms(t0, t1) << "ms"
                      << " conf=" << pms(t1, t2) << "ms"
                      << " mrf=" << pms(t2, t3) << "ms"
                      << " spec=" << pms(t3, t4) << "ms"
                      << " istft=" << pms(t4, t5) << "ms\n";
        }
        return waveform;
    }
};

AudioDecoder::AudioDecoder(const std::filesystem::path& asset_dir, Gpu& gpu)
    : impl_(std::make_unique<Impl>(asset_dir, gpu)) {}

AudioDecoder::~AudioDecoder() = default;

void AudioDecoder::prewarm_codec_projection() {
    impl_->prewarm_codec_projection();
}

namespace {
void check_code_shape(std::span<const std::int32_t> codes, std::size_t frames, std::size_t codebooks) {
    if (!frames || frames > AudioDecoder::max_code_frames || !codebooks || codebooks > 32 || codes.size() != frames * codebooks)
        throw std::invalid_argument("MOSS codes must contain 1–1500 frames of 1–32 codebooks");
}
}

std::vector<float> AudioDecoder::features(std::span<const std::int32_t> codes, std::size_t frames,
                                          std::size_t codebooks) {
    check_code_shape(codes, frames, codebooks);
    impl_->gpu.finish_pipeline_prewarm(PipelinePrewarmUse::CodecProjection);
    return impl_->features(codes, static_cast<std::uint32_t>(frames), static_cast<std::uint32_t>(codebooks));
}

std::vector<float> AudioDecoder::vocode(std::span<const float> features) {
    if (features.empty() || features.size() % feature_width != 0 || features.size() / feature_width > max_code_frames * 4)
        throw std::invalid_argument("MOSS vocoder expects 1–6000 rows of 768 features");
    return impl_->vocode(features);
}

std::vector<float> AudioDecoder::decode(std::span<const std::int32_t> codes, std::size_t frames,
                                        std::size_t codebooks, bool release_codec_weights) {
    check_code_shape(codes, frames, codebooks);
    impl_->gpu.finish_pipeline_prewarm(PipelinePrewarmUse::CodecProjection);
    impl_->prepare_frontend_during_codec(static_cast<std::uint32_t>(frames * 4));
    try {
        auto decoded_features = impl_->features(codes, static_cast<std::uint32_t>(frames), static_cast<std::uint32_t>(codebooks));
        if (release_codec_weights && !impl_->gpu.is_cpu()) {
            impl_->gpu.clear_resident();
        }
        return vocode(decoded_features);
    } catch (...) {
        // The primary decode error takes precedence. Quiesce any compiler
        // that was started before codec or vocoder processing failed.
        try {
            impl_->gpu.finish_pipeline_prewarm();
        } catch (...) {
        }
        throw;
    }
}

}  // namespace moss
