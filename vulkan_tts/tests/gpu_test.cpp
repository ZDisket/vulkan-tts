#include "assets.hpp"
#include "cpu_prefill.hpp"
#include "cpu_prefill_tail.hpp"
#include "gpu.hpp"
#include "half_bulk.hpp"
#include "sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#ifdef __linux__
#include <cstdlib>
#include <fstream>
#include <optional>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

using moss::DType;
using moss::Gpu;
using moss::Tensor;

void expect_close(std::span<const float> result, std::span<const float> expected) {
    if (result.size() != expected.size()) {
        throw std::runtime_error("Wrong Vulkan output size");
    }
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto tolerance = 0.0001f * std::max(1.0f, std::abs(expected[i]));
        if (!(std::abs(result[i] - expected[i]) <= tolerance)) {
            throw std::runtime_error("Vulkan mismatch at " + std::to_string(i) + ": " +
                                     std::to_string(result[i]) + " versus " + std::to_string(expected[i]));
        }
    }
}

std::vector<float> reference(std::uint32_t rows, std::uint32_t cols, std::uint32_t batch,
                             std::span<const float> weights, std::span<const float> input) {
    std::vector<float> output(std::size_t{batch} * rows);
    for (std::uint32_t sample = 0; sample < batch; ++sample) {
        for (std::uint32_t row = 0; row < rows; ++row) {
            for (std::uint32_t col = 0; col < cols; ++col) {
                output[std::size_t{sample} * rows + row] +=
                    weights[std::size_t{row} * cols + col] * input[std::size_t{sample} * cols + col];
            }
        }
    }
    return output;
}

void test_projection(Gpu& gpu, std::uint32_t rows, std::uint32_t cols, std::uint32_t batch,
                     bool compare_tiled_bits = false) {
    const auto count = std::size_t{rows} * cols;
    std::vector<float> input(std::size_t{batch} * cols);
    std::vector<float> floats(count), halves(count), quantized(count), scales(rows);
    std::vector<std::uint16_t> packed_halves(count);
    std::vector<std::int8_t> packed_int8(count);
    constexpr std::array<std::uint16_t, 6> half_patterns = {0x0000u, 0x3800u, 0xbc00u, 0xc000u, 0x3000u, 0x3e00u};
    constexpr std::array<float, 6> half_values = {0.0f, 0.5f, -1.0f, -2.0f, 0.125f, 1.5f};
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>((i * 13) % 17) - 8) / 7.0f;
    }
    for (std::uint32_t row = 0; row < rows; ++row) {
        scales[row] = 0.01f * static_cast<float>(row % 7u + 1u);
    }
    for (std::size_t i = 0; i < count; ++i) {
        floats[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 14.0f;
        halves[i] = half_values[i % half_values.size()];
        packed_halves[i] = half_patterns[i % half_patterns.size()];
        packed_int8[i] = static_cast<std::int8_t>(static_cast<int>((i * 73u) % 255u) - 127);
        quantized[i] = static_cast<float>(packed_int8[i]) * scales[i / cols];
    }
    const Tensor f32{DType::F32, {rows, cols}, std::as_bytes(std::span(floats)), {}};
    const Tensor f16{DType::F16, {rows, cols}, std::as_bytes(std::span(packed_halves)), {}};
    const Tensor i8{DType::I8, {rows, cols}, std::as_bytes(std::span(packed_int8)), scales};
    expect_close(gpu.project(f32, input, batch), reference(rows, cols, batch, floats, input));
    expect_close(gpu.project(f16, input, batch), reference(rows, cols, batch, halves, input));
    expect_close(gpu.project(i8, input, batch), reference(rows, cols, batch, quantized, input));
    const std::array matrices{&f16, &i8};
    const auto fused = gpu.project_many(matrices, input, batch);
    expect_close(fused[0], reference(rows, cols, batch, halves, input));
    expect_close(fused[1], reference(rows, cols, batch, quantized, input));
    if (compare_tiled_bits) {
        const auto activations = gpu.upload(std::as_bytes(std::span(input)));
        const auto row_scales = gpu.upload(std::as_bytes(std::span(scales)));
        std::vector<float> portable(std::size_t{batch} * rows);
        const auto output = gpu.allocate(portable.size() * sizeof(float), true);
        for (std::size_t i = 0; i < matrices.size(); ++i) {
            const std::array buffers{gpu.resident(*matrices[i]), activations, output, row_scales};
            const std::array<std::uint32_t, 4> push{rows, cols, i == 0 ? 0u : 2u, batch};
            gpu.begin();
            gpu.dispatch("matmul.comp", buffers, std::as_bytes(std::span(push)), (rows + 15) / 16, (batch + 15) / 16);
            gpu.submit();
            gpu.read(output, std::as_writable_bytes(std::span(portable)));
            const auto same_bits = [](float a, float b) {
                return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
            };
            if (!std::equal(portable.begin(), portable.end(), fused[i].begin(), fused[i].end(), same_bits)) {
                throw std::runtime_error("Tiled projection changed the portable result bits");
            }
        }
    }
    gpu.clear_resident();
}

void test_cpu_convolutions(Gpu& gpu) {
    // A partial final workgroup and a slice starting away from row zero
    // exercise the software kernels' channel packing and transpose phases.
    std::mt19937 random(8274);
    auto upload = [&](std::size_t size) {
        std::vector<float> values(size);
        for (auto& value : values) value = (static_cast<int>(random() % 5001) - 2500) / 1753.0f;
        return gpu.upload(std::as_bytes(std::span(values)));
    };
    auto compare = [&](std::string_view original, std::string_view optimized,
                       const std::array<moss::GpuBuffer, 3>& inputs, auto push, std::size_t size,
                       std::array<unsigned, 3> original_groups, std::array<unsigned, 3> optimized_groups) {
        auto dispatch = [&](std::string_view shader, std::array<unsigned, 3> groups) {
            const auto output = gpu.allocate(size * sizeof(float), true);
            const std::array buffers{inputs[0], inputs[1], inputs[2], output};
            gpu.begin();
            gpu.dispatch(shader, buffers, std::as_bytes(std::span(push)), groups[0], groups[1], groups[2]);
            gpu.submit();
            std::vector<std::uint32_t> bits(size);
            gpu.read(output, std::as_writable_bytes(std::span(bits)));
            return bits;
        };
        if (dispatch(original, original_groups) != dispatch(optimized, optimized_groups)) {
            throw std::runtime_error("Convolution output bits differ for " + std::string(optimized));
        }
    };
    constexpr unsigned rows = 519, input_channels = 32, output_channels = 64;
    const std::array pointwise_inputs{upload(rows * input_channels), upload(input_channels * output_channels),
                                      upload(output_channels)};
    const std::array frequency_inputs{upload(7 * 5 * input_channels), upload(2 * 4 * 3 * input_channels), upload(2)};
    const std::array spatial_inputs{upload(7 * 5 * 128), upload(64 * 3 * 3 * 128), upload(64)};
    for (unsigned activation : {0u, 1u}) {
        compare("audio_pointwise.comp", "audio_pointwise_cpu.comp", pointwise_inputs,
                std::array{rows, input_channels, output_channels, activation}, rows * output_channels,
                {4, 33, 1}, {2, 33, 1});
        // Seven input rows starting at 3, eleven output rows starting at 5,
        // a 4x3 transposed kernel with stride 2 in both dimensions.
        const std::array<int, 19> parameters{3, 7, 5, input_channels, 5, 11, 9, 2,
                                              4, 3, 2, 2, 1, 1, 1, 1, 1, 0, static_cast<int>(activation)};
        compare("audio_conv.comp", "audio_frequency_cpu.comp", frequency_inputs, parameters,
                11 * 9 * 2, {2, 1, 4}, {1, 1, 4});
        for (int transpose : {0, 1}) {
            int stride = transpose ? 2 : 1;
            unsigned groups = transpose ? 2 : 7;
            unsigned phases = stride * stride;
            const std::array<int, 19> spatial{3, 7, 5, 128, 5, 11, 9, 64,
                                              3, 3, stride, stride, 1, 1, 1, 1, transpose, 0,
                                              static_cast<int>(activation)};
            compare("audio_conv.comp", "audio_spatial_cpu.comp", spatial_inputs, spatial,
                    11 * 9 * 64, {groups, 4, phases}, {groups, 2, phases});
        }
    }
}

void test_wide_matrix_tiles(Gpu& gpu) {
    if (!gpu.supports_packed_matrix_tiles()) return;
    constexpr std::uint32_t rows = 1024, cols = 2048;
    std::vector<std::uint16_t> fp16(std::size_t{rows} * cols);
    std::vector<std::int8_t> int8(fp16.size());
    std::vector<float> scales(rows);
    for (std::size_t i = 0; i < fp16.size(); ++i) {
        fp16[i] = static_cast<std::uint16_t>(0x2900u + i * 17u % 1024u + ((i & 1u) << 15));
        int8[i] = static_cast<std::int8_t>(static_cast<int>((i * 29u + 7u) % 256u) - 128);
    }
    for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<float>(i % 7u + 1u) / 197.0f;
    const Tensor f16{DType::F16, {rows, cols}, std::as_bytes(std::span(fp16)), {}};
    const Tensor i8{DType::I8, {rows, cols}, std::as_bytes(std::span(int8)), scales};
    gpu.prepare_projection(f16);
    gpu.prepare_projection(i8);
    const auto row_scales = gpu.upload(std::as_bytes(std::span(scales)));
    for (const auto batch : {127u, 128u, 225u, 256u}) {
        std::vector<float> samples(std::size_t{batch} * cols);
        for (std::size_t i = 0; i < samples.size(); ++i) {
            samples[i] = static_cast<float>(static_cast<int>((i * 137u + 11u) % 617u) - 308) / 193.0f;
        }
        const auto input = gpu.upload(std::as_bytes(std::span(samples)));
        std::vector<std::uint32_t> reference(std::size_t{batch} * rows), actual(reference.size());
        const auto output = gpu.allocate(reference.size() * sizeof(float), true);
        for (const auto* tensor : {&f16, &i8}) {
            const bool quantized = tensor->dtype == DType::I8;
            const auto resident = gpu.resident(*tensor);
            const std::array push{rows, cols, quantized ? 2u : 0u, batch};
            gpu.begin();
            gpu.dispatch(quantized ? "matmul_nvidia_i8.comp" : "matmul_nvidia_f16.comp",
                         std::array{resident, input, output, row_scales}, std::as_bytes(std::span(push)),
                         rows / 32, (batch + 31) / 32);
            gpu.submit();
            gpu.read(output, std::as_writable_bytes(std::span(reference)));
            gpu.begin();
            gpu.record_project(*tensor, input, output, batch);
            gpu.submit();
            gpu.read(output, std::as_writable_bytes(std::span(actual)));
            if (actual != reference) throw std::runtime_error("Wide matrix tile changed the projection bits");
        }
    }
    gpu.clear_resident();
}

void test_fused_attention_cache(Gpu& gpu, std::uint32_t batch, std::uint32_t start, bool rope) {
    constexpr std::uint32_t query_heads = 16, key_heads = 8, width = 128;
    std::mt19937 rng(931);
    const auto capacity = start + batch + 3;
    std::vector<float> q(std::size_t{batch} * query_heads * width);
    std::vector<float> k(std::size_t{batch} * key_heads * width), v(k.size());
    std::vector<float> qnorm(width), knorm(width), rotations(std::size_t{capacity} * width);
    const auto populate = [&](std::span<float> vec, unsigned range) {
        for (auto& sample : vec) {
            const auto uniform = static_cast<int>(rng() % (2 * range + 1)) - static_cast<int>(range);
            sample = static_cast<float>(uniform) / 8191.0f;
        }
    };
    const auto edge = [](std::span<float> values) {
        constexpr std::array prefix{0.0f, -0.0f, 0x1p-25f, -0x1p-25f, 0x1.8p-24f, -0x1.8p-24f,
                                    0x1p-14f, -0x1p-14f, 0x1.ffcp15f, -0x1.ffcp15f};
        std::copy(prefix.begin(), prefix.end(), values.begin());
    };
    populate(q, 65536);
    populate(k, 65536);
    populate(v, 65536);
    populate(qnorm, 8191);
    populate(knorm, 8191);
    populate(rotations, 8191);
    edge(q);
    edge(k);
    edge(v);
    std::fill_n(q.begin() + width, width, 0.0f);
    std::fill_n(k.begin() + width, width, -0.0f);
    moss::round_to_fp16(qnorm);
    moss::round_to_fp16(knorm);
    moss::round_to_fp16(rotations);
    const auto qw = gpu.upload(std::as_bytes(std::span(qnorm)));
    const auto kw = gpu.upload(std::as_bytes(std::span(knorm)));
    const auto value = gpu.upload(std::as_bytes(std::span(v)));
    const auto rotation = gpu.upload(std::as_bytes(std::span(rotations)));

    const auto vector_buffer = [&](std::span<const float> data) {
        auto buffer = gpu.allocate(data.size_bytes(), true);
        gpu.write(buffer, std::as_bytes(data));
        return buffer;
    };
    const auto qa = vector_buffer(q), qb = vector_buffer(q);
    const auto ka = gpu.upload(std::as_bytes(std::span(k))), kb = gpu.upload(std::as_bytes(std::span(k)));
    const std::vector<std::uint32_t> sentinel(std::size_t{capacity} * key_heads * width / 2, 0xdeadbeefu);
    const auto cache_buffer = [&] {
        auto buffer = gpu.allocate(sentinel.size() * sizeof(std::uint32_t), true);
        gpu.write(buffer, std::as_bytes(std::span(sentinel)));
        return buffer;
    };
    const auto keys_a = cache_buffer(), values_a = cache_buffer();
    const auto keys_b = cache_buffer(), values_b = cache_buffer();
    constexpr std::array norm_push{width, 1u, 0u};
    const std::array cache_push{batch, start, std::uint32_t(rope)};
    const std::array fused_push{start, std::uint32_t(rope)};
    gpu.begin();
    gpu.dispatch("tts_norm.comp", std::array{qa, qw, qa}, std::as_bytes(std::span(norm_push)), batch * query_heads);
    gpu.dispatch("tts_norm.comp", std::array{ka, kw, ka}, std::as_bytes(std::span(norm_push)), batch * key_heads);
    gpu.dispatch("tts_cache.comp", std::array{qa, ka, value, keys_a, values_a, rotation},
                 std::as_bytes(std::span(cache_push)), rope ? 8 : 2, batch);
    gpu.submit();
    gpu.begin();
    const std::array bindings{qb, kb, value, qw, kw, keys_b, values_b, rotation};
    if (gpu.supports_cpu_norm_cache()) {
        if (!gpu.try_record_cpu_norm_cache(bindings, batch, start, rope)) {
            throw std::runtime_error("Supported CPU normalization and cache fusion did not record");
        }
    } else {
        gpu.dispatch("tts_norm_cache.comp", bindings, std::as_bytes(std::span(fused_push)), query_heads + key_heads, batch);
    }
    gpu.submit();

    const auto equal = [&](const moss::GpuBuffer& expected, const moss::GpuBuffer& actual, std::string_view output) {
        std::vector<std::uint32_t> a(expected.size() / sizeof(std::uint32_t)), b(a.size());
        gpu.read(expected, std::as_writable_bytes(std::span(a)));
        gpu.read(actual, std::as_writable_bytes(std::span(b)));
        if (const auto m = std::mismatch(a.begin(), a.end(), b.begin()); m.first != a.end()) {
            const auto i = m.first - a.begin();
            throw std::runtime_error(std::string(output) + " mismatched at " + std::to_string(i) +
                                     " " + std::to_string(*m.first) + " versus " + std::to_string(*m.second));
        }
    };
    equal(qa, qb, "query");
    equal(keys_a, keys_b, "key cache");
    equal(values_a, values_b, "value cache");
    if (batch == 1 && !rope && start <= 32 && gpu.supports_local_attention()) {
        const std::vector<float> output_seed(q.size() + 3, 19.0f);
        const auto reference = vector_buffer(output_seed), fused = vector_buffer(output_seed);
        const std::array push{start};
        gpu.begin();
        gpu.dispatch("tts_attention.comp", std::array{qb, keys_b, values_b, reference}, std::as_bytes(std::span(push)), query_heads);
        gpu.submit();

        gpu.write(qb, std::as_bytes(std::span(q)));
        for (const auto& cache : {keys_b, values_b}) gpu.write(cache, std::as_bytes(std::span(sentinel)));
        gpu.begin_reusable(2, 12);
        const std::array local{qb, kb, value, qw, kw, keys_b, values_b, fused};
        auto alias = local;
        alias.back() = qb;
        if (gpu.try_record_local_attention(alias, start) || gpu.try_record_local_attention(local, 33) ||
            !gpu.try_record_local_attention(local, start)) {
            throw std::runtime_error("Local attention admission, bounds or alias guard failed");
        }
        const auto recording = gpu.finish_reusable();
        gpu.replay(recording);
        equal(reference, fused, "local attention output and padding");
        equal(qa, qb, "local attention query");
        equal(keys_a, keys_b, "local attention key cache");
        equal(values_a, values_b, "local attention value cache");
    }
    if (batch == 1 && rope && gpu.supports_global_replay()) {
        const auto frame = gpu.allocate((query_heads * width + 1u) * sizeof(float), true);
        gpu.write(frame, std::as_bytes(std::span(&start, 1)), query_heads * width * sizeof(float));
        gpu.write(qb, std::as_bytes(std::span(q)));
        for (const auto& cache : {keys_b, values_b}) gpu.write(cache, std::as_bytes(std::span(sentinel)));
        constexpr std::array recorded_push{0u, 1u};
        gpu.begin();
        gpu.dispatch("tts_norm_cache_position.comp", std::array{qb, kb, value, qw, kw, keys_b, values_b, rotation, frame},
                     std::as_bytes(std::span(recorded_push)), query_heads + key_heads);
        gpu.submit();
        equal(qa, qb, "recorded query");
        equal(keys_a, keys_b, "recorded key cache");
        equal(values_a, values_b, "recorded value cache");
    }

}

void test_split_attention(Gpu& gpu) {
    constexpr std::uint32_t heads = 16, width = 128, capacity = 1025;
    constexpr std::size_t query_size = heads * width;
    std::mt19937 rng(652);
    const auto half = [&] {
        return static_cast<std::uint16_t>(0x2400u + rng() % 7168u + ((rng() & 1u) << 15));
    };
    std::vector<float> query_data(query_size);
    std::vector<std::uint32_t> keys_data(capacity * heads * width / 4), values_data(keys_data.size());
    for (auto& value : query_data) value = moss::fp16_to_float(half());
    const auto pack = [&] {
        const auto low = half();
        const auto high = half();
        return (std::uint32_t{high} << 16) | low;
    };
    for (auto& value : keys_data) value = pack();
    for (auto& value : values_data) value = pack();
    const auto q = gpu.upload(std::as_bytes(std::span(query_data)));
    const auto k = gpu.upload(std::as_bytes(std::span(keys_data)));
    const auto v = gpu.upload(std::as_bytes(std::span(values_data)));
    const auto scratch = gpu.allocate(capacity * heads * sizeof(float));
    const auto small_scratch = gpu.allocate(256 * heads * sizeof(float) - 4);
    const auto output = gpu.allocate(query_size * sizeof(float), true);
    gpu.begin_reusable(2, 6);
    if (gpu.try_record_split_attention(q, k, v, scratch, output, capacity)) {
        throw std::runtime_error("Split attention did not reserve descriptors for fallback");
    }
    const std::array portable_push{capacity - 1};
    gpu.dispatch("tts_attention.comp", std::array{q, k, v, output}, std::as_bytes(std::span(portable_push)), heads);
    const auto portable = gpu.finish_reusable();
    gpu.replay(portable);
    if (gpu.supports_packed_matrix_tiles()) {
        constexpr std::uint32_t batch = 128;
        constexpr std::array start{capacity - batch};
        std::vector<float> queries(batch * query_size);
        for (auto& value : queries) value = moss::fp16_to_float(half());
        const auto prompt = gpu.upload(std::as_bytes(std::span(queries)));
        const auto result = gpu.allocate(queries.size() * sizeof(float), true);
        const auto run = [&](std::string_view shader) {
            gpu.begin();
            gpu.dispatch(shader, std::array{prompt, k, v, result}, std::as_bytes(std::span(start)), heads, batch);
            gpu.submit();
            std::vector<std::uint32_t> words(queries.size());
            gpu.read(result, std::as_writable_bytes(std::span(words)));
            return words;
        };
        const auto selected = gpu.prepare_prefill_attention_shader();
        if (selected == "tts_attention.comp" || run("tts_attention.comp") != run(selected)) {
            throw std::runtime_error("NVIDIA batched prompt attention changed output bits or fell back");
        }
    }
    if (gpu.supports_global_replay()) {
        const auto frame = gpu.allocate((query_size + 1u) * sizeof(float), true);
        constexpr std::array unused_push{0u};
        gpu.begin_reusable(1, 5);
        gpu.dispatch("tts_attention_position.comp", std::array{q, k, v, output, frame},
                     std::as_bytes(std::span(unused_push)), heads);
        const auto short_recording = gpu.finish_reusable();
        for (const std::uint32_t visible : {1u, 17u, 95u, 255u}) {
            const auto position = visible - 1;
            gpu.write(frame, std::as_bytes(std::span(&position, 1)), query_size * sizeof(float));
            gpu.replay(short_recording);
            std::array<std::uint32_t, query_size> actual{}, expected{};
            gpu.read(output, std::as_writable_bytes(std::span(actual)));
            gpu.begin();
            gpu.dispatch("tts_attention.comp", std::array{q, k, v, output}, std::as_bytes(std::span(&position, 1)), heads);
            gpu.submit();
            gpu.read(output, std::as_writable_bytes(std::span(expected)));
            if (actual != expected) throw std::runtime_error("Recorded attention changed output bits");
        }
    }
    if (gpu.supports_cpu_attention()) {
        constexpr auto minimum = Gpu::cpu_attention_min_visible;
        constexpr auto maximum = Gpu::cpu_attention_max_visible;
        gpu.begin();
        if (gpu.try_record_cpu_attention(q, k, v, output, minimum - 2, 1) ||
            gpu.try_record_cpu_attention(q, k, v, output, maximum, 1) ||
            gpu.try_record_cpu_attention(q, k, v, output, minimum - 1, 3) ||
            gpu.try_record_cpu_attention(q, k, v, q, minimum - 1, 1)) {
            throw std::runtime_error("Long CPU attention accepted an unsupported context, batch or alias");
        }
        gpu.cancel();
        for (const auto visible : {minimum, capacity}) {
            const std::array push{visible - 1};
            gpu.begin();
            gpu.dispatch("tts_attention.comp", std::array{q, k, v, output}, std::as_bytes(std::span(push)), heads);
            gpu.submit();
            std::array<std::uint32_t, query_size> expected{}, actual{};
            gpu.read(output, std::as_writable_bytes(std::span(expected)));
            gpu.begin_reusable(1, 4);
            if (!gpu.try_record_cpu_attention(q, k, v, output, visible - 1, 1)) {
                throw std::runtime_error("Supported long CPU attention did not record");
            }
            gpu.replay(gpu.finish_reusable());
            gpu.read(output, std::as_writable_bytes(std::span(actual)));
            if (actual != expected) throw std::runtime_error("Long CPU attention changed output bits");
        }

        // Cover a partial final prompt batch with full-precision query components.
        constexpr auto batch = 13u;
        constexpr auto start = capacity - batch;
        std::vector<float> prompt(query_size * batch);
        for (auto& value : prompt) {
            const auto bits = static_cast<std::uint32_t>(rng());
            value = std::bit_cast<float>((bits & 0x807fffffu) | ((113u + bits % 17u) << 23));
        }
        const auto prompt_q = gpu.upload(std::as_bytes(std::span(prompt)));
        const auto prompt_output = gpu.allocate(prompt.size() * sizeof(float), true);
        std::vector<std::uint32_t> expected(prompt.size()), actual(prompt.size());
        constexpr std::array push{start};
        gpu.begin();
        gpu.dispatch("tts_attention.comp", std::array{prompt_q, k, v, prompt_output}, std::as_bytes(std::span(push)), heads, batch);
        gpu.submit();
        gpu.read(prompt_output, std::as_writable_bytes(std::span(expected)));

        {
            Gpu::CpuPrefillScope short_prompt(gpu, 61, true);
            gpu.begin_reusable(1, 5);
            if (gpu.try_record_cpu_attention(prompt_q, k, v, prompt_output, 0, batch)) {
                throw std::runtime_error("Cold short prompt unexpectedly compiled batched attention");
            }
            gpu.cancel();
        }

        {
            Gpu::CpuPrefillScope long_prompt(gpu, capacity, true);
            gpu.begin_reusable(1, 3);
            if (gpu.try_record_cpu_attention(prompt_q, k, v, prompt_output, start, batch)) {
                throw std::runtime_error("Batched CPU attention exceeded descriptor capacity");
            }
            gpu.cancel();
            gpu.begin_reusable(1, 5);
            if (gpu.try_record_cpu_attention(prompt_q, k, v, prompt_q, start, batch) ||
                gpu.try_record_cpu_attention(prompt_q, k, v, prompt_output, maximum - batch + 1, batch) ||
                !gpu.try_record_cpu_attention(prompt_q, k, v, prompt_output, start, batch)) {
                throw std::runtime_error("Batched CPU attention did not observe prompt eligibility");
            }
            gpu.replay(gpu.finish_reusable());
            if (long_prompt.retry_batched_attention()) throw std::runtime_error("Finite attention requested a replay");
        }
        gpu.read(prompt_output, std::as_writable_bytes(std::span(actual)));
        if (actual != expected) throw std::runtime_error("Batched CPU attention changed output bits");

        gpu.begin();
        if (gpu.try_record_cpu_attention(prompt_q, k, v, prompt_output, 0, batch)) {
            throw std::runtime_error("Batched CPU attention escaped the prompt scope");
        }
        gpu.cancel();
        auto nan_keys = keys_data;
        nan_keys.front() = 0x7e01fe02u;
        const auto invalid_keys = gpu.upload(std::as_bytes(std::span(nan_keys)));
        {
            Gpu::CpuPrefillScope short_prompt(gpu, 61, true);
            gpu.begin();
            if (!gpu.try_record_cpu_attention(prompt_q, invalid_keys, v, prompt_output, 0, batch)) {
                throw std::runtime_error("Warm short prompt did not reuse batched attention");
            }
            gpu.submit();
            if (!short_prompt.retry_batched_attention() || short_prompt.retry_batched_attention()) {
                throw std::runtime_error("Exceptional attention did not request one portable replay");
            }
            gpu.begin();
            if (gpu.try_record_cpu_attention(prompt_q, k, v, prompt_output, 0, batch)) {
                throw std::runtime_error("Portable replay reentered batched attention");
            }
            gpu.cancel();
        }
    }
    for (const auto visible : {255u, 256u, capacity}) {
        gpu.begin();
        if (gpu.try_record_split_attention(q, k, v, small_scratch, output, visible) ||
            gpu.try_record_split_attention(q, k, v, v, output, visible) ||
            gpu.try_record_split_attention(q, k, v, scratch, q, visible) ||
            gpu.try_record_split_attention(q, k, v, scratch, output, std::numeric_limits<std::uint32_t>::max())) {
            throw std::runtime_error("Split attention selected invalid buffers or a dispatch outside device limits");
        }
        const auto used_split = gpu.try_record_split_attention(q, k, v, scratch, output, visible);
        if (used_split && (visible < 256 || gpu.is_cpu())) {
            throw std::runtime_error("Split attention selected an unsupported context or device");
        }
        if (!used_split) {
            gpu.cancel();
            continue;
        }
        gpu.submit();
        std::array<std::uint32_t, query_size> actual{}, expected{};
        gpu.read(output, std::as_writable_bytes(std::span(actual)));
        const std::array push{visible - 1};
        gpu.begin();
        gpu.dispatch("tts_attention.comp", std::array{q, k, v, output}, std::as_bytes(std::span(push)), heads);
        gpu.submit();
        gpu.read(output, std::as_writable_bytes(std::span(expected)));
        if (actual != expected) throw std::runtime_error("Split attention changed output bits");
    }
}

void test_rvq_half_accumulation() {
    struct RestoreEnvironment {
        std::fenv_t original;
        RestoreEnvironment() {
            if (std::fegetenv(&original) != 0) throw std::runtime_error("Could not save floating-point environment");
        }
        ~RestoreEnvironment() { std::fesetenv(&original); }
    } restore;

    constexpr std::array<std::uint16_t, 16> half_values{
        0, 0x8000, 0x0001, 0x8001, 0x03ff, 0x8400, 0x3555, 0xb555,
        0x3c00, 0xbc00, 0x1234, 0x9abc, 0x7bff, 0xfbff, 0x0001, 0x7bff};
    const auto equal_bits = [](const auto& a, const auto& b) {
        return std::equal(a.begin(), a.end(), b.begin(), [](float first, float second) {
            return std::bit_cast<std::uint32_t>(first) == std::bit_cast<std::uint32_t>(second);
        });
    };
    for (int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        if (std::fesetround(mode) != 0) throw std::runtime_error("Could not set RVQ test rounding mode");
        for (bool exceptional : {false, true}) {
            auto packed = half_values;
            std::array<float, half_values.size()> initial, scratch;
            for (std::size_t i = 0; i < initial.size(); ++i) initial[i] = moss::fp16_to_float(half_values[i]);
            if (exceptional) {
                initial[0] = std::bit_cast<float>(0x7fc12345u);
                packed[0] = 0xfe01u;
                initial[1] = std::numeric_limits<float>::infinity();
                packed[1] = 0xfc00u;
                packed[2] = 0x7c01u;
            }
            const auto scalar = [&](auto& output) {
                for (std::size_t i = 0; i < output.size(); ++i) {
                    output[i] = moss::round_to_fp16(output[i] + moss::fp16_to_float(packed[i]));
                }
            };
            auto expected = initial;
            std::feclearexcept(FE_ALL_EXCEPT);
            std::feraiseexcept(FE_DIVBYZERO);
            scalar(expected);
            const int flags = std::fetestexcept(FE_ALL_EXCEPT);

            auto actual = initial;
            std::feclearexcept(FE_ALL_EXCEPT);
            std::feraiseexcept(FE_DIVBYZERO);
            const bool accepted = moss::try_accumulate_fp16_row(std::as_bytes(std::span(packed)), actual, scratch);
            if (accepted == exceptional) throw std::runtime_error("RVQ selected the wrong half accumulation path");
            if (!accepted) {
                if (!equal_bits(initial, actual)) throw std::runtime_error("RVQ modified rejected input");
                scalar(actual);
            }
            if (!equal_bits(expected, actual) || flags != std::fetestexcept(FE_ALL_EXCEPT)) {
                throw std::runtime_error("RVQ half accumulation changed bits or floating-point flags");
            }
        }
    }
}

void test_codec_normalization(Gpu& gpu) {
    constexpr std::uint32_t width = 768;
    constexpr std::uint32_t rows = 128;
    std::mt19937 rng(4817);
    std::vector<float> input(width * rows);
    std::vector<std::uint16_t> weights(width), biases(width);
    for (auto& v : input) v = moss::round_to_fp16((static_cast<int>(rng() % 65536) - 32768) / 8192.0f);
    for (auto& w : weights) w = static_cast<std::uint16_t>(0x3700u + rng() % 2048u);
    for (auto& b : biases) b = static_cast<std::uint16_t>(0xb200u + rng() % 2048u);
    const auto out = gpu.allocate(input.size() * sizeof(float), true);
    const std::array buffers{gpu.upload(std::as_bytes(std::span(input))),
                             gpu.upload(std::as_bytes(std::span(weights))),
                             gpu.upload(std::as_bytes(std::span(biases))), out};
    gpu.begin();
    gpu.dispatch("codec_norm.comp", buffers, std::as_bytes(std::span(&width, 1)), rows);
    gpu.submit();
    std::vector<float> actual(input.size());
    gpu.read(out, std::as_writable_bytes(std::span(actual)));
    for (std::uint32_t r = 0; r < rows; ++r) {
        auto row = std::span(input).subspan(r * width, width);
        const float mean = std::accumulate(row.begin(), row.end(), 0.0f) / width;
        float variance = 0.0f;
        for (float x : row) {
            // Each product rounds before addition in the codec reference.
            volatile float square = (x - mean) * (x - mean);
            variance += square;
        }
        const float inverse = 1.0f / std::sqrt(variance / width + 1e-5f);
        for (std::uint32_t c = 0; c < width; ++c) {
            volatile float scaled = (row[c] - mean) * inverse * moss::fp16_to_float(weights[c]);
            const float expected = moss::round_to_fp16(scaled + moss::fp16_to_float(biases[c]));
            if (expected != actual[r * width + c]) throw std::runtime_error("Codec LayerNorm rounding mismatch");
        }
    }
}

void test_greedy_text(Gpu& gpu) {
    const std::uint32_t count = 2349;  // Two full reduction groups and a partial group.
    const float infinity = std::numeric_limits<float>::infinity();
    struct Winner { float score; std::uint32_t id; };
    std::array<Winner, 4> winners{};  // One extra group must leave its slot untouched.
    winners.back() = Winner{100.0f, 77u};
    const auto result = gpu.allocate(sizeof(winners), true);
    gpu.write(result, std::as_bytes(std::span(winners)));
    using Entry = std::pair<std::uint32_t, float>;
    const std::vector<std::vector<Entry>> cases{
        {{1007, 6.f}, {2048, 6.f}}, {{1280, 2.00001f}, {1281, 2.0001f}},
        {{0, std::nanf("")}, {1050, 4.f}}, {{3, std::nanf("")}, {2348, 4.f}},
        {{1007, std::nanf("")}, {1008, 3.f}}, {{2348, 1e-7f}, {9, -1e-9f}}, {{2348, infinity}}, {{0, infinity}, {1024, -0.f}, {2048, 0.f}}, {}
    };
    for (const auto& entries : cases) {
        std::vector<float> logits(count, -infinity);
        for (auto [id, score] : entries) logits[id] = score;
        auto rounded = logits;
        moss::round_to_fp16(rounded);
        const auto greedy = static_cast<std::uint32_t>(std::max_element(rounded.begin(), rounded.end()) - rounded.begin());
        std::uint32_t finite = UINT32_MAX;
        for (std::uint32_t i = 0; i < count; ++i) {
            if (std::isfinite(rounded[i]) && (finite == UINT32_MAX || rounded[i] > rounded[finite])) finite = i;
        }
        for (const auto first_count : {count, 1007u}) {
            // Split inside a group so the next slice needs both an ID offset
            // and an independent output offset. One extra workgroup is inert.
            const auto first = gpu.upload(std::as_bytes(std::span(logits).first(first_count)));
            const auto second = first_count == count ? first :
                gpu.upload(std::as_bytes(std::span(logits).subspan(first_count)));
            const auto reduce = [&](std::string_view shader, const moss::GpuBuffer& input, std::uint32_t size,
                                    std::uint32_t first_row, std::uint32_t first_group) {
                const std::array buffers{input, result};
                const std::array push{size, first_row, first_group};
                const auto groups = size / 1024 + (size % 1024 != 0);
                gpu.dispatch(shader, buffers, std::as_bytes(std::span(push)), groups + 1);
                return groups;
            };
            for (const auto& [shader, expected] : {std::pair{"tts_greedy.comp", greedy},
                                                   std::pair{"tts_greedy_finite.comp", finite}}) {
                gpu.begin();
                const auto groups = reduce(shader, first, first_count, 0, 0);
                if (first_count < count) reduce(shader, second, count - first_count, first_count, groups);
                gpu.submit();
                gpu.read(result, std::as_writable_bytes(std::span(winners)));
                if (winners.back().id != 77u || winners.back().score != 100.0f) {
                    throw std::runtime_error("Greedy text wrote past its final group");
                }
                auto best = winners.front();
                for (const auto& candidate : std::span(winners).first(3)) {
                    if (candidate.score > best.score) best = candidate;
                }
                if (best.id != expected) throw std::runtime_error("Incorrect greedy text token");
            }
        }
    }
}

void test_vocoder_workgroups(Gpu& gpu) {
    const auto compare = [&](std::string_view shader, std::span<const moss::GpuBuffer> bindings,
                             std::span<const std::byte> push, std::span<const float> expected,
                             std::uint32_t x, std::uint32_t y) {
        gpu.begin();
        gpu.dispatch(shader, bindings, push, x, y);
        gpu.submit();
        std::vector<float> result(expected.size());
        gpu.read(bindings.back(), std::as_writable_bytes(std::span(result)));
        const auto equal_bits = [](float a, float b) {
            return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
        };
        if (!std::equal(result.begin(), result.end(), expected.begin(), equal_bits)) {
            throw std::runtime_error("Vulkan vocoder numerical mismatch in " + std::string(shader));
        }
    };

    constexpr auto sites = 3u * 9u;
    constexpr std::array<std::int32_t, 19> convolution{
        0, 3, 9, 5, 0, 3, 9, 19, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0
    };
    std::array<float, sites * 5> input;
    std::array<float, 19 * 5> weights;
    std::array<float, 19> bias{};
    std::array<float, sites * 19> expected;
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = (1 + i % 29) / 16.0f;
    for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = (1 + i % 17) / 16.0f;
    for (std::size_t row = 0; row < sites; ++row) {
        for (std::size_t channel = 0; channel < bias.size(); ++channel) {
            float sum = 0;
            for (std::size_t tap = 0; tap < 5; ++tap) {
                sum = std::fma(input[row * 5 + tap], weights[channel * 5 + tap], sum);
            }
            expected[row * bias.size() + channel] = sum;
        }
    }
    const std::array conv_bindings{gpu.upload(std::as_bytes(std::span(input))),
                                   gpu.upload(std::as_bytes(std::span(weights))),
                                   gpu.upload(std::as_bytes(std::span(bias))),
                                   gpu.allocate(sizeof(expected), true)};
    const auto conv_push = std::as_bytes(std::span(convolution));
    compare("audio_conv_128.comp", conv_bindings, conv_push, expected, 2, 2);
    if (gpu.supports_compute_group(16, 16)) compare("audio_conv.comp", conv_bindings, conv_push, expected, 2, 2);

    constexpr std::array grn_dims{137u, 35u};
    std::vector<float> signal(grn_dims[0] * grn_dims[1]);
    // These dyadic inputs keep every partial exactly representable on the host and in Vulkan.
    for (std::size_t i = 0; i < signal.size(); ++i) signal[i] = (1 + i % 37) / 32.0f;
    std::array<float, 2 * grn_dims[1]> partials;
    for (std::uint32_t group = 0; group < 2; ++group) {
        const auto start = group * 128u;
        const auto end = std::min(start + 128u, grn_dims[0]);
        for (std::uint32_t c = 0; c < grn_dims[1]; ++c) {
            float value = 0;
            for (std::uint32_t lane = 0; lane < 8; ++lane) {
                float sum = 0;
                for (std::uint32_t row = start + lane; row < end; row += 8) {
                    const float input_value = signal[row * grn_dims[1] + c];
                    sum = std::fma(input_value, input_value, sum);
                }
                value += sum;
            }
            partials[group * grn_dims[1] + c] = value;
        }
    }
    const std::array grn_bindings{gpu.upload(std::as_bytes(std::span(signal))),
                                  gpu.allocate(sizeof(partials), true)};
    const auto grn_push = std::as_bytes(std::span(grn_dims));
    compare("audio_grn_partial_128.comp", grn_bindings, grn_push, partials, 2, 2);
    if (gpu.supports_compute_group(32, 8)) {
        compare("audio_grn_partial.comp", grn_bindings, grn_push, partials, 2, 2);
    }
}

void test_ordered_codec_sums(Gpu& gpu) {
    constexpr std::uint32_t channels = 512;
    constexpr std::uint32_t rows = 392;
    std::vector<float> signal(rows * channels);
    std::array<float, channels> expected{};
    for (std::uint32_t row = 0; row < rows; ++row) {
        for (std::uint32_t c = 0; c < channels; ++c) {
            const float value = (1 + (row * 23 + c * 97) % 101) / (row % 4 == 0 ? 1.0f : 1024.0f);
            signal[row * channels + c] = value;
            if (row >= 3) expected[c] += value * value;
        }
    }
    std::array<float, channels> actual;
    actual.fill(37.0f);
    const std::array buffers{gpu.upload(std::as_bytes(std::span(signal))),
                             gpu.allocate(sizeof(actual), true)};
    gpu.write(buffers[1], std::as_bytes(std::span(actual)));
    gpu.begin();
    // An unaligned first strip, a continuation, and a final serial tail.
    for (const auto& push : {std::array{channels, 3u, 260u, 1u, 1u},
                                  std::array{channels, 260u, 389u, 0u, 1u},
                                  std::array{channels, 389u, rows, 0u, 0u}}) {
        gpu.dispatch("audio_compat_grn_sum_vec.comp", buffers, std::as_bytes(std::span(push)),
                     channels / (push.back() ? 4u : 64u));
    }
    gpu.submit();
    gpu.read(buffers[1], std::as_writable_bytes(std::span(actual)));
    if (actual != expected) throw std::runtime_error("Ordered codec sums changed");
}

void test_greedy_audio(Gpu& gpu) {
    constexpr std::uint32_t entries = 1025;
    constexpr std::uint32_t width = 4;
    std::array<float, entries> logits;
    logits.fill(-3.0f);
    logits[1] = 1.00001f;
    logits[513] = 1.00002f;
    logits.back() = 100.0f;
    const auto scores = gpu.allocate(sizeof(logits), true);
    const auto feedback = gpu.allocate(sizeof(logits), true);
    const auto tokens = gpu.allocate(2 * sizeof(std::uint32_t), true);
    const auto unused = gpu.allocate(sizeof(float), true);
    std::array<float, entries> initial_feedback;
    initial_feedback.fill(-3.0f);
    gpu.write(feedback, std::as_bytes(std::span(initial_feedback)));
    const float untouched = -4.0f;
    gpu.write(unused, std::as_bytes(std::span(&untouched, 1)));

    constexpr std::array<std::uint16_t, 2 * width> half_weights{0x4200, 0xbc00, 0x0400, 0x0001,
                                                               0x3800, 0xc200, 0x4200, 0x8000};
    constexpr std::array<std::int8_t, 2 * width> int8_weights{1, -1, 2, 3, -126, -1, 0, 127};
    constexpr std::array<float, width> float_weights{0.1234f, -0.9876f, 1.01f, -0.05f};
    std::vector<std::uint16_t> half_table(entries * width);
    std::vector<std::int8_t> int8_table(entries * width);
    std::vector<float> float_table(entries * width);
    std::vector<float> row_scales(entries, 0.2f);
    row_scales[1] = 0.025f;
    std::copy(half_weights.begin(), half_weights.end(), half_table.begin());
    std::copy(int8_weights.begin(), int8_weights.end(), int8_table.begin());
    std::copy(float_weights.begin(), float_weights.end(), float_table.begin() + width);
    const auto half_embedding = gpu.upload(std::as_bytes(std::span(half_table)));
    const auto int8_embedding = gpu.upload(std::as_bytes(std::span(int8_table)));
    const auto float_embedding = gpu.upload(std::as_bytes(std::span(float_table)));
    const auto scales = gpu.upload(std::as_bytes(std::span(row_scales)));

    const auto record = [&](const auto& buffers, std::array<std::uint32_t, 3> params,
                            std::string_view shader = "tts_greedy_audio.comp") {
        gpu.begin_reusable(1, buffers.size());
        gpu.dispatch(shader, buffers, std::as_bytes(std::span(params)), 1);
        return gpu.finish_reusable();
    };
    const auto first = record(std::array{scores, tokens, feedback, half_embedding, scales},
                              {0u, width, 0u});
    const auto second = record(std::array{feedback, tokens, unused, half_embedding, scales},
                               {1u, 0u, 0u});
    const auto quantized = record(std::array{scores, tokens, feedback, int8_embedding, scales},
                                  {0u, width, 2u});
    const auto full = record(std::array{scores, tokens, feedback, float_embedding, scales},
                             {0u, width, 1u});
    std::array<std::uint32_t, 2> selected;
    std::array<float, width> row;
    const auto read_outputs = [&] {
        gpu.read(tokens, std::as_writable_bytes(std::span(selected)));
        gpu.read(feedback, std::as_writable_bytes(std::span(row)));
    };

    gpu.write(scores, std::as_bytes(std::span(logits)));
    gpu.replay(first);
    gpu.replay(second);
    read_outputs();
    if (selected != std::array{1u, 2u}) throw std::runtime_error("Incorrect chained greedy audio tokens");
    for (std::uint32_t i = 0; i < width; ++i) {
        const auto expected = moss::fp16_to_float(half_weights[i + width]);
        if (std::bit_cast<std::uint32_t>(row[i]) != std::bit_cast<std::uint32_t>(expected)) {
            throw std::runtime_error("Incorrect FP16 greedy audio feedback");
        }
    }
    float suffix;
    gpu.read(unused, std::as_writable_bytes(std::span(&suffix, 1)));
    if (suffix != untouched) throw std::runtime_error("Final greedy audio token modified the feedback");

    gpu.replay(quantized);
    read_outputs();
    if (selected[0] != 1) throw std::runtime_error("Incorrect INT8 greedy audio token");
    for (std::uint32_t i = 0; i < width; ++i) {
        if (row[i] != moss::round_to_fp16(row_scales[1] * int8_weights[i + width])) {
            throw std::runtime_error("Incorrect INT8 greedy audio feedback");
        }
    }

    gpu.replay(full);
    read_outputs();
    if (selected[0] != 1 || row != float_weights) throw std::runtime_error("Incorrect FP32 greedy audio feedback");

    logits[0] = std::numeric_limits<float>::quiet_NaN();
    gpu.write(scores, std::as_bytes(std::span(logits)));
    gpu.replay(first);
    gpu.replay(second);
    read_outputs();
    if (selected != std::array{0u, 0u}) throw std::runtime_error("Incorrect greedy audio token for a leading NaN");

    const auto finite = record(std::array{scores, tokens, feedback, float_embedding, scales},
                               {0u, width, 1u}, "tts_greedy_audio_finite.comp");
    logits.fill(-std::numeric_limits<float>::infinity());
    logits[0] = std::numeric_limits<float>::quiet_NaN();
    logits[1] = -0.f;
    logits[130] = 0.f;
    logits[512] = std::numeric_limits<float>::infinity();
    logits.back() = 100.f;
    gpu.write(scores, std::as_bytes(std::span(logits)));
    gpu.replay(finite);
    read_outputs();
    if (selected[0] != 1u || row != float_weights) throw std::runtime_error("Incorrect finite audio winner");
    logits[1] = logits[130] = logits[512];
    gpu.write(scores, std::as_bytes(std::span(logits)));
    gpu.replay(finite);
    read_outputs();
    if (selected[0] != UINT32_MAX || row != float_weights) throw std::runtime_error("Empty audio distribution modified feedback");
}

void test_grouped_storage(Gpu& gpu) {
    constexpr std::uint32_t count = 4;
    constexpr std::uint32_t vectors = 32;
    std::array<float, count * vectors * 4> expected, actual;
    auto buffers = gpu.try_allocate_storage_group(vectors * 4 * sizeof(float), count);
    if (buffers.empty()) return;
    for (std::uint32_t i = 0; i < count; ++i) {
        auto values = std::span(expected).subspan(i * vectors * 4, vectors * 4);
        for (std::uint32_t j = 0; j < values.size(); ++j) values[j] = static_cast<float>(i * 512 + j);
        gpu.begin_with_storage_write(buffers[i], std::as_bytes(values));
        gpu.submit();
    }
    const auto result = gpu.allocate(sizeof(actual), true);
    gpu.begin_reusable(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::array bindings{buffers[i], result};
        const std::array push{0u, i * vectors, vectors};
        gpu.dispatch("audio_spectral_halo_copy.comp", bindings, std::as_bytes(std::span(push)), 1);
    }
    const auto replay = gpu.finish_reusable();
    buffers.clear();
    gpu.replay(replay);
    gpu.read(result, std::as_writable_bytes(std::span(actual)));
    if (actual != expected) throw std::runtime_error("Grouped Vulkan allocations lost data after capture");
}

void test_storage_upload_and_growth(Gpu& gpu) {
    const std::array<float, 4> values{1.0f, -2.0f, 0.5f, 19.0f};
    const auto old = gpu.allocate(sizeof(values), true);
    gpu.write(old, std::as_bytes(std::span(values)));
    const auto grown = gpu.grow_storage(old, sizeof(values), 64);
    const auto again = gpu.grow_storage(grown, sizeof(values), 128);
    const std::array<float, 4> identity{1.0f, 1.0f, 1.0f, 1.0f};
    try {
        static_cast<void>(gpu.upload_generated(sizeof(identity), [](std::span<std::byte> target) {
            target.front() = std::byte{1};
            throw std::range_error("Stopped storage producer");
        }));
        throw std::runtime_error("Expected storage producer error");
    } catch (const std::range_error&) {
    }
    const auto weights = gpu.upload_generated(sizeof(identity), [&](std::span<std::byte> target) {
        if (target.size() != sizeof(identity)) throw std::runtime_error("Incorrect generated storage range");
        std::ranges::copy(std::as_bytes(std::span(identity)), target.begin());
    });
    const auto result = gpu.allocate(sizeof(float), true);
    const std::array buffers{weights, again, result, weights};
    const std::array<std::uint32_t, 4> params{1, 4, 1, 1};
    gpu.begin();
    gpu.dispatch("linear.comp", buffers, std::as_bytes(std::span(params)), 1);
    gpu.submit();
    float sum{};
    gpu.read(result, std::as_writable_bytes(std::span(&sum, 1)));
    if (sum != 18.5f) throw std::runtime_error("Growing Vulkan storage changed its contents");
}

void test_dispatch_order(Gpu& gpu) {
    const std::array<float, 4> matrix{1.0f, 2.0f, 3.0f, 4.0f};
    const std::array<float, 2> input{0.5f, 1.5f};
    const std::array<float, 2> expected{18.5f, 40.5f};
    const std::array<std::uint32_t, 4> params{2, 2, 1, 1};
    const auto write = gpu.upload(std::as_bytes(std::span(matrix)));
    const auto in = gpu.upload(std::as_bytes(std::span(input)));
    const auto middle = gpu.allocate(input.size() * sizeof(float));
    const auto out = gpu.allocate(input.size() * sizeof(float), true);
    const std::array first{write, in, middle, in};
    const std::array second{write, middle, out, in};
    for (const bool split : {false, true}) {
        gpu.begin();
        const auto push = std::as_bytes(std::span(params));
        gpu.dispatch("linear.comp", first, push, 2);
        if (split) {
            gpu.submit();
            gpu.begin();
        }
        gpu.dispatch("linear.comp", second, push, 2);
        gpu.submit();
        std::array<float, 2> output{};
        gpu.read(out, std::as_writable_bytes(std::span(output)));
        expect_close(output, expected);
    }
    const Tensor tensor{DType::F32, {2, 2}, std::as_bytes(std::span(matrix)), {}};
    gpu.prepare_projection(tensor);
    gpu.begin();
    gpu.record_project(tensor, in, middle);
    gpu.record_project(tensor, middle, out);
    gpu.submit();
    std::array<float, 2> output{};
    gpu.read(out, std::as_writable_bytes(std::span(output)));
    expect_close(output, expected);
    gpu.clear_resident();
}

void test_reusable_recording(Gpu& gpu) {
    const std::array<float, 4> matrix{1.0f, 2.0f, 3.0f, 4.0f};
    const std::array<std::uint32_t, 4> params{2, 2, 1, 1};
    const std::array<float, 2> zero{};
    const auto input = gpu.allocate(sizeof(zero), true);
    const auto output = gpu.allocate(sizeof(zero), true);
    gpu.write(output, std::as_bytes(std::span(zero)));
    moss::GpuRecording captured;
    {
        const auto weights = gpu.upload(std::as_bytes(std::span(matrix)));
        const auto middle = gpu.allocate(sizeof(zero));
        const std::array first{weights, input, middle, input};
        const std::array second{weights, middle, output, input};
        const auto record = [&] {
            const auto push = std::as_bytes(std::span(params));
            gpu.dispatch("linear.comp", first, push, 2);
            gpu.dispatch("linear.comp", second, push, 2);
        };
        gpu.begin_reusable(2, 8);
        record();
        gpu.cancel();
        gpu.begin_reusable(2, 8);
        record();
        captured = gpu.finish_reusable();
    }
    auto program = std::move(captured);
    if (captured || !program) {
        throw std::runtime_error("Invalid Vulkan recording ownership after move");
    }
    std::array<float, 2> actual{};
    gpu.read(output, std::as_writable_bytes(std::span(actual)));
    expect_close(actual, zero);

    const auto replay_input = [&](const std::array<float, 2>& values, const std::array<float, 2>& expected) {
        gpu.write(input, std::as_bytes(std::span(values)));
        gpu.replay(program);
        gpu.read(output, std::as_writable_bytes(std::span(actual)));
        expect_close(actual, expected);
    };
    replay_input({2.0f, 1.0f}, {24.0f, 52.0f});
    const Tensor tensor{DType::F32, {2, 2}, std::as_bytes(std::span(matrix)), {}};
    const std::array<float, 2> immediate_input{1.0f, 2.0f};
    const std::array<float, 2> immediate_expected{5.0f, 11.0f};
    expect_close(gpu.project(tensor, immediate_input), immediate_expected);
    replay_input({0.5f, 1.5f}, {18.5f, 40.5f});
    gpu.clear_resident();
}

void test_gated_projection_shape(Gpu& gpu, std::uint32_t rows, std::uint32_t cols, bool software) {
    std::mt19937 rng(617);
    std::vector<float> input_data(cols), gate_scales(rows), up_scales(rows);
    std::vector<std::uint16_t> gate_fp16(rows * cols), up_fp16(rows * cols);
    std::vector<std::int8_t> gate_int8(rows * cols), up_int8(rows * cols);
    for (auto& value : input_data) value = static_cast<float>(static_cast<int>(rng() % 713) - 356) / 317.0f;
    for (std::uint32_t row = 0; row < rows; ++row) {
        gate_scales[row] = static_cast<float>(row % 13u + 1u) / 625.0f;
        up_scales[row] = static_cast<float>(13u - row % 13u) / 707.0f;
    }
    for (std::size_t i = 0; i < gate_fp16.size(); ++i) {
        gate_fp16[i] = static_cast<std::uint16_t>(0x3000u + rng() % 1024u + ((i & 1u) << 15));
        up_fp16[i] = static_cast<std::uint16_t>(0x3400u + rng() % 1024u + ((i & 2u) << 14));
        gate_int8[i] = static_cast<std::int8_t>(static_cast<int>(rng() % 256) - 128);
        up_int8[i] = static_cast<std::int8_t>(static_cast<int>(rng() % 256) - 128);
    }
    const auto input = gpu.allocate(input_data.size() * sizeof(float), true);
    const auto baseline = gpu.allocate(rows * sizeof(float), true);
    const auto scratch = gpu.allocate(rows * sizeof(float));
    const auto candidate = gpu.allocate(rows * sizeof(float), true);
    const std::array swiglu{rows, 0u, 1u};
    for (const auto dtype : {DType::F16, DType::I8}) {
        const bool fp16 = dtype == DType::F16;
        const Tensor gate{dtype, {rows, cols},
            fp16 ? std::as_bytes(std::span(gate_fp16)) : std::as_bytes(std::span(gate_int8)),
            fp16 ? std::span<const float>{} : std::span<const float>(gate_scales)};
        const Tensor up{dtype, {rows, cols},
            fp16 ? std::as_bytes(std::span(up_fp16)) : std::as_bytes(std::span(up_int8)),
            fp16 ? std::span<const float>{} : std::span<const float>(up_scales)};
        gpu.prepare_projection(gate);
        gpu.prepare_projection(up);
        const auto gate_weights = gpu.resident(gate);
        const auto up_weights = gpu.resident(up);

        gpu.begin_reusable(4, 17);
        if (gpu.try_record_gated_projection(gate, up, input, input) ||
            gpu.try_record_gated_projection(gate, up, input, gate_weights) ||
            gpu.try_record_gated_projection(gate, up, input, up_weights)) {
            throw std::runtime_error("Fused gated projection accepted an aliasing output");
        }
        if (!gpu.try_record_gated_projection(gate, up, input, candidate)) {
            gpu.cancel();
            if (software) throw std::runtime_error("Eligible software gated projection did not record");
            continue;
        }
        gpu.record_independent_projects(std::array{moss::ProjectionTarget{gate, baseline},
                                                   moss::ProjectionTarget{up, scratch}}, input);
        gpu.dispatch("tts_element.comp", std::array{baseline, scratch, input},
                     std::as_bytes(std::span(swiglu)), (rows + 127u) / 128u);
        const auto recording = gpu.finish_reusable();
        std::vector<std::uint32_t> expected(rows), actual(rows);
        const auto compare = [&] {
            gpu.write(input, std::as_bytes(std::span(input_data)));
            gpu.replay(recording);
            gpu.read(baseline, std::as_writable_bytes(std::span(expected)));
            gpu.read(candidate, std::as_writable_bytes(std::span(actual)));
            if (actual != expected) throw std::runtime_error("Fused gated projection changed SwiGLU output bits");
        };
        compare();
        std::ranges::reverse(input_data);
        input_data.front() = -0.0f;
        compare();
        if (software && rows != 8960) {
            const auto first = input_data[1], second = input_data[cols / 2];
            input_data[1] = std::bit_cast<float>(0x7fc10001u);
            input_data[cols / 2] = std::bit_cast<float>(0xff830abcu);
            compare();
            input_data[1] = first;
            input_data[cols / 2] = second;
            if (!fp16) {
                auto invalid = gate;
                auto invalid_scales = gate_scales;
                invalid_scales.front() = std::bit_cast<float>(0x7fc10001u);
                invalid.scales = invalid_scales;
                gpu.prepare_projection(invalid);
                gpu.begin();
                if (gpu.try_record_gated_projection(invalid, up, input, candidate)) {
                    throw std::runtime_error("Optional CPU gated projection accepted nonfinite scales");
                }
                gpu.cancel();
            }
        }
    }
    gpu.clear_resident();
}

void test_gated_projection(Gpu& gpu) {
    const bool software = gpu.supports_cpu_gated_projection();
    if (gpu.is_cpu() && !software) return;
    test_gated_projection_shape(gpu, software ? 8960u : 13u, software ? 1536u : 512u, software);
#if defined(__x86_64__) || defined(_M_X64)
    if (software) {
        for (const auto [rows, cols] : {std::pair{2048u, 1536u}, std::pair{2048u, 2048u}, std::pair{6144u, 2048u}}) {
            test_gated_projection_shape(gpu, rows, cols, true);
        }
    }
#endif
}

void test_linear_residual(Gpu& gpu) {
    constexpr std::uint32_t rows = 7;
    for (const auto [type, cols] : {std::pair{DType::F16, 256u}, std::pair{DType::I8, 512u},
                                    std::pair{DType::I8, 384u}}) {
        const bool fp16 = type == DType::F16;
        std::vector<std::uint16_t> halves(fp16 ? rows * cols : 0);
        std::vector<std::int8_t> bytes(fp16 ? 0 : rows * cols);
        std::vector<float> scales(fp16 ? 0 : rows, 1.0f);
        for (std::uint32_t row = 0; row < rows; ++row) {
            if (fp16) halves[row * cols + row] = 0x3c00u;
            else bytes[row * cols + row] = 1;
        }
        const Tensor weights{type, {rows, cols}, fp16 ? std::as_bytes(std::span(halves)) : std::as_bytes(std::span(bytes)),
                             scales};
        const auto mode = gpu.linear_residual_mode(weights);
        if (!mode) continue;

        const auto input = gpu.allocate(cols * sizeof(float), true);
        const auto product = gpu.allocate(rows * sizeof(float));
        const auto baseline = gpu.allocate((rows + 1) * sizeof(float), true);
        const auto candidate = gpu.allocate((rows + 1) * sizeof(float), true);
        gpu.prepare_projection(weights);
        const auto resident = gpu.resident(weights);
        gpu.begin_reusable(3, 11);
        if (gpu.try_record_linear_residual(weights, input, candidate, 0) ||
            gpu.try_record_linear_residual(weights, input, input) ||
            gpu.try_record_linear_residual(weights, input, resident) ||
            !gpu.try_record_linear_residual(weights, input, candidate, mode) ||
            !(gpu.cached_linear_residual_modes() & mode)) {
            throw std::runtime_error("Packed residual admission, alias check or pipeline cache failed");
        }
        gpu.record_project(weights, input, product);
        const std::array add{rows, 0u, 0u};
        gpu.dispatch("tts_element.comp", std::array{baseline, product, input}, std::as_bytes(std::span(add)), 1);
        const auto recording = gpu.finish_reusable();

        std::vector<float> values(cols, 0.0f);
        values[0] = 1.00048828125f;
        values[1] = -0.0f;
        constexpr float inf = std::numeric_limits<float>::infinity();
        const std::array<float, rows + 1> initial{
            -1.0f, -0.0f, 0x1p-25f, -0x1p-24f, inf, -inf, std::bit_cast<float>(0xffc43129u), 55.0f};
        std::array<std::uint32_t, rows + 1> expected{}, actual{};
        for (const auto special : {0.0f, inf, std::bit_cast<float>(0x7fc12121u)}) {
            values[2] = special;
            gpu.write(input, std::as_bytes(std::span(values)));
            gpu.write(baseline, std::as_bytes(std::span(initial)));
            gpu.write(candidate, std::as_bytes(std::span(initial)));
            gpu.replay(recording);
            gpu.read(baseline, std::as_writable_bytes(std::span(expected)));
            gpu.read(candidate, std::as_writable_bytes(std::span(actual)));
            if (actual != expected || actual.back() != std::bit_cast<std::uint32_t>(initial.back())) {
                throw std::runtime_error("Packed residual changed an output or rounding bit");
            }
        }
        gpu.clear_resident();
    }
}

void test_independent_projection_group(Gpu& gpu) {
    const std::array<float, 4> first{1, 2, 3, 4};
    const std::array<float, 4> second{1, 0, 0, 2};
    const Tensor a{DType::F32, {2, 2}, std::as_bytes(std::span(first)), {}};
    const Tensor b{DType::F32, {2, 2}, std::as_bytes(std::span(second)), {}};
    const auto source = gpu.allocate(2 * sizeof(float), true);
    const auto shared = gpu.allocate(2 * sizeof(float));
    const auto output = gpu.allocate(2 * sizeof(float), true);
    const auto another = gpu.allocate(2 * sizeof(float));
    const auto third = gpu.allocate(2 * sizeof(float));
    const std::array<float, 2> zero{};
    const auto unused = gpu.upload(std::as_bytes(std::span(zero)));
    gpu.prepare_projection(a);
    gpu.prepare_projection(b);
    const auto coefficient_binding = gpu.resident(a);
    const auto require_rejection = [&](std::span<const moss::ProjectionTarget> targets) {
        try {
            gpu.record_independent_projects(targets, shared);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("A projection group accepted aliasing bindings");
    };
    const auto record = [&] {
        gpu.record_project(a, source, shared);
        require_rejection(std::array{moss::ProjectionTarget{a, shared}, moss::ProjectionTarget{b, another}});
        require_rejection(std::array{moss::ProjectionTarget{a, coefficient_binding}, moss::ProjectionTarget{b, another}});
        gpu.record_independent_projects(std::array{moss::ProjectionTarget{a, output},
                                                     moss::ProjectionTarget{b, another},
                                                     moss::ProjectionTarget{b, third}}, shared);
        const std::array<std::uint32_t, 3> push{2, 0, 0};
        gpu.dispatch("tts_element.comp", std::array{output, another, unused}, std::as_bytes(std::span(push)), 1);
        gpu.dispatch("tts_element.comp", std::array{output, third, unused}, std::as_bytes(std::span(push)), 1);
    };
    const auto probe = [&](const std::array<float, 2>& expected) {
        std::array<float, 2> result{};
        gpu.read(output, std::as_writable_bytes(std::span(result)));
        if (result != expected) throw std::runtime_error("Wrong output from Vulkan projection group");
    };
    const auto write = [&](const std::array<float, 2>& input) { gpu.write(source, std::as_bytes(std::span(input))); };

    write({2, 1});
    gpu.begin();
    record();
    gpu.submit();
    probe({32, 92});
    gpu.begin_reusable(6);
    record();
    const auto capture = gpu.finish_reusable();
    write({0.5f, 1.5f});
    gpu.replay(capture);
    probe({25.5f, 70.5f});
    write({2, 1});
    gpu.replay(capture);
    probe({32, 92});

    gpu.begin();
    gpu.record_project(a, source, shared);
    gpu.record_independent_projects(std::array{moss::ProjectionTarget{a, output},
                                                 moss::ProjectionTarget{b, output}}, shared);
    gpu.submit();
    probe({4, 20});
    gpu.clear_resident();
}

void test_upload_batch_retry(Gpu& gpu) {
    // Cross the 32 MiB staging limit so cancellation must handle both a
    // submitted prefix and a pending suffix of one cached tensor.
    constexpr std::uint32_t rows = 16384;
    constexpr std::uint32_t cols = 576;
    std::vector<float> coefficients(std::size_t{rows} * cols, 1.0f);
    const Tensor tensor{DType::F32, {rows, cols}, std::as_bytes(std::span(coefficients)), {}};
    std::array<float, cols> samples{};
    samples[0] = 1.0f;
    const auto input = gpu.upload(std::as_bytes(std::span(samples)));
    const auto output = gpu.allocate(std::size_t{rows} * sizeof(float), true);
    struct CancelUpload {};
    try {
        gpu.upload_batch([&] {
            gpu.prepare_projection(tensor);
            throw CancelUpload{};
        });
        throw std::runtime_error("Vulkan upload batch suppressed callback failure");
    } catch (const CancelUpload&) {
    }

    coefficients.front() = 2.0f;
    coefficients[coefficients.size() - cols] = 3.0f;
    gpu.upload_batch([&] {
        gpu.prepare_projection(tensor);
        gpu.begin();
        gpu.record_project(tensor, input, output);
        gpu.submit();
    });
    std::vector<float> actual(rows), expected(rows, 1.0f);
    expected.front() = 2.0f;
    expected.back() = 3.0f;
    gpu.read(output, std::as_writable_bytes(std::span(actual)));
    expect_close(actual, expected);
    gpu.clear_resident();
}

#ifdef __linux__
std::optional<bool> page_present(const std::byte* address, std::size_t page_size) {
    std::ifstream pagemap("/proc/self/pagemap", std::ios::binary);
    const auto page = reinterpret_cast<std::uintptr_t>(address) / page_size;
    std::uint64_t entry = 0;
    pagemap.seekg(static_cast<std::streamoff>(page * sizeof(entry)));
    if (!pagemap.read(reinterpret_cast<char*>(&entry), sizeof(entry))) {
        return std::nullopt;
    }
    return (entry >> 63) != 0;
}

void test_projection_refault(Gpu& gpu) {
    const auto page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 64 || page_size % 64 != 0) {
        return;
    }
    auto path = (std::filesystem::temp_directory_path() / "moss-asset-pages.XXXXXX").string();
    if (!mkdtemp(path.data())) {
        throw std::runtime_error("Create temporary Vulkan asset fixture");
    }
    struct Fixture {
        std::filesystem::path directory;
        ~Fixture() {
            std::error_code ignored;
            std::filesystem::remove_all(directory, ignored);
        }
    } fixture{path};
    const auto base = fixture.directory / "weights";
    constexpr std::uint32_t cols = 16;
    const auto rows = gpu.is_cpu() ? 4u * 1024u * 1024u / (cols * sizeof(float)) :
                                     static_cast<std::uint32_t>(page_size) / sizeof(float);
    const std::array<float, 16> neighbor{11.0f};
    const auto boundary_bytes = sizeof(neighbor);
    std::vector<float> weights(rows * cols), expected(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        expected[row] = static_cast<float>(row % 127);
        weights[row * cols] = expected[row];
    }
    {
        std::ofstream data(base.string() + ".bin", std::ios::binary);
        const auto write = [&](std::span<const float> values) {
            data.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size_bytes()));
        };
        write(neighbor);
        write(weights);
        write(neighbor);
        const auto payload_bytes = weights.size() * sizeof(float);
        std::ofstream index(base.string() + ".tsv");
        index << "MOSS_TENSORS_V1\nprefix\tf32\t0\t" << boundary_bytes << "\t-\t16\n"
              << "weight\tf32\t" << boundary_bytes << '\t' << payload_bytes << "\t-\t" << rows << '\t' << cols << '\n'
              << "suffix\tf32\t" << boundary_bytes + payload_bytes << '\t' << boundary_bytes << "\t-\t16\n";
        if (!data || !index) {
            throw std::runtime_error("Write temporary Vulkan asset fixture");
        }
    }
    const moss::TensorStore store(base);
    const auto& tensor = store.at("weight");
    const std::vector original(tensor.data.begin(), tensor.data.end());
    const auto* middle = tensor.data.data() + tensor.data.size() / 2;
    const auto page = static_cast<std::size_t>(page_size);
    const bool inspect_pages = madvise(nullptr, 0, MADV_DONTNEED) == 0 && page_present(middle, page).value_or(false);
    if (inspect_pages) {
        const auto released = tensor.discard_copied_pages(tensor.data.first(2 * page));
        const auto* prior = tensor.data.data() + page;
        const auto* boundary = tensor.data.data() + 2 * page - boundary_bytes;
        if (released != 2 * page - boundary_bytes || page_present(prior, page).value_or(true) ||
            !page_present(boundary, page).value_or(false)) {
            throw std::runtime_error("An incremental copy released the wrong boundary page");
        }
        if (*prior != original[page]) {
            throw std::runtime_error("The released mapped page could not be read again");
        }
        const auto next = tensor.discard_copied_pages(tensor.data.subspan(released, 2 * page));
        if (next != 2 * page || !page_present(prior, page).value_or(false) ||
            page_present(boundary, page).value_or(true)) {
            throw std::runtime_error("Incremental release skipped or re-advised a mapped page");
        }
        if (!std::equal(original.begin(), original.end(), tensor.data.begin())) {
            throw std::runtime_error("Incremental release changed mapped source bytes");
        }
    }
    if (gpu.is_cpu()) {
        struct Interrupted {};
        try {
            gpu.upload_batch([&] {
                gpu.prepare_projection(tensor);
                throw Interrupted{};
            });
        } catch (const Interrupted&) {
        }
    }
    gpu.upload_batch([&] {
        gpu.prepare_projection(tensor);
        if (inspect_pages && (page_present(middle, page).value_or(true) ||
            !page_present(store.at("prefix").data.data(), page).value_or(false) ||
            !page_present(store.at("suffix").data.data(), page).value_or(false))) {
            throw std::runtime_error("Vulkan projection released the wrong mapped pages");
        }
    });
    std::array<float, cols> input{};
    input[0] = 1.0f;
    if (gpu.project(tensor, input) != expected) {
        throw std::runtime_error("Discarded host pages changed the resident projection");
    }
    gpu.clear_resident();
    if (!std::equal(original.begin(), original.end(), tensor.data.begin()) || gpu.project(tensor, input) != expected) {
        throw std::runtime_error("Remapped asset bytes changed Vulkan projection output");
    }
    gpu.clear_resident();
}
#endif

void test_verified_audio_sampler(Gpu& gpu) {
    if (!gpu.supports_packed_matrix_tiles() || !gpu.supports_attention_cache_fusion()) return;
    constexpr unsigned width = 1025;
    constexpr unsigned slot = 3;
    constexpr unsigned channels = 32;
    constexpr unsigned words_per_history = (width - 1) / 32;
    constexpr unsigned draws_end = 4 + 2 * channels;
    constexpr unsigned input_words = draws_end + channels * words_per_history;
    std::array<float, width> logits{};
    std::array<float, (slot + 2) * width> saved{};
    saved.fill(61.0f);
    const auto input = gpu.allocate(sizeof(logits), true);
    const auto output = gpu.allocate((slot + 1) * sizeof(std::uint32_t), true);
    const auto archive = gpu.allocate(sizeof(saved), true);
    const auto draws = gpu.allocate(input_words * sizeof(std::uint32_t), true);
    const auto unused_feedback = gpu.allocate(sizeof(float));
    gpu.write(archive, std::as_bytes(std::span(saved)));
    const auto check = [&](std::uint64_t numerator, const moss::Sampling& options, std::uint32_t expected,
                           std::uint32_t seen_id = UINT32_MAX) {
        std::array<std::uint32_t, input_words> controls{
            options.top_k, std::bit_cast<std::uint32_t>(options.temperature),
            std::bit_cast<std::uint32_t>(options.top_p),
            std::bit_cast<std::uint32_t>(options.repetition_penalty)};
        controls[4 + 2 * slot] = static_cast<std::uint32_t>(numerator);
        controls[5 + 2 * slot] = static_cast<std::uint32_t>(numerator >> 32);
        if (seen_id < width - 1) {
            controls[draws_end + slot * words_per_history + seen_id / 32] |= 1u << (seen_id % 32);
        }
        gpu.write(input, std::as_bytes(std::span(logits)));
        gpu.write(draws, std::as_bytes(std::span(controls)));
        const std::array<std::uint32_t, 3> push{slot, 0, 0};
        gpu.begin();
        const auto* shader = options.top_k == 0 || options.top_k > 8 ?
            "tts_sample_audio_full.comp" : "tts_sample_audio.comp";
        if (options.repetition_penalty != 1.0f) shader = "tts_sample_audio_repetition.comp";
        gpu.dispatch(shader, std::array{input, output, unused_feedback, input, input, archive, draws},
                     std::as_bytes(std::span(push)), 1);
        gpu.submit();
        std::uint32_t token;
        gpu.read(output, std::as_writable_bytes(std::span(&token, 1)), slot * sizeof(token));
        gpu.read(archive, std::as_writable_bytes(std::span(saved)));
        if (token != expected || saved[slot * width - 1] != 61.0f || saved[(slot + 1) * width] != 61.0f ||
            !std::equal(logits.begin(), logits.end(), saved.begin() + slot * width, [](float a, float b) {
                return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
            })) {
            throw std::runtime_error("Verified audio sampler changed its token or raw logit archive");
        }
    };

    const moss::Sampling options{1.0f, 1.0f, 2, 1.0f};
    logits.fill(-10.0f);
    logits[34] = -0.0f;
    logits[56] = 0.0f;
    logits[1024] = 15.0f;
    check(0, options, 34);
    check(std::uint64_t{3} << 51, options, 56);
    logits[34] = 1.00011f;
    logits[56] = 1.00019f;
    check(0, options, 34);
    auto rng = std::mt19937_64(42);
    auto preview = rng;
    auto rounded = logits;
    moss::round_to_fp16(rounded);
    rounded.back() = -std::numeric_limits<float>::infinity();
    check(preview() >> 11, options, moss::sampling_detail::sample_logits(rounded, options, rng, {}));

    logits[34] = 0.25f;
    logits[56] = 0.0f;
    // Logistic(0.25) is between these two draws, which share the same high word.
    constexpr auto high = std::uint64_t{1178969} << 32;
    check(high, options, 34);
    check(high | UINT32_MAX, options, 56);

    logits[10] = std::numeric_limits<float>::quiet_NaN();
    check(0, options, UINT32_MAX);
    logits[10] = std::numeric_limits<float>::infinity();
    check(0, options, UINT32_MAX);

    if (!gpu.supports_audio_sampling_shuffle()) return;
    moss::Sampling full{0.8f, 0.5f, 0, 1.0f};
    logits.fill(-0.0f);
    logits[913] = 0.0f;
    logits.back() = 400.0f;
    check(std::uint64_t{3} << 51, full, 384);
    full.top_p = 1.0f;
    check(std::uint64_t{3} << 51, full, 768);
    // Ties stay ordered by ID. The last included rank can be in a partial
    // block, at a subgroup boundary, or at the end of the full codebook.
    for (const auto k : {9u, 24u, 255u, 256u, 513u, 1023u, 1024u, UINT32_MAX}) {
        full.top_k = k;
        const auto count = std::min(k, 1024u);
        check(std::uint64_t{3} << 51, full, count * 3 / 4);
        full.top_p = 0.5f;
        check(std::uint64_t{3} << 51, full, ((count + 1) / 2) * 3 / 4);
        full.top_p = 1.0f;
    }
    full.top_k = 0;

    logits.fill(-std::numeric_limits<float>::infinity());
    logits[12] = logits[511] = logits[913] = 6.0f;
    logits[314] = std::numeric_limits<float>::quiet_NaN();
    logits[412] = std::numeric_limits<float>::infinity();
    full.top_p = 0.5f;
    check(std::uint64_t{3} << 51, full, 511);
    full.top_p = 1.0f;
    check(std::uint64_t{3} << 51, full, 913);
    logits.fill(std::numeric_limits<float>::quiet_NaN());
    check(0, full, UINT32_MAX);

    if (!gpu.supports_audio_sampling_shuffle(true)) return;
    moss::Sampling repetition{0.8f, 0.1f, 0, 2.0f};
    logits.fill(-std::numeric_limits<float>::infinity());
    logits[34] = -1.0f;
    logits[56] = -1.75f;
    check(0, repetition, 56, 34);

    logits[34] = 1.0f;
    logits[56] = 0.75f;
    check(0, repetition, 56, 34);

    // The higher ID just exceeds the untouched binary16 score after division.
    // Truncating the sortable score without the sticky bit would treat them as tied.
    logits[34] = 1.0f;
    logits[56] = -std::numeric_limits<float>::infinity();
    logits[913] = 1.0f;
    logits[1024] = 400.0f;
    repetition.repetition_penalty = 1.0f - 0x1p-15f;
    check(0, repetition, 913, 913);

    // With ties across every subgroup, a partial final lane must keep exactly
    // the eligible IDs, then apply top-p to that truncated distribution.
    logits.fill(-0.0f);
    logits[913] = 0.0f;
    logits[1024] = 400.0f;
    repetition.repetition_penalty = 0.6f;
    constexpr auto draw = std::uint64_t{3} << 51;
    for (const auto k : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 24u, 255u, 256u, 513u, 1023u, 1024u, UINT32_MAX}) {
        const auto count = std::min(k, 1024u);
        repetition.top_k = k;
        repetition.top_p = 1.0f;
        check(draw, repetition, count * 3 / 4, 913);
        repetition.top_p = 0.5f;
        check(draw, repetition, ((count + 1) / 2) * 3 / 4, 913);
    }

    // There can be fewer finite scores than included ranks, or none.
    logits.fill(-std::numeric_limits<float>::infinity());
    logits[12] = 12.0f;
    logits[511] = logits[913] = 6.0f;
    logits[314] = std::numeric_limits<float>::quiet_NaN();
    logits[412] = std::numeric_limits<float>::infinity();
    repetition = {0.8f, 0.5f, 9, 2.0f};
    check(draw, repetition, 511, 12);
    repetition.top_p = 1.0f;
    check(draw, repetition, 913, 12);
    repetition.top_k = 2;
    check(draw, repetition, 511, 12);
    repetition.top_p = 0.5f;
    check(draw, repetition, 12, 12);
    logits.fill(std::numeric_limits<float>::quiet_NaN());
    check(0, repetition, UINT32_MAX, 12);
    repetition.top_k = 1;
    check(0, repetition, UINT32_MAX, 12);

    logits.fill(-std::numeric_limits<float>::infinity());
    logits[14] = logits[935] = 65504.0f;
    logits[6] = 65520.0f; // Overflows binary16 before applying the penalty.
    repetition.repetition_penalty = 0x1p-100f;
    check(0, repetition, 935, 935);
    check((std::uint64_t{1} << 53) - 1, repetition, 935, 935);
}

void test_prefill_worker_jobs() {
    moss::cpu_prefill::WorkerTeam team(4);
    std::array<unsigned, 37> visited{};
    auto visit = [&](unsigned first, unsigned end) {
        for (auto i = first; i < end; ++i) ++visited[i];
    };
    team.run(visited.size(), visit);
    team.run(1, visit);
    team.run(0, visit);
    auto fail = [](unsigned first, unsigned end) {
        if (first <= 13 && 13 < end) throw std::runtime_error("injected worker failure");
    };
    bool caught = false;
    try {
        team.run(visited.size(), fail);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    team.run(visited.size(), visit);
    if (!caught || visited[0] != 3 ||
        !std::all_of(visited.begin() + 1, visited.end(), [](unsigned n) { return n == 2; })) {
        throw std::runtime_error("CPU prefill workers lost a row or failed to drain a job");
    }
}

void test_prefill_arithmetic_selection() {
    using namespace moss::cpu_prefill;
    if (!available()) return;
    constexpr unsigned rows = 8, columns = 256, batch = 32;
    std::array<std::uint16_t, rows * columns> weights{};
    std::array<float, columns * batch> transposed{};
    std::array<float, rows * batch> result{}, scratch{};
    std::uint32_t state = 101;
    for (auto& weight : weights) {
        state = state * 1664525u + 1013904223u;
        weight = static_cast<std::uint16_t>(0x2800 + state % 4096 + (state & 0x8000));
    }
    for (auto& value : transposed) {
        state = state * 1664525u + 1013904223u;
        value = std::bit_cast<float>((state & 0x807fffffu) | ((117u + state % 18u) << 23));
    }
    Matrix matrix{std::as_bytes(std::span(weights)), {}, result.data(), rows, columns};
    const auto expect = [&](Arithmetic expected) {
        if (qualify(matrix, transposed.data(), batch, batch, scratch.data()) != expected) {
            throw std::runtime_error("CPU prefill failed to distinguish the reference arithmetic");
        }
    };
    for (const auto mode : {Arithmetic::Fused, Arithmetic::Separate}) {
        matrix.arithmetic = mode;
        project(std::span(&matrix, 1), transposed.data(), batch, batch);
        expect(mode);
        // Exercise the four-row route even when the CPU has AVX-512.
        project<batch>(std::span(&matrix, 1), transposed.data(), batch, nullptr);
        expect(mode);
    }
    result[0] = std::numeric_limits<float>::infinity();
    expect(Arithmetic::Unavailable);
    for (auto& value : transposed) value = moss::round_to_fp16(value);
    project(std::span(&matrix, 1), transposed.data(), batch, batch);
    expect(Arithmetic::ExactOnly);
}

void test_prefill_panel_boundary() {
    using namespace moss::cpu_prefill;
    if (!available()) return;
    constexpr unsigned rows = 16, columns = 2051, batch = 17, pitch = 24;
    std::vector<std::int8_t> weights(rows * columns);
    std::array<float, rows> scales{};
    std::vector<float> transposed(columns * pitch);
    for (unsigned i = 0; i < weights.size(); ++i) weights[i] = static_cast<int>(i * 17 % 231) - 115;
    for (unsigned i = 0; i < rows; ++i) scales[i] = 0.0831f + i * 0.0011f;
    std::uint32_t state = 93;
    for (auto& value : transposed) {
        state = state * 1664525u + 1013904223u;
        value = std::bit_cast<float>((state & 0x807fffffu) | ((126u + state % 2u) << 23));
    }
    std::array<float, batch * rows> separate{}, fused{};
    const auto bytes = std::as_bytes(std::span(weights));
    const std::array matrices{
        Matrix{bytes, scales, separate.data(), rows, columns, Arithmetic::Separate},
        Matrix{bytes, scales, fused.data(), rows, columns, Arithmetic::Fused}
    };
    WorkerTeam team(3);
    project(matrices, transposed.data(), batch, pitch, &team);
    for (unsigned b = 0; b < batch; ++b) {
        for (unsigned r = 0; r < rows; ++r) {
            float split_sum = 0, fused_sum = 0;
            for (unsigned k = 0; k < columns; ++k) {
                const float input = transposed[k * pitch + b];
                const float weight = weights[r * columns + k];
                const volatile float product = input * weight;
                split_sum += product;
                // All terms are multiples of 2^-24 and the absolute sum is
                // below 2^19. Double holds each exact multiply-add here.
                fused_sum = static_cast<float>(static_cast<double>(input) * weight + fused_sum);
            }
            const auto index = b * rows + r;
            if (separate[index] != split_sum * scales[r] || fused[index] != fused_sum * scales[r]) {
                throw std::runtime_error("CPU prefill lost a partial sum or selected the wrong arithmetic");
            }
        }
    }
}

void test_int8_prefill_tail() {
    namespace tail = moss::cpu_prefill_tail;
    using namespace moss::cpu_prefill;
    if (!available() || !tail::narrow_int8_compiled) return;
    constexpr unsigned rows = 8, columns = 128;
    std::array<std::int8_t, rows * columns> weights;
    std::array<float, rows> scales;
    for (unsigned i = 0; i < weights.size(); ++i) weights[i] = static_cast<std::int8_t>(int(i * 17 % 251) - 125);
    for (unsigned row = 0; row < rows; ++row) scales[row] = 0.0323f + row * 0.0011f;

    std::array<float, columns * tail::pitch> transposed;
    std::uint32_t state = 651;
    for (auto& value : transposed) {
        state = state * 1664525u + 1013904223u;
        value = std::bit_cast<float>((state & 0x807fffffu) | (126u << 23));
    }

    WorkerTeam team(2);
    for (const auto batch : {min_tail_batch, max_tail_batch}) {
        for (const auto lanes : {4u, 8u}) {
            for (const auto mode : {Arithmetic::Separate, Arithmetic::Fused}) {
                std::array<float, max_tail_batch * rows> output;
                const Matrix matrix{std::as_bytes(std::span(weights)), scales, output.data(), rows, columns, mode};
                tail::project(std::span(&matrix, 1), transposed.data(), batch, lanes, &team, true);
                for (unsigned sample = 0; sample < batch; ++sample) {
                    for (unsigned row = 0; row < rows; ++row) {
                        float total = 0.0f;
                        for (unsigned lane = 0; lane < lanes; ++lane) {
                            float sum = 0.0f;
                            for (unsigned word = lane * 4; word < columns; word += lanes * 4) {
                                for (unsigned component = 0; component < 4; ++component) {
                                    const unsigned column = word + component;
                                    const float value = transposed[column * tail::pitch + sample];
                                    const float weight = weights[row * columns + column];
                                    if (mode == Arithmetic::Fused) {
                                        sum = std::fma(value, weight, sum);
                                    } else {
                                        const volatile float product = value * weight;
                                        sum += product;
                                    }
                                }
                            }
                            total += sum;
                        }
                        const float expected = total * scales[row];
                        const float actual = output[sample * rows + row];
                        if (std::bit_cast<std::uint32_t>(expected) != std::bit_cast<std::uint32_t>(actual)) {
                            throw std::runtime_error("AVX2 prefill tail changed packed-lane arithmetic");
                        }
                    }
                }
            }
        }
    }
}

void test_host_prefill(Gpu& gpu) {
    constexpr unsigned rows = 1024, columns = 2048, max_batch = 32;
    std::vector<std::uint16_t> half(std::size_t{rows} * columns);
    std::vector<std::int8_t> integers(half.size());
    std::vector<float> scales(rows), input(max_batch * columns);
    for (std::size_t i = 0; i < half.size(); ++i) {
        half[i] = static_cast<std::uint16_t>(0x2200 + (i * 73) % 4096 + (i % 7 < 3 ? 0x8000 : 0));
        integers[i] = static_cast<std::int8_t>(int(i % 255) - 127);
    }
    for (unsigned i = 0; i < rows; ++i) scales[i] = static_cast<float>(i % 31 + 1) / 1024.0f;
    for (unsigned i = 0; i < input.size(); ++i) {
        input[i] = moss::fp16_to_float(static_cast<std::uint16_t>(0x2000 + i * 29 % 3072 + (i % 3 ? 0x8000 : 0)));
    }
    const Tensor fp16{DType::F16, {rows, columns}, std::as_bytes(std::span(half)), {}};
    const Tensor int8{DType::I8, {rows, columns}, std::as_bytes(std::span(integers)), scales};
    auto in = gpu.allocate(input.size() * sizeof(float), true);
    auto out_f16 = gpu.allocate(max_batch * rows * sizeof(float), true);
    auto out_i8 = gpu.allocate(max_batch * rows * sizeof(float), true);
    const std::array targets{moss::ProjectionTarget{fp16, out_f16}, moss::ProjectionTarget{int8, out_i8}};

    const auto compare = [&](unsigned batch) {
        const auto values = std::span(input).first(batch * columns);
        const auto expected_f16 = gpu.project(fp16, values, batch);
        const auto expected_i8 = gpu.project(int8, values, batch);
        gpu.write(in, std::as_bytes(values));
        gpu.begin();
        if (!gpu.try_run_cpu_prefill(targets, in, batch)) gpu.record_independent_projects(targets, in, batch);
        gpu.submit();
        std::vector<float> actual(expected_f16.size());
        for (const auto& target : targets) {
            const auto& expected = target.weights.dtype == DType::F16 ? expected_f16 : expected_i8;
            gpu.read(target.output, std::as_writable_bytes(std::span(actual)));
            if (!std::equal(actual.begin(), actual.end(), expected.begin(), [](float a, float b) {
                    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
                })) {
                throw std::runtime_error("Host prefill changed a software Vulkan projection result");
            }
        }
    };
    compare(17);
    // Qualify using actual full-mantissa inputs, then check the cached mode
    // on independent input values at the same type, geometry and batch.
    std::uint32_t state = 6912;
    const auto full_precision_input = [&] {
        for (float& value : input) {
            state = state * 1664525u + 1013904223u;
            value = std::bit_cast<float>((state & 0x807fffffu) | ((114u + state % 20u) << 23));
        }
    };
    full_precision_input();
    compare(max_batch);
    full_precision_input();
    compare(max_batch);
    for (const auto batch : {moss::cpu_prefill::min_tail_batch, 13u, moss::cpu_prefill::max_tail_batch}) {
        full_precision_input();
        compare(batch);
        full_precision_input();
        compare(batch);
    }
    gpu.clear_resident();
    // Exercise an exceptional output and then a nonfinite source shared by both projections.
    half[7 * columns + 2] = 0x7c09u;
    half[7 * columns + 9] = 0x7e53u;
    scales[3] = std::bit_cast<float>(0x7fa02123u);
    compare(17);
    input[13] = std::bit_cast<float>(0xffc01234u);
    input[columns + 9] = std::bit_cast<float>(0x00000001u);
    compare(17);

    // Full-mantissa FP32 inputs distinguish fused from separately rounded
    // multiplication. Software Vulkan implementations may use either.
    full_precision_input();
    compare(17);

    gpu.begin_reusable(4);
    if (gpu.try_run_cpu_prefill(targets, in, 17)) {
        throw std::runtime_error("Host prefill executed during command capture");
    }
    gpu.cancel();
    gpu.begin();
    const std::array aliased{moss::ProjectionTarget{fp16, out_f16}, moss::ProjectionTarget{int8, out_f16}};
    if (gpu.try_run_cpu_prefill(aliased, in, 17)) {
        throw std::runtime_error("Host prefill accepted overlapping outputs");
    }
    gpu.cancel();
    gpu.begin();
    const auto saved_rounding = std::fegetround();
    if (saved_rounding != -1 && std::fesetround(FE_DOWNWARD) == 0) {
        const bool used_host = gpu.try_run_cpu_prefill(targets, in, 17);
        std::fesetround(saved_rounding);
        if (used_host) throw std::runtime_error("Host prefill accepted non-default rounding");
    }
    gpu.cancel();
    gpu.clear_resident();
}

void test_storage_split(Gpu& gpu) {
    // A device whose storage ranges end at 128 MiB needs a separate buffer per slice.
    constexpr std::uint32_t rows = 155648;
    constexpr std::uint32_t cols = 456;
    std::vector<std::uint16_t> packed(std::size_t{rows} * cols);
    std::vector<float> expected(rows);
    for (std::uint32_t row = 0; row < rows; ++row) {
        packed[std::size_t{row} * cols + 1] = row % 2u ? 0xbc00u : 0x3c00u;
        expected[row] = row % 2u ? -0.5f : 0.5f;
    }
    std::vector<float> input(cols);
    input[1] = 0.5f;
    const Tensor weights{DType::F16, {rows, cols}, std::as_bytes(std::span(packed)), {}};
    expect_close(gpu.project(weights, input), expected);
    gpu.clear_resident();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "usage: gpu_test <shader-directory> [gpu|cpu]\n";
        return 2;
    }
    try {
        const std::string_view device = argc == 3 ? argv[2] : "auto";
        if (device != "gpu" && device != "cpu" && device != "auto") {
            throw std::invalid_argument("Device must be gpu or cpu");
        }
        auto preference = moss::DevicePreference::Auto;
        if (device == "cpu") {
            preference = moss::DevicePreference::Cpu;
        } else if (device == "gpu") {
            preference = moss::DevicePreference::Gpu;
        }
        Gpu gpu(argv[1], preference);
        test_prefill_worker_jobs();
        test_prefill_arithmetic_selection();
        test_prefill_panel_boundary();
        test_int8_prefill_tail();
        test_projection(gpu, 9, 132, 1);
        test_projection(gpu, 14, 256, 1);
        test_projection(gpu, 16, 128, 1);
        test_rvq_half_accumulation();
        test_codec_normalization(gpu);
        test_split_attention(gpu);
        if (gpu.supports_attention_cache_fusion() || gpu.supports_cpu_norm_cache()) {
            for (const bool rope : {false, true}) {
                test_fused_attention_cache(gpu, 1, 0, rope);
                test_fused_attention_cache(gpu, 3, 15, rope);
                test_fused_attention_cache(gpu, 32, 319, rope);
            }
        }
        if (gpu.supports_local_attention()) test_fused_attention_cache(gpu, 1, 32, false);
        if (gpu.is_cpu()) {
            test_cpu_convolutions(gpu);
            test_host_prefill(gpu);
        }
        test_projection(gpu, 3, 9, 7);
        test_projection(gpu, 19, 35, 23);
        test_projection(gpu, 64, 64, 19, true);
        test_projection(gpu, 64, 64, 65, true);
        test_wide_matrix_tiles(gpu);
        test_greedy_text(gpu);
        test_vocoder_workgroups(gpu);
        test_ordered_codec_sums(gpu);
        test_greedy_audio(gpu);
        test_verified_audio_sampler(gpu);
        test_grouped_storage(gpu);
        test_storage_upload_and_growth(gpu);
        test_dispatch_order(gpu);
        test_reusable_recording(gpu);
        test_independent_projection_group(gpu);
        test_gated_projection(gpu);
        test_linear_residual(gpu);
        test_upload_batch_retry(gpu);
#ifdef __linux__
        test_projection_refault(gpu);
#endif
        test_storage_split(gpu);
        std::cout << "Vulkan projection and dispatch tests passed on " << gpu.device_name() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
