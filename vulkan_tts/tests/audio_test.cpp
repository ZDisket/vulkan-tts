#include "audio.hpp"
#include "gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

template<class Value>
std::vector<Value> read_values(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("Cannot read " + path.string());
    const auto size = input.tellg();
    if (size <= 0 || size % sizeof(Value)) throw std::runtime_error("Invalid size for " + path.string());
    std::vector<Value> values(static_cast<std::size_t>(size) / sizeof(Value));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(size));
    if (!input) throw std::runtime_error("Cannot read entire " + path.string());
    return values;
}

void compare(std::string_view label, std::span<const float> values, std::span<const float> expected,
             double max_normalized_error) {
    if (values.size() != expected.size() || values.empty()) throw std::runtime_error("Output length mismatch");
    double diff = 0, reference_energy = 0, actual_energy = 0, dot = 0, max_diff = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i])) throw std::runtime_error("Audio tensor values must be finite");
        double delta = static_cast<double>(values[i]) - expected[i];
        diff += delta * delta;
        reference_energy += static_cast<double>(expected[i]) * expected[i];
        actual_energy += static_cast<double>(values[i]) * values[i];
        dot += static_cast<double>(expected[i]) * values[i];
        max_diff = std::max(max_diff, std::abs(delta));
    }
    auto normalized_error = std::sqrt(diff / reference_energy);
    std::cout << label << " count=" << values.size() << " NRMSE=" << normalized_error
              << " correlation=" << dot / std::sqrt(reference_energy * actual_energy) << " max=" << max_diff << std::endl;
    if (!(normalized_error <= max_normalized_error)) throw std::runtime_error("Audio tensor differs from the reference");
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 4 || argc > 7) {
        std::cerr << "Usage: audio-test SHADERS ASSETS REFERENCE_PREFIX [cpu|gpu] [codebooks] [codec|vocoder|both]\n";
        return 2;
    }
    const auto path = std::filesystem::path(argv[3]);
    std::string_view type = argc > 4 ? argv[4] : "gpu";
    auto gpu = moss::Gpu(argv[1], type == "cpu" ? moss::DevicePreference::Cpu : moss::DevicePreference::Gpu);
    auto decoder = moss::AudioDecoder(argv[2], gpu);
    const auto codebooks = argc > 5 ? std::stoul(argv[5]) : 32;
    const std::string_view segment = argc > 6 ? argv[6] : "both";
    const auto expected_features = read_values<float>(path.string() + ".features");
    std::vector<float> computed_features;
    const auto start = std::chrono::steady_clock::now();
    std::cout << "Device: " << gpu.device_name() << std::endl;
    if (segment != "vocoder") {
        const auto codes = read_values<std::int32_t>(path.string() + ".codes");
        computed_features = decoder.features(codes, codes.size() / codebooks, codebooks);
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "Codec seconds: " << seconds << std::endl;
        compare("features", computed_features, expected_features, 0.025);
    }
    if (segment != "codec") {
        const auto vocoder_start = std::chrono::steady_clock::now();
        const auto expected_pcm = read_values<float>(path.string() + ".pcm");
        const auto audio = decoder.vocode(expected_features);
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - vocoder_start).count();
        std::cout << "Vocoder seconds: " << seconds << std::endl;
        compare("vocoder", audio, expected_pcm, 0.004);
        if (!computed_features.empty()) {
            const auto end_to_end = decoder.vocode(computed_features);
            compare("codec and vocoder", end_to_end, expected_pcm, 0.12);
        }
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
