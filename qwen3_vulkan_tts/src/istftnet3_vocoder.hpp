#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace moss {

class Gpu;
class GpuBuffer;

class IstftNet3Vocoder {
public:
    static constexpr std::uint32_t sample_rate = 48000;
    static constexpr std::uint32_t samples_per_feature_frame = 960;
    static constexpr std::uint32_t max_feature_frames = 12000;  // up to 240s @ 50 Hz

    IstftNet3Vocoder(const std::filesystem::path& asset_dir, Gpu& gpu);
    ~IstftNet3Vocoder();
    IstftNet3Vocoder(const IstftNet3Vocoder&) = delete;
    IstftNet3Vocoder& operator=(const IstftNet3Vocoder&) = delete;

    std::uint32_t feature_width() const noexcept;

    // Input is frame-major [input_frames, feature_width] float32 at 50 Hz.
    // Returns 48 kHz mono PCM float samples in [-1, 1].
    std::vector<float> vocode(std::span<const float> features);

    // Zero-copy device entry point: d_features holds [input_frames, feature_width] float32 on GPU.
    // Returns std::nullopt if the device fast path declines (caller should read to host and call vocode()).
    std::optional<std::vector<float>> try_vocode_device(const GpuBuffer& d_features, std::uint32_t input_frames);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moss
