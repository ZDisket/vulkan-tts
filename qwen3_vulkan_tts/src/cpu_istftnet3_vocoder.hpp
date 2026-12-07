#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace moss {

class CpuIstftNet3Vocoder {
public:
    static constexpr std::uint32_t sample_rate = 48000;
    static constexpr std::uint32_t samples_per_feature_frame = 960;
    static constexpr std::uint32_t max_feature_frames = 12000;

    explicit CpuIstftNet3Vocoder(const std::filesystem::path& asset_dir);
    ~CpuIstftNet3Vocoder();
    CpuIstftNet3Vocoder(const CpuIstftNet3Vocoder&) = delete;
    CpuIstftNet3Vocoder& operator=(const CpuIstftNet3Vocoder&) = delete;

    std::uint32_t feature_width() const noexcept;

    // Input is frame-major [input_frames, feature_width] float32 at 50 Hz.
    // Returns 48 kHz mono PCM float samples in [-1, 1].
    std::vector<float> vocode(std::span<const float> features) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moss
