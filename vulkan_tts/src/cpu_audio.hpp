#pragma once

#include "audio.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace moss {

class CpuAudioDecoder {
public:
    static constexpr std::uint32_t sample_rate = AudioDecoder::sample_rate;
    static constexpr std::uint32_t samples_per_code_frame = AudioDecoder::samples_per_code_frame;
    static constexpr std::uint32_t feature_width = AudioDecoder::feature_width;
    static constexpr std::uint32_t max_code_frames = AudioDecoder::max_code_frames;

    explicit CpuAudioDecoder(const std::filesystem::path& asset_dir);
    ~CpuAudioDecoder();
    CpuAudioDecoder(const CpuAudioDecoder&) = delete;
    CpuAudioDecoder& operator=(const CpuAudioDecoder&) = delete;

    std::vector<float> decode(std::span<const std::int32_t> codes, std::size_t frames,
                              std::size_t codebooks = 32);
    std::vector<float> features(std::span<const std::int32_t> codes, std::size_t frames,
                                std::size_t codebooks = 32);
    std::vector<float> vocode(std::span<const float> features);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moss
