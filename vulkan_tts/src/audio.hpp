#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace moss {

class Gpu;

class AudioDecoder {
public:
    static constexpr std::uint32_t sample_rate = 48000;
    static constexpr std::uint32_t samples_per_code_frame = 3840;
    static constexpr std::uint32_t feature_width = 768;
    static constexpr std::uint32_t max_code_frames = 1500;
    // The final codec projection processes four rows per generated code frame.
    static constexpr std::uint32_t projection_warmup_frames = 4;

    AudioDecoder(const std::filesystem::path& asset_dir, Gpu& gpu);
    ~AudioDecoder();
    AudioDecoder(const AudioDecoder&) = delete;
    AudioDecoder& operator=(const AudioDecoder&) = delete;

    void prewarm_codec_projection();

    // Input is frame-major, with one entry for each retained codebook.
    std::vector<float> decode(std::span<const std::int32_t> codes, std::size_t frames,
                              std::size_t codebooks = 32, bool release_codec_weights = false);

    // Exposed separately to allow comparison against the codec and vocoder references.
    std::vector<float> features(std::span<const std::int32_t> codes, std::size_t frames,
                                std::size_t codebooks = 32);
    std::vector<float> vocode(std::span<const float> features);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moss
