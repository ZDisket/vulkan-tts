#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace moss {

class Gpu;

enum class Qwen3VocoderMode {
    Auto,       // Use iSTFTNet3 48 kHz if vocoder.bin + vocoder.tsv exist, else BigVGAN 24 kHz
    IstftNet3,  // Force iSTFTNet3 48 kHz vocoder on upsample[1] 50 Hz features
    BigVgan,    // Force built-in Qwen3 24 kHz BigVGAN decoder
};

class Qwen3Decoder {
public:
    static constexpr std::uint32_t codebooks = 16;

    Qwen3Decoder(const std::filesystem::path& asset_dir, Gpu& gpu,
                 Qwen3VocoderMode vocoder_mode = Qwen3VocoderMode::Auto);
    ~Qwen3Decoder();
    Qwen3Decoder(const Qwen3Decoder&) = delete;
    Qwen3Decoder& operator=(const Qwen3Decoder&) = delete;

    std::uint32_t sample_rate() const noexcept;
    std::uint32_t samples_per_frame() const noexcept;
    std::string_view vocoder_name() const noexcept;

    // Input is frame-major: [frames * 16] codes in [0..2047].
    // Returns mono PCM float samples in [-1, 1] at sample_rate() Hz.
    std::vector<float> decode(std::span<const std::int32_t> codes, std::size_t frames);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moss
