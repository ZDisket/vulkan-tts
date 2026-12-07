#pragma once

#include "qwen3_decoder.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace moss {

class CpuQwen3Decoder {
public:
    static constexpr std::uint32_t codebooks = 16;

    explicit CpuQwen3Decoder(const std::filesystem::path& asset_dir,
                             Qwen3VocoderMode vocoder_mode = Qwen3VocoderMode::Auto);
    ~CpuQwen3Decoder();
    CpuQwen3Decoder(const CpuQwen3Decoder&) = delete;
    CpuQwen3Decoder& operator=(const CpuQwen3Decoder&) = delete;

    std::uint32_t sample_rate() const noexcept;
    std::uint32_t samples_per_frame() const noexcept;
    std::string_view vocoder_name() const noexcept;

    std::vector<float> decode(std::span<const std::int32_t> codes, std::size_t frames);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moss
