#pragma once

#include "assets.hpp"
#include "qwen3_talker.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace moss {

class CpuQwen3Talker {
public:
    CpuQwen3Talker(const TensorStore& weights, std::span<const Speaker> speakers = {});
    ~CpuQwen3Talker();
    CpuQwen3Talker(const CpuQwen3Talker&) = delete;
    CpuQwen3Talker& operator=(const CpuQwen3Talker&) = delete;

    Qwen3Codes generate(std::span<const std::uint32_t> text_tokens,
                        const Qwen3GenerationOptions& options) const;

    bool is_conditioned() const noexcept;
    std::uint32_t num_speakers() const noexcept;
    std::uint32_t num_emotions() const noexcept;
    std::uint32_t resolve_speaker_id(std::string_view name) const;
    std::string speaker_name(std::uint32_t id) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moss
