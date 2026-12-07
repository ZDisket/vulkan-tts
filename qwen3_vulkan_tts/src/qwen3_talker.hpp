#pragma once

#include "assets.hpp"
#include "sampling.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace moss {

class Gpu;
class TensorStore;

struct Qwen3GenerationOptions {
    std::string speaker;
    std::optional<std::uint32_t> speaker_id;
    std::string language = "english";
    std::uint32_t emotion_id = 0;
    float energy = 0.734189f;
    float style_strength = 1.0f;
    std::uint32_t max_frames = 512;
    std::uint64_t seed = 0;
    Sampling talker{0.8f, 0.92f, 50, 1.05f};
    Sampling subtalker{0.8f, 0.92f, 50, 1.0f};
};

struct Qwen3Codes {
    static constexpr std::uint32_t codebooks = 16;
    std::vector<std::int32_t> codes;  // frame-major: [frames * 16]
    bool ended = false;

    std::size_t frames() const noexcept { return codes.size() / codebooks; }
};

class Qwen3Talker {
public:
    Qwen3Talker(const TensorStore& weights, Gpu& gpu, std::span<const Speaker> speakers = {});
    ~Qwen3Talker();
    Qwen3Talker(const Qwen3Talker&) = delete;
    Qwen3Talker& operator=(const Qwen3Talker&) = delete;

    // text_tokens: BPE token IDs of the user text (without chat template wrapper).
    Qwen3Codes generate(std::span<const std::uint32_t> text_tokens,
                        const Qwen3GenerationOptions& options) const;

    // Release reusable GPU scratch/recordings (e.g. before single-render decode).
    void release_device_state() const;

    bool is_conditioned() const noexcept;
    std::uint32_t num_speakers() const noexcept;
    std::uint32_t num_emotions() const noexcept;
    std::uint32_t resolve_speaker_id(std::string_view name) const;
    std::string speaker_name(std::uint32_t id) const;

    static std::uint32_t speaker_id(std::string_view name);
    static std::uint32_t language_id(std::string_view name, std::string_view speaker);
    static std::uint32_t emotion_id(std::string_view name);
    static std::vector<std::string_view> supported_speakers();
    static std::vector<std::string_view> supported_languages();
    static std::vector<std::string_view> supported_emotions();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moss
