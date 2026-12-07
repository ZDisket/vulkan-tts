#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace moss {

class Gpu;
class TensorStore;

struct Sampling {
    float temperature = 0.8f;
    float top_p = 0.92f;
    std::uint32_t top_k = 0;
    float repetition_penalty = 1.0f;
};

struct GenerationOptions {
    std::uint32_t speaker = 31;
    std::uint32_t emotion = 0;
    float energy = 0.5f;
    std::uint32_t codebooks = 32;
    std::uint32_t max_frames = 160;
    std::uint64_t seed = 0;
    Sampling audio;
    Sampling text{0.0f, 1.0f, 0, 1.0f};
};

struct GeneratedCodes {
    std::uint32_t codebooks = 0;
    std::vector<std::int32_t> codes;
    std::vector<std::uint32_t> controls;
    bool ended = false;

    std::size_t frames() const noexcept { return controls.size(); }
};

struct FrameNotification {
    std::size_t frame_count = 0;
    std::function<void()> callback;
};

class Transformer {
public:
    // The model storage and GPU must outlive the transformer.
    Transformer(const TensorStore& weights, Gpu& gpu);
    ~Transformer();

    GeneratedCodes generate(std::span<const std::uint32_t> prompt, const GenerationOptions& options) const;
    GeneratedCodes generate(std::span<const std::uint32_t> prompt, const GenerationOptions& options,
                            const FrameNotification& notification) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moss
