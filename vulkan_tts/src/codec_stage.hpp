#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace moss {

class Gpu;
class GpuBuffer;
class TensorStore;

struct CodecStageShape {
    std::uint32_t frames;
    std::uint32_t layers;
    std::uint32_t width;
    std::uint32_t heads;
    std::uint32_t context;
};

// Returns false if this bundle or device needs the host-assisted codec path.
bool run_codec_stage(Gpu& gpu, const TensorStore& codec, const std::string& prefix,
                     CodecStageShape shape, std::span<float> state, std::span<const float> sine,
                     std::span<const float> cosine, const GpuBuffer& gelu_table,
                     std::optional<bool>* native_weight_validity = nullptr);

}  // namespace moss
