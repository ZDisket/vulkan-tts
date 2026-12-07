#pragma once

#include "transformer.hpp"

#include <memory>
#include <span>

namespace moss {

class TensorStore;

class CpuTransformer {
public:
    explicit CpuTransformer(const TensorStore& weights);
    ~CpuTransformer();

    GeneratedCodes generate(std::span<const std::uint32_t> prompt, const GenerationOptions& options) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace moss
