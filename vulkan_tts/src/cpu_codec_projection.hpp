#pragma once

#include "cpu_prefill.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace moss::cpu_codec {

inline constexpr unsigned workspace_pitch = 32;

inline bool supports_batch(unsigned batch) noexcept {
    return (batch >= 16 && batch <= 26 && batch % 2 == 0) ||
           (batch >= 32 && batch <= 48 && batch % 4 == 0) || batch == 50 || batch == 52 || batch == 100;
}

inline bool finite_weights(std::span<const std::byte> weights) noexcept {
    if (weights.size() % sizeof(std::uint16_t)) return false;
    unsigned exceptional = 0;
    for (std::size_t i = 0; i < weights.size(); i += sizeof(std::uint16_t)) {
        std::uint16_t bits;
        std::memcpy(&bits, weights.data() + i, sizeof(bits));
        exceptional |= (bits & 0x7c00u) == 0x7c00u;
    }
    return exceptional == 0;
}

template<unsigned Pitch>
void project_batch(std::span<const float> input, unsigned count, const cpu_prefill::Matrix& matrix,
                   std::span<float> workspace, cpu_prefill::WorkerTeam* team) {
    for (unsigned column = 0; column < matrix.columns; ++column) {
        auto* range = workspace.data() + column * Pitch;
        for (unsigned item = 0; item < count; ++item) {
            range[item] = input[item * matrix.columns + column];
        }
        std::fill(range + count, range + Pitch, 0.0f);
    }
    if constexpr (Pitch < 24) {
        cpu_prefill::project<Pitch>(std::span(&matrix, 1), workspace.data(), count, team);
    } else {
        cpu_prefill::project(std::span(&matrix, 1), workspace.data(), count, Pitch, team);
    }
}

inline void project(std::span<const float> input, unsigned batch, cpu_prefill::Matrix matrix, std::span<float> workspace,
                    cpu_prefill::WorkerTeam* team) {
    if (batch <= 24) {
        project_batch<24>(input, batch, matrix, workspace, team);
        return;
    }
    constexpr unsigned block = 32;
    while (batch > block) {
        project_batch<block>(input, block, matrix, workspace, team);
        matrix.output += std::size_t{block} * matrix.rows;
        input = input.subspan(std::size_t{block} * matrix.columns);
        batch -= block;
    }
    if (batch <= 8) project_batch<8>(input, batch, matrix, workspace, team);
    else if (batch <= 16) project_batch<16>(input, batch, matrix, workspace, team);
    else if (batch <= 24) project_batch<24>(input, batch, matrix, workspace, team);
    else project_batch<block>(input, batch, matrix, workspace, team);
}

}  // namespace moss::cpu_codec
