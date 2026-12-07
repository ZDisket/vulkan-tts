#include "half_bulk.hpp"
#include "prompt_padding.hpp"

#include <array>
#include <bit>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void add(std::span<float> row, std::span<const float> pad) {
    for (std::size_t i = 0; i < row.size(); ++i) row[i] += pad[i];
    moss::round_to_fp16(row);
}

void check(std::span<const float> source) {
    std::array<std::vector<float>, 32> pads;
    for (auto& row : pads) row.resize(source.size());
    for (const auto first_different : {0u, 1u, 2u, 10u, 32u}) {
        if (first_different < pads.size()) pads[first_different][0] = -0.0f;
        const auto prefix = moss::leading_positive_zero_pads(pads);
        require(prefix == first_different, "Signed-zero pad counted as positive zero");
        // A nonzero row, followed by more zero rows, must still run in order.
        if (first_different < pads.size()) pads[first_different][1] = 0x1p-24f;
        for (const auto count : {0u, 1u, 2u, 3u, 8u, 11u, 32u}) {
            std::vector<float> expected(source.begin(), source.end());
            auto actual = expected;
            for (std::uint32_t i = 0; i < count; ++i) add(expected, pads[i]);
            moss::for_each_prompt_pad(count, prefix, [&](std::uint32_t i) { add(actual, pads[i]); });
            require(std::memcmp(expected.data(), actual.data(), source.size_bytes()) == 0,
                    "FP16-rounded prompt padding changed bits");
        }
        if (first_different < pads.size()) pads[first_different].assign(source.size(), 0.0f);
    }
}

}  // namespace

int main() {
    try {
        const std::array fp32{
            -0x1p-30f, 0x1p-30f, -0x1p-25f, -0.0f, 0.0f, 0x1.002p0f, -65520.0f, 65520.0f,
            std::bit_cast<float>(0xff800001u), std::bit_cast<float>(0x7fc12345u), -0x1p-149f, 0x1p-149f};
        check(fp32);
        std::vector<float> fp16(65536);
        for (std::uint32_t bits = 0; bits < fp16.size(); ++bits) {
            fp16[bits] = moss::fp16_to_float(static_cast<std::uint16_t>(bits));
        }
        check(fp16);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
