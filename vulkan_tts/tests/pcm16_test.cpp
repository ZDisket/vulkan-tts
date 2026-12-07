#include "pcm16.hpp"

#include <array>
#include <cfenv>
#include <iostream>
#include <vector>

namespace {

void compare(std::span<const float> values, bool nearest) {
    std::vector<std::uint16_t> output(values.size() + 1, 0xc123);
    moss::encode_pcm16le(values, output, nearest);
    const auto bytes = std::as_bytes(std::span(output));
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto expected = static_cast<std::uint16_t>(std::lround(std::clamp(values[i], -1.0f, 1.0f) * 32767.0f));
        if (bytes[2 * i] != static_cast<std::byte>(expected & 0xffu) ||
            bytes[2 * i + 1] != static_cast<std::byte>(expected >> 8u)) {
            throw std::runtime_error("PCM output differs at a rounding boundary");
        }
    }
    if (output.back() != 0xc123) throw std::runtime_error("PCM conversion exceeded the requested sample count");
}

}  // namespace

int main() try {
    const int saved = std::fegetround();
    for (const auto mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        if (std::fesetround(mode) != 0) continue;
        std::vector<float> finite{0.0f, -0.0f, 1.0f, -1.0f, std::numeric_limits<float>::denorm_min()};
        for (int i = -32767; i < 32767; ++i) {
            const float boundary = (static_cast<float>(i) + 0.5f) / 32767.0f;
            finite.insert(finite.end(), {std::nextafter(boundary, -2.0f), boundary, std::nextafter(boundary, 2.0f)});
        }
        compare(finite, mode == FE_TONEAREST);
        finite.push_back(2.0f);
        finite.push_back(-2.0f);
        compare(finite, mode == FE_TONEAREST);
    }
    std::fesetround(saved);
    for (const auto special : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        std::array<std::uint16_t, 2> out{0x1234, 0x1234};
        try {
            moss::encode_pcm16le(std::array{0.0f, special}, out, true);
            return 1;
        } catch (const std::runtime_error&) {
            if (out != std::array<std::uint16_t,2>{0x1234, 0x1234}) return 1;
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
