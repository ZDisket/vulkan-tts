#include "assets.hpp"

#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::filesystem::path assets(argv[1]);
    if (!std::filesystem::exists(assets / "tokenizer.bin")) return 77;
    try {
        moss::Tokenizer tokenizer(assets);
        const auto check = [&](std::u8string_view text, std::initializer_list<std::uint32_t> expected) {
            const std::string_view bytes(reinterpret_cast<const char*>(text.data()), text.size());
            if (tokenizer.encode(bytes) != std::vector<std::uint32_t>(expected)) {
                throw std::runtime_error("Token IDs differ from checkpoint for " + std::string(bytes));
            }
        };
        check(u8"The library is open.", {785, 6733, 374, 1787, 13});
        check(u8"Caf\u00e9 and cafe\u0301", {34, 2577, 963, 323, 51950});
        check(u8"\u4e2d\u6587\u3067\u3059\u3002", {104811, 37541, 1773});
        check(u8"\uac01 \u1100\u1161\u11a8", {126317, 126804});
        check(u8"I'll check at 10:05.\n", {40, 3278, 1779, 518, 220, 16, 15, 25, 15, 20, 624});
        check(u8"<|im_start|>user<|im_end|>", {151644, 872, 151645});
        check(u8"\U0001f333\twater", {146135, 6692, 962});
        check(u8"aaaaaaa", {28458, 32646});
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
