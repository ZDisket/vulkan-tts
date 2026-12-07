#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace moss {

enum class DType { F16, F32, I8 };

struct Tensor {
    DType dtype;
    std::vector<std::uint32_t> shape;
    std::span<const std::byte> data;
    std::span<const float> scales;
    std::span<const std::byte> read_only_mapping{};
    // Keeps the read-only mapping valid if a device buffer still borrows its pages.
    std::shared_ptr<const void> mapping_owner{};

    // Return the prefix through the last complete page considered for release.
    std::size_t discard_copied_pages(std::span<const std::byte> copied) const noexcept;
};

// The views returned by at() are valid for the lifetime of this store.
class TensorStore {
public:
    explicit TensorStore(const std::filesystem::path& base);
    ~TensorStore();
    TensorStore(TensorStore&&) noexcept;
    TensorStore& operator=(TensorStore&&) noexcept;

    const Tensor& at(std::string_view name) const;
    bool contains(std::string_view name) const;
    std::span<const std::byte> payload() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct Speaker {
    std::uint32_t id;
    std::string name;
};

class Tokenizer {
public:
    explicit Tokenizer(const std::filesystem::path& asset_dir);
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

    std::vector<std::uint32_t> encode(std::string_view text) const;
    std::vector<std::uint32_t> prompt(std::string_view text, std::string_view language = "en") const;
    std::span<const Speaker> speakers() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

float fp16_to_float(std::uint16_t bits) noexcept;

}  // namespace moss
