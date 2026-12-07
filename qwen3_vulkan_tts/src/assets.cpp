#include "assets.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace moss {
namespace {

static_assert(std::endian::native == std::endian::little);

std::filesystem::path with_suffix(std::filesystem::path base, const char* suffix) {
    base += suffix;
    return base;
}

class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path) {
#ifdef _WIN32
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
        LARGE_INTEGER size;
        if (file_ != INVALID_HANDLE_VALUE && GetFileSizeEx(file_, &size) && size.QuadPart > 0 &&
            static_cast<std::uint64_t>(size.QuadPart) <= std::numeric_limits<std::size_t>::max()) {
            size_ = static_cast<std::size_t>(size.QuadPart);
            mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (mapping_) data_ = static_cast<const std::byte*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        }
#else
        file_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat info{};
        if (file_ >= 0 && fstat(file_, &info) == 0 && info.st_size > 0 &&
            static_cast<std::uint64_t>(info.st_size) <= std::numeric_limits<std::size_t>::max()) {
            size_ = static_cast<std::size_t>(info.st_size);
            void* address = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, file_, 0);
            if (address != MAP_FAILED) data_ = static_cast<const std::byte*>(address);
        }
#endif
        if (!data_) {
            close_handles();
            throw std::runtime_error("Cannot map asset file " + path.string());
        }
    }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    ~MappedFile() { close_handles(); }
    std::span<const std::byte> bytes() const { return {data_, size_}; }

private:
    void close_handles() {
#ifdef _WIN32
        if (data_) UnmapViewOfFile(data_);
        if (mapping_) CloseHandle(mapping_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
#else
        if (data_) munmap(const_cast<std::byte*>(data_), size_);
        if (file_ >= 0) close(file_);
#endif
    }

    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
#else
    int file_ = -1;
#endif
};

struct StringHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view name) const noexcept {
        return std::hash<std::string_view>{}(name);
    }
};

template<class Integer>
Integer integer(std::string_view field) {
    Integer value{};
    auto result = std::from_chars(field.data(), field.data() + field.size(), value);
    if (result.ec != std::errc{} || result.ptr != field.data() + field.size()) {
        throw std::runtime_error("Invalid numeric tensor field: " + std::string(field));
    }
    return value;
}

std::vector<std::string_view> tab_fields(std::string_view line) {
    std::vector<std::string_view> fields;
    for (std::size_t end = line.find('\t'); end != std::string_view::npos; end = line.find('\t')) {
        fields.push_back(line.substr(0, end));
        line.remove_prefix(end + 1);
    }
    fields.push_back(line);
    return fields;
}

std::span<const std::byte> checked_subspan(std::span<const std::byte> bytes, std::size_t offset,
                                           std::size_t size) {
    if (offset > bytes.size() || size > bytes.size() - offset) {
        throw std::runtime_error("Tensor data extends outside its asset file");
    }
    return bytes.subspan(offset, size);
}

class TokenReader {
public:
    explicit TokenReader(std::span<const std::byte> bytes) : bytes_(bytes) {}

    std::string_view raw(std::size_t count) {
        if (count > bytes_.size()) throw std::runtime_error("Truncated tokenizer asset");
        std::string_view value(reinterpret_cast<const char*>(bytes_.data()), count);
        bytes_ = bytes_.subspan(count);
        return value;
    }

    std::uint32_t number() {
        const auto data = raw(4);
        std::uint32_t value = 0;
        for (std::uint32_t i = 0; i < 4; ++i) {
            value |= static_cast<std::uint32_t>(static_cast<unsigned char>(data[i])) << (8 * i);
        }
        return value;
    }

    std::size_t count(std::size_t minimum_record_bytes) {
        const std::uint32_t count = number();
        if (count > bytes_.size() / minimum_record_bytes) throw std::runtime_error("Invalid tokenizer record count");
        return count;
    }

    std::string string() { return std::string(raw(number())); }
    bool empty() const { return bytes_.empty(); }

private:
    std::span<const std::byte> bytes_;
};

using Code = std::uint32_t;

std::uint64_t pair_key(Code first, Code second) {
    return (static_cast<std::uint64_t>(first) << 32) | second;
}

std::vector<Code> decode_utf8(std::string_view text) {
    std::vector<Code> codepoints;
    codepoints.reserve(text.size());
    for (std::size_t start = 0; start < text.size();) {
        const auto first = static_cast<unsigned char>(text[start++]);
        if (first < 0x80) {
            codepoints.push_back(first);
            continue;
        }
        unsigned remaining = 0;
        Code code = 0;
        Code minimum = 0;
        if (first >= 0xc2 && first <= 0xdf) {
            remaining = 1;
            code = first & 0x1f;
            minimum = 0x80;
        } else if (first >= 0xe0 && first <= 0xef) {
            remaining = 2;
            code = first & 0x0f;
            minimum = 0x800;
        } else if (first >= 0xf0 && first <= 0xf4) {
            remaining = 3;
            code = first & 0x07;
            minimum = 0x10000;
        } else {
            throw std::runtime_error("Input is not valid UTF-8");
        }
        if (remaining > text.size() - start) throw std::runtime_error("Truncated UTF-8 input");
        for (unsigned i = 0; i < remaining; ++i) {
            const auto byte = static_cast<unsigned char>(text[start++]);
            if ((byte & 0xc0) != 0x80) throw std::runtime_error("Invalid UTF-8 continuation byte");
            code = (code << 6) | (byte & 0x3f);
        }
        if (code < minimum || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)) {
            throw std::runtime_error("Invalid UTF-8 code point");
        }
        codepoints.push_back(code);
    }
    return codepoints;
}

void append_utf8(std::string& text, Code code) {
    if (code < 0x80) {
        text.push_back(static_cast<char>(code));
    } else if (code < 0x800) {
        text.push_back(static_cast<char>(0xc0 | (code >> 6)));
        text.push_back(static_cast<char>(0x80 | (code & 0x3f)));
    } else if (code < 0x10000) {
        text.push_back(static_cast<char>(0xe0 | (code >> 12)));
        text.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
        text.push_back(static_cast<char>(0x80 | (code & 0x3f)));
    } else {
        text.push_back(static_cast<char>(0xf0 | (code >> 18)));
        text.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3f)));
        text.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
        text.push_back(static_cast<char>(0x80 | (code & 0x3f)));
    }
}

constexpr Code hangul_syllables = 0xac00;
constexpr Code hangul_leads = 0x1100;
constexpr Code hangul_vowels = 0x1161;
constexpr Code hangul_tails = 0x11a7;
constexpr Code hangul_lead_count = 19;
constexpr Code hangul_vowel_count = 21;
constexpr Code hangul_tail_count = 28;
constexpr Code hangul_per_lead = hangul_vowel_count * hangul_tail_count;
constexpr Code hangul_syllable_count = hangul_lead_count * hangul_per_lead;

bool newline(Code code) { return code == '\r' || code == '\n'; }

Code contraction_lowercase(Code code) {
    if (code >= 'A' && code <= 'Z') return code + ('a' - 'A');
    if (code == 0x17f) return 's';
    return code;
}

}  // namespace

std::size_t Tensor::discard_copied_pages(std::span<const std::byte> copied) const noexcept {
#if defined(__linux__) && defined(MADV_DONTNEED)
    if (read_only_mapping.empty() || copied.empty()) {
        return 0;
    }
    static const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        return 0;
    }
    const auto base = reinterpret_cast<std::uintptr_t>(read_only_mapping.data());
    const auto begin = reinterpret_cast<std::uintptr_t>(copied.data());
    if (begin < base || begin - base > read_only_mapping.size() ||
        copied.size() > read_only_mapping.size() - (begin - base)) {
        return 0;
    }

    const auto page = static_cast<std::size_t>(page_size);
    const auto next_page = (page - begin % page) % page;
    if (copied.size() <= next_page) {
        return 0;
    }
    const auto available = copied.size() - next_page;
    const auto complete_pages = available - available % page;
    if (complete_pages != 0) {
        // Keep the partial pages, which may still contain another tensor.
        (void)madvise(const_cast<std::byte*>(copied.data() + next_page), complete_pages, MADV_DONTNEED);
        return next_page + complete_pages;
    }
#else
    (void)copied;
#endif
    return 0;
}

struct TensorStore::Impl {
    explicit Impl(const std::filesystem::path& base) : mapped(std::make_shared<MappedFile>(with_suffix(base, ".bin"))) {
        const auto index_path = with_suffix(base, ".tsv");
        std::ifstream index(index_path);
        std::string line;
        if (!std::getline(index, line) || line != "MOSS_TENSORS_V1") {
            throw std::runtime_error("Invalid tensor index " + index_path.string());
        }
        while (std::getline(index, line)) {
            const auto fields = tab_fields(line);
            if (fields.size() < 5 || fields[0].empty()) throw std::runtime_error("Invalid tensor index row");
            const auto [dtype, element_bytes] = parse_type(fields[1]);
            const auto offset = integer<std::size_t>(fields[2]);
            const auto size = integer<std::size_t>(fields[3]);
            if (offset % 64 != 0) throw std::runtime_error("Unaligned tensor payload");

            Tensor tensor{dtype, {}, checked_subspan(mapped->bytes(), offset, size), {}, mapped->bytes(), mapped};
            std::size_t elements = 1;
            for (std::size_t i = 5; i < fields.size(); ++i) {
                const auto dimension = integer<std::uint32_t>(fields[i]);
                if (dimension != 0 && elements > std::numeric_limits<std::size_t>::max() / dimension) {
                    throw std::runtime_error("Tensor shape overflows address space");
                }
                elements *= dimension;
                tensor.shape.push_back(dimension);
            }
            if (size % element_bytes != 0 || elements != size / element_bytes) {
                throw std::runtime_error("Tensor shape and payload size disagree for " + std::string(fields[0]));
            }
            if (tensor.dtype == DType::I8) {
                if (tensor.shape.size() != 2 || fields[4] == "-") throw std::runtime_error("Int8 tensor needs row scales");
                const auto scale_offset = integer<std::size_t>(fields[4]);
                if (scale_offset % alignof(float) != 0) throw std::runtime_error("Unaligned tensor scales");
                const std::size_t rows = tensor.shape[0];
                const auto bytes = checked_subspan(mapped->bytes(), scale_offset, rows * sizeof(float));
                tensor.scales = {reinterpret_cast<const float*>(bytes.data()), rows};
            } else if (fields[4] != "-") {
                throw std::runtime_error("Unquantized tensor has unexpected scales");
            }
            if (!tensors.emplace(fields[0], std::move(tensor)).second) {
                throw std::runtime_error("Duplicate tensor " + std::string(fields[0]));
            }
        }
        if (!index.eof()) throw std::runtime_error("Failed reading index " + index_path.string());
    }

    static std::pair<DType, std::size_t> parse_type(std::string_view type) {
        if (type == "f16") return {DType::F16, 2};
        if (type == "f32") return {DType::F32, 4};
        if (type == "i8") return {DType::I8, 1};
        throw std::runtime_error("Unsupported tensor dtype " + std::string(type));
    }

    std::shared_ptr<MappedFile> mapped;
    std::unordered_map<std::string, Tensor, StringHash, std::equal_to<>> tensors;
};

TensorStore::TensorStore(const std::filesystem::path& base) : impl_(std::make_unique<Impl>(base)) {}
TensorStore::~TensorStore() = default;
TensorStore::TensorStore(TensorStore&&) noexcept = default;
TensorStore& TensorStore::operator=(TensorStore&&) noexcept = default;

const Tensor& TensorStore::at(std::string_view name) const {
    const auto match = impl_->tensors.find(name);
    if (match == impl_->tensors.end()) throw std::runtime_error("Tensor not found: " + std::string(name));
    return match->second;
}

bool TensorStore::contains(std::string_view name) const { return impl_->tensors.contains(name); }
std::span<const std::byte> TensorStore::payload() const noexcept { return impl_->mapped->bytes(); }

float fp16_to_float(std::uint16_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000) << 16;
    const std::uint32_t exponent = (bits >> 10) & 0x1f;
    std::uint32_t fraction = bits & 0x3ff;
    if (exponent == 0) {
        if (fraction == 0) return std::bit_cast<float>(sign);
        const auto shift = static_cast<std::uint32_t>(std::countl_zero(fraction) - 21);
        fraction = ((fraction << shift) & 0x3ff) << 13;
        return std::bit_cast<float>(sign | ((113u - shift) << 23) | fraction);
    }
    const std::uint32_t exponent32 = exponent == 31 ? 255 : exponent + 112;
    return std::bit_cast<float>(sign | (exponent32 << 23) | (fraction << 13));
}

struct Tokenizer::Impl {
    enum class Kind : Code { Other, Letter, Number, Space };

    struct Merge { Code rank; Code output; };

    // The asset supplies the entire immutable BPE table and its record count.
    // A reserved rank marks vacant slots, so every pair of 32-bit IDs is valid.
    class MergeTable {
        struct Entry {
            std::uint64_t key = 0;
            Merge value{UINT32_MAX, 0};
        };
        std::vector<Entry> entries_;

        std::size_t find_slot(std::uint64_t key) const {
            // Mix both token IDs before indexing the power-of-two table.
            auto hash = key ^ (key >> 33);
            hash *= 0xff51afd7ed558ccdULL;
            hash ^= hash >> 33;
            const auto mask = entries_.size() - 1;
            auto slot = static_cast<std::size_t>(hash) & mask;
            while (entries_[slot].value.rank != UINT32_MAX && entries_[slot].key != key) {
                slot = (slot + 1) & mask;
            }
            return slot;
        }

    public:
        void reserve(std::size_t count) {
            // TokenReader has already checked that each record occupies 12 bytes.
            entries_.resize(std::bit_ceil(std::max<std::size_t>(2, count + count / 2 + 1)));
        }

        bool insert(std::uint64_t key, Merge value) {
            auto& entry = entries_[find_slot(key)];
            if (entry.value.rank != UINT32_MAX) return false;
            entry = {key, value};
            return true;
        }

        const Merge* find(std::uint64_t key) const {
            const auto& entry = entries_[find_slot(key)];
            return entry.value.rank == UINT32_MAX ? nullptr : &entry.value;
        }
    };

    struct Interval { Code start; Code end; Kind kind; };
    struct Decomposition { Code first; Code second; };

    explicit Impl(const std::filesystem::path& path) {
        MappedFile file(path);
        TokenReader input(file.bytes());
        if (input.raw(8) != "MOSSBPE1") throw std::runtime_error("Invalid tokenizer asset " + path.string());
        for (auto& byte_id : byte_ids) byte_id = input.number();

        const auto merge_count = input.count(12);
        merges.reserve(merge_count);
        for (std::size_t rank = 0; rank < merge_count; ++rank) {
            const Code left = input.number();
            const Code right = input.number();
            const Code output = input.number();
            if (!merges.insert(pair_key(left, right), Merge{static_cast<Code>(rank), output})) {
                throw std::runtime_error("Duplicate BPE merge");
            }
        }
        const auto interval_count = input.count(12);
        intervals.reserve(interval_count);
        for (std::size_t i = 0; i < interval_count; ++i) {
            const auto start = input.number();
            const auto end = input.number();
            const auto kind = input.number();
            if (end < start || kind < 1 || kind > 3 || (!intervals.empty() && start <= intervals.back().end)) {
                throw std::runtime_error("Invalid Unicode class interval");
            }
            intervals.push_back({start, end, static_cast<Kind>(kind)});
        }
        const auto combining_count = input.count(8);
        for (std::size_t i = 0; i < combining_count; ++i) {
            const Code code = input.number();
            combining.emplace(code, input.number());
        }
        const auto decomposition_count = input.count(12);
        for (std::size_t i = 0; i < decomposition_count; ++i) {
            const Code code = input.number();
            const Code count = input.number();
            if (count == 0 || count > 2) throw std::runtime_error("Unsupported Unicode decomposition");
            const Code first = input.number();
            const Code second = count == 2 ? input.number() : 0;
            decompositions.emplace(code, Decomposition{first, second});
        }
        const auto composition_count = input.count(12);
        for (std::size_t i = 0; i < composition_count; ++i) {
            const Code first = input.number();
            const Code second = input.number();
            compositions.emplace(pair_key(first, second), input.number());
        }
        const auto added_count = input.count(8);
        for (std::size_t i = 0; i < added_count; ++i) {
            const Code token = input.number();
            auto value = input.string();
            if (value.empty()) throw std::runtime_error("Empty added token");
            added.emplace_back(std::move(value), token);
        }
        const auto speaker_count = input.count(8);
        for (std::size_t i = 0; i < speaker_count; ++i) {
            const auto id = input.number();
            speaker_list.push_back({id, input.string()});
        }
        if (!input.empty()) throw std::runtime_error("Unexpected trailing tokenizer data");
    }

    unsigned combining_class(Code code) const {
        const auto match = combining.find(code);
        return match == combining.end() ? 0 : match->second;
    }

    Kind kind(Code code) const {
        auto range = std::upper_bound(intervals.begin(), intervals.end(), code,
            [](Code value, const Interval& interval) { return value < interval.start; });
        if (range != intervals.begin() && code <= std::prev(range)->end) return std::prev(range)->kind;
        return Kind::Other;
    }

    void append_decomposed(Code code, std::vector<Code>& result, unsigned depth = 0) const {
        if (depth > 16) throw std::runtime_error("Cyclic Unicode decomposition");
        if (code >= hangul_syllables && code < hangul_syllables + hangul_syllable_count) {
            const Code index = code - hangul_syllables;
            result.push_back(hangul_leads + index / hangul_per_lead);
            result.push_back(hangul_vowels + index % hangul_per_lead / hangul_tail_count);
            if (index % hangul_tail_count != 0) result.push_back(hangul_tails + index % hangul_tail_count);
            return;
        }
        const auto match = decompositions.find(code);
        if (match == decompositions.end()) {
            result.push_back(code);
        } else {
            append_decomposed(match->second.first, result, depth + 1);
            if (match->second.second != 0) append_decomposed(match->second.second, result, depth + 1);
        }
    }

    Code compose(Code starter, Code code) const {
        if (starter >= hangul_leads && starter < hangul_leads + hangul_lead_count &&
            code >= hangul_vowels && code < hangul_vowels + hangul_vowel_count) {
            return hangul_syllables + (starter - hangul_leads) * hangul_per_lead +
                   (code - hangul_vowels) * hangul_tail_count;
        }
        if (starter >= hangul_syllables && starter < hangul_syllables + hangul_syllable_count &&
            (starter - hangul_syllables) % hangul_tail_count == 0 && code > hangul_tails &&
            code < hangul_tails + hangul_tail_count) {
            return starter + code - hangul_tails;
        }
        const auto match = compositions.find(pair_key(starter, code));
        return match == compositions.end() ? 0 : match->second;
    }

    std::vector<Code> normalize(std::string_view text) const {
        const auto original = decode_utf8(text);
        if (std::ranges::all_of(original, [](Code code) { return code < 0x80; })) return original;

        std::vector<Code> decomposed;
        decomposed.reserve(original.size());
        for (Code code : original) append_decomposed(code, decomposed);
        // Stable sort each run delimited by a character with canonical combining class zero.
        for (auto start = decomposed.begin(); start != decomposed.end();) {
            const auto end = std::find_if(start, decomposed.end(), [this](Code code) {
                return combining_class(code) == 0;
            });
            std::stable_sort(start, end, [this](Code a, Code b) {
                return combining_class(a) < combining_class(b);
            });
            start = end == decomposed.end() ? end : std::next(end);
        }
        std::vector<Code> normalized;
        normalized.reserve(decomposed.size());
        auto starter_offset = std::numeric_limits<std::size_t>::max();
        unsigned previous_class = 0;
        for (Code code : decomposed) {
            const unsigned code_class = combining_class(code);
            if (starter_offset < normalized.size() && (previous_class < code_class || previous_class == 0)) {
                if (const Code combined = compose(normalized[starter_offset], code); combined != 0) {
                    normalized[starter_offset] = combined;
                    continue;
                }
            }
            if (code_class == 0) starter_offset = normalized.size();
            normalized.push_back(code);
            previous_class = code_class;
        }
        return normalized;
    }

    static std::size_t contraction_length(std::span<const Code> input) {
        if (input[0] != '\'' || input.size() < 2) return 0;
        const Code first = contraction_lowercase(input[1]);
        if (first == 's' || first == 't' || first == 'm' || first == 'd') return 2;
        if (input.size() < 3) return 0;
        const Code second = contraction_lowercase(input[2]);
        return ((first == 'r' && second == 'e') || (first == 'v' && second == 'e') ||
                (first == 'l' && second == 'l')) ? 3 : 0;
    }

    // Match the checkpoint's ordered Qwen Unicode regex, then apply BPE to each match.
    std::size_t piece_length(std::span<const Code> input) const {
        if (const auto length = contraction_length(input); length != 0) return length;
        const Kind first = kind(input[0]);
        const Kind second = input.size() > 1 ? kind(input[1]) : Kind::Other;
        if (first == Kind::Letter || (first != Kind::Number && !newline(input[0]) && second == Kind::Letter)) {
            auto end = first == Kind::Letter ? std::size_t{1} : std::size_t{2};
            while (end < input.size() && kind(input[end]) == Kind::Letter) ++end;
            return end;
        }
        if (first == Kind::Number) return 1;
        if (first == Kind::Other || (input[0] == ' ' && input.size() > 1 && second == Kind::Other)) {
            auto end = first == Kind::Other ? std::size_t{1} : std::size_t{2};
            while (end < input.size() && kind(input[end]) == Kind::Other) ++end;
            while (end < input.size() && newline(input[end])) ++end;
            return end;
        }
        std::size_t end = 0;
        std::size_t after_newline = 0;
        while (end < input.size() && kind(input[end]) == Kind::Space) {
            if (newline(input[end])) after_newline = end + 1;
            ++end;
        }
        if (after_newline) return after_newline;
        return end != input.size() && end > 1 ? end - 1 : end;
    }

    void encode_piece(std::span<const Code> piece, std::vector<Code>& output) const {
        std::string bytes;
        bytes.reserve(piece.size());
        for (Code code : piece) append_utf8(bytes, code);
        constexpr std::size_t nil = std::numeric_limits<std::size_t>::max();
        struct Node {
            Code token;
            std::size_t prev;
            std::size_t next;
            bool live = true;
        };
        struct Pair {
            Merge merge;
            std::size_t left;
            std::size_t right;
            Code left_token;
            Code right_token;
        };
        const auto greater = [](const Pair& a, const Pair& b) {
            return a.merge.rank != b.merge.rank ? a.merge.rank > b.merge.rank : a.left > b.left;
        };
        std::priority_queue<Pair, std::vector<Pair>, decltype(greater)> queue(greater);
        std::vector<Node> nodes;
        nodes.reserve(bytes.size());
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            nodes.push_back({byte_ids[static_cast<unsigned char>(bytes[i])], i ? i - 1 : nil,
                             i + 1 < bytes.size() ? i + 1 : nil});
        }
        const auto enqueue = [&](std::size_t left, std::size_t right) {
            if (left == nil || right == nil) return;
            const Code a = nodes[left].token;
            const Code b = nodes[right].token;
            const auto merge = merges.find(pair_key(a, b));
            if (merge) queue.push({*merge, left, right, a, b});
        };
        for (std::size_t i = 1; i < nodes.size(); ++i) enqueue(i - 1, i);
        while (!queue.empty()) {
            const Pair pair = queue.top();
            queue.pop();
            Node& left = nodes[pair.left];
            Node& right = nodes[pair.right];
            if (!left.live || !right.live || left.next != pair.right ||
                left.token != pair.left_token || right.token != pair.right_token) continue;
            left.token = pair.merge.output;
            left.next = right.next;
            if (right.next != nil) nodes[right.next].prev = pair.left;
            right.live = false;
            enqueue(left.prev, pair.left);
            enqueue(pair.left, left.next);
        }
        for (const Node& node : nodes) {
            if (node.live) output.push_back(node.token);
        }
    }

    void encode_ordinary(std::string_view text, std::vector<Code>& output) const {
        const auto normalized = normalize(text);
        auto remaining = std::span<const Code>(normalized);
        while (!remaining.empty()) {
            const auto length = piece_length(remaining);
            encode_piece(remaining.first(length), output);
            remaining = remaining.subspan(length);
        }
    }

    std::vector<Code> encode(std::string_view text) const {
        std::vector<Code> output;
        while (!text.empty()) {
            const std::pair<std::string, Code>* chosen = nullptr;
            auto offset = std::string_view::npos;
            for (const auto& candidate : added) {
                const auto match = text.find(candidate.first);
                if (match != std::string_view::npos &&
                    (match < offset || (match == offset && candidate.first.size() > chosen->first.size()))) {
                    chosen = &candidate;
                    offset = match;
                }
            }
            encode_ordinary(text.substr(0, offset), output);
            if (!chosen) break;
            output.push_back(chosen->second);
            text.remove_prefix(offset + chosen->first.size());
        }
        return output;
    }

    std::array<Code, 256> byte_ids{};
    MergeTable merges;
    std::vector<Interval> intervals;
    std::unordered_map<Code, unsigned> combining;
    std::unordered_map<Code, Decomposition> decompositions;
    std::unordered_map<std::uint64_t, Code> compositions;
    std::vector<std::pair<std::string, Code>> added;
    std::vector<Speaker> speaker_list;
};

Tokenizer::Tokenizer(const std::filesystem::path& asset_dir)
    : impl_(std::make_unique<Impl>(asset_dir / "tokenizer.bin")) {}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

std::vector<Code> Tokenizer::encode(std::string_view text) const { return impl_->encode(text); }
std::span<const Speaker> Tokenizer::speakers() const { return impl_->speaker_list; }

std::vector<Code> Tokenizer::prompt(std::string_view text, std::string_view language) const {
    std::string chat = "<|im_start|>user\n<user_inst>\n"
                       "- Reference(s):\nNone\n- Instruction:\nNone\n- Tokens:\nNone\n"
                       "- Quality:\nNone\n- Sound Event:\nNone\n- Ambient Sound:\nNone\n- Language:\n";
    chat.append(language);
    chat += "\n- Text:\n";
    chat.append(text);
    chat += "\n</user_inst><|im_end|>\n<|im_start|>assistant\n";
    auto codes = encode(chat);
    if (std::find(codes.begin(), codes.end(), 151652u) != codes.end() ||
        std::find(codes.begin(), codes.end(), 151653u) != codes.end() || chat.find("<|audio|>") != std::string::npos) {
        throw std::runtime_error("Audio placeholders require audio references");
    }
    codes.push_back(151652);
    return codes;
}

}  // namespace moss
