#include "assets.hpp"
#include "gpu.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include <unistd.h>

namespace {

unsigned imports = 0;
VkResult import_error = VK_SUCCESS;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void equal_bits(std::span<const float> left, std::span<const float> right) {
    require(left.size() == right.size() &&
                std::memcmp(left.data(), right.data(), left.size_bytes()) == 0,
            "Projection differs from ordinary upload");
}

class Fixture {
public:
    Fixture() {
        char path[] = "/tmp/moss-host-import.XXXXXX";
        require(mkdtemp(path), "Cannot create pack fixture directory");
        directory_ = path;
    }
    ~Fixture() {
        std::error_code ignored;
        std::filesystem::remove_all(directory_, ignored);
    }

    std::filesystem::path write_pack() const {
        const auto page_size = sysconf(_SC_PAGESIZE);
        require(page_size >= 4096, "Unsupported host page size for pack fixture");
        const auto page = static_cast<std::size_t>(page_size);
        const auto base = directory_ / "weights";
        std::vector<std::byte> bytes(2 * page + 256);
        std::array<std::uint16_t, 1024> halves;
        std::array<std::int8_t, 1024> quantized;
        std::array<float, 64> scales;
        for (std::size_t i = 0; i < halves.size(); ++i) {
            halves[i] = static_cast<std::uint16_t>(0x3400 + i % 177);
            quantized[i] = static_cast<std::int8_t>(static_cast<int>(i % 253) - 120);
        }
        for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = (i + 1) / 997.0f;
        std::memcpy(bytes.data() + 256, halves.data(), sizeof(halves));
        std::memcpy(bytes.data() + page, quantized.data(), sizeof(quantized));
        std::memcpy(bytes.data() + page + 1024, scales.data(), sizeof(scales));
        std::memcpy(bytes.data() + 2 * page, halves.data(), 256);
        std::memcpy(bytes.data() + 64, halves.data(), 6);

        std::ofstream data(base.string() + ".bin", std::ios::binary);
        data.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        data.close();
        require(data.good(), "Cannot write host import data fixture");
        std::ofstream index(base.string() + ".tsv");
        index << "MOSS_TENSORS_V1\n"
              << "f16\tf16\t256\t2048\t-\t64\t16\n"
              << "i8\ti8\t" << page << "\t1024\t" << page + 1024 << "\t64\t16\n"
              << "tail\tf16\t" << 2 * page << "\t256\t-\t8\t16\n"
              << "unpadded\tf16\t64\t6\t-\t3\t1\n";
        index.close();
        require(index.good(), "Cannot write host import index fixture");
        return base;
    }

private:
    std::filesystem::path directory_;
};

std::vector<float> copied_projection(moss::Gpu& gpu, moss::Tensor weights, std::span<const float> input) {
    weights.mapping_owner.reset();
    weights.read_only_mapping = {};
    return gpu.project(weights, input);
}

bool test_matrix(const std::filesystem::path& shaders, const std::filesystem::path& pack,
                 std::string_view name, std::string_view neighbor_name, bool fixture) {
    auto model = std::make_unique<moss::TensorStore>(pack);
    const auto& weights = model->at(name);
    const auto& neighbor = model->at(neighbor_name);
    std::weak_ptr<const void> mapping = weights.mapping_owner;
    require(!mapping.expired(), "Tensor failed to supply a mapping owner");
    std::vector<float> input(weights.shape[1]);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = (static_cast<int>(i % 43) - 21) / 211.0f;
    std::vector<float> output(weights.shape[0]);
    moss::Gpu gpu(shaders, moss::DevicePreference::Cpu);
    const auto expected = copied_projection(gpu, weights, input);

    for (const auto failure : {VK_ERROR_INVALID_EXTERNAL_HANDLE, VK_ERROR_OUT_OF_DEVICE_MEMORY}) {
        gpu.clear_resident();
        import_error = failure;
        const auto before = imports;
        equal_bits(expected, gpu.project(weights, input));
        import_error = VK_SUCCESS;
        if (imports == before) return false;
    }

    gpu.clear_resident();
    const auto before_batch = imports;
    struct BatchFailure {};
    try {
        gpu.upload_batch([&] {
            gpu.prepare_projection(weights);
            throw BatchFailure{};
        });
    } catch (const BatchFailure&) {
    }
    require(imports == before_batch + 1, "Faulted batch did not prepare an external allocation");

    const auto before = imports;
    gpu.prepare_projection(weights);
    gpu.prepare_projection(neighbor);
    require(imports == before + 1, "Neighbor bindings did not share a fresh imported host window");
    equal_bits(expected, gpu.project(weights, input));

    const auto resident = gpu.resident(weights);
    constexpr std::array replacement{std::byte{0x77}, std::byte{0xe9}, std::byte{0xf1}, std::byte{0x37}};
    std::array<std::byte, replacement.size()> readback{};
    const auto original = weights.data.first<replacement.size()>();
    require(!std::equal(original.begin(), original.end(), replacement.begin()), "Invalid pack marker");
    gpu.write(resident, replacement);
    gpu.read(resident, readback);
    require(readback == replacement, "Public resident buffer is no longer writable");
    require(!std::equal(original.begin(), original.end(), replacement.begin()), "Pack backing changed");
    equal_bits(expected, gpu.project(weights, input));

    if (fixture) {
        moss::Gpu baseline(shaders, moss::DevicePreference::Cpu);
        for (const auto fallback_name : {"tail", "unpadded"}) {
            const auto& fallback = model->at(fallback_name);
            const auto activation = std::span(input).first(fallback.shape[1]);
            equal_bits(copied_projection(baseline, fallback, activation), gpu.project(fallback, activation));
            require(imports == before + 1, "An incomplete pack window or unpadded weight was imported");
        }
    }

    const auto x = gpu.upload(std::as_bytes(std::span(input)));
    const auto y = gpu.allocate(output.size() * sizeof(float), true);
    gpu.begin_reusable(1);
    gpu.record_project(weights, x, y);
    auto recording = gpu.finish_reusable();
    gpu.clear_resident();
    gpu.prepare_projection(weights);
    require(imports == before + 1, "Cache clear re-imported an overlapping live window");
    gpu.clear_resident();
    model.reset();
    require(!mapping.expired(), "Recording failed to retain the model file mapping");
    gpu.replay(recording);
    gpu.read(y, std::as_writable_bytes(std::span(output)));
    equal_bits(expected, output);
    recording = {};
    require(mapping.expired(), "Model file mapping outlived its final imported allocation");
    return true;
}

}  // namespace

extern "C" {
decltype(vkAllocateMemory) __real_vkAllocateMemory;

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkAllocateMemory(
    VkDevice device, const VkMemoryAllocateInfo* allocate, const VkAllocationCallbacks* allocator,
    VkDeviceMemory* memory) {
    for (auto* extension = static_cast<const VkBaseInStructure*>(allocate->pNext); extension;
         extension = extension->pNext) {
        if (extension->sType != VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT) continue;
        ++imports;
        if (import_error != VK_SUCCESS) {
            // Failed allocators do not transfer ownership of this output value.
#if VK_USE_64_BIT_PTR_DEFINES
            *memory = reinterpret_cast<VkDeviceMemory>(std::uintptr_t{1});
#else
            *memory = 1;
#endif
            return import_error;
        }
    }
    return __real_vkAllocateMemory(device, allocate, allocator, memory);
}
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) return 2;
    try {
        if (std::ranges::none_of(moss::Gpu::devices(), &moss::DeviceInfo::cpu)) return 77;
        const std::filesystem::path shaders = argv[1];
        if (argc == 3) {
            const std::filesystem::path assets = argv[2];
            for (const auto* pack : {"tts-f16", "tts-int8"}) {
                require(test_matrix(shaders, assets / pack, "local_transformer.layers.0.self_attn.q_proj.weight",
                                    "local_transformer.layers.0.self_attn.k_proj.weight", false),
                        "Real model pack did not exercise host import");
            }
        } else {
            Fixture fixture;
            const auto pack = fixture.write_pack();
            if (!test_matrix(shaders, pack, "f16", "i8", true)) return 77;
            require(test_matrix(shaders, pack, "i8", "f16", true), "INT8 did not exercise host import");
        }
        std::cout << "Read-only Vulkan import, copy fallbacks, and retained bindings matched bitwise.\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
