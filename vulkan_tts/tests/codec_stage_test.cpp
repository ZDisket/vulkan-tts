#include "assets.hpp"
#include "codec_stage.hpp"
#include "gpu.hpp"
#include "half_bulk.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

unsigned submissions = 0;
unsigned dispatches = 0;
unsigned fail_wait_at = 0;
bool wait_failed = false;
constexpr moss::CodecStageShape paired_shape{9, 2, 1280, 20, 125};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct LegacyShaders {
    const std::filesystem::path directory = std::filesystem::temp_directory_path() /
        ("moss-codec-stage-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    LegacyShaders() { require(std::filesystem::create_directory(directory), "Cannot create codec test directory"); }
    ~LegacyShaders() {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
};

struct Fixture {
    moss::CodecStageShape shape;
    std::vector<float> sine;
    std::vector<float> cosine;
    std::vector<float> finite;
    std::vector<float> poison;
    std::vector<float> gelu = std::vector<float>(1u << 16);

    explicit Fixture(moss::CodecStageShape size = paired_shape)
        : shape(size), sine(shape.frames * 32), cosine(sine.size()), finite(shape.frames * shape.width) {
        for (unsigned t = 0; t < shape.frames; ++t) {
            for (unsigned d = 0; d < 32; ++d) {
                const auto frequency = std::exp(-std::log(10000.0f) * d * 2.0f / 64.0f);
                sine[t * 32 + d] = std::sin(frequency * t);
                cosine[t * 32 + d] = std::cos(frequency * t);
            }
        }
        for (std::size_t i = 0; i < finite.size(); ++i) {
            finite[i] = std::ldexp(float(int((i * 719 + i / 7) % 199) - 99), -7);
        }
        poison = finite;
        constexpr std::array bits{0x7fc10001u, 0xffc20321u, 0x7f850001u, 0xff830abcu, 0x7f800000u, 0xff800000u};
        for (unsigned i = 0; i < bits.size(); ++i) poison[i * shape.width + 77 + i] = std::bit_cast<float>(bits[i]);
        for (std::size_t i = 0; i < gelu.size(); ++i) {
            const auto x = moss::fp16_to_float(static_cast<std::uint16_t>(i));
            gelu[i] = moss::round_to_fp16(0.5f * x * std::erfc(-x * std::numbers::sqrt2_v<float> / 2.0f));
        }
    }

    std::vector<float> run(moss::Gpu& gpu, const moss::TensorStore& codec, const moss::GpuBuffer& table,
                           std::vector<float> state, unsigned expected_submissions, const std::string& stage = "decoder.0",
                           std::optional<bool>* finite_weights = nullptr) const {
        submissions = 0;
        dispatches = 0;
        require(moss::run_codec_stage(gpu, codec, stage, shape, state, sine, cosine, table, finite_weights),
                "Codec stage failed to record");
        require(submissions == expected_submissions, "Codec replay used the wrong submission count");
        return state;
    }
};

void exact(std::span<const float> reference, std::span<const float> actual) {
    require(reference.size() == actual.size() && std::memcmp(reference.data(), actual.data(), reference.size_bytes()) == 0,
            "Optional codec stage changed output bits");
}

void test_native_codec(moss::Gpu& gpu, const moss::TensorStore& codec, const moss::GpuBuffer& table) {
    constexpr std::array batches{
        std::pair{"decoder.2", moss::CodecStageShape{18, 2, 768, 12, 250}},
        std::pair{"decoder.2", moss::CodecStageShape{26, 2, 768, 12, 250}},
        std::pair{"decoder.2", moss::CodecStageShape{50, 2, 768, 12, 250}},
        std::pair{"decoder.4", moss::CodecStageShape{44, 2, 768, 12, 500}},
        std::pair{"decoder.4", moss::CodecStageShape{52, 2, 768, 12, 500}},
        std::pair{"decoder.4", moss::CodecStageShape{100, 2, 768, 12, 500}},
    };
    for (const auto& [stage, shape] : batches) {
        const Fixture fixture(shape);
        const auto finite = fixture.run(gpu, codec, table, fixture.finite, 1, stage);
        const auto stock_dispatches = dispatches;
        const auto poison = fixture.run(gpu, codec, table, fixture.poison, 1, stage);
        const bool supported = gpu.supports_cpu_codec_native(fixture.shape.frames);
        const unsigned native_submissions = supported ? 9 : 1;
        std::optional<bool> finite_weights;
        exact(finite, fixture.run(gpu, codec, table, fixture.finite, native_submissions, stage, &finite_weights));
        require(finite_weights.has_value() == supported && finite_weights.value_or(true), "Unexpected native weight validation");
        require(dispatches + (supported ? 8 : 0) == stock_dispatches, "Finite codec input did not use native projection");
        const auto finite_dispatches = dispatches;
        exact(poison, fixture.run(gpu, codec, table, fixture.poison, native_submissions, stage, &finite_weights));
        require(!supported || dispatches > finite_dispatches, "Exceptional input did not use original codec projection");
        exact(finite, fixture.run(gpu, codec, table, fixture.finite, native_submissions, stage, &finite_weights));
        if (!supported) continue;

        if (shape.frames == 26 || shape.frames == 100) {
            struct RestoreRounding {
                int mode = std::fegetround();
                ~RestoreRounding() { if (mode != -1) std::fesetround(mode); }
            } restore;
            if (restore.mode != -1 && std::fesetround(FE_UPWARD) == 0) {
                require(!gpu.supports_cpu_codec_native(shape.frames), "Nondefault rounding admitted native codec");
                const auto upward = fixture.run(gpu, codec, table, fixture.finite, 1, stage);
                exact(upward, fixture.run(gpu, codec, table, fixture.finite, 1, stage, &finite_weights));
            }
        }
        auto unchanged = fixture.finite;
        submissions = 0;
        fail_wait_at = 7;
        wait_failed = false;
        bool propagated = false;
        try {
            moss::run_codec_stage(gpu, codec, stage, fixture.shape, unchanged, fixture.sine, fixture.cosine, table, &finite_weights);
        } catch (const std::runtime_error& error) {
            require(std::string_view(error.what()).starts_with("Wait for Vulkan compute work"), "Late codec wait error was replaced");
            propagated = true;
        }
        require(propagated && wait_failed && submissions == 7, "Late producer wait failure was not propagated");
        exact(fixture.finite, unchanged);
        // The injected failure followed a confirmed real wait. A subsequent
        // request should start a fresh recording and use the same codec engine.
        exact(finite, fixture.run(gpu, codec, table, fixture.finite, native_submissions, stage, &finite_weights));
    }
    for (const auto frames : {14u, 28u, 52u, 100u}) {
        const Fixture unsupported({frames, 2, 768, 12, 250});
        const auto expected = unsupported.run(gpu, codec, table, unsupported.finite, 1, "decoder.2");
        std::optional<bool> finite_weights = true;
        exact(expected, unsupported.run(gpu, codec, table, unsupported.finite, 1, "decoder.2", &finite_weights));
    }
    const Fixture short_later_stage({28, 2, 768, 12, 500});
    const auto short_result = short_later_stage.run(gpu, codec, table, short_later_stage.finite, 1, "decoder.4");
    std::optional<bool> finite_weights = true;
    exact(short_result, short_later_stage.run(gpu, codec, table, short_later_stage.finite, 1, "decoder.4", &finite_weights));
}

}  // namespace

extern "C" VKAPI_ATTR VkResult VKAPI_CALL __real_vkQueueSubmit(VkQueue, std::uint32_t, const VkSubmitInfo*, VkFence);
extern "C" VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkQueueSubmit(VkQueue queue, std::uint32_t count,
                                                           const VkSubmitInfo* info, VkFence fence) {
    ++submissions;
    return __real_vkQueueSubmit(queue, count, info, fence);
}

extern "C" VKAPI_ATTR void VKAPI_CALL __real_vkCmdDispatch(VkCommandBuffer, std::uint32_t, std::uint32_t, std::uint32_t);
extern "C" VKAPI_ATTR void VKAPI_CALL __wrap_vkCmdDispatch(VkCommandBuffer command, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    ++dispatches;
    __real_vkCmdDispatch(command, x, y, z);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL __real_vkWaitForFences(VkDevice, std::uint32_t, const VkFence*, VkBool32, std::uint64_t);
extern "C" VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkWaitForFences(VkDevice device, std::uint32_t count,
                                                              const VkFence* fences, VkBool32 all, std::uint64_t timeout) {
    const auto result = __real_vkWaitForFences(device, count, fences, all, timeout);
    if (result == VK_SUCCESS && fail_wait_at && submissions == fail_wait_at) {
        fail_wait_at = 0;
        wait_failed = true;
        return VK_ERROR_DEVICE_LOST;
    }
    return result;
}

int main(int argc, char** argv) try {
    require(argc == 3, "Usage: codec-stage-test SHADERS ASSETS");
    const std::filesystem::path assets = argv[2], shaders = argv[1];
    if (!std::filesystem::exists(assets / "codec.tsv") || !std::filesystem::exists(assets / "codec.bin")) return 77;
    const auto devices = moss::Gpu::devices();
    if (std::ranges::none_of(devices, [](const auto& device) { return device.cpu; })) return 77;
    const moss::TensorStore codec(assets / "codec");
    const Fixture fixture;

    // Establish the expected bytes through a shader bundle without the
    // optional module, while exercising its permanent fallback on this device.
    const LegacyShaders old;
    for (const auto* file : {"codec_norm", "linear_subgroup", "audio_attention", "codec_rope", "codec_residual", "codec_gelu"}) {
        const auto name = std::string(file) + ".comp.spv";
        std::filesystem::copy_file(shaders / name, old.directory / name);
    }
    moss::Gpu legacy(old.directory, moss::DevicePreference::Cpu);
    moss::Gpu gpu(shaders, moss::DevicePreference::Cpu);
    const auto gpu_table = gpu.upload(std::as_bytes(std::span(fixture.gelu)));
    if (legacy.supports_codec_paired_projection()) {
        const auto table = legacy.upload(std::as_bytes(std::span(fixture.gelu)));
        const auto finite = fixture.run(legacy, codec, table, fixture.finite, 1);
        const auto poison = fixture.run(legacy, codec, table, fixture.poison, 1);
        require(!legacy.supports_codec_paired_projection(), "Missing optional shader was not remembered");
        exact(finite, fixture.run(gpu, codec, gpu_table, fixture.finite, 1));
        exact(poison, fixture.run(gpu, codec, gpu_table, fixture.poison, 2));
        exact(finite, fixture.run(gpu, codec, gpu_table, fixture.finite, 1));
    }
    test_native_codec(gpu, codec, gpu_table);
    std::cout << "Codec stage optional projection, nonfinite fallback, and late wait handling passed\n";
    return 0;
} catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
}
