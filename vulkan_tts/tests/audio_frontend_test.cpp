#include "audio.hpp"
#include "codec_math.hpp"
#include "gpu.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

struct Fixture {
    std::array<std::vector<std::uint32_t>, 2> modules;
    std::unordered_set<VkShaderModule> frontend_modules;
    std::array<std::vector<std::uint32_t>, 2> attention_code;
    std::array<std::unordered_set<VkShaderModule>, 2> attention_modules;
    std::array<std::atomic<unsigned>, 2> attention_calls{};
    VkResult attention_fault = VK_SUCCESS;
    std::mutex module_mutex;
    const std::thread::id caller = std::this_thread::get_id();
    std::atomic<unsigned> cached{}, background{}, submissions{};
    bool cache_feature = true;
    VkResult compile_fault = VK_SUCCESS;

    void reset(bool feature, VkResult fault = VK_SUCCESS) {
        cache_feature = feature;
        compile_fault = fault;
        cached = 0;
        background = 0;
        submissions = 0;
    }
} fixture;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Value>
std::vector<Value> read_binary(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto bytes = file.tellg();
    require(file && bytes > 0 && bytes % sizeof(Value) == 0, "Invalid frontend fixture file");
    std::vector<Value> result(static_cast<std::size_t>(bytes) / sizeof(Value));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(result.data()), bytes);
    require(static_cast<bool>(file), "Cannot read frontend fixture file");
    return result;
}

void exact(std::span<const float> expected, std::span<const float> actual, std::string_view label) {
    if (actual.size() != expected.size() || std::memcmp(actual.data(), expected.data(), actual.size_bytes()) != 0)
        throw std::runtime_error(std::string(label) + " changed raw PCM");
}

std::vector<std::int32_t> deterministic_codes() {
    std::vector<std::int32_t> result(19 * 32);
    std::uint32_t state = 0x9e3779b9;
    for (auto& code : result) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        code = static_cast<std::int32_t>(state & 1023u);
    }
    return result;
}

int skip(std::string_view reason) {
    std::cout << "Guarded frontend test skipped. " << reason << '\n';
    return 77;
}

struct RoundUp {
    const int previous = std::fegetround();
    RoundUp() { require(std::fesetround(FE_UPWARD) == 0, "Could not set host rounding mode"); }
    ~RoundUp() { std::fesetround(previous); }
};

struct OrdinaryAttentionShaders {
    std::filesystem::path directory;

    OrdinaryAttentionShaders() : directory(std::filesystem::temp_directory_path() /
        ("moss-audio-attention-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
        require(std::filesystem::create_directory(directory), "Cannot create ordinary attention test directory");
    }
    ~OrdinaryAttentionShaders() {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
};

std::vector<float> attention(moss::Gpu& gpu, std::uint32_t frames) {
    constexpr std::uint32_t width = 64;
    std::vector<float> result(std::size_t{frames} * width);
    std::vector<float> qkv(3 * result.size());
    for (std::size_t i = 0; i < qkv.size(); ++i)
        qkv[i] = static_cast<float>(static_cast<int>(i * 37 % 257) - 128) / 256.0f;
    const auto mapped = gpu.allocate(result.size() * sizeof(float), true);
    const std::array buffers{gpu.upload(std::as_bytes(std::span(qkv))), mapped};
    const std::array push{frames, width, 1u, 125u};
    gpu.begin();
    try {
        gpu.dispatch("audio_attention.comp", buffers, std::as_bytes(std::span(push)), 1, frames);
        gpu.submit();
    } catch (...) {
        gpu.cancel();
        throw;
    }
    gpu.read(mapped, std::as_writable_bytes(std::span(result)));
    return result;
}

void test_audio_attention(const std::filesystem::path& shaders) {
    constexpr std::string_view ordinary = "audio_attention.comp.spv";
    fixture.attention_code = {read_binary<std::uint32_t>(shaders / ordinary),
                              read_binary<std::uint32_t>(shaders / "audio_attention_tiled.comp.spv")};
    constexpr std::uint32_t short_frames = 31, long_frames = 129;
    const auto reset = [] { fixture.attention_calls[0] = fixture.attention_calls[1] = 0; };
    const auto counts = [](unsigned standard, unsigned tiled) {
        require(fixture.attention_calls[0] == standard && fixture.attention_calls[1] == tiled,
                "Audio attention initialized the wrong module or attempted to switch pipelines");
    };
    std::vector<float> short_reference, long_reference;
    {
        OrdinaryAttentionShaders legacy;
        std::filesystem::copy_file(shaders / ordinary, legacy.directory / ordinary);
        moss::Gpu gpu(legacy.directory, moss::DevicePreference::Gpu);
        long_reference = attention(gpu, long_frames);
        short_reference = attention(gpu, short_frames);
        counts(1, 0);
    }
    reset();
    {
        moss::Gpu gpu(shaders, moss::DevicePreference::Gpu);
        exact(short_reference, attention(gpu, short_frames), "Short-first audio attention");
        exact(long_reference, attention(gpu, long_frames), "Long audio attention after short");
        counts(1, 0);
    }
    reset();
    {
        moss::Gpu gpu(shaders, moss::DevicePreference::Gpu);
        const std::array request{moss::PipelineRequest{"audio_attention.comp", 2, 4 * sizeof(std::uint32_t)}};
        require(!gpu.prepare_cached_pipelines(request), "Audio attention prewarm chose a pipeline before first dispatch");
        exact(long_reference, attention(gpu, long_frames), "Long-first audio attention");
        const auto standard = fixture.attention_calls[0].load();
        const auto tiled = fixture.attention_calls[1].load();
        require(standard <= 1 && tiled <= 1 && (standard || tiled), "Unexpected initial audio attention module count");
        exact(short_reference, attention(gpu, short_frames), "Short audio attention after long");
        counts(standard, tiled);
        require(gpu.prepare_cached_pipelines(request), "Initialized audio attention pipeline was not ready");
        if (standard) {
            std::cout << "Tiled audio attention fault check skipped on this adapter\n";
            return;
        }
    }
    reset();
    {
        moss::Gpu gpu(shaders, moss::DevicePreference::Gpu);
        fixture.attention_fault = VK_ERROR_OUT_OF_HOST_MEMORY;
        exact(long_reference, attention(gpu, long_frames), "Tiled audio attention OOM fallback");
        require(fixture.attention_fault == VK_SUCCESS, "Audio attention OOM injection was not reached");
        exact(long_reference, attention(gpu, long_frames), "Reused audio attention OOM fallback");
        counts(1, 1);
    }
    std::cout << "Audio attention module selection and OOM fallback passed\n";
}

}  // namespace

extern "C" {

decltype(vkGetPhysicalDeviceFeatures2) __real_vkGetPhysicalDeviceFeatures2;
decltype(vkCreateShaderModule) __real_vkCreateShaderModule;
decltype(vkDestroyShaderModule) __real_vkDestroyShaderModule;
decltype(vkCreateComputePipelines) __real_vkCreateComputePipelines;
decltype(vkQueueSubmit) __real_vkQueueSubmit;

VKAPI_ATTR void VKAPI_CALL __wrap_vkGetPhysicalDeviceFeatures2(VkPhysicalDevice device,
                                                               VkPhysicalDeviceFeatures2* features) {
    __real_vkGetPhysicalDeviceFeatures2(device, features);
    if (fixture.cache_feature) return;
    for (auto* next = static_cast<VkBaseOutStructure*>(features->pNext); next; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES) {
            reinterpret_cast<VkPhysicalDeviceVulkan13Features*>(next)->pipelineCreationCacheControl = VK_FALSE;
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* info,
                                                           const VkAllocationCallbacks* allocator, VkShaderModule* module) {
    const auto status = __real_vkCreateShaderModule(device, info, allocator, module);
    if (status == VK_SUCCESS) {
        std::lock_guard lock(fixture.module_mutex);
        for (const auto& code : fixture.modules) {
            if (info->codeSize == code.size() * sizeof(std::uint32_t) &&
                std::memcmp(info->pCode, code.data(), info->codeSize) == 0) {
                fixture.frontend_modules.insert(*module);
                break;
            }
        }
        for (std::size_t i = 0; i < fixture.attention_code.size(); ++i) {
            const auto& code = fixture.attention_code[i];
            if (info->codeSize == code.size() * sizeof(std::uint32_t) &&
                std::memcmp(info->pCode, code.data(), info->codeSize) == 0) {
                fixture.attention_modules[i].insert(*module);
                break;
            }
        }
    }
    return status;
}

VKAPI_ATTR void VKAPI_CALL __wrap_vkDestroyShaderModule(VkDevice device, VkShaderModule module,
                                                        const VkAllocationCallbacks* allocator) {
    {
        std::lock_guard lock(fixture.module_mutex);
        fixture.frontend_modules.erase(module);
        for (auto& modules : fixture.attention_modules) modules.erase(module);
    }
    __real_vkDestroyShaderModule(device, module, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkCreateComputePipelines(VkDevice device, VkPipelineCache cache, std::uint32_t count,
        const VkComputePipelineCreateInfo* info, const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
    bool frontend = false;
    if (count == 1) {
        std::lock_guard lock(fixture.module_mutex);
        frontend = fixture.frontend_modules.contains(info->stage.module);
        for (std::size_t i = 0; i < fixture.attention_modules.size(); ++i) {
            if (!fixture.attention_modules[i].contains(info->stage.module)) continue;
            ++fixture.attention_calls[i];
            if (i == 1 && fixture.attention_fault != VK_SUCCESS) {
                const auto failure = fixture.attention_fault;
                fixture.attention_fault = VK_SUCCESS;
                *pipelines = VK_NULL_HANDLE;
                return failure;
            }
            break;
        }
    }
    if (frontend) {
        if ((info->flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0) {
            ++fixture.cached;
            *pipelines = VK_NULL_HANDLE;
            return VK_PIPELINE_COMPILE_REQUIRED;
        } else if (std::this_thread::get_id() != fixture.caller &&
                   ++fixture.background == 2 && fixture.compile_fault != VK_SUCCESS) {
            *pipelines = VK_NULL_HANDLE;
            return fixture.compile_fault;
        }
    }
    return __real_vkCreateComputePipelines(device, cache, count, info, allocator, pipelines);
}

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkQueueSubmit(VkQueue queue, std::uint32_t count,
                                                   const VkSubmitInfo* info, VkFence fence) {
    ++fixture.submissions;
    return __real_vkQueueSubmit(queue, count, info, fence);
}

}  // extern "C"

int main(int argc, char** argv) try {
    if (argc != 3 && argc != 4) throw std::invalid_argument("Usage: audio-frontend-test SHADERS ASSETS [RAW_CODES]");
#if !defined(__x86_64__) && !defined(_M_X64)
    return skip("The frontend host arithmetic check requires x86-64 in this build.");
#endif
    if (!moss::reference_separate_mul_add || std::thread::hardware_concurrency() < 4)
        return skip("This host cannot run the optional frontend compiler.");
    const auto devices = moss::Gpu::devices();
    if (std::ranges::none_of(devices, [](const auto& device) { return device.hardware_gpu; }))
        return skip("A Vulkan hardware GPU is required.");
    const std::filesystem::path shaders = argv[1];
    const std::filesystem::path assets = argv[2];
    fixture.modules = {
        read_binary<std::uint32_t>(shaders / "audio_frontend_norm.comp.spv"),
        read_binary<std::uint32_t>(shaders / "audio_frontend_residual.comp.spv"),
    };
    test_audio_attention(shaders);
    const auto codes = argc == 4 ? read_binary<std::int32_t>(argv[3]) : deterministic_codes();
    const auto frames = codes.size() / 32;
    require(frames && frames <= 630 && codes.size() == frames * 32, "Invalid frontend code fixture");
    std::vector<float> features, exotic_features, reference, exotic_reference, upward_reference;
    unsigned original_submissions = 0;
    {
        fixture.reset(false);
        moss::Gpu gpu(shaders, moss::DevicePreference::Gpu);
        constexpr std::size_t mib = 1024 * 1024;
        const auto working = frames * 4 * 13312 + sizeof(std::uint32_t);
        const auto largest = frames * 4 * 1024 * sizeof(float);
        if (!gpu.supports_compute_group(128) || !gpu.supports_storage_bindings(5) ||
            gpu.device_local_headroom() < working + 64 * mib || gpu.max_storage_bytes() < largest ||
            gpu.max_allocation_bytes() < largest + 64 * 1024)
            return skip("The selected GPU lacks the frontend memory or workgroup capacity.");
        moss::AudioDecoder model(assets, gpu);
        features = model.features(codes, frames);
        reference = model.vocode(features);
        fixture.submissions = 0;
        exact(reference, model.vocode(features), "Warmed reference");
        original_submissions = fixture.submissions;
        exotic_features = features;
        exotic_features.front() = std::bit_cast<float>(0x7fc12345u);
        exotic_reference = model.vocode(exotic_features);
        RoundUp mode;
        upward_reference = model.vocode(model.features(codes, frames));
        require(fixture.cached == 0 && fixture.background == 0, "Vocoder reference prepared a frontend shader");
    }
    for (bool supported : {true, false}) {
        fixture.reset(supported);
        moss::Gpu gpu(shaders, moss::DevicePreference::Gpu);
        moss::AudioDecoder model(assets, gpu);
        exact(reference, model.decode(codes, frames), supported ? "Cold bootstrap" : "Cold bootstrap without cache control");
        exact(reference, model.decode(codes, frames), supported ? "Warm bootstrap" : "Warm bootstrap without cache control");
        require(fixture.background == 2, "Expected exactly one two-shader background job");
        if (!supported) require(fixture.cached == 0, "Used cache-only creation without the feature");
        if (supported) {
            fixture.submissions = 0;
            exact(reference, model.vocode(features), "Resident feature-only vocoder");
            const auto ordinary_submissions = fixture.submissions.load();
            fixture.submissions = 0;
            exact(exotic_reference, model.vocode(exotic_features), "Out-of-range replay");
            if (ordinary_submissions < original_submissions) {
                require(fixture.submissions > ordinary_submissions, "Out-of-range activation skipped original replay");
                std::cout << "Out-of-range replay added " << fixture.submissions - ordinary_submissions
                          << " Vulkan submissions and matched raw PCM\n";
            }
        }
    }
    {
        fixture.reset(true, VK_ERROR_OUT_OF_HOST_MEMORY);
        moss::Gpu gpu(shaders, moss::DevicePreference::Gpu);
        moss::AudioDecoder model(assets, gpu);
        exact(reference, model.decode(codes, frames), "Compiler OOM fallback");
        exact(reference, model.decode(codes, frames), "Compiler OOM retry");
        require(fixture.background == 2, "Optional pipeline OOM did not preserve bounded fallback");
    }
    {
        fixture.reset(true, VK_ERROR_DEVICE_LOST);
        moss::Gpu gpu(shaders, moss::DevicePreference::Gpu);
        moss::AudioDecoder model(assets, gpu);
        bool lost = false;
        try {
            model.decode(codes, frames);
        } catch (const std::runtime_error& failure) {
            lost = std::string_view(failure.what()).find("Vulkan status -4") != std::string_view::npos;
        }
        require(lost && fixture.background == 2, "Compiler device loss did not reach the decoder caller");
    }
    {
        fixture.reset(true);
        moss::Gpu gpu(shaders, moss::DevicePreference::Gpu);
        moss::AudioDecoder model(assets, gpu);
        // Match the reference's codec GELU table initialization before
        // changing the rounding mode used by the frontend.
        model.features(codes, frames);
        RoundUp mode;
        exact(upward_reference, model.decode(codes, frames), "Non-nearest frontend fallback");
        require(fixture.background == 0 && fixture.cached == 0, "Non-nearest host mode prepared a frontend shader");
    }
    {
        fixture.reset(true);
        moss::Gpu gpu(shaders, moss::DevicePreference::Gpu);
        moss::AudioDecoder model(assets, gpu);
        auto invalid = codes;
        invalid[0] = -1;
        bool rejected = false;
        try {
            model.decode(invalid, frames);
        } catch (const std::runtime_error& failure) {
            rejected = std::string_view(failure.what()) == "Invalid MOSS audio code";
        }
        require(rejected && fixture.background == 2, "Failed codec input left the worker active");
        exact(reference, model.decode(codes, frames), "Reuse after invalid codec input");
    }
    require(fixture.frontend_modules.empty(), "Leaked guarded frontend shader modules");
    std::cout << "Guarded frontend PCM, codec error cleanup and pipeline failure handling passed\n";
    return 0;
} catch (const std::exception& failure) {
    if (std::string_view(failure.what()) == "No compatible Vulkan 1.3 hardware GPU device found")
        return skip("A Vulkan 1.3 hardware GPU is required.");
    std::cerr << failure.what() << '\n';
    return 1;
}
