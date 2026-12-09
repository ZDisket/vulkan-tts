#include "cpu_prefill_tail.hpp"
#include "gpu.hpp"
#include "cpu_prefill.hpp"

#include "assets.hpp"
#include "cpu_codec_projection.hpp"
#include "parallel_ranges.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <tuple>
#include <iostream>
#include <utility>

namespace moss {
namespace {

constexpr std::uint32_t api_version = VK_API_VERSION_1_3;
constexpr std::uint32_t max_dispatches = 2048;
constexpr std::uint32_t max_bindings = 16;
constexpr auto tiled_batch_min = Gpu::tiled_projection_min_batch;
constexpr std::size_t staging_capacity = Gpu::storage_write_capacity;
constexpr std::size_t max_staged_copies = 256;
constexpr VkDeviceSize mapped_scratch_limit = 4u * 1024u * 1024u;
constexpr VkDeviceSize mapped_heap_minimum = 64u * 1024u * 1024u;
static_assert(std::endian::native == std::endian::little);

enum class FailurePhase { BeforeSubmit, AfterSubmit };

bool memory_exhausted(VkResult status) {
    return status == VK_ERROR_OUT_OF_HOST_MEMORY || status == VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

void copy_upload_payload(std::byte* destination, const std::byte* source, std::size_t count) {
    if (count >= 2u * 1024u * 1024u) {
        constexpr std::size_t line = 64;
        parallel_ranges((count + line - 1) / line, host_worker_limit(),
                        [=](std::size_t begin, std::size_t end) {
            const auto first = begin * line;
            std::memcpy(destination + first, source + first, std::min(end * line, count) - first);
        });
    } else {
        std::memcpy(destination, source, count);
    }
}

bool host_has_prewarm_headroom() {
    // Fresh concurrent compilation used about 33 MiB beyond ordinary startup.
    constexpr std::uint64_t minimum_available = 1024u * 1024u * 1024u;
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) && status.ullAvailPhys >= minimum_available;
#elif defined(__linux__)
    std::ifstream info("/proc/meminfo");
    std::string field;
    std::uint64_t kib = 0;
    while (info >> field >> kib) {
        if (field == "MemAvailable:") return kib >= minimum_available / 1024;
        info.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
#endif
    return false;
}

#ifdef __linux__
bool host_import_rejected(VkResult status) {
    return memory_exhausted(status) || status == VK_ERROR_INVALID_EXTERNAL_HANDLE;
}
#endif

void check(VkResult status, std::string_view operation, FailurePhase phase = FailurePhase::BeforeSubmit) {
    if (status != VK_SUCCESS) {
        const auto message = std::string(operation) + " failed with Vulkan status " + std::to_string(status);
        if (phase == FailurePhase::BeforeSubmit) {
            if (memory_exhausted(status)) {
                throw GpuOutOfMemory(message);
            }
            if (status == VK_ERROR_MEMORY_MAP_FAILED) {
                throw GpuResourceUnavailable(message);
            }
        }
        throw std::runtime_error(message);
    }
}

VkInstance make_instance() {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "MOSS Vulkan TTS";
    app.apiVersion = api_version;
    VkInstanceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    check(vkCreateInstance(&info, nullptr, &instance), "Create Vulkan 1.3 instance");
    return instance;
}

std::vector<VkPhysicalDevice> physical_devices(VkInstance instance) {
    std::uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "Enumerate Vulkan device count");
    std::vector<VkPhysicalDevice> devices(count);
    VkResult status;
    do {
        devices.resize(count);
        status = vkEnumeratePhysicalDevices(instance, &count, devices.data());
        if (status == VK_INCOMPLETE) {
            check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "Refresh Vulkan device count");
        }
    } while (status == VK_INCOMPLETE);
    check(status, "Enumerate Vulkan devices");
    devices.resize(count);
    return devices;
}

bool hardware_gpu(VkPhysicalDeviceType type) {
    return type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
           type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
           type == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU;
}

bool supports_extension(VkPhysicalDevice physical, std::string_view name) {
    std::uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr) != VK_SUCCESS || count == 0) {
        return false;
    }
    std::vector<VkExtensionProperties> extensions(count);
    const auto status = vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data());
    if (status != VK_SUCCESS && status != VK_INCOMPLETE) {
        return false;
    }
    return std::any_of(extensions.begin(), extensions.begin() + count, [&](const auto& extension) {
        return std::string_view(extension.extensionName) == name;
    });
}

struct Context {
    VkInstance instance = make_instance();
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t queue_family = 0;
    std::uint32_t subgroup_rows = 1;
    VkSubgroupFeatureFlags subgroup_operations = 0;
    bool memory_budget = false;
    bool llvmpipe = false;
    bool pipeline_cache_control = false;
    bool coop_mat_f16 = false;
    VkDeviceSize host_import_alignment = 0;
    VkDeviceSize host_window_bytes = 0;
    PFN_vkGetMemoryHostPointerPropertiesEXT host_pointer_properties = nullptr;
    std::atomic<VkDeviceSize> mapped_scratch_used{0};

    ~Context() {
        if (device != VK_NULL_HANDLE) {
            vkDestroyDevice(device, nullptr);
        }
        vkDestroyInstance(instance, nullptr);
    }
};

std::shared_ptr<Context> make_context(DevicePreference preference) {
    auto context = std::make_shared<Context>();
    VkPhysicalDevice selected = VK_NULL_HANDLE;
    int best_score = -1;
    for (const auto physical : physical_devices(context->instance)) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physical, &properties);
        if (properties.apiVersion < api_version) {
            continue;
        }
        const auto type = properties.deviceType;
        const bool cpu = type == VK_PHYSICAL_DEVICE_TYPE_CPU;
        if ((preference == DevicePreference::Cpu && !cpu) ||
            (preference == DevicePreference::Gpu && !hardware_gpu(type))) {
            continue;
        }
        VkPhysicalDeviceVulkan13Features features13{};
        features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceFeatures2 features{};
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features.pNext = &features13;
        vkGetPhysicalDeviceFeatures2(physical, &features);
        if (!features13.synchronization2) {
            continue;
        }
        std::uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
        int device_score = 0;
        if (type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            device_score = 300;
        } else if (hardware_gpu(type)) {
            device_score = 200;
        } else if (cpu) {
            device_score = 100;
        }
        for (std::uint32_t i = 0; i < count; ++i) {
            if (families[i].queueCount == 0 || !(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                continue;
            }
            const int score = device_score + ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) ? 0 : 1);
            if (score > best_score) {
                selected = physical;
                context->queue_family = i;
                context->properties = properties;
                context->pipeline_cache_control = features13.pipelineCreationCacheControl;
                best_score = score;
            }
        }
    }
    if (selected == VK_NULL_HANDLE) {
        const char* requested = preference == DevicePreference::Cpu ? "CPU" :
                                preference == DevicePreference::Gpu ? "hardware GPU" : "compute";
        throw std::runtime_error(std::string("No compatible Vulkan 1.3 ") + requested + " device found");
    }
    context->physical = selected;
    context->memory_budget = hardware_gpu(context->properties.deviceType) &&
                             supports_extension(selected, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    VkPhysicalDeviceDriverProperties driver{};
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceSubgroupProperties subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    subgroup.pNext = &driver;
    VkPhysicalDeviceProperties2 extended{};
    extended.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    extended.pNext = &subgroup;
    vkGetPhysicalDeviceProperties2(selected, &extended);
    context->llvmpipe = context->properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU &&
                        driver.driverID == VK_DRIVER_ID_MESA_LLVMPIPE;
    constexpr auto required_subgroup = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    if ((subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) && subgroup.subgroupSize != 0 &&
        128 % subgroup.subgroupSize == 0 && (subgroup.supportedOperations & required_subgroup) == required_subgroup) {
        context->subgroup_rows = 128 / subgroup.subgroupSize;
        context->subgroup_operations = subgroup.supportedOperations;
    }
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue{};
    queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue.queueFamilyIndex = context->queue_family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    VkPhysicalDeviceVulkan13Features features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    features.synchronization2 = VK_TRUE;
    features.pipelineCreationCacheControl = context->pipeline_cache_control;
    std::vector<const char*> enabled_extensions;
    bool coop_requested = false;
#ifdef VK_KHR_cooperative_matrix
    VkPhysicalDeviceVulkan11Features features11{};
    features11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features features12{};
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_features{};
    coop_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    const char* disable_coop_env = std::getenv("MOSS_DISABLE_COOPMAT");
    const bool disable_coop = disable_coop_env && disable_coop_env[0] != '\0' && std::string_view(disable_coop_env) != "0";
    if (!disable_coop && hardware_gpu(context->properties.deviceType) && subgroup.subgroupSize == 32 &&
        supports_extension(selected, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR q_coop{};
        q_coop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        VkPhysicalDeviceVulkan12Features q_f12{};
        q_f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        q_f12.pNext = &q_coop;
        VkPhysicalDeviceVulkan11Features q_f11{};
        q_f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        q_f11.pNext = &q_f12;
        VkPhysicalDeviceFeatures2 q_f2{};
        q_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        q_f2.pNext = &q_f11;
        vkGetPhysicalDeviceFeatures2(selected, &q_f2);

        VkPhysicalDeviceCooperativeMatrixPropertiesKHR q_cm_props{};
        q_cm_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 q_p2{};
        q_p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        q_p2.pNext = &q_cm_props;
        vkGetPhysicalDeviceProperties2(selected, &q_p2);

        auto get_cm_props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(context->instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        if (q_coop.cooperativeMatrix && q_f12.shaderFloat16 && q_f12.vulkanMemoryModel &&
            q_f12.vulkanMemoryModelDeviceScope && q_f11.storageBuffer16BitAccess &&
            (q_cm_props.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) && get_cm_props) {
            std::uint32_t cm_count = 0;
            if (get_cm_props(selected, &cm_count, nullptr) == VK_SUCCESS && cm_count > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> modes(cm_count);
                for (auto& m : modes) m.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (get_cm_props(selected, &cm_count, modes.data()) == VK_SUCCESS) {
                    const bool has_f16_16x16x16 = std::any_of(modes.begin(), modes.begin() + cm_count,
                        [](const VkCooperativeMatrixPropertiesKHR& m) {
                            return m.MSize == 16 && m.NSize == 16 && m.KSize == 16 &&
                                   m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                   m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                   m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                   m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                   m.scope == VK_SCOPE_SUBGROUP_KHR && !m.saturatingAccumulation;
                        });
                    if (has_f16_16x16x16) {
                        features11.storageBuffer16BitAccess = VK_TRUE;
                        features12.shaderFloat16 = VK_TRUE;
                        features12.vulkanMemoryModel = VK_TRUE;
                        features12.vulkanMemoryModelDeviceScope = VK_TRUE;
                        coop_features.cooperativeMatrix = VK_TRUE;
                        features11.pNext = &features12;
                        features12.pNext = &coop_features;
                        features.pNext = &features11;
                        enabled_extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
                        coop_requested = true;
                        context->coop_mat_f16 = true;
                    }
                }
            }
        }
    }
#endif
    VkDeviceCreateInfo device{};
    device.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device.pNext = &features;
    device.queueCreateInfoCount = 1;
    device.pQueueCreateInfos = &queue;
#ifdef __linux__
    const char* host_extension = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    // Mesa's software device can bind a coherent host allocation directly to a
    // storage buffer without writing to the imported mapping.
    if (context->properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && supports_extension(selected, host_extension)) {
        constexpr auto handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkPhysicalDeviceExternalBufferInfo query{};
        query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
        query.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        query.handleType = handle;
        VkExternalBufferProperties capability{};
        capability.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
        vkGetPhysicalDeviceExternalBufferProperties(selected, &query, &capability);
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT host{};
        host.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        VkPhysicalDeviceMaintenance3Properties maintenance{};
        maintenance.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
        maintenance.pNext = &host;
        extended.pNext = &maintenance;
        vkGetPhysicalDeviceProperties2(selected, &extended);
        const auto& props = capability.externalMemoryProperties;
        if (driver.driverID == VK_DRIVER_ID_MESA_LLVMPIPE && host.minImportedHostPointerAlignment &&
            maintenance.maxMemoryAllocationSize >= host.minImportedHostPointerAlignment &&
            (props.compatibleHandleTypes & handle) &&
            (props.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) &&
            !(props.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT)) {
            context->host_import_alignment = host.minImportedHostPointerAlignment;
            context->host_window_bytes = maintenance.maxMemoryAllocationSize -
                                         maintenance.maxMemoryAllocationSize % context->host_import_alignment;
            enabled_extensions.push_back(host_extension);
        }
    }
#endif
    device.enabledExtensionCount = static_cast<std::uint32_t>(enabled_extensions.size());
    device.ppEnabledExtensionNames = enabled_extensions.empty() ? nullptr : enabled_extensions.data();
    VkDevice logical_device = VK_NULL_HANDLE;
    auto status = vkCreateDevice(selected, &device, nullptr, &logical_device);
    if (status != VK_SUCCESS && coop_requested) {
        features.pNext = nullptr;
        enabled_extensions.erase(
            std::remove_if(enabled_extensions.begin(), enabled_extensions.end(),
                           [](const char* e) { return std::string_view(e) == "VK_KHR_cooperative_matrix"; }),
            enabled_extensions.end());
        device.enabledExtensionCount = static_cast<std::uint32_t>(enabled_extensions.size());
        device.ppEnabledExtensionNames = enabled_extensions.empty() ? nullptr : enabled_extensions.data();
        context->coop_mat_f16 = false;
        logical_device = VK_NULL_HANDLE;
        status = vkCreateDevice(selected, &device, nullptr, &logical_device);
    }
#ifdef __linux__
    if (device.enabledExtensionCount && (memory_exhausted(status) || status == VK_ERROR_EXTENSION_NOT_PRESENT)) {
        device.enabledExtensionCount = 0;
        device.ppEnabledExtensionNames = nullptr;
        context->host_import_alignment = 0;
        context->host_window_bytes = 0;
        logical_device = VK_NULL_HANDLE;
        status = vkCreateDevice(selected, &device, nullptr, &logical_device);
    }
#endif
    check(status, "Create Vulkan compute device");
    context->device = logical_device;
#ifdef __linux__
    if (context->host_import_alignment) {
        context->host_pointer_properties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
            vkGetDeviceProcAddr(context->device, "vkGetMemoryHostPointerPropertiesEXT"));
    }
#endif
    vkGetDeviceQueue(context->device, context->queue_family, 0, &context->queue);
    vkGetPhysicalDeviceMemoryProperties(selected, &context->memory);
    return context;
}

VkBuffer make_storage_buffer(VkDevice device, std::size_t bytes) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buffer = VK_NULL_HANDLE;
    check(vkCreateBuffer(device, &info, nullptr, &buffer), "Create Vulkan buffer");
    return buffer;
}

struct StorageRequirements {
    VkMemoryRequirements memory;
    bool requires_dedicated;
    bool prefers_dedicated;
};

StorageRequirements storage_requirements(VkDevice device, VkBuffer buffer) {
    VkBufferMemoryRequirementsInfo2 query{};
    query.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
    query.buffer = buffer;
    VkMemoryDedicatedRequirements dedicated{};
    dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
    VkMemoryRequirements2 requirements{};
    requirements.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    requirements.pNext = &dedicated;
    vkGetBufferMemoryRequirements2(device, &query, &requirements);
    return {requirements.memoryRequirements, dedicated.requiresDedicatedAllocation != 0,
            dedicated.prefersDedicatedAllocation != 0};
}

std::size_t packed_bytes(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - 3) {
        throw std::length_error("Vulkan buffer size overflow");
    }
    return std::max<std::size_t>(4, (bytes + 3) & ~std::size_t{3});
}

std::size_t product(std::size_t left, std::size_t right) {
    if (right && left > std::numeric_limits<std::size_t>::max() / right) {
        throw std::length_error("Vulkan tensor size overflow");
    }
    return left * right;
}

std::uint32_t div_up(std::uint32_t value, std::uint32_t divisor) {
    return value / divisor + (value % divisor != 0);
}

std::vector<std::uint32_t> read_spirv(const std::filesystem::path& path, bool allow_missing = false) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        std::error_code error;
        if (allow_missing && std::filesystem::status(path, error).type() == std::filesystem::file_type::not_found) {
            return {};
        }
        throw std::runtime_error("Cannot open SPIR-V shader " + path.string());
    }
    const auto size = file.tellg();
    if (size < 20 || size % 4 != 0) {
        throw std::runtime_error("Malformed SPIR-V shader " + path.string());
    }
    std::vector<std::uint32_t> code(static_cast<std::size_t>(size) / sizeof(std::uint32_t));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), size) || code.front() != 0x07230203u) {
        throw std::runtime_error("Invalid SPIR-V shader " + path.string());
    }
    return code;
}

struct ComputePipeline {
    VkDevice device;
    VkDescriptorSetLayout descriptors = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    explicit ComputePipeline(VkDevice device_) : device(device_) {}
    ~ComputePipeline() {
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorSetLayout(device, descriptors, nullptr);
    }
};

struct MatrixShape {
    std::uint32_t rows;
    std::uint32_t cols;
    std::uint32_t format;
    std::size_t row_bytes;
};

MatrixShape matrix_shape(const Tensor& weights) {
    if (weights.shape.size() != 2 || weights.shape[0] == 0 || weights.shape[1] == 0) {
        throw std::invalid_argument("Vulkan projection expects a nonempty rank-two matrix");
    }
    const auto rows = weights.shape[0];
    const auto cols = weights.shape[1];
    std::uint32_t format = 0;
    std::size_t element_size = 2;
    switch (weights.dtype) {
        case DType::F16: break;
        case DType::F32: format = 1; element_size = 4; break;
        case DType::I8: format = 2; element_size = 1; break;
    }
    const auto row_bytes = product(cols, element_size);
    if (weights.data.size() != product(rows, row_bytes) ||
        (weights.dtype == DType::I8 && weights.scales.size() != rows)) {
        throw std::invalid_argument("Vulkan projection matrix payload does not match its shape or row scales");
    }
    return {rows, cols, format, row_bytes};
}

struct LinearPush {
    std::uint32_t rows, cols, format, batch;
};

}  // namespace

bool global_prefill_shape(LinearPush shape) noexcept {
    return (shape.cols == 2048 && (shape.rows == 1024 || shape.rows == 2048 || shape.rows == 6144)) ||
           (shape.cols == 6144 && shape.rows == 2048);
}

struct SharedBufferMemory {
    std::shared_ptr<Context> context;
    std::shared_ptr<const void> mapping_owner;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    std::uint32_t memory_type = 0;
    VkDeviceSize size = 0;

    ~SharedBufferMemory() {
        if (memory != VK_NULL_HANDLE) {
            vkFreeMemory(context->device, memory, nullptr);
        }
    }
};

struct GpuBuffer::Impl {
    std::shared_ptr<Context> context;
    std::shared_ptr<SharedBufferMemory> shared_memory;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkMemoryPropertyFlags flags = 0;
    void* mapped = nullptr;
    std::size_t size = 0;
    std::size_t padded_size = 0;
    VkDeviceSize mapped_scratch_size = 0;

    ~Impl() {
        if (mapped) {
            vkUnmapMemory(context->device, memory);
        }
        if (buffer != VK_NULL_HANDLE) {
            vkDestroyBuffer(context->device, buffer, nullptr);
        }
        if (!shared_memory && memory != VK_NULL_HANDLE) {
            vkFreeMemory(context->device, memory, nullptr);
        }
        if (mapped_scratch_size) {
            context->mapped_scratch_used.fetch_sub(mapped_scratch_size, std::memory_order_relaxed);
        }
    }

    void flush(bool invalidate) const {
        if (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) {
            return;
        }
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = memory;
        range.size = VK_WHOLE_SIZE;
        if (invalidate) {
            check(vkInvalidateMappedMemoryRanges(context->device, 1, &range), "Invalidate Vulkan memory");
        } else {
            check(vkFlushMappedMemoryRanges(context->device, 1, &range), "Flush Vulkan memory");
        }
    }
};

GpuBuffer::GpuBuffer(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
std::size_t GpuBuffer::size() const noexcept { return impl_ ? impl_->size : 0; }
bool GpuBuffer::host_visible() const noexcept { return impl_ && impl_->mapped; }

struct GpuRecording::Impl {
    std::shared_ptr<Context> context;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    std::uint32_t query_capacity = 0;
    std::vector<std::string> profiled_shaders;
    std::vector<GpuBuffer> retained;
    std::uint32_t dispatch_limit = max_dispatches;
    std::uint32_t storage_descriptor_limit = 0;
    bool optional_descriptors = false;

    explicit Impl(std::shared_ptr<Context> ctx) : context(std::move(ctx)) {}
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    ~Impl() {
        if (query_pool) {
            vkDestroyQueryPool(context->device, query_pool, nullptr);
        }
        if (command_pool) {
            vkDestroyCommandPool(context->device, command_pool, nullptr);
        }
        vkDestroyDescriptorPool(context->device, descriptor_pool, nullptr);
    }

    void init(VkCommandPoolCreateFlags flags, std::uint32_t sets, std::uint32_t descriptors) {
        dispatch_limit = sets;
        storage_descriptor_limit = descriptors;
        const auto device = context->device;
        VkCommandPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool.flags = flags;
        pool.queueFamilyIndex = context->queue_family;
        VkCommandPool created_command_pool = VK_NULL_HANDLE;
        check(vkCreateCommandPool(device, &pool, nullptr, &created_command_pool), "Create Vulkan command pool");
        command_pool = created_command_pool;
        VkCommandBufferAllocateInfo cmd{};
        cmd.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cmd.commandPool = command_pool;
        cmd.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmd.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device, &cmd, &command), "Allocate Vulkan command buffer");
        VkDescriptorPoolSize buffers{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptors};
        VkDescriptorPoolCreateInfo descriptor_info{};
        descriptor_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        descriptor_info.maxSets = sets;
        descriptor_info.poolSizeCount = 1;
        descriptor_info.pPoolSizes = &buffers;
        VkDescriptorPool created_descriptor_pool = VK_NULL_HANDLE;
        check(vkCreateDescriptorPool(device, &descriptor_info, nullptr, &created_descriptor_pool),
              "Create Vulkan descriptor pool");
        descriptor_pool = created_descriptor_pool;
        if (std::getenv("MOSS_GPU_TIMINGS") != nullptr && context->properties.limits.timestampPeriod > 0.0f) {
            query_capacity = sets * 2u;
            VkQueryPoolCreateInfo qp{};
            qp.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qp.queryCount = query_capacity;
            if (vkCreateQueryPool(device, &qp, nullptr, &query_pool) != VK_SUCCESS) {
                query_pool = VK_NULL_HANDLE;
                query_capacity = 0;
            }
        }
    }

    void begin(VkCommandBufferUsageFlags flags) {
        VkCommandBufferBeginInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        info.flags = flags;
        check(vkBeginCommandBuffer(command, &info), "Begin Vulkan command buffer");
        profiled_shaders.clear();
        if (query_pool) {
            vkCmdResetQueryPool(command, query_pool, 0, query_capacity);
        }
    }
};

GpuRecording::GpuRecording() = default;
GpuRecording::GpuRecording(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuRecording::~GpuRecording() = default;
GpuRecording::GpuRecording(GpuRecording&&) noexcept = default;
GpuRecording& GpuRecording::operator=(GpuRecording&&) noexcept = default;

struct Gpu::Impl {
    // The imported variant is private to read-only projection descriptors.
    using CacheKey = std::tuple<std::uintptr_t, std::size_t, bool>;
    struct StagedCopy {
        GpuBuffer destination;
        VkBufferCopy region;
    };

    std::shared_ptr<Context> context;
    std::filesystem::path shader_dir;
    VkFence fence = VK_NULL_HANDLE;
    using PipelineKey = std::tuple<std::string, std::size_t, std::size_t>;
    using PipelineMap = std::map<PipelineKey, std::unique_ptr<ComputePipeline>>;
    static constexpr std::string_view audio_attention_shader = "audio_attention.comp";
    static constexpr std::string_view ordered_grn_shader = "audio_compat_grn_sum.comp";
    static constexpr std::string_view vector_grn_shader = "audio_compat_grn_sum_vec.comp";
    static constexpr std::string_view codec_pair_shader = "codec_reuse_guarded.comp";
    bool codec_pair_missing = false;
    static constexpr std::string_view cpu_gate_four_shader = "tts_gated_cpu_i8_four.comp";
    bool cpu_gate_four_missing = false;
    static constexpr std::string_view cpu_gate_2048_shader = "tts_gated_cpu_i8_2048.comp";
    bool cpu_gate_2048_missing = false;
    bool vector_grn_unavailable = false;
    bool resident_convolution_unavailable = false;
    bool resident_convolution_cache_miss = false;
    PipelineMap pipelines;
    struct PipelinePrewarm {
        PipelinePrewarmUse use = PipelinePrewarmUse::VocoderFrontend;
        PipelineMap ready;
        std::exception_ptr fatal_error;
        std::atomic<bool> complete = false;
        std::jthread compiler;
    };
    std::unique_ptr<PipelinePrewarm> pipeline_prewarm;
    bool pipeline_prewarm_attempted = false;
    bool codec_projection_prewarm_attempted = false;
    bool split_attention_pipelines_ready = false;
    bool fixed_attention_pipelines_ready = false;
    bool regular_attention_cache_miss = false;
    std::array<bool, 2> deep_prefill_used{};
    bool batched_attention_ready = false;
    GpuBuffer batched_attention_flag;
    std::map<CacheKey, GpuBuffer> cached;
    std::map<std::uintptr_t, std::weak_ptr<SharedBufferMemory>> imported_windows;
    std::shared_ptr<TransformerLocalState> transformer_state;
    std::shared_ptr<TransformerAudioEmbeddings> transformer_audio_embeddings;
    GpuRecording::Impl immediate;
    std::unique_ptr<GpuRecording::Impl> capture;
    bool overlap_recording = false;
    GpuBuffer dummy;
    GpuBuffer staging;
    GpuBuffer alternate_staging;
    std::vector<StagedCopy> in_flight_uploads;
    bool try_overlap = true;
    GpuBuffer input_scratch;
    std::vector<GpuBuffer> output_scratch;
    std::vector<StagedCopy> staged;
    std::vector<CacheKey> batch_entries;
    std::size_t staged_bytes = 0;
    std::uint32_t storage_heap = VK_MAX_MEMORY_HEAPS;
    bool batching_uploads = false;
    std::size_t batch_staging_capacity = staging_capacity;
    bool batch_may_overlap = true;
    bool recording = false;
    std::uint32_t dispatches = 0;
    std::array<cpu_prefill::Arithmetic, cpu_prefill::arithmetic_slots> prefill_arithmetic{};
    std::unique_ptr<cpu_prefill::WorkerTeam> prefill_team;
    const GpuRecording::Impl* active_replay_rec = nullptr;
    struct ShaderStat { std::uint64_t calls = 0; double ms = 0.0; };
    mutable std::map<std::string, ShaderStat> gpu_shader_stats;

    void collect_timings(const GpuRecording::Impl& rec) const {
        if (!rec.query_pool || rec.profiled_shaders.empty()) return;
        const std::uint32_t n = static_cast<std::uint32_t>(rec.profiled_shaders.size());
        std::vector<std::uint64_t> ts(std::size_t{n} * 2u);
        if (vkGetQueryPoolResults(context->device, rec.query_pool, 0, n * 2u,
                                  ts.size() * sizeof(std::uint64_t), ts.data(),
                                  sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            const double ns_per_tick = static_cast<double>(context->properties.limits.timestampPeriod);
            for (std::uint32_t i = 0; i < n; ++i) {
                const double dt_ms = static_cast<double>(ts[i * 2u + 1u] - ts[i * 2u]) * ns_per_tick * 1e-6;
                auto& st = gpu_shader_stats[rec.profiled_shaders[i]];
                st.calls += 1;
                st.ms += dt_ms;
            }
        }
    }

    Impl(std::filesystem::path dir, DevicePreference preference)
        : context(make_context(preference)), shader_dir(std::move(dir)), immediate(context) {}

    ~Impl() {
        if (!gpu_shader_stats.empty()) {
            std::vector<std::pair<std::string, ShaderStat>> rows(gpu_shader_stats.begin(), gpu_shader_stats.end());
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
            double tot = 0.0;
            for (const auto& [_, st] : rows) tot += st.ms;
            std::cerr << "\n[GPU_TIMINGS] total_kernel_ms=" << tot << "\n";
            for (const auto& [name, st] : rows) {
                std::cerr << "  " << name << ": " << st.ms << " ms (" << (100.0 * st.ms / std::max(tot, 1e-9))
                          << "%, calls=" << st.calls << ", avg=" << (st.ms * 1000.0 / st.calls) << " us)\n";
            }
        }
        pipeline_prewarm.reset();
        vkDestroyFence(context->device, fence, nullptr);
    }

    GpuRecording::Impl& active() { return capture ? *capture : immediate; }
    const GpuRecording::Impl& active() const { return capture ? *capture : immediate; }

    void init() {
        immediate.init(VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, max_dispatches, max_dispatches * max_bindings);
        VkFenceCreateInfo fence_info{};
        fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence created_fence = VK_NULL_HANDLE;
        check(vkCreateFence(context->device, &fence_info, nullptr, &created_fence), "Create Vulkan fence");
        fence = created_fence;
    }

    void begin_immediate() {
        const auto device = context->device;
        check(vkResetCommandPool(device, immediate.command_pool, 0), "Reset Vulkan command pool");
        check(vkResetDescriptorPool(device, immediate.descriptor_pool, 0), "Reset Vulkan descriptor pool");
        immediate.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
        dispatches = 0;
        recording = true;
    }

    static std::unique_ptr<ComputePipeline> make_pipeline(VkDevice device, const std::filesystem::path& shader_dir,
                                                          std::string_view shader, std::size_t buffer_count,
                                                          std::size_t push_size, bool cache_only = false,
                                                          bool allow_missing = false) {
        const auto code = read_spirv(shader_dir / (std::string(shader) + ".spv"), allow_missing);
        if (code.empty()) return {};
        auto result = std::make_unique<ComputePipeline>(device);
        std::array<VkDescriptorSetLayoutBinding, max_bindings> bindings{};
        for (std::uint32_t i = 0; i < buffer_count; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo descriptors{};
        descriptors.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        descriptors.bindingCount = static_cast<std::uint32_t>(buffer_count);
        descriptors.pBindings = bindings.data();
        VkDescriptorSetLayout created_descriptors = VK_NULL_HANDLE;
        check(vkCreateDescriptorSetLayout(device, &descriptors, nullptr, &created_descriptors),
              "Create Vulkan descriptor set layout");
        result->descriptors = created_descriptors;
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, static_cast<std::uint32_t>(push_size)};
        VkPipelineLayoutCreateInfo layout{};
        layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &result->descriptors;
        layout.pushConstantRangeCount = push_size != 0;
        layout.pPushConstantRanges = &range;
        VkPipelineLayout created_layout = VK_NULL_HANDLE;
        check(vkCreatePipelineLayout(device, &layout, nullptr, &created_layout), "Create Vulkan pipeline layout");
        result->layout = created_layout;
        VkShaderModuleCreateInfo module_info{};
        module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        module_info.codeSize = code.size() * sizeof(std::uint32_t);
        module_info.pCode = code.data();
        VkShaderModule module = VK_NULL_HANDLE;
        check(vkCreateShaderModule(device, &module_info, nullptr, &module), "Create Vulkan shader module");
        VkComputePipelineCreateInfo pipeline_info{};
        pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        if (cache_only) pipeline_info.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline_info.stage.module = module;
        pipeline_info.stage.pName = "main";
        pipeline_info.layout = result->layout;
        VkPipeline created_pipeline = VK_NULL_HANDLE;
        const VkResult status = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
                                                        &created_pipeline);
        vkDestroyShaderModule(device, module, nullptr);
        result->pipeline = created_pipeline;
        if (status == VK_PIPELINE_COMPILE_REQUIRED && cache_only) return {};
        if (status != VK_SUCCESS) check(status, "Create Vulkan compute pipeline for " + std::string(shader));
        return result;
    }

    bool supports_pipeline_request(const PipelineRequest& request) const {
        const auto& limits = context->properties.limits;
        return request.buffers && request.buffers <= max_bindings &&
               request.buffers <= limits.maxPerStageDescriptorStorageBuffers &&
               request.buffers <= limits.maxDescriptorSetStorageBuffers &&
               request.push_bytes % 4 == 0 && request.push_bytes <= limits.maxPushConstantsSize;
    }

    ComputePipeline& pipeline(std::string_view shader, std::size_t buffer_count, std::size_t push_size,
                              std::uint32_t grid_y = 0, std::uint32_t grid_x = 0, bool allow_missing = false,
                              std::uint32_t feature_rows = 0) {
        if (shader == vector_grn_shader && vector_grn_unavailable) shader = ordered_grn_shader;
        const PipelineKey key{shader, buffer_count, push_size};
        if (const auto it = pipelines.find(key); it != pipelines.end()) {
            return *it->second;
        }
        constexpr std::uint32_t attention_min_rows = 128;
        constexpr std::uint32_t attention_shared_bytes = (512 + 64 + 64 + 64 * 17) * sizeof(float);
        const auto& p = context->properties;
        const auto& limits = p.limits;
        const bool nvidia_wave = p.vendorID == 0x10de && hardware_gpu(p.deviceType) &&
            context->subgroup_rows == 4 && limits.maxComputeWorkGroupSize[0] >= 64 &&
            limits.maxComputeWorkGroupInvocations >= 64;
        if (shader == "audio_conv_resident_8x8.comp") {
            const auto ordinary = [&]() -> ComputePipeline& {
                return pipeline("audio_conv.comp", buffer_count, push_size, grid_y, grid_x);
            };
            constexpr std::uint32_t cold_min_feature_rows = 32;
            const bool cache_only = feature_rows < cold_min_feature_rows;
            if (resident_convolution_unavailable || !feature_rows || !nvidia_wave ||
                buffer_count != 4 || push_size != 19 * sizeof(std::uint32_t) ||
                limits.maxComputeWorkGroupSize[1] < 8 ||
                limits.maxComputeSharedMemorySize < 2 * 16 * 17 * sizeof(float) ||
                (cache_only && (resident_convolution_cache_miss || !context->pipeline_cache_control))) {
                return ordinary();
            }
            try {
                auto selected = make_pipeline(context->device, shader_dir, shader, buffer_count, push_size,
                                              cache_only, /*allow_missing=*/true);
                if (selected) return *pipelines.emplace(key, std::move(selected)).first->second;
                if (cache_only) resident_convolution_cache_miss = true;
                else resident_convolution_unavailable = true;
            } catch (const GpuResourceUnavailable&) {
                resident_convolution_unavailable = true;
            } catch (const std::bad_alloc&) {
                resident_convolution_unavailable = true;
            }
            return ordinary();
        }
        std::string_view optional_shader;
        if (nvidia_wave && shader == audio_attention_shader && grid_y >= attention_min_rows &&
            buffer_count == 2 && push_size == 4 * sizeof(std::uint32_t) &&
            limits.maxComputeSharedMemorySize >= attention_shared_bytes) {
            optional_shader = "audio_attention_tiled.comp";
        } else if (nvidia_wave && shader == vector_grn_shader && grid_x == 128 &&
                   buffer_count == 2 && push_size == 5 * sizeof(std::uint32_t) &&
                   limits.maxComputeSharedMemorySize >= (128 + 256) * 4 * sizeof(float)) {
            optional_shader = vector_grn_shader;
        } else if (nvidia_wave && limits.maxComputeWorkGroupSize[1] >= 8 &&
                   limits.maxComputeSharedMemorySize >= 2 * 32 * 33 * sizeof(float) &&
                   push_size == 4 * sizeof(std::uint32_t)) {
            // The compatible spectral kernels use the same 32-by-32 output tile,
            // ordered FP32 accumulators, and descriptor layouts in both modules.
            if (shader == "audio_spectral_pointwise.comp" && buffer_count == 4 &&
                (grid_x == 4 || grid_x == 16)) {
                optional_shader = "audio_spectral_pointwise_vec.comp";
            } else if (shader == "audio_spectral_grn_reduce.comp" && buffer_count == 6 && grid_x == 4) {
                optional_shader = "audio_spectral_grn_reduce_vec.comp";
            }
        }
        std::unique_ptr<ComputePipeline> result;
        if (!optional_shader.empty()) {
            try {
                result = make_pipeline(context->device, shader_dir, optional_shader, buffer_count, push_size,
                                       /*cache_only=*/false, /*allow_missing=*/true);
            } catch (const GpuResourceUnavailable&) {
            } catch (const std::bad_alloc&) {
            }
        }
        if (!result && shader == vector_grn_shader) {
            // A fallback uses the ordinary key even when the resident path requested the vector shader.
            vector_grn_unavailable = true;
            return pipeline(ordered_grn_shader, buffer_count, push_size);
        }
        if (!result) {
            const bool optional_codec = shader == codec_pair_shader;
            const bool optional_gate = shader == cpu_gate_four_shader;
            const bool optional_compact_gate = shader == cpu_gate_2048_shader;
            result = make_pipeline(context->device, shader_dir, shader, buffer_count, push_size,
                                   /*cache_only=*/false, /*allow_missing=*/allow_missing || optional_codec || optional_gate || optional_compact_gate);
            if (!result) {
                if (optional_codec) codec_pair_missing = true;
                if (optional_gate) cpu_gate_four_missing = true;
                if (optional_compact_gate) cpu_gate_2048_missing = true;
                throw GpuResourceUnavailable("Optional Vulkan shader is unavailable");
            }
        }
        return *pipelines.emplace(key, std::move(result)).first->second;
    }

    void barrier(VkPipelineStageFlags2 producer_stage, VkAccessFlags2 producer_access,
                 VkPipelineStageFlags2 consumer_stage, VkAccessFlags2 consumer_access) const {
        VkMemoryBarrier2 barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        barrier.srcStageMask = producer_stage;
        barrier.srcAccessMask = producer_access;
        barrier.dstStageMask = consumer_stage;
        barrier.dstAccessMask = consumer_access;
        VkDependencyInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        info.memoryBarrierCount = 1;
        info.pMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(active().command, &info);
    }

    void end() const {
        if (dispatches) {
            barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        check(vkEndCommandBuffer(active().command), "End Vulkan command buffer");
    }

    void enqueue(VkCommandBuffer command) const {
        if (overlap_recording) throw std::logic_error("An overlapped Vulkan recording must not submit work");
        const auto device = context->device;
        check(vkResetFences(device, 1, &fence), "Reset Vulkan fence");
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        check(vkQueueSubmit(context->queue, 1, &submit, fence), "Submit Vulkan compute work");
    }

    VkResult wait_for_completion() const {
        const auto device = context->device;
        const auto status = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        if (status == VK_SUCCESS || status == VK_ERROR_DEVICE_LOST) return status;

        // A failed wait may leave a submitted command buffer pending. Keep its
        // ownership intact until a queue drain or fence status confirms completion.
        auto delay = std::chrono::milliseconds(1);
        for (;;) {
            const auto drained = vkQueueWaitIdle(context->queue);
            if (drained == VK_SUCCESS) return status;
            if (drained == VK_ERROR_DEVICE_LOST) return drained;
            const auto fence_status = vkGetFenceStatus(device, fence);
            if (fence_status == VK_SUCCESS) return status;
            if (fence_status == VK_ERROR_DEVICE_LOST) return fence_status;
            std::this_thread::sleep_for(delay);
            const auto retry = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
            if (retry == VK_SUCCESS) return status;
            if (retry == VK_ERROR_DEVICE_LOST) return retry;
            delay = std::min(delay * 2, std::chrono::milliseconds(32));
        }
    }

    VkResult run(VkCommandBuffer command) const {
        enqueue(command);
        return wait_for_completion();
    }

    VkResult complete_copy() {
        if (in_flight_uploads.empty()) return VK_SUCCESS;
        const auto status = wait_for_completion();
        in_flight_uploads.clear();
        return status;
    }

    void flush_uploads(Gpu& gpu, bool filling = false) {
        check(complete_copy(), "Wait for Vulkan model upload", FailurePhase::AfterSubmit);
        if (staged.empty()) {
            return;
        }
        if (filling && try_overlap && !alternate_staging && hardware_gpu(context->properties.deviceType)) {
            try {
                alternate_staging = gpu.allocate(staging_capacity, true);
            } catch (const GpuResourceUnavailable&) {
                try_overlap = false;
            }
        }
        staging.impl_->flush(false);
        begin_immediate();
        try {
            for (const auto& copy : staged) {
                vkCmdCopyBuffer(immediate.command, staging.impl_->buffer, copy.destination.impl_->buffer,
                                1, &copy.region);
            }
            barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            if (filling && alternate_staging) {
                end();
                enqueue(immediate.command);
                // No allocation or throwing operation between submission and transfer of ownership.
                staged.swap(in_flight_uploads);
                std::swap(staging, alternate_staging);
                recording = false;
            } else {
                gpu.submit();
            }
        } catch (...) {
            gpu.cancel();
            throw;
        }
        staged.clear();
        staged_bytes = 0;
    }

    void stage_upload(Gpu& gpu, const GpuBuffer& destination, std::span<const std::byte> bytes,
                      const Tensor* source) {
        if (bytes.empty()) {
            return;
        }
        ensure_scratch(gpu, staging, batch_staging_capacity);
        std::size_t released = 0;
        for (std::size_t offset = 0; offset < bytes.size();) {
            if (staged_bytes == batch_staging_capacity || staged.size() == max_staged_copies) {
                flush_uploads(gpu, batch_may_overlap);
            }
            auto* mapping = static_cast<std::byte*>(staging.impl_->mapped);
            const auto count = std::min(batch_staging_capacity - staged_bytes, bytes.size() - offset);
            const auto padded = packed_bytes(count);
            const auto* input = bytes.data() + offset;
            auto* destination_bytes = mapping + staged_bytes;
            // Large file-backed tensors can fill the staging slab faster from
            // disjoint cache-line ranges. Join before flushing or submitting it.
            copy_upload_payload(destination_bytes, input, count);
            if (padded != count) {
                std::memset(mapping + staged_bytes + count, 0, padded - count);
            }
            staged.push_back({destination, {staged_bytes, offset, padded}});
            staged_bytes += padded;
            offset += count;
            if (source) {
                // Staging now owns the copied bytes and the memcpy workers
                // have joined. Wait for a full copy before releasing its last page.
                released += source->discard_copied_pages(bytes.subspan(released, offset - released));
            }
        }
    }

    GpuBuffer import_projection(std::span<const std::byte> bytes, const Tensor& source) {
#ifdef __linux__
        const auto& host = *context;
        if (!host.host_pointer_properties || !source.mapping_owner || bytes.empty() || bytes.size() % 4) {
            return {};
        }

        const auto mapping = source.read_only_mapping;
        const auto base = reinterpret_cast<std::uintptr_t>(mapping.data());
        const auto address = reinterpret_cast<std::uintptr_t>(bytes.data());
        const auto alignment = host.host_import_alignment;
        if (base % alignment || address < base || address - base > mapping.size() ||
            bytes.size() > mapping.size() - (address - base)) {
            return {};
        }

        // Disjoint, page-aligned windows let neighboring tensor buffers share
        // one external allocation without overlapping host imports.
        const auto offset = address - base;
        const auto window_start = offset - offset % host.host_window_bytes;
        auto window_size = std::min<VkDeviceSize>(host.host_window_bytes, mapping.size() - window_start);
        window_size -= window_size % alignment;
        const auto buffer_offset = offset - window_start;
        if (buffer_offset >= window_size || bytes.size() > window_size - buffer_offset) return {};

        constexpr auto handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkExternalMemoryBufferCreateInfo external{};
        external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        external.handleTypes = handle;
        VkBufferCreateInfo create{};
        create.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        create.pNext = &external;
        create.size = bytes.size();
        create.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        create.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        const auto device = host.device;
        auto result = std::make_shared<GpuBuffer::Impl>();
        result->context = context;
        result->size = bytes.size();
        result->padded_size = bytes.size();
        VkBuffer created = VK_NULL_HANDLE;
        auto status = vkCreateBuffer(device, &create, nullptr, &created);
        if (host_import_rejected(status)) return {};
        check(status, "Create read-only imported Vulkan projection buffer");
        result->buffer = created;

        const auto requirements = storage_requirements(device, result->buffer);
        const auto& required = requirements.memory;
        if (requirements.requires_dedicated || !required.alignment || buffer_offset % required.alignment ||
            required.size > window_size - buffer_offset) {
            return {};
        }

        const auto window_address = base + window_start;
        auto& weak = imported_windows[window_address];
        auto window = weak.lock();
        if (!window) {
            auto* memory = const_cast<std::byte*>(mapping.data() + window_start);
            VkMemoryHostPointerPropertiesEXT options{};
            options.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
            status = host.host_pointer_properties(device, handle, memory, &options);
            if (host_import_rejected(status)) return {};
            check(status, "Query imported Vulkan host pointer");

            const auto supported = options.memoryTypeBits & required.memoryTypeBits;
            std::uint32_t type = 0;
            for (; type < host.memory.memoryTypeCount; ++type) {
                constexpr auto coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                const auto& candidate = host.memory.memoryTypes[type];
                if ((supported & (1u << type)) && (candidate.propertyFlags & coherent) == coherent &&
                    !(candidate.propertyFlags & VK_MEMORY_PROPERTY_PROTECTED_BIT) &&
                    window_size <= host.memory.memoryHeaps[candidate.heapIndex].size) break;
            }
            if (type == host.memory.memoryTypeCount) return {};

            window = std::make_shared<SharedBufferMemory>();
            window->context = context;
            window->mapping_owner = source.mapping_owner;
            window->memory_type = type;
            window->size = window_size;
            VkImportMemoryHostPointerInfoEXT import{};
            import.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
            import.handleType = handle;
            import.pHostPointer = memory;
            VkMemoryAllocateInfo allocate{};
            allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocate.pNext = &import;
            allocate.allocationSize = window_size;
            allocate.memoryTypeIndex = type;
            VkDeviceMemory imported = VK_NULL_HANDLE;
            status = vkAllocateMemory(device, &allocate, nullptr, &imported);
            if (host_import_rejected(status)) return {};
            check(status, "Import read-only Vulkan host memory");
            window->memory = imported;
            weak = window;
        }
        if (!(required.memoryTypeBits & (1u << window->memory_type)) || window->size != window_size ||
            window->mapping_owner != source.mapping_owner) return {};

        status = vkBindBufferMemory(device, result->buffer, window->memory, buffer_offset);
        if (host_import_rejected(status)) return {};
        check(status, "Bind read-only imported Vulkan projection buffer");
        // Keep mapped null. Projection descriptors are the only users of this buffer.
        result->memory = window->memory;
        result->shared_memory = std::move(window);
        return GpuBuffer(std::move(result));
#else
        static_cast<void>(bytes);
        static_cast<void>(source);
        return {};
#endif
    }

    bool overlaps_imported_pages(std::span<const std::byte> bytes) const {
        const auto address = reinterpret_cast<std::uintptr_t>(bytes.data());
        for (const auto& [start, weak] : imported_windows) {
            if (const auto window = weak.lock()) {
                if (address >= start ? address - start < window->size : start - address < bytes.size()) {
                    return true;
                }
            }
        }
        return false;
    }

    const GpuBuffer& cached_upload(Gpu& gpu, std::span<const std::byte> bytes, const Tensor* source = nullptr) {
        const auto address = reinterpret_cast<std::uintptr_t>(bytes.data());
        if (source && context->host_pointer_properties) {
            if (const auto it = cached.find({address, bytes.size(), true}); it != cached.end()) return it->second;
        }
        const CacheKey writable{address, bytes.size(), false};
        if (const auto it = cached.find(writable); it != cached.end()) {
            return it->second;
        }
        if (recording) {
            throw std::logic_error("Finish the Vulkan recording before uploading resident weights");
        }
        GpuBuffer buffer = source ? import_projection(bytes, *source) : GpuBuffer{};
        const CacheKey key{address, bytes.size(), static_cast<bool>(buffer)};
        if (batching_uploads) {
            batch_entries.push_back(key);
        }
        if (!buffer) {
            // Keep pages still borrowed by a live external allocation.
            buffer = gpu.upload_buffer(bytes, source && !overlaps_imported_pages(bytes) ? source : nullptr);
        }
        return cached.emplace(key, std::move(buffer)).first->second;
    }

    const GpuBuffer& cached_buffer(std::span<const std::byte> bytes) const {
        const auto address = reinterpret_cast<std::uintptr_t>(bytes.data());
        if (context->host_pointer_properties) {
            if (const auto it = cached.find({address, bytes.size(), true}); it != cached.end()) return it->second;
        }
        const auto it = cached.find({address, bytes.size(), false});
        if (it == cached.end()) {
            throw std::logic_error("Prepare Vulkan projection weights before starting a recording");
        }
        return it->second;
    }

    void ensure_scratch(Gpu& gpu, GpuBuffer& scratch, std::size_t bytes) {
        if (scratch.size() < bytes) {
            scratch = gpu.allocate(bytes, true);
        }
    }

    std::uint32_t matrix_tile() const {
        return context->properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ? 32u : 16u;
    }

    struct PreparedProjection {
        const GpuBuffer& weights;
        const GpuBuffer& scales;
        const GpuBuffer& output;
        LinearPush shape;
    };

    PreparedProjection prepared_projection(const Tensor& weights, const GpuBuffer& input,
                                           const GpuBuffer& output, std::uint32_t batch) const {
        const auto shape = matrix_shape(weights);
        if (!batch || input.size() < product(product(shape.cols, batch), sizeof(float)) ||
            output.size() < product(product(shape.rows, batch), sizeof(float))) {
            throw std::invalid_argument("Vulkan projection input or output buffer is smaller than its shape");
        }
        const auto& values = cached_buffer(weights.data);
        const auto& scales = shape.format == 2 ? cached_buffer(std::as_bytes(weights.scales)) : dummy;
        return {values, scales, output, {shape.rows, shape.cols, shape.format, batch}};
    }

    struct NvidiaVectorShader {
        std::string_view projection;
        std::string_view residual;
        std::string_view round;
        std::uint32_t rows_per_group;
        std::uint32_t mode;
    };
    static constexpr std::array nvidia_vector_shaders{
        NvidiaVectorShader{"linear_nvidia_f16.comp", "linear_nvidia_f16_residual.comp", "linear_nvidia_f16_round.comp", 4, 1},
        NvidiaVectorShader{"linear_nvidia_i8.comp", "linear_nvidia_i8_residual.comp", "linear_nvidia_i8_round.comp", 4, 2},
        NvidiaVectorShader{"linear_nvidia_i8_tail.comp", "linear_nvidia_i8_tail_residual.comp", "linear_nvidia_i8_tail_round.comp", 4, 4},
        NvidiaVectorShader{"linear_nvidia_wide_f16.comp", "linear_nvidia_wide_f16_residual.comp", "linear_nvidia_wide_f16_round.comp", 1, 8},
        NvidiaVectorShader{"linear_nvidia_wide_i8.comp", "linear_nvidia_wide_i8_residual.comp", "linear_nvidia_wide_i8_round.comp", 1, 16}
    };

    const NvidiaVectorShader* nvidia_vector_shader(LinearPush shape) const noexcept {
        if (context->properties.vendorID != 0x10de || !hardware_gpu(context->properties.deviceType) ||
            context->subgroup_rows != 4 || shape.batch != 1) return nullptr;
        const bool wide = shape.rows <= 2048u &&
                          shape.cols >= (shape.format == 0 ? 4096u : 2048u) &&
                          shape.rows <= context->properties.limits.maxComputeWorkGroupCount[0];
        if (shape.format == 0 && shape.cols % 256 == 0) return &nvidia_vector_shaders[wide ? 3 : 0];
        if (shape.format == 2 && shape.cols % 128 == 0) {
            if (wide && shape.cols % 512 == 0) return &nvidia_vector_shaders[4];
            return &nvidia_vector_shaders[shape.cols % 512 == 0 ? 1 : 2];
        }
        return nullptr;
    }

    struct PackedMatrixTile {
        std::string_view shader;
        std::uint32_t rows;
    };

    PackedMatrixTile packed_matrix_tile(const Gpu& gpu, LinearPush shape) const noexcept {
        constexpr std::uint32_t tile = 32;
        const bool quantized = shape.format == 2;
        const auto& limits = context->properties.limits;
        // Reuse K64 for a smaller batch once a larger batch has paid its first-use cost.
        const auto minimum = deep_prefill_used[quantized] ? 48u : 128u;
        if (global_prefill_shape(shape) && shape.batch >= minimum && shape.batch <= 256 &&
            div_up(shape.batch, tile) <= limits.maxComputeWorkGroupCount[1]) {
            constexpr std::uint32_t wide_rows = 64;
            constexpr auto wide_shared_bytes = 32 * (wide_rows / 4 + 1 + tile / 4 + 1) * 4 * sizeof(float);
            constexpr auto deep_shared_bytes = 64 * (tile / 4 + 1) * 2 * 4 * sizeof(float);
            if (shape.batch == 256 && shape.rows % wide_rows == 0 && gpu.supports_compute_group(16, 8) &&
                limits.maxComputeSharedMemorySize >= wide_shared_bytes) {
                if (div_up(shape.rows, wide_rows) <= limits.maxComputeWorkGroupCount[0]) {
                    return {quantized ? "matmul_nvidia_vec_i8_64_32_32.comp" : "matmul_nvidia_vec_f16_64_32_32.comp",
                            wide_rows};
                }
            } else if (shape.cols % 64 == 0 && limits.maxComputeSharedMemorySize >= deep_shared_bytes &&
                       div_up(shape.rows, tile) <= limits.maxComputeWorkGroupCount[0]) {
                return {quantized ? "matmul_nvidia_vec_i8_32_32_64.comp" : "matmul_nvidia_vec_f16_32_32_64.comp", tile};
            }
        }
        return {};
    }

    static std::string_view packed_matrix_shader(std::uint32_t format) noexcept {
        return format == 0 ? "matmul_nvidia_f16.comp" : "matmul_nvidia_i8.comp";
    }

    void emit_linear(Gpu& gpu, const GpuBuffer& weights, const GpuBuffer& scales, const GpuBuffer& input,
                     const GpuBuffer& output, LinearPush shape, bool after_producer = true) {
        const std::array buffers{weights, input, output, scales};
        const auto push = std::as_bytes(std::span(&shape, 1));
        const auto dispatch = [&](std::string_view shader, std::uint32_t x, std::uint32_t y = 1) {
            gpu.dispatch_compute(shader, buffers, push, x, y, 1, after_producer);
        };
        // An optional shader can fail while preparing its pipeline or
        // descriptor set. Both failures precede the first recorded dispatch.
        const auto try_dispatch = [&](std::string_view shader, std::uint32_t x, std::uint32_t y = 1) {
            try {
                dispatch(shader, x, y);
                return true;
            } catch (const GpuResourceUnavailable&) {
            } catch (const std::bad_alloc&) {
            }
            return false;
        };
        const auto subgroup_rows = context->subgroup_rows;
        const auto& limits = context->properties.limits;
        constexpr std::uint32_t cpu_prefill_rows = 64;
        constexpr auto cpu_prefill_shared_bytes = 32 * (65 + 33) * sizeof(float);
        const bool global_projection = global_prefill_shape(shape);
        constexpr std::uint32_t packed_tile = 32;
        if (gpu.is_cpu() && shape.batch >= tiled_batch_min && shape.batch <= 32 && global_projection &&
            (shape.format == 0 || shape.format == 2) && gpu.supports_compute_group(16, 4) &&
            limits.maxComputeSharedMemorySize >= cpu_prefill_shared_bytes &&
            shape.rows / cpu_prefill_rows <= limits.maxComputeWorkGroupCount[0]) {
            if (try_dispatch(shape.format == 0 ? "matmul_cpu_prefill_f16.comp" : "matmul_cpu_prefill_i8.comp",
                             shape.rows / cpu_prefill_rows)) return;
        }
        if (shape.batch >= tiled_batch_min && (shape.format == 0 || shape.format == 2) &&
            shape.cols % packed_tile == 0 && shape.rows % packed_tile == 0 && gpu.supports_packed_matrix_tiles()) {
            const auto selected = packed_matrix_tile(gpu, shape);
            const auto groups = div_up(shape.batch, packed_tile);
            if (!selected.shader.empty() &&
                try_dispatch(selected.shader, div_up(shape.rows, selected.rows), groups)) {
                if (selected.rows == packed_tile) deep_prefill_used[shape.format == 2] = true;
                return;
            }
            dispatch(packed_matrix_shader(shape.format), div_up(shape.rows, packed_tile), groups);
        } else if (shape.batch >= tiled_batch_min ||
                   div_up(shape.rows, subgroup_rows) > limits.maxComputeWorkGroupCount[0]) {
            const auto tile = matrix_tile();
            dispatch(tile == 32 ? "matmul_wide.comp" : "matmul.comp",
                         div_up(shape.rows, tile), div_up(shape.batch, tile));
        } else if (const auto* shader = nvidia_vector_shader(shape)) {
            dispatch(shader->projection, div_up(shape.rows, shader->rows_per_group));
        } else if (subgroup_rows > 1 && context->properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU &&
                   shape.batch == 1 && shape.rows % 2 == 0 &&
                   ((shape.format == 0 && shape.cols % 2 == 0) || (shape.format == 2 && shape.cols % 4 == 0))) {
            if (shape.format == 2 && shape.rows % 4 == 0) {
                dispatch("linear_cpu_i8_four.comp", div_up(shape.rows, subgroup_rows * 4));
            } else {
                dispatch("linear_cpu.comp", div_up(shape.rows, subgroup_rows * 2));
            }
        } else if (subgroup_rows > 1) {
            dispatch("linear_subgroup.comp", div_up(shape.rows, subgroup_rows), shape.batch);
        } else {
            dispatch("linear.comp", shape.rows, shape.batch);
        }
    }
};

Gpu::Gpu(std::filesystem::path shader_dir, DevicePreference preference)
    : impl_(std::make_unique<Impl>(std::move(shader_dir), preference)) {
    impl_->init();
    const std::uint32_t zero = 0;
    impl_->dummy = upload(std::as_bytes(std::span(&zero, 1)));
}

Gpu::~Gpu() = default;

std::vector<DeviceInfo> Gpu::devices() {
    Context context;
    std::vector<DeviceInfo> result;
    for (const auto physical : physical_devices(context.instance)) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physical, &properties);
        VkPhysicalDeviceMemoryProperties mem{};
        vkGetPhysicalDeviceMemoryProperties(physical, &mem);
        std::uint64_t vram_bytes = 0;
        for (std::uint32_t i = 0; i < mem.memoryHeapCount; ++i) {
            if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                vram_bytes = std::max<std::uint64_t>(vram_bytes, mem.memoryHeaps[i].size);
            }
        }
        result.push_back({properties.deviceName, properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU,
                          hardware_gpu(properties.deviceType),
                          properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                          vram_bytes});
    }
    return result;
}

std::string Gpu::device_name() const { return impl_->context->properties.deviceName; }

bool Gpu::is_cpu() const noexcept {
    return impl_->context->properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
}

bool Gpu::supports_storage_bindings(std::uint32_t count) const noexcept {
    const auto& limits = impl_->context->properties.limits;
    return count != 0 && count <= max_bindings && count <= limits.maxPerStageDescriptorStorageBuffers &&
           count <= limits.maxDescriptorSetStorageBuffers && count <= limits.maxPerStageResources;
}

bool Gpu::supports_compute_group(std::uint32_t x, std::uint32_t y, std::uint32_t z) const noexcept {
    const auto& limits = impl_->context->properties.limits;
    return x && y && z &&
           x <= limits.maxComputeWorkGroupSize[0] && y <= limits.maxComputeWorkGroupSize[1] &&
           z <= limits.maxComputeWorkGroupSize[2] && z <= limits.maxComputeWorkGroupInvocations / x / y;
}

bool Gpu::supports_attention_cache_fusion() const noexcept {
    const auto& properties = impl_->context->properties;
    const auto& limits = properties.limits;
    return hardware_gpu(properties.deviceType) && supports_compute_group(128) &&
           limits.maxPerStageDescriptorStorageBuffers >= 8 && limits.maxDescriptorSetStorageBuffers >= 8 &&
           limits.maxComputeSharedMemorySize >= 2 * 128 * sizeof(float);
}

bool Gpu::supports_local_attention() const noexcept {
    constexpr auto heads = 16u;
    constexpr auto shared_bytes = (6 * 128u + 16u + 3u) * sizeof(float);
    const auto& properties = impl_->context->properties;
    return properties.vendorID == 0x10de && impl_->context->subgroup_rows == 4 &&
           supports_attention_cache_fusion() &&
           properties.limits.maxComputeWorkGroupCount[0] >= heads &&
           properties.limits.maxComputeSharedMemorySize >= shared_bytes;
}

bool Gpu::supports_cpu_norm_cache() const noexcept {
    const auto& device = *impl_->context;
    constexpr auto operations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    return device.llvmpipe && (device.subgroup_rows == 16 || device.subgroup_rows == 32) &&
           (device.subgroup_operations & operations) == operations && supports_compute_group(16) &&
           supports_storage_bindings(8);
}

bool Gpu::supports_global_replay() const noexcept {
    const auto& properties = impl_->context->properties;
    const auto& limits = properties.limits;
    return properties.vendorID == 0x10de && supports_attention_cache_fusion() &&
           limits.maxPerStageDescriptorStorageBuffers >= 9 && limits.maxDescriptorSetStorageBuffers >= 9;
}

bool Gpu::prepare_regular_attention_replay(bool look_up_cached) {
    constexpr auto word = sizeof(std::uint32_t);
    constexpr std::array requests{PipelineRequest{"tts_norm_cache_position.comp", 9, 2 * word},
                                  PipelineRequest{"tts_attention_position.comp", 5, word}};
    try {
        for (const auto& request : requests) {
            Impl::PipelineKey key{request.shader, request.buffers, request.push_bytes};
            if (impl_->pipelines.contains(key)) continue;
            if (!look_up_cached || impl_->regular_attention_cache_miss ||
                !impl_->context->pipeline_cache_control) return false;
            auto pipeline = Impl::make_pipeline(impl_->context->device, impl_->shader_dir, request.shader,
                                                request.buffers, request.push_bytes, true, true);
            if (!pipeline) {
                impl_->regular_attention_cache_miss = true;
                return false;
            }
            impl_->pipelines.emplace(std::move(key), std::move(pipeline));
        }
        return true;
    } catch (const GpuResourceUnavailable&) {
    } catch (const GpuAllocationLimit&) {
    } catch (const std::bad_alloc&) {
    }
    return false;
}

bool Gpu::supports_packed_matrix_tiles() const noexcept {
    const auto& properties = impl_->context->properties;
    constexpr auto shared_bytes = 2 * 32 * 33 * sizeof(float);
    return properties.vendorID == 0x10de && hardware_gpu(properties.deviceType) &&
           impl_->context->subgroup_rows == 4 && supports_compute_group(8, 8) &&
           properties.limits.maxComputeSharedMemorySize >= shared_bytes;
}

bool Gpu::supports_coop_mat_f16() const noexcept {
    const auto& context = *impl_->context;
    return context.coop_mat_f16 && supports_compute_group(128) &&
           context.properties.limits.maxComputeSharedMemorySize >= 16384;
}

std::string_view Gpu::prefill_projection_shader(const Tensor& weights, std::uint32_t batch) const noexcept {
    if (weights.shape.size() != 2 || batch < tiled_batch_min ||
        (weights.dtype != DType::F16 && weights.dtype != DType::I8) ||
        !weights.shape[0] || !weights.shape[1] || weights.shape[0] % 32 || weights.shape[1] % 32 ||
        !supports_packed_matrix_tiles()) return {};
    const LinearPush shape{weights.shape[0], weights.shape[1], weights.dtype == DType::I8 ? 2u : 0u, batch};
    const auto selected = impl_->packed_matrix_tile(*this, shape);
    return selected.shader.empty() ? Impl::packed_matrix_shader(shape.format) : selected.shader;
}

std::string_view Gpu::prepare_prefill_attention_shader() {
    constexpr std::string_view portable = "tts_attention.comp";
    if (!supports_packed_matrix_tiles()) return portable;
    constexpr std::string_view fixed = "tts_attention_prefill_nvidia.comp";
    try {
        impl_->pipeline(fixed, 4, sizeof(std::uint32_t));
        return fixed;
    } catch (const GpuResourceUnavailable&) {
        return portable;
    } catch (const std::bad_alloc&) {
        return portable;
    }
}

bool Gpu::supports_audio_sampling_shuffle(bool cache_scores) const noexcept {
    const auto& context = *impl_->context;
    constexpr auto operations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    const auto score_storage = 1024 * sizeof(std::uint32_t) + (cache_scores ? 1024 * sizeof(float) : 0);
    const auto shared_bytes = score_storage + (128 + 4 + 7) * sizeof(std::uint32_t);
    return context.subgroup_rows == 4 && (context.subgroup_operations & operations) == operations &&
           supports_compute_group(128) && supports_storage_bindings(7) &&
           context.properties.limits.maxComputeSharedMemorySize >= shared_bytes;
}

std::size_t Gpu::max_storage_bytes() const {
    return impl_->context->properties.limits.maxStorageBufferRange & ~std::uint32_t{3};
}

std::size_t Gpu::max_allocation_bytes() const noexcept {
    VkPhysicalDeviceMaintenance3Properties limits{};
    limits.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &limits;
    vkGetPhysicalDeviceProperties2(impl_->context->physical, &properties);
    return static_cast<std::size_t>(std::min<VkDeviceSize>(limits.maxMemoryAllocationSize,
                                                         std::numeric_limits<std::size_t>::max()));
}

std::size_t Gpu::device_local_headroom() const {
    const auto& context = *impl_->context;
    const auto heap = impl_->storage_heap;
    if (!context.memory_budget || heap >= context.memory.memoryHeapCount ||
        !(context.memory.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) {
        return 0;
    }
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 memory{};
    memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    memory.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(context.physical, &memory);
    if (budget.heapUsage[heap] >= budget.heapBudget[heap]) {
        return 0;
    }
    const auto available = budget.heapBudget[heap] - budget.heapUsage[heap];
    return static_cast<std::size_t>(std::min<VkDeviceSize>(available, std::numeric_limits<std::size_t>::max()));
}

GpuBuffer Gpu::allocate(std::size_t bytes, bool host_visible) {
    return allocate_buffer(bytes, host_visible, false);
}

std::vector<GpuBuffer> Gpu::try_allocate_storage_group(std::size_t bytes, std::size_t count) {
    constexpr VkDeviceSize limit = maximum_storage_group_bytes;
    if (!bytes || count < 2 || bytes > limit / count) return {};
    auto& ctx = *impl_->context;
    const auto device = ctx.device;
    std::vector<GpuBuffer> buffers;
    std::vector<VkBindBufferMemoryInfo> bindings;
    try {
        auto block = std::make_shared<SharedBufferMemory>();
        block->context = impl_->context;
        buffers.reserve(count);
        bindings.reserve(count);
        std::uint32_t types = UINT32_MAX;
        VkDeviceSize size = 0;
        for (std::size_t i = 0; i < count; ++i) {
            auto buffer = std::make_shared<GpuBuffer::Impl>();
            buffer->context = impl_->context;
            buffer->size = bytes;
            buffer->padded_size = packed_bytes(bytes);
            buffer->shared_memory = block;
            buffer->buffer = make_storage_buffer(device, buffer->padded_size);
            const auto requirements = storage_requirements(device, buffer->buffer);
            const auto& r = requirements.memory;
            // Separate allocations never need padding between buffers. Only group
            // them if their native sizes fit each successive binding exactly.
            if (requirements.requires_dedicated || requirements.prefers_dedicated || !r.alignment ||
                size % r.alignment || r.size > limit - size) return {};
            const auto offset = size;
            size += r.size;
            types &= r.memoryTypeBits;
            VkBindBufferMemoryInfo binding{};
            binding.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
            binding.buffer = buffer->buffer;
            binding.memoryOffset = offset;
            bindings.push_back(binding);
            buffers.emplace_back(GpuBuffer(std::move(buffer)));
        }
        std::uint32_t type = 0;
        for (; type < ctx.memory.memoryTypeCount; ++type) {
            auto flags = ctx.memory.memoryTypes[type].propertyFlags;
            if ((types & (1u << type)) && (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                !(flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT |
                           VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT))) break;
        }
        if (type == ctx.memory.memoryTypeCount || size > max_allocation_bytes()) return {};
        VkMemoryAllocateInfo allocation{};
        allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocation.memoryTypeIndex = type;
        allocation.allocationSize = size;
        VkDeviceMemory owned = VK_NULL_HANDLE;
        const auto status = vkAllocateMemory(device, &allocation, nullptr, &owned);
        if (status == VK_ERROR_TOO_MANY_OBJECTS) return {};
        check(status, "Allocate grouped Vulkan storage");
        block->memory = owned;
        for (auto& binding : bindings) binding.memory = owned;
        check(vkBindBufferMemory2(device, static_cast<std::uint32_t>(bindings.size()), bindings.data()),
              "Bind grouped Vulkan storage");
        for (auto& buffer : buffers) {
            buffer.impl_->memory = owned;
            buffer.impl_->flags = ctx.memory.memoryTypes[type].propertyFlags;
        }
        impl_->storage_heap = ctx.memory.memoryTypes[type].heapIndex;
    } catch (const GpuResourceUnavailable&) {
        return {};
    } catch (const std::bad_alloc&) {
        return {};
    }
    return buffers;
}

GpuBuffer Gpu::grow_storage(const GpuBuffer& previous, std::size_t copy_bytes, std::size_t new_bytes) {
    if (!previous || previous.impl_->context != impl_->context || !copy_bytes || copy_bytes % 4 ||
        copy_bytes > previous.size() || new_bytes <= previous.size() || new_bytes > max_storage_bytes()) {
        throw std::invalid_argument("Invalid Vulkan buffer growth");
    }
    auto result = allocate(new_bytes);
    begin();
    try {
        impl_->barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferCopy copy{0, 0, copy_bytes};
        vkCmdCopyBuffer(impl_->active().command, previous.impl_->buffer, result.impl_->buffer, 1, &copy);
        impl_->barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        submit();
    } catch (...) {
        cancel();
        throw;
    }
    return result;
}

GpuBuffer Gpu::allocate_mapped_scratch(std::size_t bytes) {
    if (auto buffer = try_allocate_device_mapped_scratch(bytes)) {
        return buffer;
    }
    return allocate(bytes, true);
}

GpuBuffer Gpu::try_allocate_device_mapped_scratch(std::size_t bytes) {
    if (impl_->context->properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
        bytes <= mapped_scratch_limit) {
        try {
            return allocate_buffer(bytes, true, true);
        } catch (const GpuOutOfMemory&) {
            // The caller can use a different allocation or execution path.
        }
    }
    return {};
}

GpuBuffer Gpu::allocate_buffer(std::size_t bytes, bool host_visible, bool prefer_device_local) {
    auto result = std::make_shared<GpuBuffer::Impl>();
    result->context = impl_->context;
    result->size = bytes;
    result->padded_size = packed_bytes(bytes);
    const auto device = result->context->device;
    result->buffer = make_storage_buffer(device, result->padded_size);
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, result->buffer, &requirements);
    if (prefer_device_local && requirements.size > mapped_scratch_limit -
            result->context->mapped_scratch_used.load(std::memory_order_relaxed)) {
        return {};
    }
    const auto& memory = result->context->memory;
    int best_score = -1;
    std::uint32_t type_index = 0;
    for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        if ((requirements.memoryTypeBits & (1u << i)) == 0) {
            continue;
        }
        const auto flags = memory.memoryTypes[i].propertyFlags;
        const bool visible = (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        if (host_visible && !visible) {
            continue;
        }
        const bool local = (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        const bool coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        const bool cached = (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
        if (prefer_device_local &&
            (!local || !coherent || memory.memoryHeaps[memory.memoryTypes[i].heapIndex].size < mapped_heap_minimum)) {
            continue;
        }
        const int score = host_visible ? (coherent ? 4 : 0) + (cached ? 2 : 0) + (local ? 1 : 0)
                                       : (local ? 4 : 0) + (local && !visible ? 1 : 0);
        if (score > best_score) {
            result->flags = flags;
            type_index = i;
            best_score = score;
        }
    }
    if (best_score < 0) {
        if (prefer_device_local) {
            return {};
        }
        throw std::runtime_error("No compatible Vulkan buffer memory type");
    }
    VkMemoryAllocateInfo memory_info{};
    memory_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memory_info.allocationSize = requirements.size;
    memory_info.memoryTypeIndex = type_index;
    VkDeviceMemory allocation = VK_NULL_HANDLE;
    auto allocation_status = vkAllocateMemory(device, &memory_info, nullptr, &allocation);
    if (memory_exhausted(allocation_status) && (impl_->transformer_state || impl_->transformer_audio_embeddings)) {
        impl_->transformer_state.reset();
        impl_->transformer_audio_embeddings.reset();
        allocation_status = vkAllocateMemory(device, &memory_info, nullptr, &allocation);
    }
    if (allocation_status == VK_ERROR_TOO_MANY_OBJECTS) {
        throw GpuAllocationLimit("Vulkan buffer memory allocation limit reached");
    }
    check(allocation_status, "Allocate Vulkan buffer memory");
    result->memory = allocation;
    check(vkBindBufferMemory(device, result->buffer, result->memory, 0), "Bind Vulkan buffer memory");
    if (result->flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        void* mapping = nullptr;
        const auto status = vkMapMemory(device, result->memory, 0, VK_WHOLE_SIZE, 0, &mapping);
        if (prefer_device_local && status == VK_ERROR_MEMORY_MAP_FAILED) {
            return {};
        }
        check(status, "Map Vulkan buffer memory");
        result->mapped = mapping;
    }
    if (prefer_device_local) {
        result->mapped_scratch_size = requirements.size;
        result->context->mapped_scratch_used.fetch_add(requirements.size, std::memory_order_relaxed);
    }
    if (!host_visible) {
        impl_->storage_heap = memory.memoryTypes[type_index].heapIndex;
    }
    return GpuBuffer(std::move(result));
}

void Gpu::write(const GpuBuffer& buffer, std::span<const std::byte> bytes, std::size_t offset) {
    if (impl_->recording) {
        throw std::logic_error("Vulkan host writes are only allowed outside a recording");
    }
    if (!buffer.impl_ || buffer.impl_->context != impl_->context || !buffer.impl_->mapped ||
        offset > buffer.size() || bytes.size() > buffer.size() - offset) {
        throw std::invalid_argument("Invalid Vulkan host write buffer or range");
    }
    if (!bytes.empty()) {
        std::memcpy(static_cast<std::byte*>(buffer.impl_->mapped) + offset, bytes.data(), bytes.size());
        buffer.impl_->flush(false);
    }
}

void Gpu::read(const GpuBuffer& buffer, std::span<std::byte> bytes, std::size_t offset) {
    if (impl_->recording) {
        throw std::logic_error("Submit the Vulkan recording before host readback");
    }
    if (!buffer.impl_ || buffer.impl_->context != impl_->context || !buffer.impl_->mapped ||
        offset > buffer.size() || bytes.size() > buffer.size() - offset) {
        throw std::invalid_argument("Invalid Vulkan host read buffer or range");
    }
    if (!bytes.empty()) {
        buffer.impl_->flush(true);
        std::memcpy(bytes.data(), static_cast<const std::byte*>(buffer.impl_->mapped) + offset, bytes.size());
    }
}

GpuBuffer Gpu::upload(std::span<const std::byte> bytes) {
    return upload_buffer(bytes, nullptr);
}

GpuBuffer Gpu::upload_buffer(std::span<const std::byte> bytes, const Tensor* source) {
    if (impl_->recording) {
        throw std::logic_error("Finish the Vulkan recording before uploading resident weights");
    }
    auto result = allocate(bytes.size());
    if (result.impl_->mapped) {
        if (source && !source->read_only_mapping.empty() && is_cpu() && bytes.size() >= 4u * 1024u * 1024u) {
            auto* destination = static_cast<std::byte*>(result.impl_->mapped);
            std::size_t released = 0;
            for (std::size_t offset = 0; offset < bytes.size();) {
                const auto count = std::min(staging_capacity, bytes.size() - offset);
                copy_upload_payload(destination + offset, bytes.data() + offset, count);
                offset += count;
                // Copy workers have joined, so only the destination still
                // needs these bytes. Preserve an incomplete boundary page.
                released += source->discard_copied_pages(bytes.subspan(released, offset - released));
            }
            result.impl_->flush(false);
            return result;
        }
        write(result, bytes);
        if (source) source->discard_copied_pages(bytes);
        return result;
    }
    if (impl_->batching_uploads) {
        const Tensor* incremental = nullptr;
#ifdef __linux__
        if (bytes.size() > staging_capacity) incremental = source;
#endif
        impl_->stage_upload(*this, result, bytes, incremental);
        if (source && !incremental) source->discard_copied_pages(bytes);
        return result;
    }
    const auto chunk_bytes = std::min(staging_capacity, packed_bytes(bytes.size()));
    impl_->ensure_scratch(*this, impl_->staging, chunk_bytes);
    for (std::size_t offset = 0; offset < bytes.size(); offset += chunk_bytes) {
        const auto slice = bytes.subspan(offset, std::min(chunk_bytes, bytes.size() - offset));
        write(impl_->staging, slice);
        submit_staging_copy(result, offset, packed_bytes(slice.size()));
    }
    if (source) source->discard_copied_pages(bytes);
    return result;
}

void Gpu::submit_staging_copy(const GpuBuffer& destination, std::size_t offset, std::size_t bytes) {
    begin();
    try {
        const VkBufferCopy copy{0, offset, bytes};
        vkCmdCopyBuffer(impl_->active().command, impl_->staging.impl_->buffer, destination.impl_->buffer, 1, &copy);
        impl_->barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        submit();
    } catch (...) {
        cancel();
        throw;
    }
}

GpuBuffer Gpu::upload_generated(std::size_t bytes, const std::function<void(std::span<std::byte>)>& fill) {
    if (impl_->recording || impl_->batching_uploads) throw std::logic_error("Generated upload requires an idle encoder");
    if (!bytes || bytes % 4 || bytes > staging_capacity) throw std::invalid_argument("Invalid generated upload size");
    auto result = allocate(bytes);
    if (!result.impl_->mapped) impl_->ensure_scratch(*this, impl_->staging, bytes);
    const auto& target = result.impl_->mapped ? result : impl_->staging;
    fill({static_cast<std::byte*>(target.impl_->mapped), bytes});
    target.impl_->flush(false);
    if (!result.impl_->mapped) submit_staging_copy(result, 0, bytes);
    return result;
}

void Gpu::upload_batch(const std::function<void()>& load) {
    if (impl_->recording || impl_->batching_uploads) {
        throw std::logic_error("A Vulkan upload batch requires an idle command encoder");
    }
    impl_->batching_uploads = true;
    try {
        load();
        if (impl_->recording) {
            throw std::logic_error("Finish the active Vulkan command before ending the upload batch");
        }
        impl_->flush_uploads(*this);
    } catch (...) {
        cancel();
        const auto completion = impl_->complete_copy();
        impl_->alternate_staging = {};
        impl_->staged.clear();
        impl_->staged_bytes = 0;
        for (const auto& key : impl_->batch_entries) {
            impl_->cached.erase(key);
        }
        impl_->batch_entries.clear();
        impl_->batching_uploads = false;
        check(completion, "Wait for interrupted Vulkan model upload", FailurePhase::AfterSubmit);
        throw;
    }
    impl_->batch_entries.clear();
    impl_->alternate_staging = {};
    impl_->batching_uploads = false;
}

bool Gpu::upload_batch_existing_staging(const std::function<void()>& load) {
    constexpr std::size_t minimum_slab = 512 * 1024;
    if (impl_->recording || impl_->batching_uploads || impl_->staging.size() < minimum_slab) return false;
    const auto capacity = std::exchange(impl_->batch_staging_capacity,
                                        std::min(staging_capacity, impl_->staging.size()) & ~std::size_t{3});
    const auto overlap = std::exchange(impl_->batch_may_overlap, false);
    const auto restore = [&] {
        impl_->batch_staging_capacity = capacity;
        impl_->batch_may_overlap = overlap;
    };
    try {
        upload_batch(load);
    } catch (...) {
        restore();
        throw;
    }
    restore();
    return true;
}

GpuBuffer Gpu::resident(const Tensor& tensor) { return impl_->cached_upload(*this, tensor.data); }
void Gpu::clear_resident() {
    impl_->transformer_state.reset();
    impl_->transformer_audio_embeddings.reset();
    impl_->cached.clear();
    std::erase_if(impl_->imported_windows, [](const auto& entry) { return entry.second.expired(); });
}

bool Gpu::retain_resident(std::span<const std::byte> source, std::size_t required_headroom) {
    impl_->transformer_state.reset();
    if (required_headroom) {
        impl_->transformer_audio_embeddings.reset();
    }
    auto& cached = impl_->cached;
    const auto base = reinterpret_cast<std::uintptr_t>(source.data());
    std::erase_if(cached, [&](const auto& entry) {
        const auto& [address, size, imported] = entry.first;
        return address < base || address - base > source.size() || size > source.size() - (address - base);
    });
    if (required_headroom) {
        auto available = device_local_headroom();
        while (available < required_headroom && !cached.empty()) {
            if (!available) {
                cached.clear();
                break;
            }
            // Descriptors can share storage. Recheck the reported budget after each group of releases.
            auto deficit = required_headroom - available;
            while (deficit && !cached.empty()) {
                deficit -= std::min(deficit, cached.begin()->second.size());
                cached.erase(cached.begin());
            }
            available = device_local_headroom();
        }
    }
    std::erase_if(impl_->imported_windows, [](const auto& entry) { return entry.second.expired(); });
    return !cached.empty();
}

std::shared_ptr<Gpu::TransformerLocalState>& Gpu::retained_transformer_state() noexcept {
    return impl_->transformer_state;
}

std::shared_ptr<Gpu::TransformerAudioEmbeddings>& Gpu::retained_audio_embeddings() noexcept {
    return impl_->transformer_audio_embeddings;
}

std::uint32_t Gpu::vector_projection_rows(const Tensor& weights) const {
    const auto shape = matrix_shape(weights);
    const auto& context = *impl_->context;
    const auto range = max_storage_bytes();
    if (shape.cols > range / sizeof(float)) return 0;
    const auto grid_rows = std::uint64_t{context.properties.limits.maxComputeWorkGroupCount[0]} * context.subgroup_rows;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>({
        shape.rows, grid_rows, range / shape.row_bytes, range / sizeof(float)}));
}

bool Gpu::prepare_cached_pipelines(std::span<const PipelineRequest> shaders) {
    if (impl_->recording || impl_->batching_uploads) {
        throw std::logic_error("Vulkan pipeline preflight requires an idle command encoder");
    }
    for (const auto& request : shaders) {
        if (!impl_->supports_pipeline_request(request)) return false;
        Impl::PipelineKey key{request.shader, request.buffers, request.push_bytes};
        if (impl_->pipelines.contains(key)) continue;
        // Audio attention needs the dimensions of its first real dispatch.
        if (request.shader == Impl::audio_attention_shader || !impl_->context->pipeline_cache_control) return false;
        auto pipeline = Impl::make_pipeline(impl_->context->device, impl_->shader_dir, request.shader,
                                            request.buffers, request.push_bytes, true);
        if (!pipeline) return false;
        impl_->pipelines.emplace(std::move(key), std::move(pipeline));
    }
    return true;
}

void Gpu::start_pipeline_prewarm(std::span<const PipelineRequest> shaders) {
    start_pipeline_prewarm(shaders, PipelinePrewarmUse::VocoderFrontend);
}

void Gpu::start_pipeline_prewarm(std::span<const PipelineRequest> shaders, PipelinePrewarmUse use) {
    auto& attempted = use == PipelinePrewarmUse::CodecProjection ? impl_->codec_projection_prewarm_attempted
                                                               : impl_->pipeline_prewarm_attempted;
    if (attempted || impl_->pipeline_prewarm || !hardware_gpu(impl_->context->properties.deviceType) ||
        shaders.empty() || shaders.size() > 2 || std::ranges::all_of(shaders, [](const PipelineRequest& request) {
            return request.shader == Impl::audio_attention_shader;
        }) || !host_has_prewarm_headroom() ||
        std::thread::hardware_concurrency() < 4) return;
    if (impl_->recording || impl_->batching_uploads) {
        throw std::logic_error("Vulkan pipeline prewarm requires an idle command encoder");
    }
    attempted = true;
    try {
        std::vector<Impl::PipelineKey> pending;
        for (const auto& request : shaders) {
            if (request.shader == Impl::audio_attention_shader) continue;
            if (!impl_->supports_pipeline_request(request)) return;
            Impl::PipelineKey key{request.shader, request.buffers, request.push_bytes};
            if (!impl_->pipelines.contains(key) && std::ranges::find(pending, key) == pending.end()) {
                pending.push_back(std::move(key));
            }
        }
        if (pending.empty()) return;
        auto result = std::make_unique<Impl::PipelinePrewarm>();
        result->use = use;
        result->compiler = std::jthread([context = impl_->context, dir = impl_->shader_dir, state = result.get(),
                                        pending = std::move(pending)](std::stop_token stop) {
            try {
                for (const auto& key : pending) {
                    if (stop.stop_requested()) break;
                    const auto& [shader, buffers, push] = key;
                    auto pipeline = Impl::make_pipeline(context->device, dir, shader, buffers, push);
                    state->ready.emplace(key, std::move(pipeline));
                }
            } catch (const GpuResourceUnavailable&) {
            } catch (const GpuAllocationLimit&) {
            } catch (const std::bad_alloc&) {
            } catch (...) {
                state->fatal_error = std::current_exception();
            }
            state->complete.store(true, std::memory_order_release);
        });
        impl_->pipeline_prewarm = std::move(result);
    } catch (const std::system_error&) {
    } catch (const std::bad_alloc&) {
    }
}

bool Gpu::poll_pipeline_prewarm() {
    if (!impl_->pipeline_prewarm) return true;
    const bool ready = impl_->pipeline_prewarm->complete.load(std::memory_order_acquire);
    if (ready) finish_pipeline_prewarm();
    return ready;
}

void Gpu::finish_pipeline_prewarm() {
    auto pending = std::move(impl_->pipeline_prewarm);
    if (!pending) return;
    pending->compiler.join();
    impl_->pipelines.merge(pending->ready);
    if (pending->fatal_error) std::rethrow_exception(pending->fatal_error);
}

void Gpu::finish_pipeline_prewarm(PipelinePrewarmUse use) {
    if (impl_->pipeline_prewarm && impl_->pipeline_prewarm->use == use) finish_pipeline_prewarm();
}

void Gpu::prepare_projection(const Tensor& weights) {
    const auto shape = matrix_shape(weights);
    if (packed_bytes(weights.data.size()) > max_storage_bytes()) {
        throw std::length_error("Vulkan projection needs more than one device storage range");
    }
    impl_->cached_upload(*this, weights.data, &weights);
    if (shape.format == 2) {
        impl_->cached_upload(*this, std::as_bytes(weights.scales), &weights);
    }
}

bool Gpu::can_prewarm_pipelines() const noexcept {
    return supports_packed_matrix_tiles() && impl_->cached.empty() && std::thread::hardware_concurrency() >= 4;
}

void Gpu::prepare_projections(std::span<const Tensor* const> weights, std::span<const PipelineRequest> shaders) {
    if (impl_->recording || impl_->batching_uploads) {
        throw std::logic_error("A Vulkan upload batch requires an idle command encoder");
    }
    if (std::ranges::find(weights, nullptr) != weights.end()) {
        throw std::invalid_argument("Null Vulkan projection weight");
    }
    const auto stage = [&] {
        upload_batch([&] {
            for (const auto* weight : weights) prepare_projection(*weight);
        });
    };
    constexpr std::size_t max_shaders = 8;
    if (weights.empty() || shaders.empty() || shaders.size() > max_shaders || !can_prewarm_pipelines()) {
        stage();
        return;
    }

    std::vector<Impl::PipelineKey> pending;
    Impl::PipelineMap completed;
    std::jthread compiler;
    try {
        constexpr std::size_t reserve = 128u * 1024u * 1024u;
        constexpr std::size_t allocation_margin = 64u * 1024u;
        auto available = device_local_headroom();
        const auto fits = [&](std::size_t bytes) {
            if (!bytes) return true;
            if (bytes > available || allocation_margin > available - bytes) return false;
            available -= bytes + allocation_margin;
            return true;
        };
        if (available >= reserve) {
            available -= reserve;
            const bool staged_weights_fit = std::ranges::all_of(weights, [&](const auto* weight) {
                return fits(weight->data.size()) && fits(weight->scales.size_bytes());
            });
            if (staged_weights_fit && host_has_prewarm_headroom()) {
                const auto& limits = impl_->context->properties.limits;
                for (const auto& shader : shaders) {
                    if (shader.shader == Impl::audio_attention_shader) continue;
                    if (shader.buffers == 0 || shader.buffers > max_bindings ||
                        shader.buffers > limits.maxPerStageDescriptorStorageBuffers ||
                        shader.buffers > limits.maxDescriptorSetStorageBuffers ||
                        shader.push_bytes % 4 || shader.push_bytes > limits.maxPushConstantsSize) {
                        continue;
                    }
                    Impl::PipelineKey key{shader.shader, shader.buffers, shader.push_bytes};
                    if (!impl_->pipelines.contains(key) && std::ranges::find(pending, key) == pending.end()) {
                        if (shader.additional_upload_headroom) {
                            if (available < shader.additional_upload_headroom) continue;
                            try {
                                if (prepare_cached_pipelines(std::span(&shader, 1))) continue;
                            } catch (const GpuResourceUnavailable&) {
                                continue;
                            } catch (const GpuAllocationLimit&) {
                                continue;
                            } catch (const std::bad_alloc&) {
                                continue;
                            }
                        }
                        pending.push_back(std::move(key));
                    }
                }
            }
        }
        if (!pending.empty()) {
            // The compiler only uses immutable device information and its private map.
            compiler = std::jthread([context = impl_->context, dir = impl_->shader_dir, &pending, &completed](
                                        std::stop_token stop) {
                for (const auto& key : pending) {
                    if (stop.stop_requested()) break;
                    try {
                        const auto& [shader, buffers, bytes] = key;
                        auto pipeline = Impl::make_pipeline(context->device, dir, shader, buffers, bytes);
                        completed.emplace(key, std::move(pipeline));
                    } catch (...) {
                        // Normal dispatch builds any missing pipeline on demand.
                        break;
                    }
                }
            });
        }
    } catch (const std::system_error&) {
    } catch (const std::bad_alloc&) {
    }
    stage();
    if (compiler.joinable()) compiler.join();
    impl_->pipelines.merge(completed);
}

bool Gpu::supports_cpu_gated_projection() const noexcept {
    const auto& context = *impl_->context;
    // The software shader has been checked against the four- and eight-lane reductions.
    return context.llvmpipe && (context.subgroup_rows == 16 || context.subgroup_rows == 32) &&
           supports_compute_group(128) && supports_storage_bindings(6);
}

bool Gpu::try_record_gated_projection(const Tensor& gate, const Tensor& up,
                                      const GpuBuffer& input, const GpuBuffer& output) {
    const auto& context = *impl_->context;
    const auto& properties = context.properties;
    const auto& limits = properties.limits;
    const bool software = supports_cpu_gated_projection();
    const bool nvidia = properties.vendorID == 0x10de && hardware_gpu(properties.deviceType) &&
                        context.subgroup_rows == 4 && supports_compute_group(128) &&
                        limits.maxPerStageDescriptorStorageBuffers >= 6 && limits.maxDescriptorSetStorageBuffers >= 6;
    if ((!software && !nvidia) || gate.dtype != up.dtype ||
        (gate.dtype != DType::F16 && gate.dtype != DType::I8) ||
        gate.shape != up.shape || !input.impl_ || !output.impl_ || input.impl_ == output.impl_) {
        return false;
    }
    const auto shape = matrix_shape(gate);
    const bool fp16 = shape.format == 0;
    const auto rows_per_group = software ? context.subgroup_rows * 2u : 4u;
    // The additional shapes have bitwise software-Vulkan coverage on x86-64.
#if defined(__x86_64__) || defined(_M_X64)
    const bool compact = software && ((shape.rows == 2048 && (shape.cols == 1536 || shape.cols == 2048)) ||
                                     (shape.rows == 6144 && shape.cols == 2048));
#else
    constexpr bool compact = false;
#endif
    if ((software && !compact && (shape.rows != 8960 || shape.cols != 1536)) ||
        (compact && input.impl_->memory == output.impl_->memory) ||
        shape.cols % (fp16 ? 256 : 512) != 0 || div_up(shape.rows, rows_per_group) > limits.maxComputeWorkGroupCount[0]) {
        return false;
    }
    if (compact && !fp16) {
        const auto finite = [](float value) { return (std::bit_cast<std::uint32_t>(value) & 0x7f800000u) != 0x7f800000u; };
        if (!std::ranges::all_of(gate.scales, finite) || !std::ranges::all_of(up.scales, finite)) return false;
    }
    const auto a = impl_->prepared_projection(gate, input, output, 1);
    const auto b = impl_->prepared_projection(up, input, output, 1);
    const auto destination = output.impl_->memory;
    if (destination == a.weights.impl_->memory || destination == b.weights.impl_->memory ||
        destination == a.scales.impl_->memory || destination == b.scales.impl_->memory) {
        return false;
    }
    const std::array buffers{a.weights, b.weights, input, output, a.scales, b.scales};
    const std::array push{shape.rows, shape.cols};
    const auto groups = div_up(shape.rows, rows_per_group);
    if (!software) {
        dispatch(fp16 ? "tts_gated_nvidia_f16.comp" : "tts_gated_nvidia_i8.comp",
                 buffers, std::as_bytes(std::span(push)), groups);
        return true;
    }
    try {
        // Reserve the capture ownership before allocating a descriptor set so
        // a host allocation failure can leave the recording ready for fallback.
        auto& retained = impl_->active().retained;
        const auto needed = retained.size() + buffers.size();
        if (needed > retained.capacity()) {
            retained.reserve(std::max(needed, retained.capacity() * 2));
        }
        if (compact) {
            const bool wide = shape.cols == 2048;
            if (!fp16 && (wide ? impl_->cpu_gate_2048_missing : impl_->cpu_gate_four_missing)) return false;
            const auto shader = fp16 ? std::string_view("tts_gated_cpu_f16.comp") :
                                      (wide ? Impl::cpu_gate_2048_shader : Impl::cpu_gate_four_shader);
            const auto rows = (fp16 ? 2u : 4u) * context.subgroup_rows;
            dispatch_compute(shader, buffers, std::as_bytes(std::span(push)), div_up(shape.rows, rows), 1, 1, true,
                             DescriptorAllocation::Optional);
            return true;
        }
        if (!fp16 && !impl_->cpu_gate_four_missing) {
            try {
                dispatch_compute(Impl::cpu_gate_four_shader, buffers, std::as_bytes(std::span(push)),
                                 div_up(shape.rows, context.subgroup_rows * 4u), 1, 1, true,
                                 DescriptorAllocation::Optional);
                return true;
            } catch (const GpuResourceUnavailable&) {
            } catch (const std::bad_alloc&) {
            }
        }
        dispatch(fp16 ? "tts_gated_cpu_f16.comp" : "tts_gated_cpu_i8.comp",
                 buffers, std::as_bytes(std::span(push)), groups);
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

std::uint32_t Gpu::linear_residual_mode(const Tensor& weights) const noexcept {
    if (weights.shape.size() != 2 || !weights.shape[0] || !weights.shape[1] ||
        !supports_compute_group(128) || !supports_storage_bindings(4)) return 0;
    const auto format = weights.dtype == DType::F16 ? 0u : weights.dtype == DType::I8 ? 2u : 1u;
    const auto* shader = impl_->nvidia_vector_shader({weights.shape[0], weights.shape[1], format, 1});
    return shader ? shader->mode : 0;
}

std::uint32_t Gpu::cached_linear_residual_modes() const noexcept {
    std::uint32_t modes = 0;
    for (const auto& pipeline : impl_->pipelines) {
        const auto& [shader, bindings, push_bytes] = pipeline.first;
        if (bindings != 4 || push_bytes != sizeof(LinearPush)) continue;
        for (const auto& entry : Impl::nvidia_vector_shaders) {
            if (shader == entry.residual) modes |= entry.mode;
        }
    }
    return modes;
}

bool Gpu::try_record_linear_residual(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& residual,
                                    std::uint32_t modes) {
    if (!supports_compute_group(128) || !supports_storage_bindings(4) ||
        !input.impl_ || !residual.impl_ || input.impl_->context != impl_->context ||
        residual.impl_->context != impl_->context || input.impl_->memory == residual.impl_->memory) return false;
    const auto shape = matrix_shape(weights);
    const LinearPush push{shape.rows, shape.cols, shape.format, 1};
    const auto* shader = impl_->nvidia_vector_shader(push);
    const auto groups = shader ? div_up(shape.rows, shader->rows_per_group) : 0u;
    if (!shader || !(modes & shader->mode) || groups > impl_->context->properties.limits.maxComputeWorkGroupCount[0] ||
        input.size() < std::size_t{shape.cols} * sizeof(float) || residual.size() < std::size_t{shape.rows} * sizeof(float) ||
        input.impl_->padded_size > max_storage_bytes() || residual.impl_->padded_size > max_storage_bytes()) return false;
    const auto prepared = impl_->prepared_projection(weights, input, residual, 1);
    const auto destination = residual.impl_->memory;
    if (destination == prepared.weights.impl_->memory || destination == prepared.scales.impl_->memory ||
        prepared.weights.impl_->padded_size > max_storage_bytes() ||
        prepared.scales.impl_->padded_size > max_storage_bytes()) return false;
    const std::array buffers{prepared.weights, input, residual, prepared.scales};
    try {
        auto& commands = impl_->active();
        const auto needed = commands.retained.size() + buffers.size();
        if (needed > commands.storage_descriptor_limit || impl_->dispatches >= commands.dispatch_limit) return false;
        if (needed > commands.retained.capacity()) {
            commands.retained.reserve(std::min<std::size_t>(commands.storage_descriptor_limit,
                std::max(needed, commands.retained.capacity() * 2)));
        }
        dispatch_compute(shader->residual, buffers, std::as_bytes(std::span(&push, 1)), groups, 1, 1,
                         true, DescriptorAllocation::Optional);
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const GpuAllocationLimit&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::try_record_linear_round(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& output) {
    if (!supports_compute_group(128) || !supports_storage_bindings(4) ||
        !input.impl_ || !output.impl_ || input.impl_->context != impl_->context ||
        output.impl_->context != impl_->context || input.impl_->memory == output.impl_->memory) return false;
    const auto shape = matrix_shape(weights);
    const LinearPush push{shape.rows, shape.cols, shape.format, 1};
    const auto* shader = impl_->nvidia_vector_shader(push);
    const auto groups = shader ? div_up(shape.rows, shader->rows_per_group) : 0u;
    if (!shader || groups > impl_->context->properties.limits.maxComputeWorkGroupCount[0] ||
        input.size() < std::size_t{shape.cols} * sizeof(float) || output.size() < std::size_t{shape.rows} * sizeof(float) ||
        input.impl_->padded_size > max_storage_bytes() || output.impl_->padded_size > max_storage_bytes()) return false;
    const auto prepared = impl_->prepared_projection(weights, input, output, 1);
    const auto destination = output.impl_->memory;
    if (destination == prepared.weights.impl_->memory || destination == prepared.scales.impl_->memory ||
        prepared.weights.impl_->padded_size > max_storage_bytes() ||
        prepared.scales.impl_->padded_size > max_storage_bytes()) return false;
    const std::array buffers{prepared.weights, input, output, prepared.scales};
    try {
        auto& commands = impl_->active();
        const auto needed = commands.retained.size() + buffers.size();
        if (needed > commands.storage_descriptor_limit || impl_->dispatches >= commands.dispatch_limit) return false;
        if (needed > commands.retained.capacity()) {
            commands.retained.reserve(std::min<std::size_t>(commands.storage_descriptor_limit,
                std::max(needed, commands.retained.capacity() * 2)));
        }
        dispatch_compute(shader->round, buffers, std::as_bytes(std::span(&push, 1)), groups, 1, 1,
                         true, DescriptorAllocation::Optional);
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const GpuAllocationLimit&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::try_record_norm_qkv(const GpuBuffer& input, const GpuBuffer& norm_weight,
                              const Tensor& q, const Tensor& k, const Tensor& v,
                              const GpuBuffer& out_q, const GpuBuffer& out_k, const GpuBuffer& out_v) {
    const auto& ctx = *impl_->context;
    const auto& limits = ctx.properties.limits;
    const bool fp16 = q.dtype == DType::F16;
    const bool i8 = q.dtype == DType::I8;
    const std::uint32_t binding_count = fp16 ? 8u : 11u;
    constexpr std::size_t shared_bytes = (2112u + 8u) * sizeof(float);
    if (!impl_->recording || (!fp16 && !i8) || k.dtype != q.dtype || v.dtype != q.dtype ||
        !supports_packed_matrix_tiles() || !supports_compute_group(256) ||
        !supports_storage_bindings(binding_count) || limits.maxComputeSharedMemorySize < shared_bytes ||
        !input.impl_ || !norm_weight.impl_ || !out_q.impl_ || !out_k.impl_ || !out_v.impl_) return false;
    const auto sq = matrix_shape(q);
    const auto sk = matrix_shape(k);
    const auto sv = matrix_shape(v);
    const auto cols = sq.cols;
    if (sk.cols != cols || sv.cols != cols || cols > 2048 || cols % (fp16 ? 256u : 512u) != 0) return false;
    const auto total_rows = sq.rows + sk.rows + sv.rows;
    const auto groups = div_up(total_rows, 8u);
    if (groups > limits.maxComputeWorkGroupCount[0] ||
        input.size() < std::size_t{cols} * sizeof(float) ||
        norm_weight.size() < std::size_t{cols} * sizeof(float)) return false;
    const auto pq = impl_->prepared_projection(q, input, out_q, 1);
    const auto pk = impl_->prepared_projection(k, input, out_k, 1);
    const auto pv = impl_->prepared_projection(v, input, out_v, 1);
    const auto mem_q = out_q.impl_->memory, mem_k = out_k.impl_->memory, mem_v = out_v.impl_->memory;
    if (mem_q == mem_k || mem_q == mem_v || mem_k == mem_v) return false;
    for (const auto& out_mem : {mem_q, mem_k, mem_v}) {
        if (out_mem == input.impl_->memory || out_mem == norm_weight.impl_->memory ||
            out_mem == pq.weights.impl_->memory || out_mem == pk.weights.impl_->memory || out_mem == pv.weights.impl_->memory ||
            (i8 && (out_mem == pq.scales.impl_->memory || out_mem == pk.scales.impl_->memory || out_mem == pv.scales.impl_->memory))) {
            return false;
        }
    }
    try {
        auto& commands = impl_->active();
        const auto needed = commands.retained.size() + binding_count;
        if (needed > commands.storage_descriptor_limit || impl_->dispatches >= commands.dispatch_limit) return false;
        if (needed > commands.retained.capacity()) {
            commands.retained.reserve(std::min<std::size_t>(commands.storage_descriptor_limit,
                std::max(needed, commands.retained.capacity() * 2)));
        }
        const std::array push{sq.rows, sk.rows, sv.rows, cols};
        if (fp16) {
            const std::array buffers{input, norm_weight, pq.weights, pk.weights, pv.weights, out_q, out_k, out_v};
            dispatch_compute("tts_norm_qkv_nvidia_f16.comp", buffers, std::as_bytes(std::span(push)),
                             groups, 1, 1, true, DescriptorAllocation::Optional);
        } else {
            const std::array buffers{input, norm_weight, pq.weights, pk.weights, pv.weights, out_q, out_k, out_v,
                                     pq.scales, pk.scales, pv.scales};
            dispatch_compute("tts_norm_qkv_nvidia_i8.comp", buffers, std::as_bytes(std::span(push)),
                             groups, 1, 1, true, DescriptorAllocation::Optional);
        }
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const GpuAllocationLimit&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::try_record_norm_qkv_b2(const GpuBuffer& input, const GpuBuffer& norm_weight,
                                 const Tensor& q, const Tensor& k, const Tensor& v,
                                 const GpuBuffer& out_q, const GpuBuffer& out_k, const GpuBuffer& out_v) {
    const auto& limits = impl_->context->properties.limits;
    const bool fp16 = q.dtype == DType::F16;
    const bool i8 = q.dtype == DType::I8;
    const std::uint32_t binding_count = fp16 ? 8u : 11u;
    constexpr std::size_t shared_bytes = (1056u * 2u + 16u) * sizeof(float);
    if (!impl_->recording || (!fp16 && !i8) || k.dtype != q.dtype || v.dtype != q.dtype ||
        !supports_packed_matrix_tiles() || !supports_compute_group(256) ||
        !supports_storage_bindings(binding_count) || limits.maxComputeSharedMemorySize < shared_bytes ||
        !input.impl_ || !norm_weight.impl_ || !out_q.impl_ || !out_k.impl_ || !out_v.impl_) return false;
    const auto sq = matrix_shape(q);
    const auto sk = matrix_shape(k);
    const auto sv = matrix_shape(v);
    const auto cols = sq.cols;
    if (sk.cols != cols || sv.cols != cols || cols > 1024 || cols % (fp16 ? 256u : 512u) != 0) return false;
    const auto groups = div_up(sq.rows + sk.rows + sv.rows, 8u);
    if (groups > limits.maxComputeWorkGroupCount[0] ||
        input.size() < std::size_t{2u * cols} * sizeof(float) ||
        norm_weight.size() < std::size_t{cols} * sizeof(float)) return false;
    const auto pq = impl_->prepared_projection(q, input, out_q, 2);
    const auto pk = impl_->prepared_projection(k, input, out_k, 2);
    const auto pv = impl_->prepared_projection(v, input, out_v, 2);
    try {
        auto& commands = impl_->active();
        const auto needed = commands.retained.size() + binding_count;
        if (needed > commands.storage_descriptor_limit || impl_->dispatches >= commands.dispatch_limit) return false;
        const std::array push{sq.rows, sk.rows, sv.rows, cols};
        if (fp16) {
            const std::array buffers{input, norm_weight, pq.weights, pk.weights, pv.weights, out_q, out_k, out_v};
            dispatch_compute("tts_norm_qkv_b2_nvidia_f16.comp", buffers, std::as_bytes(std::span(push)),
                             groups, 1, 1, true, DescriptorAllocation::Optional);
        } else {
            const std::array buffers{input, norm_weight, pq.weights, pk.weights, pv.weights, out_q, out_k, out_v,
                                     pq.scales, pk.scales, pv.scales};
            dispatch_compute("tts_norm_qkv_b2_nvidia_i8.comp", buffers, std::as_bytes(std::span(push)),
                             groups, 1, 1, true, DescriptorAllocation::Optional);
        }
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const GpuAllocationLimit&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::try_record_linear_residual_b2(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& residual) {
    const bool fp16 = weights.dtype == DType::F16;
    const bool i8 = weights.dtype == DType::I8;
    if (!impl_->recording || (!fp16 && !i8) || !supports_packed_matrix_tiles() ||
        !supports_compute_group(128) || !supports_storage_bindings(4) ||
        !input.impl_ || !residual.impl_ || input.impl_->memory == residual.impl_->memory) return false;
    const auto shape = matrix_shape(weights);
    if (shape.cols % (fp16 ? 256u : 512u) != 0) return false;
    const auto groups = div_up(shape.rows, 4u);
    if (groups > impl_->context->properties.limits.maxComputeWorkGroupCount[0] ||
        input.size() < std::size_t{2u * shape.cols} * sizeof(float) ||
        residual.size() < std::size_t{2u * shape.rows} * sizeof(float)) return false;
    const auto prepared = impl_->prepared_projection(weights, input, residual, 2);
    const std::array buffers{prepared.weights, input, residual, prepared.scales};
    const LinearPush push{shape.rows, shape.cols, shape.format, 2};
    try {
        auto& commands = impl_->active();
        const auto needed = commands.retained.size() + buffers.size();
        if (needed > commands.storage_descriptor_limit || impl_->dispatches >= commands.dispatch_limit) return false;
        dispatch_compute(fp16 ? "linear_nvidia_b2_f16_residual.comp" : "linear_nvidia_b2_i8_residual.comp",
                         buffers, std::as_bytes(std::span(&push, 1)), groups, 1, 1,
                         true, DescriptorAllocation::Optional);
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const GpuAllocationLimit&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::try_record_norm_gated_b2(const Tensor& gate, const Tensor& up,
                                   const GpuBuffer& input, const GpuBuffer& norm_weight, const GpuBuffer& output) {
    const auto& limits = impl_->context->properties.limits;
    const bool fp16 = gate.dtype == DType::F16;
    const bool i8 = gate.dtype == DType::I8;
    constexpr std::size_t shared_bytes = (1056u * 2u + 16u) * sizeof(float);
    if (!impl_->recording || (!fp16 && !i8) || up.dtype != gate.dtype || gate.shape != up.shape ||
        !supports_packed_matrix_tiles() || !supports_compute_group(256) || !supports_storage_bindings(7) ||
        limits.maxComputeSharedMemorySize < shared_bytes ||
        !input.impl_ || !norm_weight.impl_ || !output.impl_ ||
        input.impl_->memory == output.impl_->memory) return false;
    const auto shape = matrix_shape(gate);
    if (shape.cols > 1024 || shape.cols % (fp16 ? 256u : 512u) != 0) return false;
    const auto groups = div_up(shape.rows, 8u);
    if (groups > limits.maxComputeWorkGroupCount[0] ||
        input.size() < std::size_t{2u * shape.cols} * sizeof(float) ||
        norm_weight.size() < std::size_t{shape.cols} * sizeof(float) ||
        output.size() < std::size_t{2u * shape.rows} * sizeof(float)) return false;
    const auto a = impl_->prepared_projection(gate, input, output, 2);
    const auto b = impl_->prepared_projection(up, input, output, 2);
    const std::array buffers{a.weights, b.weights, input, norm_weight, output, a.scales, b.scales};
    const std::array push{shape.rows, shape.cols};
    try {
        auto& commands = impl_->active();
        const auto needed = commands.retained.size() + buffers.size();
        if (needed > commands.storage_descriptor_limit || impl_->dispatches >= commands.dispatch_limit) return false;
        dispatch_compute(fp16 ? "tts_norm_gated_b2_nvidia_f16.comp" : "tts_norm_gated_b2_nvidia_i8.comp",
                         buffers, std::as_bytes(std::span(push)), groups, 1, 1,
                         true, DescriptorAllocation::Optional);
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const GpuAllocationLimit&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::try_record_adaln_norm_qkv(const GpuBuffer& input, const GpuBuffer& adaln_norm, const GpuBuffer& coeffs,
                                    const GpuBuffer& input_norm, const Tensor& q, const Tensor& k, const Tensor& v,
                                    const GpuBuffer& out_x, const GpuBuffer& out_q, const GpuBuffer& out_k, const GpuBuffer& out_v) {
    const auto& ctx = *impl_->context;
    const auto& limits = ctx.properties.limits;
    const bool fp16 = q.dtype == DType::F16;
    const bool i8 = q.dtype == DType::I8;
    const std::uint32_t binding_count = fp16 ? 11u : 14u;
    constexpr std::size_t shared_bytes = (2112u + 8u) * sizeof(float);
    if (!impl_->recording || (!fp16 && !i8) || k.dtype != q.dtype || v.dtype != q.dtype ||
        !supports_packed_matrix_tiles() || !supports_compute_group(256) ||
        !supports_storage_bindings(binding_count) || limits.maxComputeSharedMemorySize < shared_bytes ||
        !input.impl_ || !adaln_norm.impl_ || !coeffs.impl_ || !input_norm.impl_ ||
        !out_x.impl_ || !out_q.impl_ || !out_k.impl_ || !out_v.impl_) return false;
    const auto sq = matrix_shape(q);
    const auto sk = matrix_shape(k);
    const auto sv = matrix_shape(v);
    const auto cols = sq.cols;
    if (sk.cols != cols || sv.cols != cols || cols > 2048 || cols % (fp16 ? 256u : 512u) != 0) return false;
    const auto total_rows = sq.rows + sk.rows + sv.rows;
    const auto groups = div_up(total_rows, 8u);
    if (groups > limits.maxComputeWorkGroupCount[0] ||
        input.size() < std::size_t{cols} * sizeof(float) ||
        out_x.size() < std::size_t{cols} * sizeof(float) ||
        adaln_norm.size() < std::size_t{cols} * sizeof(float) ||
        coeffs.size() < std::size_t{2u * cols} * sizeof(float) ||
        input_norm.size() < std::size_t{cols} * sizeof(float)) return false;
    const auto pq = impl_->prepared_projection(q, input, out_q, 1);
    const auto pk = impl_->prepared_projection(k, input, out_k, 1);
    const auto pv = impl_->prepared_projection(v, input, out_v, 1);
    const std::array outs{out_x.impl_->memory, out_q.impl_->memory, out_k.impl_->memory, out_v.impl_->memory};
    for (std::size_t i = 0; i < outs.size(); ++i) {
        for (std::size_t j = i + 1; j < outs.size(); ++j) {
            if (outs[i] == outs[j]) return false;
        }
        if (outs[i] == input.impl_->memory || outs[i] == adaln_norm.impl_->memory ||
            outs[i] == coeffs.impl_->memory || outs[i] == input_norm.impl_->memory ||
            outs[i] == pq.weights.impl_->memory || outs[i] == pk.weights.impl_->memory || outs[i] == pv.weights.impl_->memory ||
            (i8 && (outs[i] == pq.scales.impl_->memory || outs[i] == pk.scales.impl_->memory || outs[i] == pv.scales.impl_->memory))) {
            return false;
        }
    }
    try {
        auto& commands = impl_->active();
        const auto needed = commands.retained.size() + binding_count;
        if (needed > commands.storage_descriptor_limit || impl_->dispatches >= commands.dispatch_limit) return false;
        if (needed > commands.retained.capacity()) {
            commands.retained.reserve(std::min<std::size_t>(commands.storage_descriptor_limit,
                std::max(needed, commands.retained.capacity() * 2)));
        }
        const std::array push{sq.rows, sk.rows, sv.rows, cols};
        if (fp16) {
            const std::array buffers{input, adaln_norm, coeffs, input_norm, pq.weights, pk.weights, pv.weights,
                                     out_x, out_q, out_k, out_v};
            dispatch_compute("tts_adaln_norm_qkv_nvidia_f16.comp", buffers, std::as_bytes(std::span(push)),
                             groups, 1, 1, true, DescriptorAllocation::Optional);
        } else {
            const std::array buffers{input, adaln_norm, coeffs, input_norm, pq.weights, pk.weights, pv.weights,
                                     out_x, out_q, out_k, out_v, pq.scales, pk.scales, pv.scales};
            dispatch_compute("tts_adaln_norm_qkv_nvidia_i8.comp", buffers, std::as_bytes(std::span(push)),
                             groups, 1, 1, true, DescriptorAllocation::Optional);
        }
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const GpuAllocationLimit&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::try_record_norm_gated(const Tensor& gate, const Tensor& up,
                                const GpuBuffer& input, const GpuBuffer& norm_weight, const GpuBuffer& output) {
    const auto& limits = impl_->context->properties.limits;
    const bool fp16 = gate.dtype == DType::F16;
    const bool i8 = gate.dtype == DType::I8;
    constexpr std::size_t shared_bytes = (2112u + 8u) * sizeof(float);
    if (!impl_->recording || (!fp16 && !i8) || up.dtype != gate.dtype || gate.shape != up.shape ||
        !supports_packed_matrix_tiles() || !supports_compute_group(256) || !supports_storage_bindings(7) ||
        limits.maxComputeSharedMemorySize < shared_bytes ||
        !input.impl_ || !norm_weight.impl_ || !output.impl_ ||
        input.impl_->memory == output.impl_->memory || norm_weight.impl_->memory == output.impl_->memory) return false;
    const auto shape = matrix_shape(gate);
    if (shape.cols > 2048 || shape.cols % (fp16 ? 256u : 512u) != 0) return false;
    const auto groups = div_up(shape.rows, 8u);
    if (groups > limits.maxComputeWorkGroupCount[0] ||
        norm_weight.size() < std::size_t{shape.cols} * sizeof(float)) return false;
    const auto a = impl_->prepared_projection(gate, input, output, 1);
    const auto b = impl_->prepared_projection(up, input, output, 1);
    const auto dest = output.impl_->memory;
    if (dest == a.weights.impl_->memory || dest == b.weights.impl_->memory ||
        dest == a.scales.impl_->memory || dest == b.scales.impl_->memory) return false;
    const std::array buffers{a.weights, b.weights, input, norm_weight, output, a.scales, b.scales};
    const std::array push{shape.rows, shape.cols};
    try {
        auto& commands = impl_->active();
        const auto needed = commands.retained.size() + buffers.size();
        if (needed > commands.storage_descriptor_limit || impl_->dispatches >= commands.dispatch_limit) return false;
        if (needed > commands.retained.capacity()) {
            commands.retained.reserve(std::min<std::size_t>(commands.storage_descriptor_limit,
                std::max(needed, commands.retained.capacity() * 2)));
        }
        dispatch_compute(fp16 ? "tts_norm_gated_nvidia_f16.comp" : "tts_norm_gated_nvidia_i8.comp",
                         buffers, std::as_bytes(std::span(push)), groups, 1, 1, true, DescriptorAllocation::Optional);
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const GpuAllocationLimit&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::try_record_norm_linear(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& norm_weight,
                                 const GpuBuffer& output, bool round_input, bool half_variance) {
    const auto& limits = impl_->context->properties.limits;
    const bool fp16 = weights.dtype == DType::F16;
    const bool i8 = weights.dtype == DType::I8;
    constexpr std::size_t shared_bytes = (2112u + 8u) * sizeof(float);
    if (!impl_->recording || (!fp16 && !i8) || !supports_packed_matrix_tiles() ||
        !supports_compute_group(256) || !supports_storage_bindings(5) ||
        limits.maxComputeSharedMemorySize < shared_bytes ||
        !input.impl_ || !norm_weight.impl_ || !output.impl_ ||
        input.impl_->memory == output.impl_->memory || norm_weight.impl_->memory == output.impl_->memory) return false;
    const auto shape = matrix_shape(weights);
    if (shape.cols > 2048 || shape.cols % (fp16 ? 256u : 512u) != 0) return false;
    const auto groups = div_up(shape.rows, 8u);
    if (groups > limits.maxComputeWorkGroupCount[0] ||
        norm_weight.size() < std::size_t{shape.cols} * sizeof(float)) return false;
    const auto prepared = impl_->prepared_projection(weights, input, output, 1);
    const auto dest = output.impl_->memory;
    if (dest == prepared.weights.impl_->memory || dest == prepared.scales.impl_->memory) return false;
    const std::array buffers{prepared.weights, input, norm_weight, output, prepared.scales};
    const std::array push{shape.rows, shape.cols, std::uint32_t(round_input), std::uint32_t(half_variance)};
    try {
        auto& commands = impl_->active();
        const auto needed = commands.retained.size() + buffers.size();
        if (needed > commands.storage_descriptor_limit || impl_->dispatches >= commands.dispatch_limit) return false;
        if (needed > commands.retained.capacity()) {
            commands.retained.reserve(std::min<std::size_t>(commands.storage_descriptor_limit,
                std::max(needed, commands.retained.capacity() * 2)));
        }
        dispatch_compute(fp16 ? "tts_norm_linear_nvidia_f16.comp" : "tts_norm_linear_nvidia_i8.comp",
                         buffers, std::as_bytes(std::span(push)), groups, 1, 1, true, DescriptorAllocation::Optional);
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const GpuAllocationLimit&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::try_record_adaln(const GpuBuffer& x, const GpuBuffer& norm_weight, const GpuBuffer& coeffs,
                           std::uint32_t width, std::uint32_t batch) {
    const auto& limits = impl_->context->properties.limits;
    if (!impl_->recording || !batch || !width || !supports_packed_matrix_tiles() ||
        !supports_compute_group(128) || !supports_storage_bindings(3) ||
        batch > limits.maxComputeWorkGroupCount[0] ||
        !x.impl_ || !norm_weight.impl_ || !coeffs.impl_ ||
        x.impl_->memory == norm_weight.impl_->memory || x.impl_->memory == coeffs.impl_->memory) return false;
    const std::array buffers{x, norm_weight, coeffs};
    const std::array push{width};
    try {
        auto& commands = impl_->active();
        const auto needed = commands.retained.size() + buffers.size();
        if (needed > commands.storage_descriptor_limit || impl_->dispatches >= commands.dispatch_limit) return false;
        if (needed > commands.retained.capacity()) {
            commands.retained.reserve(std::min<std::size_t>(commands.storage_descriptor_limit,
                std::max(needed, commands.retained.capacity() * 2)));
        }
        dispatch_compute("tts_adaln_nvidia.comp", buffers, std::as_bytes(std::span(push)),
                         batch, 1, 1, true, DescriptorAllocation::Optional);
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const GpuAllocationLimit&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::try_record_cpu_norm_cache(std::span<const GpuBuffer, 8> bindings, std::uint32_t batch,
                                   std::uint32_t start, bool rope) {
    constexpr std::uint32_t group_size = 16;
    constexpr std::uint32_t query_heads = 16, kv_heads = 8, head_width = 128;
    if (!impl_->recording || !supports_cpu_norm_cache() || batch == 0 || batch > 32) return false;

    const auto& device = *impl_->context;
    const auto& limits = device.properties.limits;
    const auto subgroup_size = 128 / device.subgroup_rows;
    const auto groups = div_up(query_heads + kv_heads, group_size / subgroup_size);
    if (groups > limits.maxComputeWorkGroupCount[0] || batch > limits.maxComputeWorkGroupCount[1]) return false;

    const auto positions = std::uint64_t{start} + batch;
    const auto cache_bytes = positions * kv_heads * head_width * sizeof(std::uint16_t);
    const auto q_bytes = std::uint64_t{batch} * query_heads * head_width * sizeof(float);
    const auto kv_bytes = q_bytes / (query_heads / kv_heads);
    const auto rope_bytes = rope ? positions * head_width * sizeof(float) : 4;
    const auto weights_bytes = std::uint64_t{head_width * sizeof(float)};
    const std::array minimum{q_bytes, kv_bytes, kv_bytes, weights_bytes, weights_bytes, cache_bytes, cache_bytes, rope_bytes};
    const auto limit = max_storage_bytes();
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        const auto& buffer = bindings[i];
        if (!buffer.impl_ || buffer.impl_->context != impl_->context || buffer.size() < minimum[i] ||
            buffer.impl_->padded_size > limit) return false;
    }
    for (const auto destination : {0u, 5u, 6u}) {
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            if (destination != i && bindings[destination].impl_->memory == bindings[i].impl_->memory) return false;
        }
    }

    auto& commands = impl_->active();
    // Leave the original normalization and cache dispatches room to recover.
    const auto needed = commands.retained.size() + 12;
    if (needed > commands.storage_descriptor_limit || commands.dispatch_limit - impl_->dispatches < 3) return false;
    try {
        if (needed > commands.retained.capacity()) {
            commands.retained.reserve(std::min<std::size_t>(commands.storage_descriptor_limit,
                std::max(needed, commands.retained.capacity() * 2)));
        }
        const std::array push{start, std::uint32_t(rope)};
        dispatch_compute("tts_norm_cache_cpu.comp", bindings, std::as_bytes(std::span(push)), groups, batch, 1,
                         true, DescriptorAllocation::Optional);
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::supports_cpu_attention() const noexcept {
    constexpr auto features = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    const auto& context = *impl_->context;
    return context.llvmpipe && (context.subgroup_rows == 16 || context.subgroup_rows == 32) &&
           (context.subgroup_operations & features) == features && supports_compute_group(8) &&
           supports_storage_bindings(4) && context.properties.limits.maxPushConstantsSize >= sizeof(std::uint32_t);
}

bool Gpu::try_record_cpu_attention(const GpuBuffer& query, const GpuBuffer& keys, const GpuBuffer& values,
                                  const GpuBuffer& output, std::uint32_t start, std::uint32_t batch) {
    constexpr auto group_size = 8u;
    constexpr auto heads = 16u, head_width = 128u;
    const auto& context = *impl_->context;
    constexpr auto max_prefill_batch = 32u;
    const bool prefill = batch > 1;
    const auto visible = std::uint64_t{start} + batch;
    if (!impl_->recording || !supports_cpu_attention() || batch == 0 || batch > max_prefill_batch ||
        visible > cpu_attention_max_visible || (prefill && !impl_->batched_attention_flag) ||
        (!prefill && visible < cpu_attention_min_visible)) return false;

    const auto groups = heads * (128 / context.subgroup_rows) / group_size;
    const auto x = prefill ? batch : groups;
    const auto y = prefill ? groups : 1u;
    const auto& limits = context.properties.limits;
    if (x > limits.maxComputeWorkGroupCount[0] || y > limits.maxComputeWorkGroupCount[1] ||
        limits.maxComputeWorkGroupCount[2] == 0) return false;
    const auto cache_bytes = visible * heads * head_width / 2 * sizeof(std::uint16_t);
    const auto query_bytes = std::uint64_t{batch} * heads * head_width * sizeof(float);
    const std::array buffers{query, keys, values, output, impl_->batched_attention_flag};
    const auto bindings = std::span(buffers).first(prefill ? 5 : 4);
    const std::array minimum{query_bytes, cache_bytes, cache_bytes, query_bytes, std::uint64_t{sizeof(std::uint32_t)}};
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        const auto& buffer = bindings[i];
        if (!buffer.impl_ || buffer.impl_->context != impl_->context || buffer.size() < minimum[i] ||
            buffer.impl_->padded_size > max_storage_bytes()) return false;
    }
    for (unsigned i = 0; i < 3; ++i) {
        if (output.impl_->memory == bindings[i].impl_->memory) return false;
    }
    auto& commands = impl_->active();
    const auto needed = commands.retained.size() + bindings.size();
    if (needed > commands.storage_descriptor_limit || impl_->dispatches >= commands.dispatch_limit) return false;
    try {
        if (needed > commands.retained.capacity()) {
            commands.retained.reserve(std::min<std::size_t>(commands.storage_descriptor_limit,
                std::max(needed, commands.retained.capacity() * 2)));
        }
        dispatch_compute(prefill ? "tts_attention_prefill_cpu.comp" : "tts_attention_cpu.comp",
                         bindings, std::as_bytes(std::span(&start, 1)), x, y, 1, true, DescriptorAllocation::Optional);
        if (prefill) impl_->batched_attention_ready = true;
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::try_record_local_attention(std::span<const GpuBuffer, 8> bindings, std::uint32_t channel) {
    constexpr std::uint32_t heads = 16;
    constexpr std::uint32_t head_size = 128;
    constexpr std::size_t query_bytes = heads * head_size * sizeof(float);
    constexpr std::size_t kv_bytes = query_bytes / 2;
    constexpr std::size_t norm_bytes = head_size * sizeof(float);
    if (!impl_->recording || channel > 32 || !supports_local_attention()) return false;
    const auto cache_bytes = (std::size_t{channel} + 1) * kv_bytes / 2;
    const std::array minimum{query_bytes, kv_bytes, kv_bytes, norm_bytes, norm_bytes, cache_bytes, cache_bytes, query_bytes};
    const auto limit = max_storage_bytes();
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        const auto& buffer = bindings[i];
        if (!buffer.impl_ || buffer.impl_->context != impl_->context || buffer.size() < minimum[i] ||
            buffer.impl_->padded_size > limit) return false;
    }
    for (const auto destination : {0u, 5u, 6u, 7u}) {
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            if (destination != i && bindings[destination].impl_->memory == bindings[i].impl_->memory) return false;
        }
    }

    auto& commands = impl_->active();
    const auto needed = commands.retained.size() + 12;
    if (needed > commands.storage_descriptor_limit || commands.dispatch_limit - impl_->dispatches < 2) return false;
    try {
        if (needed > commands.retained.capacity()) {
            commands.retained.reserve(std::min<std::size_t>(commands.storage_descriptor_limit,
                std::max(needed, commands.retained.capacity() * 2)));
        }
        const std::array push{channel};
        dispatch_compute("tts_local_norm_attention.comp", bindings, std::as_bytes(std::span(push)), heads, 1, 1,
                         true, DescriptorAllocation::Optional);
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::try_record_split_attention(const GpuBuffer& query, const GpuBuffer& keys, const GpuBuffer& values,
                                     const GpuBuffer& scratch, const GpuBuffer& output, std::uint32_t visible,
                                     const GpuBuffer* position) {
    constexpr auto heads = 16u;
    constexpr auto head_size = 128u;
    constexpr auto splits = head_size / 32;
    const auto& properties = impl_->context->properties;
    const auto& limits = properties.limits;
    const auto key_groups = div_up(visible, 16);
    if (visible < split_attention_min_visible || properties.vendorID != 0x10de || !hardware_gpu(properties.deviceType) ||
        !supports_compute_group(128) || limits.maxComputeSharedMemorySize < 2 * head_size * sizeof(float) ||
        limits.maxPerStageDescriptorStorageBuffers < (position ? 4u : 3u) ||
        limits.maxDescriptorSetStorageBuffers < (position ? 4u : 3u) ||
        heads > limits.maxComputeWorkGroupCount[0] ||
        std::max(key_groups, splits) > limits.maxComputeWorkGroupCount[1]) {
        return false;
    }
    if (!impl_->recording) throw std::logic_error("Begin a Vulkan command recording before dispatch");
    auto& commands = impl_->active();
    // Reserve for the score pass and a four-binding portable dispatch if the
    // second allocation fails before submission.
    // The position-driven variant cancels the whole capture on failure.
    const auto reserve = commands.retained.size() + (position ? 8 : 7);
    if (commands.dispatch_limit - impl_->dispatches < 2 || reserve > commands.storage_descriptor_limit) return false;

    constexpr auto query_bytes = heads * head_size * sizeof(float);
    const auto cache_bytes = std::size_t{visible} * (heads / 2) * head_size * sizeof(std::uint16_t);
    const auto score_bytes = std::size_t{visible} * heads * sizeof(float);
    const auto fits = [&](const GpuBuffer& buffer, std::size_t size) {
        return buffer.impl_ && buffer.impl_->context == impl_->context && buffer.size() >= size &&
               buffer.impl_->padded_size <= max_storage_bytes();
    };
    if (!fits(query, query_bytes) || !fits(keys, cache_bytes) || !fits(values, cache_bytes) ||
        !fits(scratch, score_bytes) || !fits(output, query_bytes) || scratch.impl_ == output.impl_ ||
        scratch.impl_ == query.impl_ || scratch.impl_ == keys.impl_ || scratch.impl_ == values.impl_ ||
        output.impl_ == query.impl_ || output.impl_ == keys.impl_ || output.impl_ == values.impl_ ||
        (position && (!fits(*position, query_bytes + sizeof(std::uint32_t)) ||
                      position->impl_ == scratch.impl_ || position->impl_ == output.impl_))) {
        return false;
    }
    const auto push = std::as_bytes(std::span(&visible, 1));
    try {
        if (reserve > commands.retained.capacity()) {
            commands.retained.reserve(std::min<std::size_t>(commands.storage_descriptor_limit,
                std::max(reserve, commands.retained.capacity() * 2)));
        }
        if (position) {
            constexpr std::string_view scores = "tts_attention_scores_position.comp";
            constexpr std::string_view apply = "tts_attention_apply32_position.comp";
            if (!impl_->fixed_attention_pipelines_ready) {
                impl_->pipeline(scores, 4, 0, 0, 0, true);
                impl_->pipeline(apply, 4, 0, 0, 0, true);
                impl_->fixed_attention_pipelines_ready = true;
            }
            dispatch(scores, std::array{query, keys, scratch, *position}, {}, heads, key_groups);
            dispatch(apply, std::array{scratch, values, output, *position}, {}, heads, splits);
            return true;
        }
        // Prepare both pipelines before adding work to the caller's recording.
        if (!impl_->split_attention_pipelines_ready) {
            impl_->pipeline("tts_attention_scores.comp", 3, push.size());
            impl_->pipeline("tts_attention_apply32.comp", 3, push.size());
            impl_->split_attention_pipelines_ready = true;
        }
        dispatch("tts_attention_scores.comp", std::array{query, keys, scratch}, push, heads, key_groups);
        dispatch("tts_attention_apply32.comp", std::array{scratch, values, output}, push, heads, splits);
    } catch (const GpuResourceUnavailable&) {
        // If the second dispatch could not be appended, the first can only
        // write scratch. The portable attention dispatch does not read it.
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool Gpu::supports_fixed_attention_replay() const {
    if (!supports_global_replay() || !supports_packed_matrix_tiles()) return false;
    for (const auto name : {"tts_attention_scores_position.comp.spv", "tts_attention_apply32_position.comp.spv"}) {
        std::error_code error;
        if (!std::filesystem::is_regular_file(impl_->shader_dir / name, error)) return false;
    }
    return true;
}

bool Gpu::fixed_attention_replay_ready() const noexcept {
    return impl_->fixed_attention_pipelines_ready;
}

Gpu::CpuPrefillScope::CpuPrefillScope(Gpu& gpu, std::size_t positions, bool guard_attention) : gpu_(gpu) {
    // A short prompt can reuse a compiled pipeline. A longer one can recoup its first compilation.
    constexpr std::size_t minimum_cold_positions = 128;
    GpuBuffer flag;
    if (guard_attention && !gpu.impl_->recording && gpu.supports_cpu_attention() && gpu.supports_storage_bindings(5) &&
        (gpu.impl_->batched_attention_ready || positions >= minimum_cold_positions)) {
        try {
            constexpr std::uint32_t clear = 0;
            flag = gpu.allocate(sizeof(clear), true);
            gpu.write(flag, std::as_bytes(std::span(&clear, 1)));
        } catch (const GpuResourceUnavailable&) {
            flag = {};
        } catch (const GpuAllocationLimit&) {
            flag = {};
        } catch (const std::bad_alloc&) {
            flag = {};
        }
    }
    previous_attention_flag_ = std::exchange(gpu.impl_->batched_attention_flag, std::move(flag));
    if (!gpu.impl_->context->llvmpipe || positions < tiled_batch_min ||
        gpu.impl_->prefill_team || !cpu_prefill::available()) return;
    const auto count = cpu_prefill::workers();
    if (count < 2) return;
    try {
        gpu.impl_->prefill_team = std::make_unique<cpu_prefill::WorkerTeam>(count);
        owns_team_ = true;
    } catch (const std::bad_alloc&) {
    } catch (const std::system_error&) {
    }
}

Gpu::CpuPrefillScope::~CpuPrefillScope() {
    gpu_.impl_->batched_attention_flag = std::move(previous_attention_flag_);
    if (owns_team_) gpu_.impl_->prefill_team.reset();
}

bool Gpu::CpuPrefillScope::retry_batched_attention() {
    auto& flag = gpu_.impl_->batched_attention_flag;
    if (!flag) return false;
    std::uint32_t exceptional = 0;
    // The prefill submission already made shader writes visible to the host.
    gpu_.read(flag, std::as_writable_bytes(std::span(&exceptional, 1)));
    if (exceptional) flag = {};
    return exceptional != 0;
}

bool Gpu::try_run_cpu_prefill(std::span<const ProjectionTarget> targets, const GpuBuffer& input, std::uint32_t batch) {
    constexpr std::size_t max_targets = 3;  // Query, key and value share one input.
    const auto& context = *impl_->context;
    const bool tail = cpu_prefill::tail_batch_supported(batch);
    if ((!tail && batch < tiled_batch_min) || batch > 32 || !context.llvmpipe || !impl_->recording || impl_->capture ||
        targets.empty() || targets.size() > max_targets || !cpu_prefill::available()) {
        return false;
    }
    const auto& limits = context.properties.limits;
    const bool narrow_tail = tail && !cpu_prefill_tail::has_wide();
    if (tail && ((narrow_tail && !cpu_prefill_tail::narrow_int8_compiled) ||
        (context.subgroup_rows != 16 && context.subgroup_rows != 32) ||
        !(context.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ||
        !supports_compute_group(128) || batch > limits.maxComputeWorkGroupCount[1])) return false;
    const auto coherent = [&](const GpuBuffer& buffer) {
        return buffer.impl_ && buffer.impl_->context == impl_->context && buffer.impl_->mapped &&
               (buffer.impl_->flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    };
    if (!coherent(input)) return false;
    // When the ICD copied the weights, read its immutable resident copy. This
    // keeps source pages available for reclamation on non-importing devices.
    const auto host_bytes = [&](const GpuBuffer& buffer, std::span<const std::byte> source) {
        if (buffer.impl_->shared_memory && buffer.impl_->shared_memory->mapping_owner) return source;
        if (!coherent(buffer)) return std::span<const std::byte>{};
        return std::span(static_cast<const std::byte*>(buffer.impl_->mapped), source.size());
    };
    std::array<cpu_prefill::Matrix, max_targets> matrices{};
    std::array<std::size_t, max_targets> keys{};
    std::size_t probe_size = 0;
    unsigned columns = 0;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const auto& target = targets[i];
        const auto prepared = impl_->prepared_projection(target.weights, input, target.output, batch);
        const auto shape = prepared.shape;
        if ((shape.format != 0 && shape.format != 2) || (narrow_tail && shape.format != 2) || !coherent(target.output) ||
            !global_prefill_shape(shape) || (columns && shape.cols != columns) ||
            (tail && shape.rows / context.subgroup_rows > limits.maxComputeWorkGroupCount[0]) ||
            target.output.impl_ == input.impl_) return false;
        for (std::size_t j = 0; j < i; ++j) {
            if (targets[j].output.impl_ == target.output.impl_) return false;
        }
        const auto values = host_bytes(prepared.weights, target.weights.data);
        if (values.empty()) return false;
        std::span<const float> scales;
        if (shape.format == 2) {
            const auto bytes = host_bytes(prepared.scales, std::as_bytes(target.weights.scales));
            if (bytes.empty()) return false;
            scales = {reinterpret_cast<const float*>(bytes.data()), shape.rows};
            if (!cpu_prefill::safe_inputs(scales)) return false;
        }
        // Reject aliases before the first submission. A publicly obtained resident
        // buffer can refer to the same allocation as a projection weight.
        for (const auto& other : targets) {
            if (!other.output.impl_) return false;
            const auto memory = other.output.impl_->memory;
            if (memory == prepared.weights.impl_->memory || memory == prepared.scales.impl_->memory) return false;
        }
        matrices[i] = {values, scales, static_cast<float*>(target.output.impl_->mapped), shape.rows, shape.cols};
        keys[i] = cpu_prefill::arithmetic_slot(shape.rows, shape.cols, shape.format == 2, batch);
        matrices[i].arithmetic = impl_->prefill_arithmetic[keys[i]];
        if (matrices[i].arithmetic == cpu_prefill::Arithmetic::Unavailable) return false;
        if (matrices[i].arithmetic == cpu_prefill::Arithmetic::Unknown) {
            probe_size = std::max(probe_size, std::size_t{shape.rows} * batch);
        }
        columns = shape.cols;
    }

    const auto pitch = tail ? cpu_prefill_tail::pitch : batch <= 24 ? 24u : 32u;
    std::vector<float> transposed;
    std::vector<float> probe;
    try {
        transposed.resize(std::size_t{columns} * pitch);
        probe.resize(probe_size);
    } catch (const std::bad_alloc&) {
        return false;
    }
    // The first request for a type, geometry and batch uses the actual Vulkan
    // result to establish which FP32 arithmetic its driver implements.
    if (probe_size) record_independent_projects(targets, input, batch);
    submit();  // Fence the producer before reading the shared activation.
    const auto* source = static_cast<const float*>(input.impl_->mapped);
    const auto values = std::span(source, std::size_t{columns} * batch);
    const auto group = std::span(matrices).first(targets.size());
    const bool only_half = std::any_of(group.begin(), group.end(), [](const auto& m) {
        return m.arithmetic == cpu_prefill::Arithmetic::ExactOnly;
    });
    if (!cpu_prefill::safe_inputs(values) || (only_half && !cpu_prefill::exact_product_inputs(values))) {
        begin();
        if (!probe_size) record_independent_projects(targets, input, batch);
        return true;
    }
    for (unsigned k = 0; k < columns; ++k) {
        for (unsigned b = 0; b < batch; ++b) transposed[k * pitch + b] = source[b * columns + k];
    }
    const auto run_native = [&](std::span<const cpu_prefill::Matrix> matrices) {
        if (tail) {
            cpu_prefill_tail::project(matrices, transposed.data(), batch, 128 / context.subgroup_rows,
                                     impl_->prefill_team.get(), narrow_tail);
        } else {
            cpu_prefill::project(matrices, transposed.data(), batch, pitch, impl_->prefill_team.get());
        }
    };
    if (probe_size) {
        for (std::size_t i = 0; i < group.size(); ++i) {
            auto& mode = impl_->prefill_arithmetic[keys[i]];
            if (mode == cpu_prefill::Arithmetic::Unknown) {
                mode = cpu_prefill::qualify(group[i], batch, probe.data(), run_native);
                if (tail && mode == cpu_prefill::Arithmetic::Fused) mode = cpu_prefill::Arithmetic::Unavailable;
            }
        }
        begin();
        return true;  // The original Vulkan output is authoritative for this group.
    }
    run_native(group);
    begin();  // Host writes become available to the device at its next submission.
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const auto& matrix = group[i];
        if (!cpu_prefill::ordinary_values({matrix.output, std::size_t{matrix.rows} * batch})) {
            record_project(targets[i].weights, input, targets[i].output, batch);
        }
    }
    return true;
}

bool Gpu::supports_cpu_codec_native(std::uint32_t batch) const noexcept {
    const auto& device = *impl_->context;
    return device.llvmpipe && (device.subgroup_rows == 16 || device.subgroup_rows == 32) &&
           cpu_codec::supports_batch(batch) && cpu_prefill::available();
}

bool Gpu::try_run_cpu_codec_projection(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& output,
                                      std::uint32_t batch, std::span<float> workspace) {
    if (!impl_->recording || impl_->capture || !supports_cpu_codec_native(batch) ||
        (!impl_->prefill_team && cpu_prefill::workers() > 1) || weights.dtype != DType::F16 ||
        weights.shape.size() != 2) return false;
    const auto rows = weights.shape[0], cols = weights.shape[1];
    if (!(cols == 768 && (rows == 768 || rows == 2304 || rows == 3072)) && !(rows == 768 && cols == 3072)) return false;
    const auto coherent = [&](const GpuBuffer& buffer) {
        return buffer.impl_ && buffer.impl_->context == impl_->context && buffer.impl_->mapped &&
               (buffer.impl_->flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    };
    if (!coherent(input) || !coherent(output) || workspace.size() < std::size_t{cols} * cpu_codec::workspace_pitch ||
        input.impl_->memory == output.impl_->memory) return false;
    const auto prepared = impl_->prepared_projection(weights, input, output, batch);
    if (prepared.weights.impl_->memory == input.impl_->memory || prepared.weights.impl_->memory == output.impl_->memory) {
        return false;
    }

    // End the recording before directly reading its activation producer. The
    // packed binary16 weights belong to the decoder's immutable asset store.
    submit();
    const auto values = std::span(static_cast<const float*>(input.impl_->mapped), std::size_t{batch} * cols);
    // Finite half × half products are exact in FP32 and preserve the ordered
    // sum regardless of contraction. All other inputs use the stock shader.
    bool used = cpu_prefill::exact_product_inputs(values);
    if (used) {
        auto* result = static_cast<float*>(output.impl_->mapped);
        const cpu_prefill::Matrix matrix{weights.data, {}, result, rows, cols, cpu_prefill::Arithmetic::Separate};
        try {
            cpu_codec::project(values, batch, matrix, workspace, impl_->prefill_team.get());
        } catch (const std::bad_alloc&) {
            used = false;
        } catch (const std::system_error&) {
            used = false;
        }
    }
    begin();
    if (!used) record_project(weights, input, output, batch);
    return true;
}

bool Gpu::supports_codec_paired_projection() const noexcept {
    const auto& device = *impl_->context;
    return !impl_->codec_pair_missing && device.llvmpipe && (device.subgroup_rows == 16 || device.subgroup_rows == 32) &&
           supports_compute_group(128) && supports_storage_bindings(4);
}

bool Gpu::try_record_codec_paired_projection(const Tensor& weights, const GpuBuffer& input,
                                            const GpuBuffer& output, std::uint32_t batch, const GpuBuffer& flag) {
    if (!flag || batch < 8 || batch >= tiled_batch_min || weights.dtype != DType::F16 ||
        weights.shape.size() != 2 || !impl_->recording || !supports_codec_paired_projection()) return false;
    const auto rows = weights.shape[0], cols = weights.shape[1];
    if (!(cols == 1280 && (rows == 1280 || rows == 3840 || rows == 5120)) &&
        !(cols == 5120 && rows == 1280)) return false;
    const auto& device = *impl_->context;
    const auto& limits = device.properties.limits;
    const auto x = div_up(rows, device.subgroup_rows), y = div_up(batch, 2);
    if (x > limits.maxComputeWorkGroupCount[0] || y > limits.maxComputeWorkGroupCount[1] ||
        limits.maxComputeWorkGroupCount[2] == 0 || flag.size() != sizeof(std::uint32_t) ||
        flag.impl_->context != impl_->context || !flag.impl_->mapped || !input || !output ||
        input.impl_->context != impl_->context || output.impl_->context != impl_->context ||
        output.impl_->memory == input.impl_->memory || flag.impl_->memory == input.impl_->memory ||
        flag.impl_->memory == output.impl_->memory) return false;
    const auto prepared = impl_->prepared_projection(weights, input, output, batch);
    if (flag.impl_->memory == prepared.weights.impl_->memory || output.impl_->memory == prepared.weights.impl_->memory) {
        return false;
    }
    const auto& commands = impl_->active();
    if (commands.retained.size() + 4 > commands.storage_descriptor_limit ||
        impl_->dispatches >= commands.dispatch_limit) return false;
    try {
        const std::array bindings{prepared.weights, input, output, flag};
        dispatch_compute(Impl::codec_pair_shader, bindings, std::as_bytes(std::span(&prepared.shape, 1)),
                         x, y, 1, true, DescriptorAllocation::Optional);
    } catch (const GpuResourceUnavailable&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

void Gpu::record_project(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& output,
                         std::uint32_t batch) {
    const auto project = impl_->prepared_projection(weights, input, output, batch);
    impl_->emit_linear(*this, project.weights, project.scales, input, output, project.shape);
}

bool Gpu::try_record_coop_project(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& output,
                                  std::uint32_t batch) {
    if (!impl_->recording || !supports_coop_mat_f16() || batch < 8 ||
        (weights.dtype != DType::F16 && weights.dtype != DType::I8) ||
        !input.impl_ || !output.impl_ || input.impl_->context != impl_->context ||
        output.impl_->context != impl_->context || input.impl_->memory == output.impl_->memory) {
        return false;
    }
    const auto project = impl_->prepared_projection(weights, input, output, batch);
    const auto shape = project.shape;
    const auto& limits = impl_->context->properties.limits;
    const std::uint32_t gx = div_up(shape.rows, 64u);
    const std::uint32_t gy = div_up(batch, 64u);
    if (shape.cols % 32 != 0 || gx > limits.maxComputeWorkGroupCount[0] ||
        gy > limits.maxComputeWorkGroupCount[1] || !supports_storage_bindings(4) ||
        output.impl_->memory == project.weights.impl_->memory ||
        output.impl_->memory == project.scales.impl_->memory ||
        project.weights.impl_->padded_size > max_storage_bytes() ||
        project.scales.impl_->padded_size > max_storage_bytes() ||
        input.impl_->padded_size > max_storage_bytes() ||
        output.impl_->padded_size > max_storage_bytes()) {
        return false;
    }
    const std::array buffers{project.weights, input, output, project.scales};
    try {
        auto& commands = impl_->active();
        const auto needed = commands.retained.size() + buffers.size();
        if (needed > commands.storage_descriptor_limit || impl_->dispatches >= commands.dispatch_limit) return false;
        if (needed > commands.retained.capacity()) {
            commands.retained.reserve(std::min<std::size_t>(commands.storage_descriptor_limit,
                std::max(needed, commands.retained.capacity() * 2)));
        }
        const auto shader = shape.format == 0 ? std::string_view("matmul_coop_f16.comp")
                                              : std::string_view("matmul_coop_i8.comp");
        dispatch_compute(shader, buffers, std::as_bytes(std::span(&shape, 1)), gx, gy, 1,
                         true, DescriptorAllocation::Optional);
        return true;
    } catch (const GpuResourceUnavailable&) {
    } catch (const GpuAllocationLimit&) {
    } catch (const std::bad_alloc&) {
    }
    return false;
}

void Gpu::record_independent_projects(std::span<const ProjectionTarget> projections, const GpuBuffer& input,
                                      std::uint32_t batch) {
    if (!impl_->recording) {
        throw std::logic_error("Begin a Vulkan command recording before dispatch");
    }
    if (projections.size() > impl_->active().dispatch_limit - impl_->dispatches) {
        throw std::invalid_argument("Vulkan projection group exceeds the remaining dispatch capacity");
    }
    const auto has_buffer = [&](const GpuBuffer& buffer) {
        return buffer.impl_ && buffer.impl_->context == impl_->context && buffer.impl_->padded_size <= max_storage_bytes();
    };
    std::vector<Impl::PreparedProjection> prepared;
    prepared.reserve(projections.size());
    if (!has_buffer(input)) {
        throw std::invalid_argument("Invalid Vulkan projection group input buffer");
    }
    for (const auto& target : projections) {
        const auto project = impl_->prepared_projection(target.weights, input, target.output, batch);
        if (!has_buffer(project.weights) || !has_buffer(project.scales) || !has_buffer(project.output)) {
            throw std::invalid_argument("Invalid Vulkan projection group storage buffer");
        }
        prepared.push_back(project);
    }
    bool independent = true;
    for (std::size_t i = 0; i < prepared.size(); ++i) {
        const auto& project = prepared[i];
        const auto memory = project.output.impl_->memory;
        if (memory == input.impl_->memory || memory == project.weights.impl_->memory ||
            memory == project.scales.impl_->memory) {
            throw std::invalid_argument("A Vulkan projection output aliases a read buffer in the same dispatch");
        }
        for (std::size_t j = 0; j < prepared.size(); ++j) {
            if (i == j) continue;
            const auto& other = prepared[j];
            if (memory == other.weights.impl_->memory || memory == other.scales.impl_->memory ||
                memory == other.output.impl_->memory) {
                independent = false;
            }
        }
    }

    // The first global compute barrier covers every projection's accesses.
    // The consumer's next default barrier covers all of the group's writes.
    bool after_producer = true;
    for (const auto& project : prepared) {
        impl_->emit_linear(*this, project.weights, project.scales, input, project.output, project.shape, after_producer);
        after_producer = !independent;
    }
}

void Gpu::begin() {
    if (impl_->recording) {
        throw std::logic_error("A Vulkan command recording is already open");
    }
    impl_->flush_uploads(*this);
    impl_->begin_immediate();
}

void Gpu::begin_with_storage_write(const GpuBuffer& buffer, std::span<const std::byte> bytes) {
    if (impl_->recording || impl_->batching_uploads || !buffer.impl_ || buffer.impl_->context != impl_->context ||
        bytes.empty() || bytes.size() % 4 != 0 || bytes.size() > buffer.size() || bytes.size() > staging_capacity) {
        throw std::invalid_argument("Invalid Vulkan storage write for an immediate recording");
    }
    impl_->flush_uploads(*this);
    if (buffer.impl_->mapped) {
        write(buffer, bytes);
        impl_->begin_immediate();
        return;
    }
    impl_->ensure_scratch(*this, impl_->staging, bytes.size());
    write(impl_->staging, bytes);
    impl_->begin_immediate();
    try {
        auto& commands = impl_->active();
        commands.retained.push_back(impl_->staging);
        commands.retained.push_back(buffer);
        const VkBufferCopy copy{0, 0, bytes.size()};
        vkCmdCopyBuffer(commands.command, impl_->staging.impl_->buffer, buffer.impl_->buffer, 1, &copy);
        impl_->barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    } catch (...) {
        cancel();
        throw;
    }
}

void Gpu::begin_reusable(std::uint32_t capacity, std::uint32_t storage_descriptors) {
    begin_reusable_capture(capacity, storage_descriptors, false);
}

void Gpu::begin_optional_reusable(std::uint32_t capacity, std::uint32_t storage_descriptors) {
    begin_reusable_capture(capacity, storage_descriptors, true);
}

void Gpu::begin_reusable_capture(std::uint32_t capacity, std::uint32_t storage_descriptors, bool optional_descriptors) {
    if (impl_->recording) {
        throw std::logic_error("A Vulkan command recording is already open");
    }
    if (!capacity || capacity > max_dispatches) {
        throw std::invalid_argument("Invalid reusable Vulkan command capacity");
    }
    impl_->flush_uploads(*this);
    auto capture = std::make_unique<GpuRecording::Impl>(impl_->context);
    capture->optional_descriptors = optional_descriptors;
    capture->init(0, capacity, storage_descriptors ? storage_descriptors : capacity * max_bindings);
    capture->begin(0);
    impl_->capture = std::move(capture);
    impl_->dispatches = 0;
    impl_->recording = true;
}

void Gpu::begin_overlap_recording(GpuRecording& slot, std::uint32_t capacity, std::uint32_t descriptors) {
    if (impl_->recording || impl_->overlap_recording || impl_->batching_uploads || !impl_->staged.empty() ||
        !impl_->in_flight_uploads.empty() || !capacity || capacity > max_dispatches || !descriptors) {
        throw std::logic_error("An overlapped Vulkan recording requires a separate idle encoder");
    }
    impl_->overlap_recording = true;
    auto capture = std::move(slot.impl_);
    if (!capture) {
        capture = std::make_unique<GpuRecording::Impl>(impl_->context);
        capture->init(VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, capacity, descriptors);
    } else {
        if (capture->context != impl_->context || capture->dispatch_limit != capacity ||
            capture->storage_descriptor_limit != descriptors) {
            throw std::logic_error("Invalid Vulkan pool for overlapped reuse");
        }
        const auto device = impl_->context->device;
        check(vkResetCommandPool(device, capture->command_pool, 0), "Reset overlapped Vulkan command pool");
        check(vkResetDescriptorPool(device, capture->descriptor_pool, 0), "Reset overlapped Vulkan descriptor pool");
        capture->retained.clear();
    }
    capture->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    impl_->capture = std::move(capture);
    impl_->dispatches = 0;
    impl_->recording = true;
}

void Gpu::finish_overlap_replay() {
    impl_->overlap_recording = false;
    finish_replay();
}

void Gpu::dispatch(std::string_view shader, std::span<const GpuBuffer> buffers,
                   std::span<const std::byte> push, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    dispatch_compute(shader, buffers, push, x, y, z, true);
}

void Gpu::dispatch_resident_audio_convolution(std::span<const GpuBuffer> buffers, std::span<const std::byte> push,
                                     std::uint32_t x, std::uint32_t y, std::uint32_t z,
                                     std::uint32_t feature_rows) {
    dispatch_compute("audio_conv_resident_8x8.comp", buffers, push, x, y, z,
                     true, DescriptorAllocation::Required, feature_rows);
}

void Gpu::dispatch_compute(std::string_view shader, std::span<const GpuBuffer> buffers,
                           std::span<const std::byte> push, std::uint32_t x, std::uint32_t y, std::uint32_t z,
                           bool after_producer, DescriptorAllocation allocation, std::uint32_t feature_rows) {
    if (!impl_->recording) {
        throw std::logic_error("Begin a Vulkan command recording before dispatch");
    }
    auto& commands = impl_->active();
    const auto& limits = impl_->context->properties.limits;
    if (buffers.empty() || buffers.size() > max_bindings ||
        buffers.size() > limits.maxPerStageDescriptorStorageBuffers ||
        push.size() > limits.maxPushConstantsSize || push.size() % 4 ||
        x == 0 || y == 0 || z == 0 || x > limits.maxComputeWorkGroupCount[0] ||
        y > limits.maxComputeWorkGroupCount[1] || z > limits.maxComputeWorkGroupCount[2] ||
        impl_->dispatches >= commands.dispatch_limit) {
        throw std::invalid_argument("Vulkan dispatch exceeds descriptor, push, or dispatch limits");
    }
    std::array<VkDescriptorBufferInfo, max_bindings> info{};
    std::array<VkWriteDescriptorSet, max_bindings> writes{};
    for (std::uint32_t i = 0; i < buffers.size(); ++i) {
        const auto& buffer = buffers[i].impl_;
        if (!buffer || buffer->context != impl_->context || buffer->padded_size > max_storage_bytes()) {
            throw std::invalid_argument("Invalid Vulkan storage buffer or range");
        }
        info[i] = {buffer->buffer, 0, buffer->padded_size};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &info[i];
    }
    const auto& pipeline = impl_->pipeline(shader, buffers.size(), push.size(), y, x,
                                           /*allow_missing=*/false, feature_rows);
    VkDescriptorSetAllocateInfo set_info{};
    set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    set_info.descriptorPool = commands.descriptor_pool;
    set_info.descriptorSetCount = 1;
    set_info.pSetLayouts = &pipeline.descriptors;
    VkDescriptorSet set = VK_NULL_HANDLE;
    const auto device = impl_->context->device;
    const auto status = vkAllocateDescriptorSets(device, &set_info, &set);
    if ((allocation == DescriptorAllocation::Optional || commands.optional_descriptors || impl_->overlap_recording) &&
        (status == VK_ERROR_OUT_OF_POOL_MEMORY || status == VK_ERROR_FRAGMENTED_POOL)) {
        throw GpuResourceUnavailable("Optional Vulkan descriptor set unavailable");
    }
    check(status, "Allocate Vulkan descriptor set");
    for (std::size_t i = 0; i < buffers.size(); ++i) {
        writes[i].dstSet = set;
    }
    vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(buffers.size()), writes.data(), 0, nullptr);
    commands.retained.insert(commands.retained.end(), buffers.begin(), buffers.end());
    const auto cmd = commands.command;
    if (impl_->dispatches++ != 0 && after_producer) {
        impl_->barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 1, &set, 0, nullptr);
    if (!push.empty()) {
        vkCmdPushConstants(cmd, pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           static_cast<std::uint32_t>(push.size()), push.data());
    }
    const bool do_time = commands.query_pool && (commands.profiled_shaders.size() * 2u + 2u <= commands.query_capacity);
    std::uint32_t qidx = 0;
    if (do_time) {
        qidx = static_cast<std::uint32_t>(commands.profiled_shaders.size()) * 2u;
        commands.profiled_shaders.emplace_back(shader);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, commands.query_pool, qidx);
    }
    vkCmdDispatch(cmd, x, y, z);
    if (do_time) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, commands.query_pool, qidx + 1u);
    }
}

void Gpu::submit() {
    if (!impl_->recording || impl_->capture) {
        throw std::logic_error("Submit requires a non-reusable Vulkan command recording");
    }
    impl_->end();
    const auto status = impl_->run(impl_->immediate.command);
    impl_->recording = false;
    impl_->immediate.retained.clear();
    check(status, "Wait for Vulkan compute work", FailurePhase::AfterSubmit);
    impl_->collect_timings(impl_->immediate);
}

GpuRecording Gpu::finish_reusable() {
    if (!impl_->recording || !impl_->capture) {
        throw std::logic_error("There is no reusable Vulkan command recording to finish");
    }
    impl_->end();
    impl_->recording = false;
    return GpuRecording(std::move(impl_->capture));
}

void Gpu::enqueue_replay(const GpuRecording& recording) {
    if (impl_->recording || impl_->overlap_recording) {
        throw std::logic_error("Finish the active Vulkan command recording before replay");
    }
    if (!recording.impl_ || recording.impl_->context != impl_->context) {
        throw std::invalid_argument("Replay requires a recording captured on this Vulkan device");
    }
    impl_->flush_uploads(*this);
    impl_->active_replay_rec = recording.impl_.get();
    impl_->enqueue(recording.impl_->command);
}

void Gpu::finish_replay() {
    check(impl_->wait_for_completion(), "Wait for Vulkan replay", FailurePhase::AfterSubmit);
    if (impl_->active_replay_rec) {
        impl_->collect_timings(*impl_->active_replay_rec);
        impl_->active_replay_rec = nullptr;
    }
}

void Gpu::replay(const GpuRecording& recording) {
    enqueue_replay(recording);
    finish_replay();
}

void Gpu::cancel() noexcept {
    if (impl_->recording) {
        if (impl_->capture) {
            impl_->capture.reset();
        } else {
            vkResetCommandPool(impl_->context->device, impl_->immediate.command_pool, 0);
            impl_->immediate.retained.clear();
        }
        impl_->recording = false;
    }
}

std::vector<float> Gpu::project(const Tensor& weights, std::span<const float> input, std::uint32_t batch) {
    const auto shape = matrix_shape(weights);
    std::vector<float> output(product(shape.rows, batch));
    project(weights, input, output, batch);
    return output;
}

void Gpu::project(const Tensor& weights, std::span<const float> input, std::span<float> output, std::uint32_t batch) {
    const auto shape = matrix_shape(weights);
    if (input.size() != product(shape.cols, batch) || output.size() != product(shape.rows, batch)) {
        throw std::invalid_argument("Vulkan projection input or output does not match its shape");
    }
    if (!batch) {
        return;
    }
    if (impl_->output_scratch.empty()) {
        impl_->output_scratch.resize(1);
    }
    const auto& limits = impl_->context->properties.limits;
    const std::size_t storage_limit = max_storage_bytes();
    const auto batch_tile = batch >= tiled_batch_min ? impl_->matrix_tile() : 1u;
    const auto dispatch_rows = std::uint64_t{limits.maxComputeWorkGroupCount[0]} *
        (batch >= tiled_batch_min ? impl_->matrix_tile() : impl_->context->subgroup_rows);
    const auto row_limit = std::min<std::uint64_t>({shape.rows, dispatch_rows,
        storage_limit / shape.row_bytes, storage_limit / sizeof(float)});
    const auto max_batch_for_input = storage_limit / (std::size_t{shape.cols} * sizeof(float));
    if (row_limit == 0 || max_batch_for_input == 0) {
        throw std::length_error("Vulkan projection row exceeds device storage range");
    }
    std::vector<float> compact_output;
    for (std::uint32_t row = 0; row < shape.rows;) {
        const auto rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(shape.rows - row, row_limit));
        const auto row_data = weights.data.subspan(row * shape.row_bytes, rows * shape.row_bytes);
        const GpuBuffer& values = impl_->cached_upload(*this, row_data, &weights);
        const GpuBuffer& scales = shape.format == 2
            ? impl_->cached_upload(*this, std::as_bytes(weights.scales.subspan(row, rows)), &weights) : impl_->dummy;
        const auto batch_limit = std::min<std::uint64_t>({batch, max_batch_for_input,
            storage_limit / (std::size_t{rows} * sizeof(float)),
            std::uint64_t{limits.maxComputeWorkGroupCount[1]} * batch_tile});
        for (std::uint32_t start = 0; start < batch;) {
            const auto samples = static_cast<std::uint32_t>(std::min<std::uint64_t>(batch - start, batch_limit));
            const auto inputs = input.subspan(std::size_t{start} * shape.cols, std::size_t{samples} * shape.cols);
            impl_->ensure_scratch(*this, impl_->input_scratch, inputs.size_bytes());
            impl_->ensure_scratch(*this, impl_->output_scratch[0], std::size_t{samples} * rows * sizeof(float));
            write(impl_->input_scratch, std::as_bytes(inputs));
            begin();
            try {
                impl_->emit_linear(*this, values, scales, impl_->input_scratch, impl_->output_scratch[0],
                                   {rows, shape.cols, shape.format, samples});
                submit();
            } catch (...) {
                cancel();
                throw;
            }
            if (rows == shape.rows) {
                read(impl_->output_scratch[0], std::as_writable_bytes(output.subspan(
                     std::size_t{start} * rows, std::size_t{samples} * rows)));
            } else {
                compact_output.resize(std::size_t{samples} * rows);
                read(impl_->output_scratch[0], std::as_writable_bytes(std::span(compact_output)));
                for (std::uint32_t item = 0; item < samples; ++item) {
                    std::copy_n(compact_output.data() + std::size_t{item} * rows, rows,
                                output.data() + std::size_t{start + item} * shape.rows + row);
                }
            }
            start += samples;
        }
        row += rows;
    }
}

std::vector<std::vector<float>> Gpu::project_many(std::span<const Tensor* const> weights,
                                                 std::span<const float> input, std::uint32_t batch) {
    const auto& limits = impl_->context->properties.limits;
    std::vector<MatrixShape> shapes;
    shapes.reserve(weights.size());
    bool can_combine = weights.size() <= max_dispatches && input.size_bytes() <= max_storage_bytes() && batch != 0;
    for (const Tensor* weight : weights) {
        if (!weight) {
            throw std::invalid_argument("Null Vulkan projection weight");
        }
        const auto shape = matrix_shape(*weight);
        if (input.size() != product(shape.cols, batch)) {
            throw std::invalid_argument("Vulkan projection input does not match its shape");
        }
        const auto output_bytes = product(product(shape.rows, batch), sizeof(float));
        const auto row_tile = batch >= tiled_batch_min ? impl_->matrix_tile() : impl_->context->subgroup_rows;
        const auto batch_tile = batch >= tiled_batch_min ? impl_->matrix_tile() : 1u;
        can_combine = can_combine && div_up(shape.rows, row_tile) <= limits.maxComputeWorkGroupCount[0] &&
            div_up(batch, batch_tile) <= limits.maxComputeWorkGroupCount[1] &&
            packed_bytes(weight->data.size()) <= max_storage_bytes() && output_bytes <= max_storage_bytes();
        shapes.push_back(shape);
    }
    std::vector<std::vector<float>> result;
    result.reserve(weights.size());
    if (!can_combine || weights.size() < 2) {
        for (const auto* weight : weights) {
            result.push_back(project(*weight, input, batch));
        }
        return result;
    }
    if (impl_->output_scratch.size() < weights.size()) {
        impl_->output_scratch.resize(weights.size());
    }
    impl_->ensure_scratch(*this, impl_->input_scratch, input.size_bytes());
    write(impl_->input_scratch, std::as_bytes(input));
    std::vector<std::array<GpuBuffer, 2>> data;
    data.reserve(weights.size());
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto& weight = *weights[i];
        auto values = impl_->cached_upload(*this, weight.data, &weight);
        auto scales = shapes[i].format == 2
            ? impl_->cached_upload(*this, std::as_bytes(weight.scales), &weight) : impl_->dummy;
        data.push_back({std::move(values), std::move(scales)});
        const auto count = product(shapes[i].rows, batch);
        result.emplace_back(count);
        impl_->ensure_scratch(*this, impl_->output_scratch[i], count * sizeof(float));
    }
    begin();
    try {
        for (std::size_t i = 0; i < weights.size(); ++i) {
            const auto shape = shapes[i];
            impl_->emit_linear(*this, data[i][0], data[i][1], impl_->input_scratch, impl_->output_scratch[i],
                               {shape.rows, shape.cols, shape.format, batch});
        }
        submit();
    } catch (...) {
        cancel();
        throw;
    }
    for (std::size_t i = 0; i < weights.size(); ++i) {
        read(impl_->output_scratch[i], std::as_writable_bytes(std::span(result[i])));
    }
    return result;
}

}  // namespace moss
