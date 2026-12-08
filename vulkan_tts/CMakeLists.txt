cmake_minimum_required(VERSION 3.24)
project(MossTtsVulkan VERSION 0.1.0 LANGUAGES CXX)

include(CTest)
find_package(Threads REQUIRED)
if(NOT TARGET Vulkan::Vulkan)
    find_package(Vulkan 1.3 QUIET)
endif()
if(NOT TARGET Vulkan::Vulkan AND NOT Vulkan_FOUND AND CMAKE_SYSTEM_NAME STREQUAL "Windows" AND CMAKE_CROSSCOMPILING AND MINGW)
    find_path(MOSS_HOST_VULKAN_HEADERS vulkan/vulkan.h NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    if(NOT EXISTS "${MOSS_HOST_VULKAN_HEADERS}/vk_video")
        message(FATAL_ERROR "Vulkan headers must include their vk_video sibling directory")
    endif()
    # Avoid putting the native system include directory in the Windows compiler search path.
    set(cross_header_root "${CMAKE_CURRENT_BINARY_DIR}/vulkan-headers")
    file(COPY "${MOSS_HOST_VULKAN_HEADERS}/vulkan" "${MOSS_HOST_VULKAN_HEADERS}/vk_video"
        DESTINATION "${cross_header_root}")
    set(loader_import "${CMAKE_CURRENT_BINARY_DIR}/libvulkan-1.dll.a")
    set(loader_exports "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vulkan-win64.def")
    add_custom_command(OUTPUT "${loader_import}"
        COMMAND "${CMAKE_DLLTOOL}" --input-def "${loader_exports}" --output-lib "${loader_import}"
        DEPENDS "${loader_exports}"
        VERBATIM)
    add_custom_target(moss-vulkan-import DEPENDS "${loader_import}")
    add_library(moss-vulkan-loader INTERFACE)
    target_include_directories(moss-vulkan-loader SYSTEM INTERFACE "${cross_header_root}")
    target_link_libraries(moss-vulkan-loader INTERFACE "${loader_import}")
    add_dependencies(moss-vulkan-loader moss-vulkan-import)
    add_library(Vulkan::Vulkan ALIAS moss-vulkan-loader)
elseif(NOT TARGET Vulkan::Vulkan AND NOT Vulkan_FOUND)
    message(FATAL_ERROR "Vulkan 1.3 headers and loader are required")
endif()

find_program(MOSS_GLSLANG_VALIDATOR NAMES glslangValidator NO_CMAKE_FIND_ROOT_PATH REQUIRED)
find_program(MOSS_SPIRV_VALIDATOR NAMES spirv-val NO_CMAKE_FIND_ROOT_PATH)
file(GLOB shader_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp")
file(GLOB shader_includes CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.glsl")
function(moss_compile_compute_shader source output)
    get_filename_component(shader_name "${source}" NAME)
    set(target_env vulkan1.1)
    if(shader_name MATCHES "_coop\\.comp$")
        set(target_env vulkan1.3)
    endif()
    set(validate_shader)
    if(MOSS_SPIRV_VALIDATOR)
        set(validate_shader COMMAND "${MOSS_SPIRV_VALIDATOR}" --target-env ${target_env} "${output}")
    endif()
    add_custom_command(OUTPUT "${output}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND "${MOSS_GLSLANG_VALIDATOR}" -V --target-env ${target_env} ${ARGN} "${source}" -o "${output}"
        ${validate_shader}
        DEPENDS "${source}" ${shader_includes}
        VERBATIM)
endfunction()

set(shader_outputs)
foreach(source IN LISTS shader_sources)
    get_filename_component(name "${source}" NAME)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/shaders/${name}.spv")
    moss_compile_compute_shader("${source}" "${output}")
    list(APPEND shader_outputs "${output}")
endforeach()
set(tiled_audio_attention "${CMAKE_CURRENT_BINARY_DIR}/shaders/audio_attention_tiled.comp.spv")
moss_compile_compute_shader("${CMAKE_CURRENT_SOURCE_DIR}/shaders/audio_attention.comp"
    "${tiled_audio_attention}" -DMOSS_AUDIO_ATTENTION_TILED=1)
list(APPEND shader_outputs "${tiled_audio_attention}")
set(vector_grn_sum "${CMAKE_CURRENT_BINARY_DIR}/shaders/audio_compat_grn_sum_vec.comp.spv")
moss_compile_compute_shader("${CMAKE_CURRENT_SOURCE_DIR}/shaders/audio_compat_grn_sum.comp"
    "${vector_grn_sum}" -DMOSS_ORDERED_GRN_VEC4=1)
list(APPEND shader_outputs "${vector_grn_sum}")
add_custom_target(moss-shaders ALL DEPENDS ${shader_outputs})

add_library(moss-core STATIC
    src/assets.cpp
    src/audio.cpp
    src/codec_stage.cpp
    src/cpu_audio.cpp
    src/cpu_ops.cpp
    src/cpu_transformer.cpp
    src/gpu.cpp
    src/transformer.cpp)
target_compile_features(moss-core PUBLIC cxx_std_20)
target_include_directories(moss-core PUBLIC src)
target_link_libraries(moss-core PUBLIC Vulkan::Vulkan PRIVATE Threads::Threads)
set_target_properties(moss-core PROPERTIES CXX_EXTENSIONS OFF)
add_dependencies(moss-core moss-shaders)

add_executable(moss-tts src/main.cpp)
target_link_libraries(moss-tts PRIVATE moss-core)
set_target_properties(moss-tts PROPERTIES CXX_EXTENSIONS OFF)
if(MINGW)
    target_link_options(moss-tts PRIVATE -municode -static)
endif()
if(CMAKE_CONFIGURATION_TYPES)
    add_custom_command(TARGET moss-tts POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
                "$<TARGET_FILE_DIR:moss-tts>/shaders"
        VERBATIM)
endif()

if(BUILD_TESTING)
    add_test(NAME console-usage COMMAND moss-tts --help)
    add_executable(moss-tokenizer-test tests/tokenizer_test.cpp)
    target_link_libraries(moss-tokenizer-test PRIVATE moss-core)
    add_test(NAME tokenizer-encodings COMMAND moss-tokenizer-test "${CMAKE_CURRENT_SOURCE_DIR}/assets")
    set_tests_properties(tokenizer-encodings PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(moss-sampling-test tests/sampling_test.cpp)
    target_link_libraries(moss-sampling-test PRIVATE moss-core)
    add_test(NAME sampling-numerics COMMAND moss-sampling-test)
    add_executable(moss-pcm16-test tests/pcm16_test.cpp)
    target_link_libraries(moss-pcm16-test PRIVATE moss-core)
    add_test(NAME pcm16-output COMMAND moss-pcm16-test)
    add_executable(moss-prompt-padding-test tests/prompt_padding_test.cpp)
    target_link_libraries(moss-prompt-padding-test PRIVATE moss-core)
    add_test(NAME prompt-padding-numerics COMMAND moss-prompt-padding-test)
    add_executable(moss-cpu-test tests/cpu_test.cpp)
    target_link_libraries(moss-cpu-test PRIVATE moss-core)
    add_test(NAME cpu-simd-numerics COMMAND moss-cpu-test)
    add_executable(moss-gpu-test tests/gpu_test.cpp)
    target_link_libraries(moss-gpu-test PRIVATE moss-core)
    add_test(NAME vulkan-numerics COMMAND moss-gpu-test "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    add_executable(moss-audio-test tests/audio_test.cpp)
    target_link_libraries(moss-audio-test PRIVATE moss-core)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_executable(moss-audio-frontend-test tests/audio_frontend_test.cpp)
        target_link_libraries(moss-audio-frontend-test PRIVATE moss-core)
        foreach(symbol IN ITEMS vkGetPhysicalDeviceFeatures2 vkCreateShaderModule
                                vkDestroyShaderModule vkCreateComputePipelines vkQueueSubmit)
            target_link_options(moss-audio-frontend-test PRIVATE "LINKER:--wrap=${symbol}")
        endforeach()
        set(MOSS_AUDIO_FRONTEND_TEST_ASSETS "" CACHE PATH "Model asset directory for the optional GPU audio frontend CTest")
        if(MOSS_AUDIO_FRONTEND_TEST_ASSETS)
            add_test(NAME vulkan-audio-frontend COMMAND moss-audio-frontend-test
                     "${CMAKE_CURRENT_BINARY_DIR}/shaders" "${MOSS_AUDIO_FRONTEND_TEST_ASSETS}")
            set_tests_properties(vulkan-audio-frontend PROPERTIES SKIP_RETURN_CODE 77)
        endif()
        add_executable(moss-codec-stage-test tests/codec_stage_test.cpp)
        target_link_libraries(moss-codec-stage-test PRIVATE moss-core)
        target_link_options(moss-codec-stage-test PRIVATE "LINKER:--wrap=vkQueueSubmit" "LINKER:--wrap=vkWaitForFences"
                            "LINKER:--wrap=vkCmdDispatch")
        add_test(NAME vulkan-codec-stage-recovery COMMAND moss-codec-stage-test
                 "${CMAKE_CURRENT_BINARY_DIR}/shaders" "${CMAKE_CURRENT_SOURCE_DIR}/assets")
        set_tests_properties(vulkan-codec-stage-recovery PROPERTIES SKIP_RETURN_CODE 77)
        add_executable(moss-vulkan-fault-test tests/vulkan_fault_test.cpp)
        target_link_libraries(moss-vulkan-fault-test PRIVATE moss-core)
        foreach(symbol IN ITEMS vkCreateDescriptorPool vkDestroyDescriptorPool
                                vkCreateDescriptorSetLayout vkDestroyDescriptorSetLayout
                                vkAllocateDescriptorSets
                                vkCreateBuffer vkDestroyBuffer vkAllocateMemory vkBindBufferMemory2
                                vkMapMemory vkWaitForFences vkQueueWaitIdle vkGetFenceStatus
                                vkGetPhysicalDeviceMemoryProperties2)
            target_link_options(moss-vulkan-fault-test PRIVATE "LINKER:--wrap=${symbol}")
        endforeach()
        add_test(NAME vulkan-fault-recovery COMMAND moss-vulkan-fault-test "${CMAKE_CURRENT_BINARY_DIR}/shaders")
        add_executable(moss-host-import-test tests/host_import_test.cpp)
        target_link_libraries(moss-host-import-test PRIVATE moss-core)
        target_link_options(moss-host-import-test PRIVATE "LINKER:--wrap=vkAllocateMemory")
        add_test(NAME vulkan-host-import COMMAND moss-host-import-test "${CMAKE_CURRENT_BINARY_DIR}/shaders")
        set_tests_properties(vulkan-host-import PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

install(TARGETS moss-tts RUNTIME DESTINATION bin)
install(FILES ${shader_outputs} DESTINATION bin/shaders)
