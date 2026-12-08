cmake_minimum_required(VERSION 3.24)
project(Qwen3TtsVulkan VERSION 0.1.0 LANGUAGES CXX)

find_package(Threads REQUIRED)
if(NOT TARGET Vulkan::Vulkan)
    find_package(Vulkan 1.3 QUIET)
endif()
if(NOT TARGET Vulkan::Vulkan AND NOT Vulkan_FOUND AND CMAKE_SYSTEM_NAME STREQUAL "Windows" AND CMAKE_CROSSCOMPILING AND MINGW)
    find_path(MOSS_HOST_VULKAN_HEADERS vulkan/vulkan.h NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    set(cross_header_root "${CMAKE_CURRENT_BINARY_DIR}/vulkan-headers")
    file(COPY "${MOSS_HOST_VULKAN_HEADERS}/vulkan" "${MOSS_HOST_VULKAN_HEADERS}/vk_video"
        DESTINATION "${cross_header_root}")
    set(loader_import "${CMAKE_CURRENT_BINARY_DIR}/libvulkan-1.dll.a")
    set(loader_exports "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vulkan-win64.def")
    add_custom_command(OUTPUT "${loader_import}"
        COMMAND "${CMAKE_DLLTOOL}" --input-def "${loader_exports}" --output-lib "${loader_import}"
        DEPENDS "${loader_exports}"
        VERBATIM)
    add_custom_target(qwen3-vulkan-import DEPENDS "${loader_import}")
    add_library(qwen3-vulkan-loader INTERFACE)
    target_include_directories(qwen3-vulkan-loader SYSTEM INTERFACE "${cross_header_root}")
    target_link_libraries(qwen3-vulkan-loader INTERFACE "${loader_import}")
    add_dependencies(qwen3-vulkan-loader qwen3-vulkan-import)
    add_library(Vulkan::Vulkan ALIAS qwen3-vulkan-loader)
elseif(NOT TARGET Vulkan::Vulkan AND NOT Vulkan_FOUND)
    message(FATAL_ERROR "Vulkan 1.3 headers and loader are required")
endif()

find_program(MOSS_GLSLANG_VALIDATOR NAMES glslangValidator NO_CMAKE_FIND_ROOT_PATH REQUIRED)
find_program(MOSS_SPIRV_VALIDATOR NAMES spirv-val NO_CMAKE_FIND_ROOT_PATH)
file(GLOB shader_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp")
file(GLOB shader_includes CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.glsl")

function(qwen3_compile_shader source output)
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
    qwen3_compile_shader("${source}" "${output}")
    list(APPEND shader_outputs "${output}")
endforeach()
add_custom_target(qwen3-shaders ALL DEPENDS ${shader_outputs})

add_library(qwen3-core STATIC
    src/assets.cpp
    src/cpu_ops.cpp
    src/gpu.cpp
    src/istftnet3_vocoder.cpp
    src/cpu_istftnet3_vocoder.cpp
    src/qwen3_talker.cpp
    src/qwen3_decoder.cpp
    src/qwen3_cpu_talker.cpp
    src/qwen3_cpu_decoder.cpp)
target_compile_features(qwen3-core PUBLIC cxx_std_20)
target_include_directories(qwen3-core PUBLIC src)
target_link_libraries(qwen3-core PUBLIC Vulkan::Vulkan PRIVATE Threads::Threads)
set_target_properties(qwen3-core PROPERTIES CXX_EXTENSIONS OFF)
add_dependencies(qwen3-core qwen3-shaders)

add_executable(qwen3-tts src/main.cpp)
target_link_libraries(qwen3-tts PRIVATE qwen3-core)
set_target_properties(qwen3-tts PROPERTIES CXX_EXTENSIONS OFF)
if(MINGW)
    target_link_options(qwen3-tts PRIVATE -municode -static)
endif()

install(TARGETS qwen3-tts RUNTIME DESTINATION bin)
install(FILES ${shader_outputs} DESTINATION bin/shaders)
