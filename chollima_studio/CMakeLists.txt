cmake_minimum_required(VERSION 3.24)
project(ChollimaStudio VERSION 1.1.1 LANGUAGES CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_TESTING OFF CACHE BOOL "Disable unit tests when building Studio" FORCE)

find_package(Threads REQUIRED)
find_package(Vulkan 1.3 QUIET)
if(NOT Vulkan_FOUND AND CMAKE_SYSTEM_NAME STREQUAL "Windows" AND CMAKE_CROSSCOMPILING AND MINGW)
    find_path(STUDIO_HOST_VULKAN_HEADERS vulkan/vulkan.h NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    set(cross_header_root "${CMAKE_CURRENT_BINARY_DIR}/vulkan-headers")
    file(COPY "${STUDIO_HOST_VULKAN_HEADERS}/vulkan" "${STUDIO_HOST_VULKAN_HEADERS}/vk_video"
        DESTINATION "${cross_header_root}")
    set(loader_import "${CMAKE_CURRENT_BINARY_DIR}/libvulkan-1.dll.a")
    set(loader_exports "${CMAKE_CURRENT_SOURCE_DIR}/../qwen3_vulkan_tts/cmake/vulkan-win64.def")
    add_custom_command(OUTPUT "${loader_import}"
        COMMAND "${CMAKE_DLLTOOL}" --input-def "${loader_exports}" --output-lib "${loader_import}"
        DEPENDS "${loader_exports}"
        VERBATIM)
    add_custom_target(studio-vulkan-import DEPENDS "${loader_import}")
    add_library(studio-vulkan-loader INTERFACE)
    target_include_directories(studio-vulkan-loader SYSTEM INTERFACE "${cross_header_root}")
    target_link_libraries(studio-vulkan-loader INTERFACE "${loader_import}")
    add_dependencies(studio-vulkan-loader studio-vulkan-import)
    add_library(Vulkan::Vulkan ALIAS studio-vulkan-loader)
    set(Vulkan_FOUND TRUE)
elseif(NOT Vulkan_FOUND)
    message(FATAL_ERROR "Vulkan 1.3 headers and loader are required")
endif()

# Add both TTS cores as static libraries (compiled with PIC, isolated inside separate shared engine plugins)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../qwen3_vulkan_tts" "${CMAKE_CURRENT_BINARY_DIR}/qwen3_tts")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../vulkan_tts" "${CMAKE_CURRENT_BINARY_DIR}/moss_tts")

# 1. Chollima in-process engine library (chollima_engine.dll / libchollima_engine.so)
add_library(chollima_engine SHARED src/chollima_plugin.cpp)
target_compile_features(chollima_engine PRIVATE cxx_std_20)
set_target_properties(chollima_engine PROPERTIES
    CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(chollima_engine PRIVATE qwen3-core)
if(MINGW)
    set_target_properties(chollima_engine PROPERTIES PREFIX "")
    target_link_options(chollima_engine PRIVATE -static)
endif()

# 2. MOSS-TTS-PNY in-process engine library (moss_engine.dll / libmoss_engine.so)
add_library(moss_engine SHARED src/moss_plugin.cpp)
target_compile_features(moss_engine PRIVATE cxx_std_20)
set_target_properties(moss_engine PROPERTIES
    CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(moss_engine PRIVATE moss-core)
if(MINGW)
    set_target_properties(moss_engine PROPERTIES PREFIX "")
    target_link_options(moss_engine PRIVATE -static)
endif()

# 3. Chollima Studio Desktop App (dynamically loads chollima_engine or moss_engine in-process)
add_executable(ChollimaStudio
    src/main.cpp
    src/engine.cpp
    src/downloader.cpp
    src/http_server.cpp
    src/webview_win.cpp)

target_compile_features(ChollimaStudio PRIVATE cxx_std_20)
set_target_properties(ChollimaStudio PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(ChollimaStudio PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
add_dependencies(ChollimaStudio chollima_engine moss_engine)

# Copy both shader sets next to ChollimaStudio
add_custom_command(TARGET ChollimaStudio POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:ChollimaStudio>/shaders/chollima"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:ChollimaStudio>/shaders/moss"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_BINARY_DIR}/qwen3_tts/shaders"
        "$<TARGET_FILE_DIR:ChollimaStudio>/shaders/chollima"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_BINARY_DIR}/moss_tts/shaders"
        "$<TARGET_FILE_DIR:ChollimaStudio>/shaders/moss"
    COMMENT "Copying Chollima and MOSS-TTS SPIR-V shaders next to ChollimaStudio")

if(WIN32)
    target_sources(ChollimaStudio PRIVATE src/app.rc)
    set(WV2_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/webview2")
    if(NOT EXISTS "${WV2_ROOT}/build/native/include/WebView2.h")
        set(WV2_ROOT "${CMAKE_CURRENT_BINARY_DIR}/webview2")
        if(NOT EXISTS "${WV2_ROOT}/build/native/include/WebView2.h")
            set(WV2_NUPKG "${CMAKE_CURRENT_BINARY_DIR}/Microsoft.Web.WebView2.nupkg")
            message(STATUS "Downloading Microsoft.Web.WebView2 SDK (1.0.2903.40)...")
            file(DOWNLOAD
                "https://www.nuget.org/api/v2/package/Microsoft.Web.WebView2/1.0.2903.40"
                "${WV2_NUPKG}"
                SHOW_PROGRESS
                STATUS WV2_DL_STATUS)
            list(GET WV2_DL_STATUS 0 WV2_DL_CODE)
            if(NOT WV2_DL_CODE EQUAL 0)
                message(FATAL_ERROR "Failed to download WebView2 SDK: ${WV2_DL_STATUS}")
            endif()
            file(MAKE_DIRECTORY "${WV2_ROOT}")
            file(ARCHIVE_EXTRACT INPUT "${WV2_NUPKG}" DESTINATION "${WV2_ROOT}"
                PATTERNS "build/native/include/WebView2.h" "build/native/x64/WebView2Loader.dll")
        endif()
    endif()

    target_include_directories(ChollimaStudio PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/mingw_shims"
        "${WV2_ROOT}/build/native/include")
    target_link_libraries(ChollimaStudio PRIVATE
        user32 gdi32 ole32 shell32 comdlg32 shlwapi winhttp ws2_32 uuid)
    if(MINGW)
        target_link_options(ChollimaStudio PRIVATE -mwindows -municode -static -Wl,--stack,16777216)
    endif()

    add_custom_command(TARGET ChollimaStudio POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${WV2_ROOT}/build/native/x64/WebView2Loader.dll"
            "$<TARGET_FILE_DIR:ChollimaStudio>/WebView2Loader.dll"
        COMMENT "Copying WebView2Loader.dll next to ChollimaStudio.exe")
endif()
