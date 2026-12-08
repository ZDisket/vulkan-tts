cmake_minimum_required(VERSION 3.24)
project(ChollimaStudio VERSION 1.0.0 LANGUAGES CXX)

# Pull in the C++20 Vulkan / Native CPU TTS runtime as a static library (in-process, zero subprocesses)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../qwen3_vulkan_tts" "${CMAKE_CURRENT_BINARY_DIR}/qwen3_tts")

add_executable(ChollimaStudio
    src/main.cpp
    src/engine.cpp
    src/downloader.cpp
    src/http_server.cpp
    src/webview_win.cpp)

target_compile_features(ChollimaStudio PRIVATE cxx_std_20)
set_target_properties(ChollimaStudio PROPERTIES CXX_EXTENSIONS OFF)

# Directly link qwen3-core static library (ChollimaEngine owns model objects in-process)
target_link_libraries(ChollimaStudio PRIVATE qwen3-core)

# Copy compiled SPIR-V shaders alongside the ChollimaStudio executable so it runs directly from build dir
add_custom_command(TARGET ChollimaStudio POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_BINARY_DIR}/qwen3_tts/shaders"
        "$<TARGET_FILE_DIR:ChollimaStudio>/shaders"
    COMMENT "Copying compiled SPIR-V shaders next to ChollimaStudio")

if(WIN32)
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
        target_link_options(ChollimaStudio PRIVATE -mwindows -municode -static)
    endif()

    add_custom_command(TARGET ChollimaStudio POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${WV2_ROOT}/build/native/x64/WebView2Loader.dll"
            "$<TARGET_FILE_DIR:ChollimaStudio>/WebView2Loader.dll"
        COMMENT "Copying WebView2Loader.dll next to ChollimaStudio.exe")
endif()
