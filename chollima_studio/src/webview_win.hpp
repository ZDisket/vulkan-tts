#pragma once

#include <filesystem>
#include <optional>
#include <string>

namespace studio {

// Launches the native Win32 WebView2 desktop window (blocks until closed).
// On non-Windows platforms, returns false so main() runs headless HTTP mode.
bool run_native_webview(const std::string& url,
                        const std::string& title,
                        const std::filesystem::path& app_dir);

void native_open_folder(const std::filesystem::path& dir);

void native_open_browser(const std::string& url);

// Returns chosen destination path, or std::nullopt if cancelled / unsupported.
std::optional<std::filesystem::path> native_save_wav_dialog(const std::string& suggested_name);

}  // namespace studio
