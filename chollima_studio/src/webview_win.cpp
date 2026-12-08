#include "webview_win.hpp"

#ifdef _WIN32

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commdlg.h>
#include <objbase.h>
#include <shellapi.h>
#include <shlobj.h>
#include <WebView2.h>

#include <atomic>
#include <cstring>
#include <string>

namespace studio {
namespace {

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<std::size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), len);
    return w;
}

using PfnCreateEnv = HRESULT(STDAPICALLTYPE*)(
    PCWSTR browserExecutableFolder,
    PCWSTR userDataFolder,
    ICoreWebView2EnvironmentOptions* environmentOptions,
    ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler* environmentCreatedHandler);

struct AppWindowState {
    HWND hwnd = nullptr;
    ICoreWebView2Controller* controller = nullptr;
    ICoreWebView2* webview = nullptr;
    std::wstring start_url;
    bool ready = false;
};

// Minimal COM callback handler for CreateCoreWebView2Controller
class ControllerHandler final : public ICoreWebView2CreateCoreWebView2ControllerCompletedHandler {
public:
    explicit ControllerHandler(AppWindowState* st) : st_(st) {}
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = --refs_;
        if (r == 0) delete this;
        return r;
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == IID_IUnknown || riid == IID_ICoreWebView2CreateCoreWebView2ControllerCompletedHandler) {
            *ppv = static_cast<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    HRESULT STDMETHODCALLTYPE Invoke(HRESULT result, ICoreWebView2Controller* controller) override {
        if (SUCCEEDED(result) && controller) {
            st_->controller = controller;
            st_->controller->AddRef();
            st_->controller->get_CoreWebView2(&st_->webview);

            ICoreWebView2Settings* settings = nullptr;
            if (st_->webview && SUCCEEDED(st_->webview->get_Settings(&settings)) && settings) {
                settings->put_AreDefaultContextMenusEnabled(TRUE);
                settings->put_IsStatusBarEnabled(FALSE);
                settings->put_AreDevToolsEnabled(TRUE);
                settings->Release();
            }

            RECT bounds{};
            GetClientRect(st_->hwnd, &bounds);
            st_->controller->put_Bounds(bounds);
            st_->controller->put_IsVisible(TRUE);
            st_->ready = true;
            if (st_->webview) {
                st_->webview->Navigate(st_->start_url.c_str());
            }
        } else {
            // Fallback: open in default browser
            ShellExecuteW(nullptr, L"open", st_->start_url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        }
        return S_OK;
    }

private:
    std::atomic<ULONG> refs_{1};
    AppWindowState* st_;
};

// Minimal COM callback handler for CreateCoreWebView2EnvironmentWithOptions
class EnvHandler final : public ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler {
public:
    explicit EnvHandler(AppWindowState* st) : st_(st) {}
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = --refs_;
        if (r == 0) delete this;
        return r;
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == IID_IUnknown || riid == IID_ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler) {
            *ppv = static_cast<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    HRESULT STDMETHODCALLTYPE Invoke(HRESULT result, ICoreWebView2Environment* env) override {
        if (SUCCEEDED(result) && env) {
            auto* ctrl_cb = new ControllerHandler(st_);
            env->CreateCoreWebView2Controller(st_->hwnd, ctrl_cb);
            ctrl_cb->Release();
        } else {
            ShellExecuteW(nullptr, L"open", st_->start_url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        }
        return S_OK;
    }

private:
    std::atomic<ULONG> refs_{1};
    AppWindowState* st_;
};

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* st = reinterpret_cast<AppWindowState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
        case WM_SIZE:
            if (st && st->controller) {
                RECT r{};
                GetClientRect(hwnd, &r);
                st->controller->put_Bounds(r);
            }
            return 0;
        case WM_GETMINMAXINFO: {
            auto* mmi = reinterpret_cast<MINMAXINFO*>(lParam);
            mmi->ptMinTrackSize.x = 960;
            mmi->ptMinTrackSize.y = 640;
            return 0;
        }
        case WM_DESTROY:
            if (st) {
                if (st->webview) { st->webview->Release(); st->webview = nullptr; }
                if (st->controller) { st->controller->Close(); st->controller->Release(); st->controller = nullptr; }
            }
            PostQuitMessage(0);
            return 0;
        default:
            return DefWindowProcW(hwnd, msg, wParam, lParam);
    }
}

}  // namespace

bool run_native_webview(const std::string& url,
                        const std::string& title,
                        const std::filesystem::path& app_dir) {
    // Per-monitor DPI awareness v2 (loaded dynamically for wide Windows 10/11 compatibility)
    if (HMODULE u32 = GetModuleHandleW(L"user32.dll")) {
        using PfnDpi = BOOL(WINAPI*)(DPI_AWARENESS_CONTEXT);
        auto fn = reinterpret_cast<PfnDpi>(GetProcAddress(u32, "SetProcessDpiAwarenessContext"));
        if (fn) fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }

    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);

    HINSTANCE hInst = GetModuleHandleW(nullptr);
    HICON hIconBig = static_cast<HICON>(LoadImageW(
        hInst, MAKEINTRESOURCEW(101), IMAGE_ICON,
        GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR));
    HICON hIconSm = static_cast<HICON>(LoadImageW(
        hInst, MAKEINTRESOURCEW(101), IMAGE_ICON,
        GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR));

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.hIcon = hIconBig;
    wc.hIconSm = hIconSm;
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    wc.lpszClassName = L"ChollimaStudioWindow";
    RegisterClassExW(&wc);

    const int win_w = 1320;
    const int win_h = 860;
    const int screen_w = GetSystemMetrics(SM_CXSCREEN);
    const int screen_h = GetSystemMetrics(SM_CYSCREEN);
    const int x = (screen_w > win_w) ? (screen_w - win_w) / 2 : CW_USEDEFAULT;
    const int y = (screen_h > win_h) ? (screen_h - win_h) / 2 : CW_USEDEFAULT;

    AppWindowState state;
    state.start_url = utf8_to_wide(url);

    std::wstring wtitle = utf8_to_wide(title);
    HWND hwnd = CreateWindowExW(
        0, wc.lpszClassName, wtitle.c_str(),
        WS_OVERLAPPEDWINDOW,
        x, y, win_w, win_h,
        nullptr, nullptr, hInst, nullptr);
    if (!hwnd) {
        CoUninitialize();
        return false;
    }
    state.hwnd = hwnd;
    SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&state));
    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);

    // Load WebView2Loader.dll from app_dir first, then fallback to system search
    const auto local_dll = app_dir / "WebView2Loader.dll";
    HMODULE wv2 = LoadLibraryW(local_dll.c_str());
    if (!wv2) wv2 = LoadLibraryW(L"WebView2Loader.dll");

    bool launched_wv2 = false;
    if (wv2) {
        auto create_env = reinterpret_cast<PfnCreateEnv>(
            GetProcAddress(wv2, "CreateCoreWebView2EnvironmentWithOptions"));
        if (create_env) {
            std::filesystem::path udf = app_dir / "webview2_data";
            std::error_code ec;
            std::filesystem::create_directories(udf, ec);
            if (ec) {
                wchar_t local_app[MAX_PATH]{};
                if (SUCCEEDED(SHGetFolderPathW(nullptr, CSIDL_LOCAL_APPDATA, nullptr, 0, local_app))) {
                    udf = std::filesystem::path(local_app) / "ChollimaStudio" / "WebView2";
                }
            }
            auto* cb = new EnvHandler(&state);
            HRESULT hr = create_env(nullptr, udf.c_str(), nullptr, cb);
            cb->Release();
            launched_wv2 = SUCCEEDED(hr);
        }
    }

    if (!launched_wv2) {
        // Fallback: open UI in default browser while keeping the lightweight native host alive
        ShellExecuteW(nullptr, L"open", state.start_url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        MessageBoxW(
            hwnd,
            L"Microsoft Edge WebView2 Runtime was not detected, so Chollima Studio opened in your default browser.\n\nKeep this window open while using Chollima Studio.",
            L"Chollima Studio",
            MB_OK | MB_ICONINFORMATION);
    }

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    if (wv2) FreeLibrary(wv2);
    CoUninitialize();
    return true;
}

void native_open_folder(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    ShellExecuteW(nullptr, L"open", dir.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

void native_open_browser(const std::string& url) {
    std::wstring wurl = utf8_to_wide(url);
    ShellExecuteW(nullptr, L"open", wurl.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

std::optional<std::filesystem::path> native_save_wav_dialog(const std::string& suggested_name) {
    wchar_t file_buf[MAX_PATH]{};
    std::wstring wdef = utf8_to_wide(suggested_name);
    if (wdef.size() >= MAX_PATH) wdef.resize(MAX_PATH - 1);
    std::memcpy(file_buf, wdef.c_str(), (wdef.size() + 1) * sizeof(wchar_t));

    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = L"WAV Audio (*.wav)\0*.wav\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile = file_buf;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrDefExt = L"wav";
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST;

    if (GetSaveFileNameW(&ofn)) {
        return std::filesystem::path(file_buf);
    }
    return std::nullopt;
}

}  // namespace studio

#else

#include <cstdlib>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace studio {
namespace {

void spawn_xdg_open(const std::string& target) {
    if (!std::getenv("DISPLAY") && !std::getenv("WAYLAND_DISPLAY")) return;
    pid_t pid = ::fork();
    if (pid == 0) {
        if (::fork() == 0) {
            int devnull = ::open("/dev/null", O_RDWR);
            if (devnull >= 0) {
                ::dup2(devnull, STDIN_FILENO);
                ::dup2(devnull, STDOUT_FILENO);
                ::dup2(devnull, STDERR_FILENO);
                if (devnull > 2) ::close(devnull);
            }
            ::execlp("xdg-open", "xdg-open", target.c_str(), static_cast<char*>(nullptr));
            ::_exit(0);
        }
        ::_exit(0);
    } else if (pid > 0) {
        int st = 0;
        ::waitpid(pid, &st, 0);
    }
}

}  // namespace

bool run_native_webview(const std::string&, const std::string&, const std::filesystem::path&) {
    return false;
}

void native_open_folder(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    spawn_xdg_open(dir.string());
}

void native_open_browser(const std::string& url) {
    spawn_xdg_open(url);
}

std::optional<std::filesystem::path> native_save_wav_dialog(const std::string&) {
    return std::nullopt;
}

}  // namespace studio

#endif
