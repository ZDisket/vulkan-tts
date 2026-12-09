#include "downloader.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>
#else
#include <csignal>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace studio {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<std::size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), len);
    return w;
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<std::size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), len, nullptr, nullptr);
    return s;
}
#endif

}  // namespace

const std::vector<ModelProfile>& ModelDownloader::profiles() {
    // Exact repo benchmarks & Hugging Face manifests:
    // Primary: Chollima 2 (1.7B, Full FP16 & Mixed-B)
    // Legacy:  Chollima (0.6B FP16) & MOSS-TTS-PNY (INT8 / FP16)
    static const std::vector<ModelProfile> kProfiles = {
        ModelProfile{
            "chollima2-fp16",
            "chollima",
            "Chollima 2",
            "fp16",
            "Full FP16",
            false,
            "ZDisket/Chollima-2",
            "chollima2",
            8.62, 1.12, 3.45, 1.06, 4.11,
            {
                {"conditioning_config.json", 1145ull},
                {"speaker_id_map_44.csv", 2115ull},
                {"tokenizer.bin", 1874511ull},
                {"qwen3-f16.tsv", 38183ull},
                {"decoder.tsv", 17319ull},
                {"vocoder.tsv", 22708ull},
                {"vocoder.bin", 126436416ull},
                {"decoder.bin", 429898500ull},
                {"qwen3-f16.bin", 4306778624ull},
            },
        },
        ModelProfile{
            "chollima2-int8",
            "chollima",
            "Chollima 2",
            "int8",
            "Mixed-B",
            false,
            "ZDisket/Chollima-2",
            "chollima2",
            10.16, 1.41, 2.15, 1.06, 2.79,
            {
                {"conditioning_config.json", 1145ull},
                {"speaker_id_map_44.csv", 2115ull},
                {"tokenizer.bin", 1874511ull},
                {"qwen3-int8.tsv", 39710ull},
                {"decoder.tsv", 17319ull},
                {"vocoder.tsv", 22708ull},
                {"vocoder.bin", 126436416ull},
                {"decoder.bin", 429898500ull},
                {"qwen3-int8.bin", 2899786240ull},
            },
        },
        ModelProfile{
            "chollima-fp16",
            "chollima",
            "Chollima (0.6B)",
            "fp16",
            "FP16",
            true,
            "ZDisket/Chollima",
            "chollima",
            11.95, 1.71, 1.56, 0.66, 2.01,
            {
                {"conditioning_config.json", 1086ull},
                {"speaker_id_map_44.csv", 2115ull},
                {"tokenizer.bin", 1874511ull},
                {"qwen3-f16.tsv", 37630ull},
                {"decoder.tsv", 17319ull},
                {"vocoder.tsv", 22708ull},
                {"vocoder.bin", 126436416ull},
                {"decoder.bin", 429898500ull},
                {"qwen3-f16.bin", 1930983936ull},
            },
        },
        ModelProfile{
            "moss-int8",
            "moss",
            "MOSS-TTS-PNY",
            "int8",
            "INT8",
            true,
            "ZDisket/moss-tts-pny-vulkan",
            "moss",
            4.58, 0.56, 4.05, 0.66, 4.70,
            {
                {"tokenizer.bin", 1875528ull},
                {"codec.tsv", 46296ull},
                {"vocoder.tsv", 22704ull},
                {"tts-int8.tsv", 55680ull},
                {"vocoder.bin", 125910080ull},
                {"codec.bin", 1636623872ull},
                {"tts-int8.bin", 2983453676ull},
            },
        },
        ModelProfile{
            "moss-fp16",
            "moss",
            "MOSS-TTS-PNY",
            "fp16",
            "FP16",
            true,
            "ZDisket/moss-tts-pny-vulkan",
            "moss",
            2.94, 0.35, 6.28, 0.94, 7.32,
            {
                {"tokenizer.bin", 1875528ull},
                {"codec.tsv", 46296ull},
                {"vocoder.tsv", 22704ull},
                {"tts-f16.tsv", 52547ull},
                {"vocoder.bin", 125910080ull},
                {"codec.bin", 1636623872ull},
                {"tts-f16.bin", 5955127552ull},
            },
        },
    };
    return kProfiles;
}

const ModelProfile* ModelDownloader::find_profile(const std::string& id) {
    for (const auto& p : profiles()) {
        if (p.id == id) return &p;
    }
    return nullptr;
}

std::uint64_t ModelDownloader::total_profile_bytes(const ModelProfile& p) {
    std::uint64_t total = 0;
    for (const auto& f : p.files) total += f.expected_bytes;
    return total;
}

ModelDownloader::ModelDownloader(fs::path chollima2_dir, fs::path chollima_dir, fs::path moss_dir)
    : chollima2_dir_(std::move(chollima2_dir)),
      chollima_dir_(std::move(chollima_dir)),
      moss_dir_(std::move(moss_dir)) {}

ModelDownloader::~ModelDownloader() {
    cancel();
    if (worker_.joinable()) worker_.join();
}

fs::path ModelDownloader::dir_for(const std::string& model_id) const {
    const auto* p = find_profile(model_id);
    if (p) {
        if (p->subdir == "chollima2") return chollima2_dir_;
        if (p->subdir == "moss") return moss_dir_;
    }
    return chollima_dir_;
}

bool ModelDownloader::is_ready(const std::string& model_id) const {
    const auto* prof = find_profile(model_id);
    if (!prof) return false;
    const fs::path dir = dir_for(model_id);
    std::error_code ec;
    for (const auto& f : prof->files) {
        const auto p = dir / f.filename;
        if (!fs::exists(p, ec)) return false;
        const auto sz = fs::file_size(p, ec);
        if (ec || sz == 0) return false;
        if (f.expected_bytes > 100000 && sz + 4096 < f.expected_bytes) return false;
    }
    return true;
}

std::size_t ModelDownloader::missing_count(const std::string& model_id) const {
    const auto* prof = find_profile(model_id);
    if (!prof) return 0;
    const fs::path dir = dir_for(model_id);
    std::size_t n = 0;
    std::error_code ec;
    for (const auto& f : prof->files) {
        const auto p = dir / f.filename;
        if (!fs::exists(p, ec) || fs::file_size(p, ec) < (f.expected_bytes > 100000 ? f.expected_bytes - 4096 : 1)) {
            ++n;
        }
    }
    return n;
}

std::uint64_t ModelDownloader::missing_bytes(const std::string& model_id) const {
    const auto* prof = find_profile(model_id);
    if (!prof) return 0;
    const fs::path dir = dir_for(model_id);
    std::uint64_t rem = 0;
    std::error_code ec;
    for (const auto& f : prof->files) {
        const auto p = dir / f.filename;
        if (fs::exists(p, ec) && fs::file_size(p, ec) >= (f.expected_bytes > 100000 ? f.expected_bytes - 4096 : 1)) {
            continue;
        }
        const auto part = dir / (f.filename + ".part");
        std::uint64_t have = fs::exists(part, ec) ? fs::file_size(part, ec) : 0;
        rem += (have < f.expected_bytes) ? (f.expected_bytes - have) : 0;
    }
    return rem;
}

void ModelDownloader::start(const std::string& model_id, std::function<void(const std::string&)> on_complete) {
    const auto* prof = find_profile(model_id);
    if (!prof) return;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (prog_.active) return;
        prog_ = DownloadProgress{};
        prog_.active = true;
        prog_.model_id = prof->id;
        prog_.file_count = prof->files.size();
        prog_.total_expected = total_profile_bytes(*prof);
    }
    cancel_req_.store(false);
    if (worker_.joinable()) worker_.join();
    worker_ = std::thread([this, p = *prof, cb = std::move(on_complete)]() mutable {
        run(std::move(p), std::move(cb));
    });
}

void ModelDownloader::cancel() {
    cancel_req_.store(true);
}

DownloadProgress ModelDownloader::progress() const {
    std::lock_guard<std::mutex> lock(mu_);
    return prog_;
}

void ModelDownloader::run(ModelProfile profile, std::function<void(const std::string&)> on_complete) {
    const fs::path target_dir = dir_for(profile.id);
    std::error_code ec;
    fs::create_directories(target_dir, ec);

    const std::string base_url = "https://huggingface.co/" + profile.hf_repo + "/resolve/main/";
    std::uint64_t completed_before = 0;

    for (std::size_t i = 0; i < profile.files.size(); ++i) {
        if (cancel_req_.load()) {
            std::lock_guard<std::mutex> lock(mu_);
            prog_.active = false;
            prog_.cancelled = true;
            return;
        }

        const auto& spec = profile.files[i];
        const auto final_path = target_dir / spec.filename;
        const bool already_ok = fs::exists(final_path, ec) &&
            fs::file_size(final_path, ec) >= (spec.expected_bytes > 100000 ? spec.expected_bytes - 4096 : 1);

        {
            std::lock_guard<std::mutex> lock(mu_);
            prog_.file_index = i;
            prog_.current_file = spec.filename;
            prog_.file_total = spec.expected_bytes;
            prog_.file_bytes = already_ok ? spec.expected_bytes : 0;
            prog_.total_bytes = completed_before + prog_.file_bytes;
        }

        if (already_ok) {
            completed_before += spec.expected_bytes;
            continue;
        }

        std::string err;
        const std::string url = base_url + spec.filename;
        if (!download_one(url, final_path, spec.expected_bytes, completed_before, err)) {
            std::lock_guard<std::mutex> lock(mu_);
            prog_.active = false;
            if (cancel_req_.load()) {
                prog_.cancelled = true;
            } else {
                prog_.error = err.empty() ? ("Failed to download " + spec.filename) : err;
            }
            return;
        }
        completed_before += spec.expected_bytes;
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        prog_.active = false;
        prog_.done = true;
        prog_.total_bytes = prog_.total_expected;
        prog_.speed_mbps = 0.0;
    }
    if (on_complete) on_complete(profile.id);
}

bool ModelDownloader::download_one(const std::string& initial_url,
                                   const fs::path& final_path,
                                   std::uint64_t expected_bytes,
                                   std::uint64_t completed_before,
                                   std::string& err_out) {
    const fs::path part_path = fs::path(final_path.string() + ".part");
    std::error_code ec;
    std::uint64_t existing = fs::exists(part_path, ec) ? fs::file_size(part_path, ec) : 0;
    if (existing >= expected_bytes) {
        existing = 0;
        fs::remove(part_path, ec);
    }

#ifdef _WIN32
    HINTERNET hSession = WinHttpOpen(
        L"ChollimaStudio/2.0",
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
        WINHTTP_NO_PROXY_NAME,
        WINHTTP_NO_PROXY_BYPASS,
        0);
    if (!hSession) {
        err_out = "WinHttpOpen failed";
        return false;
    }

    std::string current_url = initial_url;
    bool ok = false;

    for (int hop = 0; hop < 12; ++hop) {
        if (cancel_req_.load()) break;

        std::wstring wurl = utf8_to_wide(current_url);
        URL_COMPONENTSW uc{};
        uc.dwStructSize = sizeof(uc);
        wchar_t host[512]{};
        wchar_t path[4096]{};
        wchar_t extra[4096]{};
        uc.lpszHostName = host;
        uc.dwHostNameLength = static_cast<DWORD>(std::size(host));
        uc.lpszUrlPath = path;
        uc.dwUrlPathLength = static_cast<DWORD>(std::size(path));
        uc.lpszExtraInfo = extra;
        uc.dwExtraInfoLength = static_cast<DWORD>(std::size(extra));

        if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) {
            err_out = "Invalid redirect URL: " + current_url;
            break;
        }

        std::wstring full_path(uc.lpszUrlPath, uc.dwUrlPathLength);
        if (uc.dwExtraInfoLength > 0) full_path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
        std::wstring host_str(uc.lpszHostName, uc.dwHostNameLength);
        const bool is_https = (uc.nScheme == INTERNET_SCHEME_HTTPS);

        HINTERNET hConn = WinHttpConnect(hSession, host_str.c_str(), uc.nPort, 0);
        if (!hConn) {
            err_out = "WinHttpConnect failed for " + wide_to_utf8(host_str);
            break;
        }

        HINTERNET hReq = WinHttpOpenRequest(
            hConn, L"GET", full_path.c_str(), nullptr,
            WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
            is_https ? WINHTTP_FLAG_SECURE : 0);
        if (!hReq) {
            WinHttpCloseHandle(hConn);
            err_out = "WinHttpOpenRequest failed";
            break;
        }

        DWORD redir_policy = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
        WinHttpSetOption(hReq, WINHTTP_OPTION_REDIRECT_POLICY, &redir_policy, sizeof(redir_policy));
        WinHttpSetTimeouts(hReq, 30000, 30000, 60000, 120000);

        std::wstring headers;
        if (existing > 0) {
            headers = L"Range: bytes=" + std::to_wstring(existing) + L"-\r\n";
        }

        BOOL sent = WinHttpSendRequest(
            hReq,
            headers.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : headers.c_str(),
            headers.empty() ? 0 : static_cast<DWORD>(headers.size()),
            WINHTTP_NO_REQUEST_DATA, 0, 0, 0);
        if (!sent || !WinHttpReceiveResponse(hReq, nullptr)) {
            err_out = "Network error while requesting " + final_path.filename().string() +
                      " (WinHTTP err " + std::to_string(GetLastError()) + ")";
            WinHttpCloseHandle(hReq);
            WinHttpCloseHandle(hConn);
            break;
        }

        DWORD status_code = 0;
        DWORD status_size = sizeof(status_code);
        WinHttpQueryHeaders(hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &status_code, &status_size, WINHTTP_NO_HEADER_INDEX);

        if (status_code == 301 || status_code == 302 || status_code == 303 ||
            status_code == 307 || status_code == 308) {
            DWORD loc_bytes = 0;
            WinHttpQueryHeaders(hReq, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX,
                                nullptr, &loc_bytes, WINHTTP_NO_HEADER_INDEX);
            if (loc_bytes == 0) {
                err_out = "Redirect without Location header";
                WinHttpCloseHandle(hReq);
                WinHttpCloseHandle(hConn);
                break;
            }
            std::wstring loc(loc_bytes / sizeof(wchar_t), L'\0');
            WinHttpQueryHeaders(hReq, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX,
                                loc.data(), &loc_bytes, WINHTTP_NO_HEADER_INDEX);
            while (!loc.empty() && loc.back() == L'\0') loc.pop_back();
            std::string next_loc = wide_to_utf8(loc);
            if (!next_loc.empty() && next_loc[0] == '/') {
                current_url = std::string(is_https ? "https://" : "http://") +
                              wide_to_utf8(host_str) + next_loc;
            } else {
                current_url = next_loc;
            }
            WinHttpCloseHandle(hReq);
            WinHttpCloseHandle(hConn);
            continue;
        }

        if (status_code != 200 && status_code != 206) {
            err_out = "HTTP " + std::to_string(status_code) + " downloading " + final_path.filename().string();
            WinHttpCloseHandle(hReq);
            WinHttpCloseHandle(hConn);
            break;
        }

        std::ios::openmode mode = std::ios::binary | ((status_code == 206 && existing > 0) ? std::ios::app : std::ios::trunc);
        if (status_code == 200) existing = 0;

        std::ofstream out(part_path, mode);
        if (!out) {
            err_out = "Cannot open file for writing: " + part_path.string();
            WinHttpCloseHandle(hReq);
            WinHttpCloseHandle(hConn);
            break;
        }

        std::vector<char> buf(256 * 1024);
        std::uint64_t written = existing;
        auto last_tick = Clock::now();
        std::uint64_t bytes_since_tick = 0;

        bool read_ok = true;
        while (!cancel_req_.load()) {
            DWORD avail = 0;
            if (!WinHttpQueryDataAvailable(hReq, &avail)) {
                read_ok = false;
                err_out = "Connection interrupted while downloading " + final_path.filename().string();
                break;
            }
            if (avail == 0) break;

            DWORD to_read = static_cast<DWORD>(std::min<std::size_t>(avail, buf.size()));
            DWORD got = 0;
            if (!WinHttpReadData(hReq, buf.data(), to_read, &got)) {
                read_ok = false;
                err_out = "Read failed while downloading " + final_path.filename().string();
                break;
            }
            if (got == 0) break;

            out.write(buf.data(), static_cast<std::streamsize>(got));
            if (!out) {
                read_ok = false;
                err_out = "Disk write failed (check free space)";
                break;
            }
            written += got;
            bytes_since_tick += got;

            const auto now = Clock::now();
            const double dt = std::chrono::duration<double>(now - last_tick).count();
            if (dt >= 0.20) {
                const double mbps = (static_cast<double>(bytes_since_tick) / (1024.0 * 1024.0)) / dt;
                std::lock_guard<std::mutex> lock(mu_);
                prog_.file_bytes = written;
                prog_.total_bytes = completed_before + written;
                prog_.speed_mbps = mbps;
                last_tick = now;
                bytes_since_tick = 0;
            }
        }
        out.flush();
        out.close();
        WinHttpCloseHandle(hReq);
        WinHttpCloseHandle(hConn);

        if (read_ok && !cancel_req_.load()) {
            std::error_code rec;
            fs::remove(final_path, rec);
            fs::rename(part_path, final_path, rec);
            if (rec) {
                err_out = "Failed to finalize " + final_path.filename().string() + ": " + rec.message();
            } else {
                ok = true;
            }
        }
        break;
    }

    WinHttpCloseHandle(hSession);
    return ok;
#else
    pid_t pid = ::fork();
    if (pid < 0) {
        err_out = "fork() failed while starting download";
        return false;
    }
    if (pid == 0) {
        int devnull = ::open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::dup2(devnull, STDOUT_FILENO);
            ::dup2(devnull, STDERR_FILENO);
            if (devnull > 2) ::close(devnull);
        }
        std::string part_s = part_path.string();
        ::execlp("curl", "curl", "-f", "-s", "-S", "-L", "-C", "-",
                 initial_url.c_str(), "-o", part_s.c_str(), static_cast<char*>(nullptr));
        ::_exit(127);
    }

    auto last_tick = Clock::now();
    std::uint64_t last_bytes = existing;
    int status = 0;
    while (true) {
        if (cancel_req_.load()) {
            ::kill(pid, SIGTERM);
            ::waitpid(pid, &status, 0);
            return false;
        }
        pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid) break;
        if (w < 0) {
            err_out = "waitpid() failed";
            return false;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(180));
        std::error_code sz_ec;
        const std::uint64_t cur = fs::exists(part_path, sz_ec) ? fs::file_size(part_path, sz_ec) : last_bytes;
        const auto now = Clock::now();
        const double dt = std::chrono::duration<double>(now - last_tick).count();
        if (dt >= 0.18) {
            const std::uint64_t delta = (cur > last_bytes) ? (cur - last_bytes) : 0;
            const double mbps = (static_cast<double>(delta) / (1024.0 * 1024.0)) / dt;
            std::lock_guard<std::mutex> lock(mu_);
            prog_.file_bytes = cur;
            prog_.total_bytes = completed_before + cur;
            prog_.speed_mbps = mbps;
            last_tick = now;
            last_bytes = cur;
        }
    }

    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        err_out = (code == 127)
            ? "curl not found on PATH (install curl to download weights on Linux)"
            : ("Download failed for " + final_path.filename().string() + " (curl exit " + std::to_string(code) + ")");
        return false;
    }

    std::error_code rec;
    fs::remove(final_path, rec);
    fs::rename(part_path, final_path, rec);
    if (rec) {
        err_out = "Failed to finalize " + final_path.filename().string() + ": " + rec.message();
        return false;
    }
    return true;
#endif
}

}  // namespace studio
