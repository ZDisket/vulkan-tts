#include "http_server.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidSock = INVALID_SOCKET;
inline void close_socket(NativeSocket s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using NativeSocket = int;
constexpr NativeSocket kInvalidSock = -1;
inline void close_socket(NativeSocket s) { ::close(s); }
#endif

namespace studio {
namespace {

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 206: return "Partial Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 416: return "Range Not Satisfiable";
        default: return "Internal Server Error";
    }
}

bool send_all(NativeSocket s, const char* data, std::size_t len) {
    std::size_t sent = 0;
    while (sent < len) {
        const int chunk = static_cast<int>(std::min<std::size_t>(len - sent, 65536));
        const int n = ::send(s, data + sent, chunk, 0);
        if (n <= 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

}  // namespace

LoopbackHttpServer::LoopbackHttpServer() {
#ifdef _WIN32
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
}

LoopbackHttpServer::~LoopbackHttpServer() {
    stop();
#ifdef _WIN32
    WSACleanup();
#endif
}

bool LoopbackHttpServer::start(std::uint16_t preferred_port, Handler handler) {
    handler_ = std::move(handler);
    NativeSocket s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == kInvalidSock) return false;

    int opt = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(preferred_port);

    if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        if (preferred_port != 0) {
            addr.sin_port = 0;
            if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
                close_socket(s);
                return false;
            }
        } else {
            close_socket(s);
            return false;
        }
    }

    socklen_t alen = sizeof(addr);
    if (::getsockname(s, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) {
        close_socket(s);
        return false;
    }
    port_ = ntohs(addr.sin_port);

    if (::listen(s, 32) != 0) {
        close_socket(s);
        return false;
    }

    listen_sock_ = static_cast<std::intptr_t>(s);
    running_.store(true);
    accept_thread_ = std::thread(&LoopbackHttpServer::accept_loop, this);
    return true;
}

void LoopbackHttpServer::stop() {
    if (!running_.exchange(false)) return;
    if (listen_sock_ != static_cast<std::intptr_t>(kInvalidSock)) {
        auto s = static_cast<NativeSocket>(listen_sock_);
#ifdef _WIN32
        ::shutdown(s, SD_BOTH);
#else
        ::shutdown(s, SHUT_RDWR);
#endif
        close_socket(s);
        listen_sock_ = static_cast<std::intptr_t>(kInvalidSock);
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
}

void LoopbackHttpServer::accept_loop() {
    while (running_.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        NativeSocket c = ::accept(static_cast<NativeSocket>(listen_sock_),
                                  reinterpret_cast<sockaddr*>(&cli), &clen);
        if (c == kInvalidSock) {
            if (!running_.load()) break;
            continue;
        }
#ifdef _WIN32
        // Use an explicit 16 MiB stack reserve on Windows so deep Vulkan driver
        // shader compilation (nvoglv64.dll) inside synthesis requests never overflows.
        struct ClientArg {
            LoopbackHttpServer* self;
            std::intptr_t sock;
        };
        auto* arg = new ClientArg{this, static_cast<std::intptr_t>(c)};
        HANDLE th = CreateThread(
            nullptr,
            16u * 1024u * 1024u,
            [](LPVOID param) -> DWORD {
                auto* a = static_cast<ClientArg*>(param);
                auto* self = a->self;
                const auto sock = a->sock;
                delete a;
                self->handle_client(sock);
                return 0;
            },
            arg,
            STACK_SIZE_PARAM_IS_A_RESERVATION,
            nullptr);
        if (th) {
            CloseHandle(th);
        } else {
            delete arg;
            close_socket(c);
        }
#else
        std::thread([this, sock = static_cast<std::intptr_t>(c)]() {
            handle_client(sock);
        }).detach();
#endif
    }
}

void LoopbackHttpServer::handle_client(std::intptr_t sock_raw) {
    NativeSocket s = static_cast<NativeSocket>(sock_raw);
    std::string raw;
    raw.reserve(4096);
    char buf[4096];

    std::size_t header_end = std::string::npos;
    while (header_end == std::string::npos && raw.size() < 65536) {
        int n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) { close_socket(s); return; }
        raw.append(buf, static_cast<std::size_t>(n));
        header_end = raw.find("\r\n\r\n");
    }
    if (header_end == std::string::npos) { close_socket(s); return; }

    HttpRequest req;
    std::istringstream hs(raw.substr(0, header_end));
    std::string req_line;
    std::getline(hs, req_line);
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();
    {
        std::istringstream rl(req_line);
        std::string target;
        rl >> req.method >> target;
        const auto qpos = target.find('?');
        if (qpos == std::string::npos) {
            req.path = target;
        } else {
            req.path = target.substr(0, qpos);
            req.query = target.substr(qpos + 1);
        }
    }

    std::string hline;
    std::size_t content_length = 0;
    while (std::getline(hs, hline)) {
        if (!hline.empty() && hline.back() == '\r') hline.pop_back();
        const auto colon = hline.find(':');
        if (colon == std::string::npos) continue;
        std::string k = to_lower(hline.substr(0, colon));
        std::string v = hline.substr(colon + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
        if (k == "content-length") {
            try { content_length = std::stoull(v); } catch (...) {}
        }
        req.headers[std::move(k)] = std::move(v);
    }

    req.body = raw.substr(header_end + 4);
    if (content_length > 16 * 1024 * 1024) {
        close_socket(s);
        return;
    }
    while (req.body.size() < content_length) {
        int n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.body.append(buf, static_cast<std::size_t>(n));
    }
    if (req.body.size() > content_length && content_length > 0) {
        req.body.resize(content_length);
    }

    HttpResponse resp;
    try {
        resp = handler_(req);
    } catch (const std::exception& e) {
        resp.status = 500;
        resp.content_type = "application/json; charset=utf-8";
        resp.body = std::string("{\"ok\":false,\"error\":\"") + e.what() + "\"}";
    } catch (...) {
        resp.status = 500;
        resp.content_type = "application/json; charset=utf-8";
        resp.body = "{\"ok\":false,\"error\":\"Unexpected internal error during request\"}";
    }

    if (!resp.file_path.empty()) {
        std::error_code ec;
        const auto fsize = std::filesystem::file_size(resp.file_path, ec);
        if (ec) {
            std::string msg = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            send_all(s, msg.data(), msg.size());
            close_socket(s);
            return;
        }

        std::uint64_t r_start = 0;
        std::uint64_t r_end = fsize > 0 ? fsize - 1 : 0;
        bool partial = false;
        auto it = req.headers.find("range");
        if (it != req.headers.end() && it->second.rfind("bytes=", 0) == 0 && fsize > 0) {
            std::string spec = it->second.substr(6);
            const auto dash = spec.find('-');
            if (dash != std::string::npos) {
                std::string s0 = spec.substr(0, dash);
                std::string s1 = spec.substr(dash + 1);
                try {
                    if (!s0.empty()) r_start = std::stoull(s0);
                    if (!s1.empty()) r_end = std::min<std::uint64_t>(fsize - 1, std::stoull(s1));
                    if (r_start <= r_end && r_start < fsize) partial = true;
                } catch (...) {}
            }
        }

        const std::uint64_t out_len = fsize > 0 ? (r_end - r_start + 1) : 0;
        std::ostringstream oss;
        oss << "HTTP/1.1 " << (partial ? 206 : 200) << " " << status_text(partial ? 206 : 200) << "\r\n"
            << "Content-Type: " << resp.content_type << "\r\n"
            << "Accept-Ranges: bytes\r\n"
            << "Content-Length: " << out_len << "\r\n";
        if (partial) {
            oss << "Content-Range: bytes " << r_start << "-" << r_end << "/" << fsize << "\r\n";
        }
        for (const auto& [k, v] : resp.extra_headers) {
            oss << k << ": " << v << "\r\n";
        }
        oss << "Connection: close\r\n\r\n";
        std::string hdr = oss.str();
        if (send_all(s, hdr.data(), hdr.size()) && out_len > 0) {
            std::ifstream in(resp.file_path, std::ios::binary);
            in.seekg(static_cast<std::streamoff>(r_start));
            std::vector<char> chunk(65536);
            std::uint64_t rem = out_len;
            while (rem > 0 && in) {
                const auto want = static_cast<std::streamsize>(std::min<std::uint64_t>(rem, chunk.size()));
                in.read(chunk.data(), want);
                const auto got = static_cast<std::size_t>(in.gcount());
                if (got == 0) break;
                if (!send_all(s, chunk.data(), got)) break;
                rem -= got;
            }
        }
        close_socket(s);
        return;
    }

    std::ostringstream oss;
    oss << "HTTP/1.1 " << resp.status << " " << status_text(resp.status) << "\r\n"
        << "Content-Type: " << resp.content_type << "\r\n"
        << "Content-Length: " << resp.body.size() << "\r\n"
        << "Cache-Control: no-store\r\n";
    for (const auto& [k, v] : resp.extra_headers) {
        oss << k << ": " << v << "\r\n";
    }
    oss << "Connection: close\r\n\r\n";
    std::string hdr = oss.str();
    if (send_all(s, hdr.data(), hdr.size()) && !resp.body.empty()) {
        send_all(s, resp.body.data(), resp.body.size());
    }
    close_socket(s);
}

}  // namespace studio
