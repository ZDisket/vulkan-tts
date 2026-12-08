#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <thread>

namespace studio {

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::map<std::string, std::string> headers;  // lowercase keys
    std::string body;
};

struct HttpResponse {
    int status = 200;
    std::string content_type = "application/json; charset=utf-8";
    std::string body;
    std::map<std::string, std::string> extra_headers;
    std::filesystem::path file_path;  // if non-empty, stream file (supports Range)
};

class LoopbackHttpServer {
public:
    using Handler = std::function<HttpResponse(const HttpRequest&)>;

    LoopbackHttpServer();
    ~LoopbackHttpServer();

    bool start(std::uint16_t preferred_port, Handler handler);
    void stop();
    std::uint16_t port() const noexcept { return port_; }

private:
    void accept_loop();
    void handle_client(std::intptr_t sock);

    Handler handler_;
    std::intptr_t listen_sock_ = -1;
    std::uint16_t port_ = 0;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
};

}  // namespace studio
