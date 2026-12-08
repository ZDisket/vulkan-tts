#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace studio {

struct ModelFileSpec {
    std::string filename;
    std::uint64_t expected_bytes;
};

struct DownloadProgress {
    bool active = false;
    bool done = false;
    bool cancelled = false;
    std::string error;
    std::string current_file;
    std::size_t file_index = 0;
    std::size_t file_count = 0;
    std::uint64_t file_bytes = 0;
    std::uint64_t file_total = 0;
    std::uint64_t total_bytes = 0;
    std::uint64_t total_expected = 0;
    double speed_mbps = 0.0;
};

class ModelDownloader {
public:
    explicit ModelDownloader(std::filesystem::path assets_dir);
    ~ModelDownloader();

    static const std::vector<ModelFileSpec>& manifest();
    static std::uint64_t total_manifest_bytes();

    bool assets_ready() const;
    std::size_t missing_count() const;
    std::uint64_t missing_bytes() const;

    void start(std::function<void()> on_complete);
    void cancel();
    DownloadProgress progress() const;

private:
    void run(std::function<void()> on_complete);
    bool download_one(const std::string& url,
                      const std::filesystem::path& final_path,
                      std::uint64_t expected_bytes,
                      std::uint64_t completed_before,
                      std::string& err_out);

    std::filesystem::path assets_dir_;
    mutable std::mutex mu_;
    DownloadProgress prog_;
    std::atomic<bool> cancel_req_{false};
    std::thread worker_;
};

}  // namespace studio
