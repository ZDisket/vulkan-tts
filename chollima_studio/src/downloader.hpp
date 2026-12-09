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

struct ModelProfile {
    std::string id;              // "chollima2-fp16", "chollima2-int8", "chollima-fp16", "moss-int8", "moss-fp16"
    std::string family;          // "chollima" | "moss"
    std::string name;            // "Chollima 2" | "Chollima (0.6B)" | "MOSS-TTS-PNY"
    std::string precision;       // "fp16" | "int8"
    std::string precision_label; // "Full FP16" | "Mixed-B" | "FP16" | "INT8"
    bool legacy = false;
    std::string hf_repo;         // "ZDisket/Chollima-2" | "ZDisket/Chollima" | "ZDisket/moss-tts-pny-vulkan"
    std::string subdir;          // "chollima2" | "chollima" | "moss"
    double gpu_rtf = 0.0;
    double cpu_rtf = 0.0;
    double vram_gib = 0.0;
    double gpu_ram_gib = 0.0;
    double cpu_ram_gib = 0.0;
    std::vector<ModelFileSpec> files;
};

struct DownloadProgress {
    bool active = false;
    bool done = false;
    bool cancelled = false;
    std::string model_id;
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
    ModelDownloader(std::filesystem::path chollima2_dir,
                    std::filesystem::path chollima_dir,
                    std::filesystem::path moss_dir);
    ~ModelDownloader();

    static const std::vector<ModelProfile>& profiles();
    static const ModelProfile* find_profile(const std::string& id);
    static std::uint64_t total_profile_bytes(const ModelProfile& p);

    std::filesystem::path dir_for(const std::string& model_id) const;
    bool is_ready(const std::string& model_id) const;
    std::size_t missing_count(const std::string& model_id) const;
    std::uint64_t missing_bytes(const std::string& model_id) const;

    void start(const std::string& model_id, std::function<void(const std::string&)> on_complete);
    void cancel();
    DownloadProgress progress() const;

private:
    void run(ModelProfile profile, std::function<void(const std::string&)> on_complete);
    bool download_one(const std::string& url,
                      const std::filesystem::path& final_path,
                      std::uint64_t expected_bytes,
                      std::uint64_t completed_before,
                      std::string& err_out);

    std::filesystem::path chollima2_dir_;
    std::filesystem::path chollima_dir_;
    std::filesystem::path moss_dir_;
    mutable std::mutex mu_;
    DownloadProgress prog_;
    std::atomic<bool> cancel_req_{false};
    std::thread worker_;
};

}  // namespace studio
