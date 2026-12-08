#pragma once

#include "assets.hpp"
#include "gpu.hpp"
#include "qwen3_cpu_decoder.hpp"
#include "qwen3_cpu_talker.hpp"
#include "qwen3_decoder.hpp"
#include "qwen3_talker.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace studio {

struct EngineStatus {
    bool ready = false;
    bool starting = false;
    std::string device;
    std::string device_mode = "auto";
    std::string weights = "fp16";
    std::string vocoder = "istftnet3-48k";
    std::uint32_t sample_rate = 48000;
    bool tensor_cores = false;
    std::string error;
};

struct SynthParams {
    std::string text;
    std::uint32_t speaker_id = 31;
    std::uint32_t emotion_id = 0;
    float energy = 0.734189f;
    float style_strength = 1.0f;
    float temperature = 0.9f;
    float top_p = 1.0f;
    std::uint32_t top_k = 50;
    float repetition_penalty = 1.05f;
    float subtalker_temperature = 0.9f;
    float subtalker_top_p = 1.0f;
    std::uint32_t subtalker_top_k = 50;
    std::uint32_t max_frames = 400;
    std::uint64_t seed = 42;
};

struct SynthOutput {
    std::vector<float> pcm;
    std::uint32_t sample_rate = 48000;
    std::size_t frames = 0;
    double duration = 0.0;
    double gen_sec = 0.0;
    double dec_sec = 0.0;
    double rtf = 0.0;
    bool ended = true;
    std::string speaker_name;
    std::string emotion_name;
};

class ChollimaEngine {
public:
    ChollimaEngine(std::filesystem::path assets_dir, std::filesystem::path shaders_dir);
    ~ChollimaEngine();

    ChollimaEngine(const ChollimaEngine&) = delete;
    ChollimaEngine& operator=(const ChollimaEngine&) = delete;

    void start_async(const std::string& device_mode = "auto");
    void shutdown();

    EngineStatus status() const;
    std::vector<std::pair<std::uint32_t, std::string>> speakers() const;
    std::vector<std::string> emotions() const;

    SynthOutput synthesize(const SynthParams& params);

    static void save_wav_pcm16(const std::filesystem::path& path,
                               const std::vector<float>& pcm,
                               std::uint32_t sample_rate);

private:
    void load_internal(std::string device_mode, std::uint64_t gen_id);

    std::filesystem::path assets_dir_;
    std::filesystem::path shaders_dir_;

    mutable std::mutex status_mu_;
    EngineStatus status_;

    std::mutex synth_mu_;
    std::atomic<std::uint64_t> load_gen_{0};
    std::thread loader_thread_;

    // Directly owned in-process Chollima FP16 + iSTFTNet3 model objects (zero subprocesses)
    std::unique_ptr<moss::Tokenizer> tokenizer_;
    std::unique_ptr<moss::TensorStore> weights_;
    bool native_cpu_ = false;
    std::optional<moss::Gpu> gpu_;
    std::unique_ptr<moss::Qwen3Talker> gpu_talker_;
    std::unique_ptr<moss::Qwen3Decoder> gpu_decoder_;
    std::unique_ptr<moss::CpuQwen3Talker> cpu_talker_;
    std::unique_ptr<moss::CpuQwen3Decoder> cpu_decoder_;
};

}  // namespace studio
