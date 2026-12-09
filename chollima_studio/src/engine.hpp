#pragma once

#include "tts_plugin_api.h"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace studio {

struct HardwareInfo {
    bool probed = false;
    bool has_gpu = false;
    bool discrete_gpu = false;
    std::uint64_t vram_bytes = 0;
    double vram_gib = 0.0;
    std::string gpu_name;
    std::string recommended_model_id = "chollima2-int8";
    std::string recommendation_reason;
};

struct EngineStatus {
    bool ready = false;
    bool starting = false;
    std::string model_id = "chollima2-int8";
    std::string model_name = "Chollima 2";
    std::string family = "chollima";
    std::string device;
    std::string device_mode = "auto";
    std::string weights = "int8";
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

class StudioEngine {
public:
    StudioEngine(std::filesystem::path exe_dir,
                 std::filesystem::path chollima_shaders,
                 std::filesystem::path moss_shaders);
    ~StudioEngine();

    StudioEngine(const StudioEngine&) = delete;
    StudioEngine& operator=(const StudioEngine&) = delete;

    void load_async(const std::string& model_id,
                    const std::filesystem::path& assets_dir,
                    const std::string& device_mode = "auto");
    void shutdown();

    HardwareInfo probe_hardware();
    EngineStatus status() const;
    std::vector<std::pair<std::uint32_t, std::string>> speakers() const;
    std::vector<std::string> emotions() const;

    SynthOutput synthesize(const SynthParams& params);

    static void save_wav_pcm16(const std::filesystem::path& path,
                               const std::vector<float>& pcm,
                               std::uint32_t sample_rate);

private:
    struct LoadedPlugin {
        void* lib = nullptr;
        PfnTtsCreate create = nullptr;
        PfnTtsDestroy destroy = nullptr;
        PfnTtsGetInfo get_info = nullptr;
        PfnTtsGetSpeakers get_speakers = nullptr;
        PfnTtsGetEmotions get_emotions = nullptr;
        PfnTtsSynthesize synthesize = nullptr;
        PfnTtsFreeResult free_result = nullptr;
        PfnTtsProbeHardware probe_hardware = nullptr;
        std::string family;
    };

    void unload_locked();
    LoadedPlugin open_plugin(const std::string& family);
    void load_internal(std::string model_id,
                       std::filesystem::path assets_dir,
                       std::string device_mode,
                       std::uint64_t gen_id);

    std::filesystem::path exe_dir_;
    std::filesystem::path chollima_shaders_;
    std::filesystem::path moss_shaders_;

    mutable std::mutex status_mu_;
    EngineStatus status_;
    std::vector<std::pair<std::uint32_t, std::string>> cached_speakers_;
    std::vector<std::string> cached_emotions_;

    std::mutex synth_mu_;
    std::atomic<std::uint64_t> load_gen_{0};
    std::thread loader_thread_;

    std::map<std::string, LoadedPlugin> plugin_cache_;
    LoadedPlugin plugin_;
    TtsEngineHandle* handle_ = nullptr;
};

}  // namespace studio
