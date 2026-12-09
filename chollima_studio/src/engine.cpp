#include "engine.hpp"
#include "downloader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace studio {
namespace {

namespace fs = std::filesystem;

const std::vector<std::pair<std::uint32_t, std::string>>& default_speakers_list() {
    static const std::vector<std::pair<std::uint32_t, std::string>> kSpeakers = {
        {0, "Apple Bloom"}, {1, "Applejack"}, {2, "Autumn Blaze"}, {3, "Big Mac"},
        {4, "Cadance"}, {5, "Celestia"}, {6, "Cheerilee"}, {7, "Chrysalis"},
        {8, "Cozy Glow"}, {9, "Diamond Tiara"}, {10, "Discord"}, {11, "Fluttershy"},
        {12, "Goldie Delicious"}, {13, "Granny Smith"}, {14, "Luna"}, {15, "Maud"},
        {16, "Mrs. Cake"}, {17, "Pinkie"}, {18, "Rainbow"}, {19, "Rarity"},
        {20, "Scootaloo"}, {21, "Shining Armor"}, {22, "Spike"}, {23, "Spitfire"},
        {24, "Starlight"}, {25, "Sunburst"}, {26, "Sunset Shimmer"}, {27, "Sweetie Belle"},
        {28, "Thorax"}, {29, "Tirek"}, {30, "Trixie"}, {31, "Twilight"},
        {32, "Zecora"}, {33, "Demo"}, {34, "Engineer"}, {35, "Heavy"},
        {36, "Medic"}, {37, "Merasmus"}, {38, "Pauling"}, {39, "Scout"},
        {40, "Sniper"}, {41, "Soldier"}, {42, "Spy"}, {43, "Announcer"},
    };
    return kSpeakers;
}

const std::vector<std::string>& default_emotions_list(const std::string& family) {
    static const std::vector<std::string> kChollima = {
        "Neutral", "Happy", "Sad", "Angry", "Annoyed",
        "Fearful", "Surprised", "Disgusted", "Whispering", "Nonverbal", "Shouting",
    };
    static const std::vector<std::string> kMoss = {
        "Neutral", "Happy", "Sad", "Angry", "Annoyed", "Fearful",
        "Surprised", "Calm", "Disgusted", "Whispering", "Nonverbal", "Shouting",
    };
    return (family == "moss") ? kMoss : kChollima;
}

void put_le(std::ostream& out, std::uint32_t number, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) {
        out.put(static_cast<char>((number >> (i * 8)) & 0xffu));
    }
}

}  // namespace

StudioEngine::StudioEngine(fs::path exe_dir, fs::path chollima_shaders, fs::path moss_shaders)
    : exe_dir_(std::move(exe_dir)),
      chollima_shaders_(std::move(chollima_shaders)),
      moss_shaders_(std::move(moss_shaders)),
      cached_speakers_(default_speakers_list()),
      cached_emotions_(default_emotions_list("chollima")) {}

StudioEngine::~StudioEngine() {
    shutdown();
}

void StudioEngine::unload_locked() {
    if (handle_ && plugin_.destroy) {
        plugin_.destroy(handle_);
        handle_ = nullptr;
    }
    // Keep plugin DLLs loaded in plugin_cache_ for process lifetime so we never
    // call FreeLibrary() on a DLL with a live static ThreadPool (which deadlocks
    // the Windows Loader Lock in DllMain). plugin_.destroy() already frees 100%
    // of VRAM, mapped files, and model state.
    plugin_ = LoadedPlugin{};
}

void StudioEngine::shutdown() {
    load_gen_.fetch_add(1);
    if (loader_thread_.joinable()) loader_thread_.join();
    std::lock_guard<std::mutex> lock(synth_mu_);
    unload_locked();
    std::lock_guard<std::mutex> sl(status_mu_);
    status_.ready = false;
    status_.starting = false;
}

StudioEngine::LoadedPlugin StudioEngine::open_plugin(const std::string& family) {
    if (auto it = plugin_cache_.find(family); it != plugin_cache_.end()) {
        return it->second;
    }
    const std::string base = (family == "moss") ? "moss_engine" : "chollima_engine";
#ifdef _WIN32
    const fs::path lib_path = exe_dir_ / (base + ".dll");
    HMODULE mod = LoadLibraryW(lib_path.c_str());
    if (!mod) {
        throw std::runtime_error("Failed to load " + lib_path.filename().string() +
                                 " (Win32 err " + std::to_string(GetLastError()) + ")");
    }
    auto sym = [&](const char* name) -> void* {
        void* p = reinterpret_cast<void*>(GetProcAddress(mod, name));
        if (!p) throw std::runtime_error(std::string("Missing symbol ") + name + " in " + base);
        return p;
    };
#else
    const fs::path lib_path = exe_dir_ / ("lib" + base + ".so");
    void* mod = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!mod) {
        const char* e = dlerror();
        throw std::runtime_error("Failed to load " + lib_path.string() + ": " + (e ? e : "unknown"));
    }
    auto sym = [&](const char* name) -> void* {
        void* p = dlsym(mod, name);
        if (!p) throw std::runtime_error(std::string("Missing symbol ") + name + " in " + base);
        return p;
    };
#endif

    LoadedPlugin pl;
    pl.lib = mod;
    pl.family = family;
    pl.create = reinterpret_cast<PfnTtsCreate>(sym("tts_create"));
    pl.destroy = reinterpret_cast<PfnTtsDestroy>(sym("tts_destroy"));
    pl.get_info = reinterpret_cast<PfnTtsGetInfo>(sym("tts_get_info"));
    pl.get_speakers = reinterpret_cast<PfnTtsGetSpeakers>(sym("tts_get_speakers"));
    pl.get_emotions = reinterpret_cast<PfnTtsGetEmotions>(sym("tts_get_emotions"));
    pl.synthesize = reinterpret_cast<PfnTtsSynthesize>(sym("tts_synthesize"));
    pl.free_result = reinterpret_cast<PfnTtsFreeResult>(sym("tts_free_result"));
#ifdef _WIN32
    pl.probe_hardware = reinterpret_cast<PfnTtsProbeHardware>(GetProcAddress(mod, "tts_probe_hardware"));
#else
    pl.probe_hardware = reinterpret_cast<PfnTtsProbeHardware>(dlsym(mod, "tts_probe_hardware"));
#endif
    plugin_cache_[family] = pl;
    return pl;
}

HardwareInfo StudioEngine::probe_hardware() {
    HardwareInfo info;
    try {
        std::lock_guard<std::mutex> lock(synth_mu_);
        auto pl = open_plugin("chollima");
        if (pl.probe_hardware) {
            TtsHardwareInfo raw{};
            if (pl.probe_hardware(&raw)) {
                info.probed = true;
                info.has_gpu = raw.has_gpu != 0;
                info.discrete_gpu = raw.discrete_gpu != 0;
                info.vram_bytes = raw.vram_bytes;
                info.vram_gib = static_cast<double>(raw.vram_bytes) / (1024.0 * 1024.0 * 1024.0);
                info.gpu_name = raw.gpu_name;
            }
        }
    } catch (...) {}

    // Full FP16 peaks at 3.45 GiB VRAM; recommend Full FP16 when GPU has >= 7.5 GiB (8 GB+ class)
    // so there is plenty of headroom for OS/desktop/apps. Otherwise recommend Mixed-B (2.15 GiB VRAM,
    // faster on GPU & CPU, and near-lossless FP16 acoustic quality).
    if (info.has_gpu && info.vram_gib >= 7.5) {
        info.recommended_model_id = "chollima2-fp16";
        info.recommendation_reason =
            "Plenty of VRAM detected — Full FP16 (3.45 GiB peak) fits with generous headroom. Mixed-B is also available for faster speed.";
    } else if (info.has_gpu && info.vram_gib >= 3.0) {
        info.recommended_model_id = "chollima2-int8";
        info.recommendation_reason =
            "Best fit for your GPU VRAM — Mixed-B uses only 2.15 GiB peak VRAM with FP16 Code Predictor quality and faster speed.";
    } else if (info.has_gpu) {
        info.recommended_model_id = "chollima2-int8";
        info.recommendation_reason =
            "Limited VRAM detected — Mixed-B (2.15 GiB VRAM / 2.79 GiB CPU RAM) is the comfiest Chollima 2 choice.";
    } else {
        info.recommended_model_id = "chollima2-int8";
        info.recommendation_reason =
            "No dedicated Vulkan GPU detected — Mixed-B runs faster than real-time on Native CPU (1.41x RT, 2.79 GiB RAM).";
    }
    return info;
}

void StudioEngine::load_async(const std::string& model_id,
                              const fs::path& assets_dir,
                              const std::string& device_mode) {
    const auto* prof = ModelDownloader::find_profile(model_id);
    if (!prof) return;
    const auto gen = load_gen_.fetch_add(1) + 1;
    if (loader_thread_.joinable()) loader_thread_.join();
    {
        std::lock_guard<std::mutex> sl(status_mu_);
        status_.ready = false;
        status_.starting = true;
        status_.model_id = prof->id;
        status_.model_name = prof->name;
        status_.family = prof->family;
        status_.weights = prof->precision;
        status_.device_mode = device_mode;
        status_.error.clear();
        cached_emotions_ = default_emotions_list(prof->family);
    }
    loader_thread_ = std::thread([this, id = prof->id, assets_dir, device_mode, gen]() {
        load_internal(id, assets_dir, device_mode, gen);
    });
}

void StudioEngine::load_internal(std::string model_id,
                                 fs::path assets_dir,
                                 std::string device_mode,
                                 std::uint64_t gen_id) {
    std::lock_guard<std::mutex> lock(synth_mu_);
    if (load_gen_.load() != gen_id) return;

    const auto* prof = ModelDownloader::find_profile(model_id);
    if (!prof) return;

    // Release previous in-process model & VRAM cleanly before loading the new model
    unload_locked();

    try {
        plugin_ = open_plugin(prof->family);
        const fs::path shaders = (prof->family == "moss") ? moss_shaders_ : chollima_shaders_;
        char err[512]{};
        handle_ = plugin_.create(
            assets_dir.string().c_str(),
            shaders.string().c_str(),
            device_mode.c_str(),
            prof->precision.c_str(),
            err,
            sizeof(err));
        if (!handle_) {
            throw std::runtime_error(err[0] ? err : "Failed to initialize TTS engine");
        }

        TtsEngineInfo info{};
        plugin_.get_info(handle_, &info);

        std::vector<TtsSpeakerEntry> raw_spks(256);
        const size_t nspk = plugin_.get_speakers(handle_, raw_spks.data(), raw_spks.size());
        std::vector<std::pair<std::uint32_t, std::string>> spks;
        for (size_t i = 0; i < nspk; ++i) {
            spks.emplace_back(raw_spks[i].id, std::string(raw_spks[i].name));
        }
        std::sort(spks.begin(), spks.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<const char*> raw_emos(32);
        const size_t nemo = plugin_.get_emotions(handle_, raw_emos.data(), raw_emos.size());
        std::vector<std::string> emos;
        for (size_t i = 0; i < nemo; ++i) emos.emplace_back(raw_emos[i]);

        EngineStatus st;
        st.ready = true;
        st.starting = false;
        st.model_id = prof->id;
        st.model_name = prof->name;
        st.family = prof->family;
        st.device = info.device;
        st.device_mode = device_mode;
        st.weights = info.weights;
        st.vocoder = info.vocoder;
        st.sample_rate = info.sample_rate;
        st.tensor_cores = info.tensor_cores != 0;

        std::lock_guard<std::mutex> sl(status_mu_);
        status_ = std::move(st);
        if (!spks.empty()) cached_speakers_ = std::move(spks);
        if (!emos.empty()) cached_emotions_ = std::move(emos);
    } catch (const std::exception& e) {
        unload_locked();
        std::lock_guard<std::mutex> sl(status_mu_);
        status_.ready = false;
        status_.starting = false;
        status_.error = e.what();
    } catch (...) {
        unload_locked();
        std::lock_guard<std::mutex> sl(status_mu_);
        status_.ready = false;
        status_.starting = false;
        status_.error = "Unexpected internal error while loading model";
    }
}

EngineStatus StudioEngine::status() const {
    std::lock_guard<std::mutex> sl(status_mu_);
    return status_;
}

std::vector<std::pair<std::uint32_t, std::string>> StudioEngine::speakers() const {
    std::lock_guard<std::mutex> sl(status_mu_);
    return cached_speakers_;
}

std::vector<std::string> StudioEngine::emotions() const {
    std::lock_guard<std::mutex> sl(status_mu_);
    return cached_emotions_;
}

SynthOutput StudioEngine::synthesize(const SynthParams& p) {
    std::lock_guard<std::mutex> lock(synth_mu_);
    if (!handle_ || !plugin_.synthesize) {
        throw std::runtime_error("Model engine is not loaded yet");
    }

    TtsSynthRequest req{};
    req.text = p.text.c_str();
    req.speaker_id = p.speaker_id;
    req.emotion_id = p.emotion_id;
    req.energy = p.energy;
    req.style_strength = p.style_strength;
    req.temperature = p.temperature;
    req.top_p = p.top_p;
    req.top_k = p.top_k;
    req.repetition_penalty = p.repetition_penalty;
    req.subtalker_temperature = p.subtalker_temperature;
    req.subtalker_top_p = p.subtalker_top_p;
    req.subtalker_top_k = p.subtalker_top_k;
    req.max_frames = p.max_frames;
    req.seed = p.seed;

    TtsSynthResult res{};
    char err[512]{};
    if (!plugin_.synthesize(handle_, &req, &res, err, sizeof(err))) {
        throw std::runtime_error(err[0] ? err : "Synthesis failed");
    }

    SynthOutput out;
    out.pcm.assign(res.pcm, res.pcm + res.pcm_len);
    out.sample_rate = res.sample_rate;
    out.frames = res.frames;
    out.duration = res.duration;
    out.gen_sec = res.gen_sec;
    out.dec_sec = res.dec_sec;
    out.rtf = res.rtf;
    out.ended = res.ended != 0;
    out.speaker_name = res.speaker_name;
    out.emotion_name = res.emotion_name;
    plugin_.free_result(&res);
    return out;
}

void StudioEngine::save_wav_pcm16(const fs::path& path,
                                  const std::vector<float>& pcm,
                                  std::uint32_t sample_rate) {
    const auto length = static_cast<std::uint32_t>(pcm.size() * 2);
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write("RIFF", 4);
    put_le(out, length + 36, 4);
    out.write("WAVEfmt ", 8);
    put_le(out, 16, 4);
    put_le(out, 1, 2);
    put_le(out, 1, 2);
    put_le(out, sample_rate, 4);
    put_le(out, sample_rate * 2, 4);
    put_le(out, 2, 2);
    put_le(out, 16, 2);
    out.write("data", 4);
    put_le(out, length, 4);

    std::array<std::int16_t, 4096> buf;
    std::size_t off = 0;
    while (off < pcm.size()) {
        const std::size_t n = std::min(buf.size(), pcm.size() - off);
        for (std::size_t i = 0; i < n; ++i) {
            float v = std::clamp(pcm[off + i], -1.0f, 1.0f);
            float scaled = std::clamp(v * 32768.0f, -32768.0f, 32767.0f);
            buf[i] = static_cast<std::int16_t>(std::lrintf(scaled));
        }
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(2 * n));
        off += n;
    }
}

}  // namespace studio
