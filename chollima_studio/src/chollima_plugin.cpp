#include "tts_plugin_api.h"

#include "assets.hpp"
#include "cpu_ops.hpp"
#include "gpu.hpp"
#include "qwen3_cpu_decoder.hpp"
#include "qwen3_cpu_talker.hpp"
#include "qwen3_decoder.hpp"
#include "qwen3_talker.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

void copy_str(char* dst, size_t cap, const std::string& src) {
    if (!dst || cap == 0) return;
    size_t n = std::min(cap - 1, src.size());
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

std::string native_cpu_label() {
    std::ostringstream oss;
    oss << "Native CPU (" << moss::cpu::isa_name(moss::cpu::detected_isa()) << ", "
        << moss::cpu::shared_pool().size() << " threads)";
    return oss.str();
}

bool has_hardware_gpu() {
    try {
        for (const auto& d : moss::Gpu::devices()) {
            if (d.hardware_gpu) return true;
        }
    } catch (...) {}
    return false;
}

}  // namespace

struct TtsEngineHandle {
    std::unique_ptr<moss::Tokenizer> tokenizer;
    std::unique_ptr<moss::TensorStore> weights;
    bool native_cpu = false;
    std::optional<moss::Gpu> gpu;
    std::unique_ptr<moss::Qwen3Talker> gpu_talker;
    std::unique_ptr<moss::Qwen3Decoder> gpu_decoder;
    std::unique_ptr<moss::CpuQwen3Talker> cpu_talker;
    std::unique_ptr<moss::CpuQwen3Decoder> cpu_decoder;
    std::string weights_name;
    std::string device_label;
};

extern "C" {

TTS_PLUGIN_EXPORT TtsEngineHandle* tts_create(
    const char* assets_dir_c,
    const char* shaders_dir_c,
    const char* device_mode_c,
    const char* weights_c,
    char* err_buf,
    size_t err_cap) {
    try {
        const fs::path assets_dir(assets_dir_c ? assets_dir_c : "");
        const fs::path shaders_dir(shaders_dir_c ? shaders_dir_c : "");
        const std::string device_mode = device_mode_c ? device_mode_c : "auto";
        const std::string wname = (weights_c && std::string(weights_c) == "int8") ? "int8" : "fp16";

        auto h = std::make_unique<TtsEngineHandle>();
        h->weights_name = wname;
        h->tokenizer = std::make_unique<moss::Tokenizer>(assets_dir);
        h->weights = std::make_unique<moss::TensorStore>(
            assets_dir / (wname == "int8" ? "qwen3-int8" : "qwen3-f16"));

        bool use_cpu = (device_mode == "cpu");
        if (device_mode == "auto") use_cpu = !has_hardware_gpu();

        auto load_cpu = [&]() {
            h->native_cpu = true;
            h->cpu_talker = std::make_unique<moss::CpuQwen3Talker>(*h->weights, h->tokenizer->speakers());
            h->cpu_decoder = std::make_unique<moss::CpuQwen3Decoder>(assets_dir, moss::Qwen3VocoderMode::IstftNet3);
            h->device_label = native_cpu_label();
        };

        if (use_cpu) {
            load_cpu();
        } else {
            try {
                h->native_cpu = false;
                h->gpu.emplace(shaders_dir, moss::DevicePreference::Gpu);
                h->gpu_talker = std::make_unique<moss::Qwen3Talker>(*h->weights, *h->gpu, h->tokenizer->speakers());
                h->gpu_decoder = std::make_unique<moss::Qwen3Decoder>(assets_dir, *h->gpu, moss::Qwen3VocoderMode::IstftNet3);
                h->device_label = h->gpu->device_name();
            } catch (const std::exception&) {
                if (device_mode == "gpu") throw;
                h->gpu_decoder.reset();
                h->gpu_talker.reset();
                h->gpu.reset();
                load_cpu();
            }
        }
        return h.release();
    } catch (const std::exception& e) {
        copy_str(err_buf, err_cap, e.what());
        return nullptr;
    } catch (...) {
        copy_str(err_buf, err_cap, "Unknown internal error initializing Chollima engine");
        return nullptr;
    }
}

TTS_PLUGIN_EXPORT void tts_destroy(TtsEngineHandle* h) {
    delete h;
}

TTS_PLUGIN_EXPORT void tts_get_info(const TtsEngineHandle* h, TtsEngineInfo* out) {
    if (!h || !out) return;
    std::memset(out, 0, sizeof(*out));
    copy_str(out->device, sizeof(out->device), h->device_label);
    copy_str(out->weights, sizeof(out->weights), h->weights_name);
    const std::string voc(h->native_cpu ? h->cpu_decoder->vocoder_name() : h->gpu_decoder->vocoder_name());
    copy_str(out->vocoder, sizeof(out->vocoder), voc);
    out->sample_rate = h->native_cpu ? h->cpu_decoder->sample_rate() : h->gpu_decoder->sample_rate();
    out->tensor_cores = (!h->native_cpu && h->gpu && h->gpu->supports_coop_mat_f16()) ? 1 : 0;
}

TTS_PLUGIN_EXPORT size_t tts_get_speakers(const TtsEngineHandle* h, TtsSpeakerEntry* out, size_t cap) {
    if (!h) return 0;
    const auto& spks = h->tokenizer->speakers();
    size_t count = std::min(cap, spks.size());
    for (size_t i = 0; i < count; ++i) {
        out[i].id = spks[i].id;
        copy_str(out[i].name, sizeof(out[i].name), spks[i].name);
    }
    return count;
}

TTS_PLUGIN_EXPORT size_t tts_get_emotions(const TtsEngineHandle*, const char** out, size_t cap) {
    static const char* kEmos[] = {
        "Neutral", "Happy", "Sad", "Angry", "Annoyed",
        "Fearful", "Surprised", "Disgusted", "Whispering", "Nonverbal", "Shouting",
    };
    const size_t n = std::min(cap, sizeof(kEmos) / sizeof(kEmos[0]));
    for (size_t i = 0; i < n; ++i) out[i] = kEmos[i];
    return n;
}

TTS_PLUGIN_EXPORT int tts_synthesize(
    TtsEngineHandle* h,
    const TtsSynthRequest* req,
    TtsSynthResult* out,
    char* err_buf,
    size_t err_cap) {
    if (!h || !req || !out) return 0;
    std::memset(out, 0, sizeof(*out));
    try {
        moss::Qwen3GenerationOptions opt;
        opt.speaker_id = req->speaker_id;
        opt.emotion_id = req->emotion_id;
        opt.energy = std::clamp(req->energy, 0.0f, 1.0f);
        opt.style_strength = std::clamp(req->style_strength, 0.0f, 3.0f);
        opt.max_frames = std::clamp(req->max_frames, 16u, 1500u);
        opt.seed = req->seed;
        opt.talker = moss::Sampling{req->temperature, req->top_p, req->top_k, req->repetition_penalty};
        opt.subtalker = moss::Sampling{req->subtalker_temperature, req->subtalker_top_p, req->subtalker_top_k, 1.0f};

        const auto tokens = h->tokenizer->encode(req->text ? req->text : "");
        const auto t0 = Clock::now();
        const auto result = h->native_cpu
            ? h->cpu_talker->generate(tokens, opt)
            : h->gpu_talker->generate(tokens, opt);
        const auto t1 = Clock::now();
        if (result.frames() == 0) throw std::runtime_error("Model ended without producing audio");

        std::vector<float> wav = h->native_cpu
            ? h->cpu_decoder->decode(result.codes, result.frames())
            : h->gpu_decoder->decode(result.codes, result.frames());
        const auto t2 = Clock::now();

        const uint32_t sr = h->native_cpu ? h->cpu_decoder->sample_rate() : h->gpu_decoder->sample_rate();
        const uint32_t spf = h->native_cpu ? h->cpu_decoder->samples_per_frame() : h->gpu_decoder->samples_per_frame();
        const double audio_sec = static_cast<double>(result.frames() * spf) / static_cast<double>(sr);
        const double gen_sec = std::chrono::duration<double>(t1 - t0).count();
        const double dec_sec = std::chrono::duration<double>(t2 - t1).count();

        out->pcm = new float[wav.size()];
        std::memcpy(out->pcm, wav.data(), wav.size() * sizeof(float));
        out->pcm_len = wav.size();
        out->sample_rate = sr;
        out->frames = result.frames();
        out->duration = audio_sec;
        out->gen_sec = gen_sec;
        out->dec_sec = dec_sec;
        out->rtf = audio_sec / std::max(1e-6, gen_sec + dec_sec);
        out->ended = result.ended ? 1 : 0;

        const std::string spk = h->native_cpu
            ? h->cpu_talker->speaker_name(req->speaker_id)
            : h->gpu_talker->speaker_name(req->speaker_id);
        copy_str(out->speaker_name, sizeof(out->speaker_name), spk);

        const auto emos = moss::Qwen3Talker::supported_emotions();
        const std::string emo = (req->emotion_id < emos.size()) ? std::string(emos[req->emotion_id]) : "Neutral";
        copy_str(out->emotion_name, sizeof(out->emotion_name), emo);
        return 1;
    } catch (const std::exception& e) {
        copy_str(err_buf, err_cap, e.what());
        return 0;
    } catch (...) {
        copy_str(err_buf, err_cap, "Unknown internal error during Chollima synthesis");
        return 0;
    }
}

TTS_PLUGIN_EXPORT void tts_free_result(TtsSynthResult* res) {
    if (res && res->pcm) {
        delete[] res->pcm;
        res->pcm = nullptr;
        res->pcm_len = 0;
    }
}

TTS_PLUGIN_EXPORT int tts_probe_hardware(TtsHardwareInfo* out) {
    if (!out) return 0;
    std::memset(out, 0, sizeof(*out));
    try {
        const auto devs = moss::Gpu::devices();
        const moss::DeviceInfo* best = nullptr;
        for (const auto& d : devs) {
            if (!d.hardware_gpu) continue;
            if (!best ||
                (d.discrete_gpu && !best->discrete_gpu) ||
                (d.discrete_gpu == best->discrete_gpu && d.vram_bytes > best->vram_bytes)) {
                best = &d;
            }
        }
        if (best) {
            out->has_gpu = 1;
            out->discrete_gpu = best->discrete_gpu ? 1 : 0;
            out->vram_bytes = best->vram_bytes;
            copy_str(out->gpu_name, sizeof(out->gpu_name), best->name);
        }
        return 1;
    } catch (...) {
        return 0;
    }
}

}  // extern "C"
