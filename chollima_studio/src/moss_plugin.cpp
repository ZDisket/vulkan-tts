#include "tts_plugin_api.h"

#include "assets.hpp"
#include "audio.hpp"
#include "cpu_audio.hpp"
#include "cpu_ops.hpp"
#include "cpu_transformer.hpp"
#include "gpu.hpp"
#include "transformer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr std::array<const char*, 12> kMossEmotions = {
    "Neutral", "Happy", "Sad", "Angry", "Annoyed", "Fearful",
    "Surprised", "Calm", "Disgusted", "Whispering", "Nonverbal", "Shouting",
};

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
    std::unique_ptr<moss::Gpu> gpu;
    std::unique_ptr<moss::Transformer> gpu_transformer;
    std::unique_ptr<moss::AudioDecoder> gpu_audio;
    std::unique_ptr<moss::CpuTransformer> cpu_transformer;
    std::unique_ptr<moss::CpuAudioDecoder> cpu_audio;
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
            assets_dir / (wname == "int8" ? "tts-int8" : "tts-f16"));

        bool use_cpu = (device_mode == "cpu");
        if (device_mode == "auto") use_cpu = !has_hardware_gpu();

        auto load_cpu = [&]() {
            h->native_cpu = true;
            h->cpu_transformer = std::make_unique<moss::CpuTransformer>(*h->weights);
            h->cpu_audio = std::make_unique<moss::CpuAudioDecoder>(assets_dir);
            h->device_label = native_cpu_label();
        };

        if (use_cpu) {
            load_cpu();
        } else {
            try {
                h->native_cpu = false;
                h->gpu = std::make_unique<moss::Gpu>(shaders_dir, moss::DevicePreference::Gpu);
                h->gpu_transformer = std::make_unique<moss::Transformer>(*h->weights, *h->gpu);
                h->gpu_audio = std::make_unique<moss::AudioDecoder>(assets_dir, *h->gpu);
                h->device_label = h->gpu->device_name();
            } catch (const std::exception&) {
                if (device_mode == "gpu") throw;
                h->gpu_audio.reset();
                h->gpu_transformer.reset();
                h->gpu.reset();
                load_cpu();
            }
        }
        return h.release();
    } catch (const std::exception& e) {
        copy_str(err_buf, err_cap, e.what());
        return nullptr;
    } catch (...) {
        copy_str(err_buf, err_cap, "Unknown internal error initializing MOSS-TTS engine");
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
    copy_str(out->vocoder, sizeof(out->vocoder), "istftnet3-48k");
    out->sample_rate = moss::AudioDecoder::sample_rate;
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
    const size_t n = std::min(cap, kMossEmotions.size());
    for (size_t i = 0; i < n; ++i) out[i] = kMossEmotions[i];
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
        uint32_t spk_id = req->speaker_id;
        const auto& spk_list = h->tokenizer->speakers();
        bool valid_spk = false;
        for (const auto& s : spk_list) {
            if (s.id == spk_id) { valid_spk = true; break; }
        }
        if (!valid_spk && !spk_list.empty()) {
            // Clamp gracefully if user switched from 44-speaker Chollima (e.g. Announcer #43) to 43-speaker MOSS
            spk_id = std::min<uint32_t>(spk_id, static_cast<uint32_t>(spk_list.size() - 1));
        }

        moss::GenerationOptions opt;
        opt.speaker = spk_id;
        opt.emotion = std::min<uint32_t>(req->emotion_id, static_cast<uint32_t>(kMossEmotions.size() - 1));
        opt.energy = std::clamp(req->energy, 0.0f, 1.0f);
        opt.codebooks = 32;
        opt.max_frames = std::clamp(req->max_frames, 16u, static_cast<uint32_t>(moss::AudioDecoder::max_code_frames));
        opt.seed = req->seed;
        opt.audio = moss::Sampling{req->temperature, req->top_p, req->top_k, req->repetition_penalty};
        opt.text = moss::Sampling{0.0f, 1.0f, 0, 1.0f};

        const auto prompt = h->tokenizer->prompt(req->text ? req->text : "", "en");
        moss::FrameNotification notification;
#ifndef _WIN32
        if (!h->native_cpu && h->gpu_audio && h->weights_name == "int8" && opt.max_frames >= 8 &&
            h->gpu->supports_packed_matrix_tiles()) {
            notification = {moss::AudioDecoder::projection_warmup_frames,
                            [h] { h->gpu_audio->prewarm_codec_projection(); }};
        }
#endif

        const auto t0 = Clock::now();
        moss::GeneratedCodes result;
        if (h->native_cpu) {
            result = h->cpu_transformer->generate(prompt, opt);
        } else {
            try {
                result = h->gpu_transformer->generate(prompt, opt, notification);
            } catch (const moss::GpuOutOfMemory&) {
                h->gpu->clear_resident();
                result = h->gpu_transformer->generate(prompt, opt, {});
            } catch (const moss::GpuAllocationLimit&) {
                h->gpu->clear_resident();
                result = h->gpu_transformer->generate(prompt, opt, {});
            }
        }
        const auto t1 = Clock::now();
        if (result.frames() == 0) throw std::runtime_error("Model ended without producing audio");

        std::vector<float> wav;
        if (h->native_cpu) {
            wav = h->cpu_audio->decode(result.codes, result.frames(), result.codebooks);
        } else {
            // Port MOSS CLI's VRAM pressure & OOM recovery (vulkan_tts/src/main.cpp)
            constexpr std::size_t codec_headroom_bytes = 2304ull << 20;
            const auto avail = h->gpu->device_local_headroom();
            const bool tight_vram = (avail > 0 && avail < codec_headroom_bytes);
            if (tight_vram) {
                h->gpu->clear_resident();
            }
            try {
                wav = h->gpu_audio->decode(result.codes, result.frames(), result.codebooks, tight_vram);
            } catch (const moss::GpuOutOfMemory&) {
                h->gpu->clear_resident();
                wav = h->gpu_audio->decode(result.codes, result.frames(), result.codebooks, true);
            } catch (const moss::GpuResourceUnavailable&) {
                h->gpu->clear_resident();
                wav = h->gpu_audio->decode(result.codes, result.frames(), result.codebooks, true);
            } catch (const moss::GpuAllocationLimit&) {
                h->gpu->clear_resident();
                wav = h->gpu_audio->decode(result.codes, result.frames(), result.codebooks, true);
            } catch (const std::bad_alloc&) {
                h->gpu->clear_resident();
                wav = h->gpu_audio->decode(result.codes, result.frames(), result.codebooks, true);
            }
        }
        const auto t2 = Clock::now();

        const uint32_t sr = moss::AudioDecoder::sample_rate;
        const double audio_sec = static_cast<double>(wav.size()) / static_cast<double>(sr);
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

        std::string spk = "Speaker #" + std::to_string(spk_id);
        for (const auto& s : spk_list) {
            if (s.id == spk_id) { spk = s.name; break; }
        }
        copy_str(out->speaker_name, sizeof(out->speaker_name), spk);
        copy_str(out->emotion_name, sizeof(out->emotion_name),
                 (opt.emotion < kMossEmotions.size()) ? kMossEmotions[opt.emotion] : "Neutral");
        return 1;
    } catch (const std::exception& e) {
        copy_str(err_buf, err_cap, e.what());
        return 0;
    } catch (...) {
        copy_str(err_buf, err_cap, "Unknown internal error during MOSS-TTS synthesis");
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

}  // extern "C"
