#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define TTS_PLUGIN_EXPORT __declspec(dllexport)
#else
#define TTS_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TtsEngineHandle TtsEngineHandle;

typedef struct TtsHardwareInfo {
    int has_gpu;
    int discrete_gpu;
    uint64_t vram_bytes;
    char gpu_name[256];
} TtsHardwareInfo;

typedef struct TtsEngineInfo {
    char device[256];
    char weights[32];
    char vocoder[64];
    uint32_t sample_rate;
    int tensor_cores;
} TtsEngineInfo;

typedef struct TtsSpeakerEntry {
    uint32_t id;
    char name[128];
} TtsSpeakerEntry;

typedef struct TtsSynthRequest {
    const char* text;
    uint32_t speaker_id;
    uint32_t emotion_id;
    float energy;
    float style_strength;
    float temperature;
    float top_p;
    uint32_t top_k;
    float repetition_penalty;
    float subtalker_temperature;
    float subtalker_top_p;
    uint32_t subtalker_top_k;
    uint32_t max_frames;
    uint64_t seed;
} TtsSynthRequest;

typedef struct TtsSynthResult {
    float* pcm;
    size_t pcm_len;
    uint32_t sample_rate;
    size_t frames;
    double duration;
    double gen_sec;
    double dec_sec;
    double rtf;
    int ended;
    char speaker_name[128];
    char emotion_name[64];
} TtsSynthResult;

typedef TtsEngineHandle* (*PfnTtsCreate)(
    const char* assets_dir,
    const char* shaders_dir,
    const char* device_mode,
    const char* weights,
    char* err_buf,
    size_t err_cap);

typedef void (*PfnTtsDestroy)(TtsEngineHandle* h);
typedef void (*PfnTtsGetInfo)(const TtsEngineHandle* h, TtsEngineInfo* out);
typedef size_t (*PfnTtsGetSpeakers)(const TtsEngineHandle* h, TtsSpeakerEntry* out, size_t cap);
typedef size_t (*PfnTtsGetEmotions)(const TtsEngineHandle* h, const char** out, size_t cap);
typedef int (*PfnTtsSynthesize)(
    TtsEngineHandle* h,
    const TtsSynthRequest* req,
    TtsSynthResult* out,
    char* err_buf,
    size_t err_cap);
typedef void (*PfnTtsFreeResult)(TtsSynthResult* res);
typedef int (*PfnTtsProbeHardware)(TtsHardwareInfo* out);

#ifdef __cplusplus
}
#endif
