#include "qwen3_talker.hpp"

#include "assets.hpp"
#include "cpu_ops.hpp"
#include "gpu.hpp"
#include "half_bulk.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace moss {
namespace {

using Vec = std::vector<float>;
using Weights = const Tensor*;

constexpr std::uint32_t cp_hidden_size = 1024;
constexpr std::uint32_t text_hidden_size = 2048;
constexpr std::uint32_t cp_intermediate_size = 3072;
constexpr std::uint32_t talker_layers = 28;
constexpr std::uint32_t cp_layers = 5;
constexpr std::uint32_t query_heads = 16;
constexpr std::uint32_t kv_heads = 8;
constexpr std::uint32_t head_size = 128;
constexpr std::uint32_t query_size = query_heads * head_size;  // 2048
constexpr std::uint32_t kv_size = kv_heads * head_size;      // 1024
constexpr std::uint32_t talker_vocab = 3072;
constexpr std::uint32_t cp_vocab = 2048;
constexpr std::uint32_t codebook_count = 16;
constexpr std::uint32_t cp_steps = codebook_count - 1;       // 15

// Special token IDs from Qwen3-TTS-12Hz-0.6B-CustomVoice config.json
constexpr std::uint32_t tok_im_start = 151644;
constexpr std::uint32_t tok_assistant = 77091;
constexpr std::uint32_t tok_newline = 198;
constexpr std::uint32_t tok_tts_pad = 151671;
constexpr std::uint32_t tok_tts_bos = 151672;
constexpr std::uint32_t tok_tts_eos = 151673;

constexpr std::uint32_t codec_pad_id = 2148;
constexpr std::uint32_t codec_bos_id = 2149;
constexpr std::uint32_t codec_eos_id = 2150;
constexpr std::uint32_t codec_think_id = 2154;
constexpr std::uint32_t codec_nothink_id = 2155;
constexpr std::uint32_t codec_think_bos_id = 2156;
constexpr std::uint32_t codec_think_eos_id = 2157;

constexpr std::uint32_t prefill_batch = 64;
constexpr std::size_t kv_row_bytes = kv_size * sizeof(std::uint16_t);  // 2048 bytes

struct Rotary {
    std::array<float, head_size / 2> cos;
    std::array<float, head_size / 2> sin;
};
static_assert(sizeof(Rotary) == head_size * sizeof(float));

std::string lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string normalize_lookup_key(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc)) {
            out.push_back(static_cast<char>(std::tolower(uc)));
        }
    }
    return out;
}

constexpr std::array<std::string_view, 11> emotion_names_11{
    "Neutral", "Happy", "Sad", "Angry", "Annoyed", "Fearful",
    "Surprised", "Disgusted", "Whispering", "Nonverbal", "Shouting",
};

Vec linear_f32_cpu(const Tensor& weight, std::span<const float> bias, std::span<const float> input) {
    const std::uint32_t rows = weight.shape.at(0);
    const std::uint32_t cols = weight.shape.at(1);
    if (input.size() != cols || bias.size() != rows) {
        throw std::runtime_error("linear_f32_cpu dimension mismatch");
    }
    Vec out(rows);
    if (weight.dtype == DType::F32) {
        const auto* w = reinterpret_cast<const float*>(weight.data.data());
        for (std::uint32_t r = 0; r < rows; ++r) {
            float acc = bias[r];
            const float* wrow = w + std::size_t{r} * cols;
            for (std::uint32_t c = 0; c < cols; ++c) {
                acc += wrow[c] * input[c];
            }
            out[r] = acc;
        }
    } else {
        auto& pool = cpu::shared_pool();
        cpu::gemv(pool, weight, input.data(), out.data(), bias.data(), false, false);
    }
    return out;
}

Vec load_row(const Tensor& tensor, std::uint32_t row = 0) {
    if (tensor.shape.empty() || tensor.shape.size() > 2 ||
        (tensor.shape.size() == 2 && row >= tensor.shape[0])) {
        throw std::runtime_error("Invalid tensor row lookup");
    }
    const std::size_t width = tensor.shape.back();
    const std::size_t offset = std::size_t{row} * width;
    Vec result(width);
    switch (tensor.dtype) {
    case DType::F16:
        decode_fp16(tensor.data.subspan(offset * sizeof(std::uint16_t), width * sizeof(std::uint16_t)), result);
        break;
    case DType::F32:
        std::memcpy(result.data(), tensor.data.data() + offset * sizeof(float), width * sizeof(float));
        break;
    case DType::I8: {
        const float scale = tensor.scales[row];
        for (std::size_t i = 0; i < width; ++i) {
            result[i] = scale * static_cast<float>(std::bit_cast<std::int8_t>(tensor.data[offset + i]));
        }
        break;
    }
    }
    return result;
}

template <std::size_t N, std::size_t P>
void dispatch(Gpu& gpu, std::string_view shader, const std::array<GpuBuffer, N>& buffers,
              const std::array<std::uint32_t, P>& push, std::uint32_t x, std::uint32_t y = 1) {
    gpu.dispatch(shader, buffers, std::as_bytes(std::span(push)), x, y);
}

GpuBuffer upload_floats(Gpu& gpu, std::span<const float> values) {
    return gpu.upload(std::as_bytes(values));
}

GpuBuffer upload_norm(const TensorStore& store, Gpu& gpu, const std::string& name) {
    return upload_floats(gpu, load_row(store.at(name + ".weight")));
}

void gpu_norm(Gpu& gpu, const GpuBuffer& input, const GpuBuffer& norm, const GpuBuffer& output,
              std::uint32_t width, std::uint32_t rows) {
    dispatch(gpu, "tts_norm.comp", std::array{input, norm, output},
             std::array{width, 0u, 0u}, rows);
}

enum class ElementOp : std::uint32_t { Add = 0, SwiGLU = 1 };

void gpu_element(Gpu& gpu, const GpuBuffer& a, const GpuBuffer& b, const GpuBuffer& aux,
                 std::uint32_t count, ElementOp mode) {
    dispatch(gpu, "tts_element.comp", std::array{a, b, aux},
             std::array{count, 0u, static_cast<std::uint32_t>(mode)}, (count + 127u) / 128u);
}

std::vector<Rotary> make_rotations(std::size_t count) {
    std::array<float, head_size / 2> freq{};
    for (std::size_t i = 0; i < freq.size(); ++i) {
        freq[i] = std::pow(1000000.0f, -2.0f * static_cast<float>(i) / static_cast<float>(head_size));
    }
    std::vector<Rotary> rot(count);
    for (std::size_t pos = 0; pos < count; ++pos) {
        for (std::size_t i = 0; i < freq.size(); ++i) {
            const float angle = static_cast<float>(pos) * freq[i];
            rot[pos].cos[i] = std::cos(angle);
            rot[pos].sin[i] = std::sin(angle);
        }
    }
    return rot;
}

struct Block {
    Weights q_proj;
    Weights k_proj;
    Weights v_proj;
    Weights o_proj;
    Weights gate_proj;
    Weights up_proj;
    Weights down_proj;
    GpuBuffer input_norm;
    GpuBuffer post_norm;
    GpuBuffer q_norm;
    GpuBuffer k_norm;

    Block(const TensorStore& store, Gpu& gpu, const std::string& pfx)
        : q_proj(&store.at(pfx + ".self_attn.q_proj.weight")),
          k_proj(&store.at(pfx + ".self_attn.k_proj.weight")),
          v_proj(&store.at(pfx + ".self_attn.v_proj.weight")),
          o_proj(&store.at(pfx + ".self_attn.o_proj.weight")),
          gate_proj(&store.at(pfx + ".mlp.gate_proj.weight")),
          up_proj(&store.at(pfx + ".mlp.up_proj.weight")),
          down_proj(&store.at(pfx + ".mlp.down_proj.weight")),
          input_norm(upload_norm(store, gpu, pfx + ".input_layernorm")),
          post_norm(upload_norm(store, gpu, pfx + ".post_attention_layernorm")),
          q_norm(upload_norm(store, gpu, pfx + ".self_attn.q_norm")),
          k_norm(upload_norm(store, gpu, pfx + ".self_attn.k_norm")) {}

    void prepare(Gpu& gpu) const {
        for (const Tensor* w : {q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj}) {
            gpu.prepare_projection(*w);
        }
    }
};

struct AdaptiveNorm {
    GpuBuffer norm;
    Weights mod_w;
    Vec mod_b;

    AdaptiveNorm(const TensorStore& store, Gpu& gpu, const std::string& pfx)
        : norm(upload_norm(store, gpu, pfx + ".norm")),
          mod_w(&store.at(pfx + ".modulation.weight")),
          mod_b(load_row(store.at(pfx + ".modulation.bias"))) {}

    Vec compute_coeffs(std::span<const float> cond) const {
        auto& pool = cpu::shared_pool();
        Vec out(mod_w->shape.front());
        cpu::gemv(pool, *mod_w, cond.data(), out.data(), mod_b.data(), false, false);
        return out;
    }
};

struct EmotionConditioner {
    Weights emotions;
    Weights energy_bins;
    Weights interactions;
    Weights gate_in_w;
    Vec gate_in_b;
    Weights gate_out_w;
    Vec gate_out_b;
    Weights proj_in_w;
    Vec proj_in_b;
    Weights proj_out_w;
    Vec proj_out_b;

    explicit EmotionConditioner(const TensorStore& store, const std::string& pfx = "emotion_conditioner")
        : emotions(&store.at(pfx + ".emotion_embedding.weight")),
          energy_bins(&store.at(pfx + ".energy_bin_embedding.weight")),
          interactions(&store.at(pfx + ".emotion_energy_embedding.weight")),
          gate_in_w(&store.at(pfx + ".energy_gate.0.weight")),
          gate_in_b(load_row(store.at(pfx + ".energy_gate.0.bias"))),
          gate_out_w(&store.at(pfx + ".energy_gate.2.weight")),
          gate_out_b(load_row(store.at(pfx + ".energy_gate.2.bias"))),
          proj_in_w(&store.at(pfx + ".proj.0.weight")),
          proj_in_b(load_row(store.at(pfx + ".proj.0.bias"))),
          proj_out_w(&store.at(store.contains(pfx + ".proj.3.weight") ? (pfx + ".proj.3.weight")
                                                                      : (pfx + ".proj.2.weight"))),
          proj_out_b(load_row(store.at(store.contains(pfx + ".proj.3.bias") ? (pfx + ".proj.3.bias")
                                                                            : (pfx + ".proj.2.bias")))) {}

    std::uint32_t num_emotions() const noexcept { return emotions->shape.front(); }

    Vec make(std::uint32_t emotion_id, float energy, float strength = 1.0f) const {
        const std::uint32_t num_emo = emotions->shape.front();
        const std::uint32_t num_bins = energy_bins->shape.front();
        const std::uint32_t eid = std::min(emotion_id, num_emo - 1u);
        const float e = std::clamp(energy, 0.0f, 1.0f);
        const std::uint32_t bin = std::min(
            num_bins - 1u,
            static_cast<std::uint32_t>(std::floor(e * static_cast<float>(num_bins))));
        const std::uint32_t inter_id = eid * num_bins + bin;

        // energy_gate: Linear(1 -> 64) -> SiLU -> Linear(64 -> 64) -> Sigmoid
        Vec gate = linear_f32_cpu(*gate_in_w, gate_in_b, std::span<const float>(&e, 1));
        for (float& v : gate) v = v / (1.0f + std::exp(-v));
        gate = linear_f32_cpu(*gate_out_w, gate_out_b, gate);
        for (float& v : gate) v = 1.0f / (1.0f + std::exp(-v));

        Vec emo = load_row(*emotions, eid);
        for (std::size_t i = 0; i < emo.size(); ++i) {
            emo[i] *= (1.0f + gate[i]);
        }
        const Vec ebin = load_row(*energy_bins, bin);
        const Vec inter = load_row(*interactions, inter_id);

        Vec cat;
        cat.reserve(emo.size() + ebin.size() + inter.size());
        cat.insert(cat.end(), emo.begin(), emo.end());
        cat.insert(cat.end(), ebin.begin(), ebin.end());
        cat.insert(cat.end(), inter.begin(), inter.end());

        Vec h = linear_f32_cpu(*proj_in_w, proj_in_b, cat);
        for (float& v : h) v = v / (1.0f + std::exp(-v));
        Vec out = linear_f32_cpu(*proj_out_w, proj_out_b, h);
        if (strength != 1.0f) {
            for (float& v : out) v *= strength;
        }
        return out;
    }
};

struct KvPair {
    GpuBuffer keys;
    GpuBuffer values;

    KvPair(Gpu& gpu, std::size_t capacity)
        : keys(gpu.allocate(capacity * kv_row_bytes)),
          values(gpu.allocate(capacity * kv_row_bytes)) {}
};

struct CpDraws {
    float temperature;
    float top_p;
    std::uint32_t top_k;
    std::uint32_t pad0;
    std::array<float, cp_steps> uniform_draws;
};
static_assert(sizeof(CpDraws) == (4 + cp_steps) * sizeof(float));

// Standard host sampling for Talker c_0 (vocab = 3072):
// Suppresses [2048..3071] except codec_eos_id (2150); suppresses EOS when step < 2.
std::uint32_t sample_talker_c0(std::span<float> logits, const Sampling& s,
                               std::span<const std::uint8_t> seen, std::uint32_t step,
                               std::mt19937_64& rng) {
    // Apply repetition penalty over previously generated c_0 tokens.
    if (s.repetition_penalty != 1.0f) {
        for (std::size_t i = 0; i < logits.size(); ++i) {
            if (seen[i]) {
                logits[i] = logits[i] < 0.0f ? logits[i] * s.repetition_penalty
                                             : logits[i] / s.repetition_penalty;
            }
        }
    }
    // Suppress control tokens [2048..3071] except codec_eos_id.
    for (std::uint32_t i = 2048; i < talker_vocab; ++i) {
        if (i != codec_eos_id) logits[i] = -std::numeric_limits<float>::infinity();
    }
    if (step < 2) {
        logits[codec_eos_id] = -std::numeric_limits<float>::infinity();
    }
    if (s.temperature <= 0.0f || s.top_k == 1) {
        std::uint32_t best = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (std::uint32_t i = 0; i < talker_vocab; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best = i;
            }
        }
        return best;
    }
    return sampling_detail::sample_logits(logits, Sampling{s.temperature, s.top_p, s.top_k, 1.0f}, rng, {});
}

}  // namespace

std::uint32_t Qwen3Talker::speaker_id(std::string_view name) {
    const auto key = lower_ascii(name);
    if (key == "aiden") return 2861;
    if (key == "sohee") return 2864;
    if (key == "ono_anna") return 2873;
    if (key == "eric") return 2875;
    if (key == "dylan") return 2878;
    if (key == "uncle_fu") return 3010;
    if (key == "ryan") return 3061;
    if (key == "vivian") return 3065;
    if (key == "serena") return 3066;
    throw std::invalid_argument("Unsupported Qwen3-TTS speaker: " + std::string(name));
}

std::uint32_t Qwen3Talker::language_id(std::string_view name, std::string_view speaker) {
    const auto lang = lower_ascii(name);
    const auto spk = lower_ascii(speaker);
    if ((lang == "chinese" || lang == "auto")) {
        if (spk == "eric") return 2062;   // sichuan_dialect
        if (spk == "dylan") return 2074;  // beijing_dialect
    }
    if (lang == "auto") return 0;  // 0 sentinel = no language tag (nothink)
    if (lang == "english" || lang == "en") return 2050;
    if (lang == "german" || lang == "de") return 2053;
    if (lang == "spanish" || lang == "es") return 2054;
    if (lang == "chinese" || lang == "zh") return 2055;
    if (lang == "japanese" || lang == "ja") return 2058;
    if (lang == "french" || lang == "fr") return 2061;
    if (lang == "korean" || lang == "ko") return 2064;
    if (lang == "russian" || lang == "ru") return 2069;
    if (lang == "italian" || lang == "it") return 2070;
    if (lang == "portuguese" || lang == "pt") return 2071;
    throw std::invalid_argument("Unsupported Qwen3-TTS language: " + std::string(name));
}

std::uint32_t Qwen3Talker::emotion_id(std::string_view name) {
    if (!name.empty() && std::all_of(name.begin(), name.end(), [](unsigned char c) { return std::isdigit(c); })) {
        std::uint32_t parsed = 0;
        const auto res = std::from_chars(name.data(), name.data() + name.size(), parsed);
        if (res.ec == std::errc{} && res.ptr == name.data() + name.size() && parsed < emotion_names_11.size()) {
            return parsed;
        }
    }
    const auto key = normalize_lookup_key(name);
    for (std::uint32_t i = 0; i < emotion_names_11.size(); ++i) {
        if (normalize_lookup_key(emotion_names_11[i]) == key) {
            return i;
        }
    }
    throw std::invalid_argument("Unsupported Qwen3-TTS emotion: " + std::string(name));
}

std::vector<std::string_view> Qwen3Talker::supported_speakers() {
    return {"aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"};
}

std::vector<std::string_view> Qwen3Talker::supported_languages() {
    return {"auto", "chinese", "english", "french", "german", "italian", "japanese", "korean", "portuguese", "russian", "spanish"};
}

std::vector<std::string_view> Qwen3Talker::supported_emotions() {
    return {emotion_names_11.begin(), emotion_names_11.end()};
}

struct Qwen3Talker::Impl {
    Gpu& gpu;
    // Host-only text projection (593 MiB text_embedding never enters VRAM!)
    Weights text_embedding;
    Weights text_fc1_w;
    Vec text_fc1_b;
    Weights text_fc2_w;
    Vec text_fc2_b;
    Weights talker_codec_emb;
    std::array<Weights, cp_steps> cp_codec_embs;
    std::array<Weights, cp_steps> cp_lm_heads;
    Weights talker_codec_head;

    // Model dimensions (auto-detected: 0.6B = 1024/3072, 1.7B = 2048/6144)
    std::uint32_t talker_hidden = cp_hidden_size;
    std::uint32_t talker_inter = cp_intermediate_size;
    bool has_cp_proj = false;
    Weights cp_proj_w = nullptr;
    GpuBuffer cp_proj_b;

    // Optional MOSS-style Speaker + Emotion/Energy conditioning (auto-detected)
    bool conditioned = false;
    Weights speaker_embed_table = nullptr;
    std::optional<EmotionConditioner> emotion_cond;
    std::vector<AdaptiveNorm> adaln;
    std::vector<Speaker> speaker_catalog;

    // GPU-resident norm weights & blocks
    std::vector<Block> talker;
    GpuBuffer talker_norm;
    std::vector<Block> cp;
    GpuBuffer cp_norm;
    std::uint32_t residual_modes = 0;

    // Precomputed host special embeddings
    Vec tts_bos_embed;
    Vec tts_eos_embed;
    Vec tts_pad_embed;
    std::array<Vec, 3> role_embeds;  // <|im_start|>, assistant, \n

    // Persistent GPU device state (reused across utterances in interactive sessions!)
    struct DeviceState {
        bool weights_prepared = false;
        GpuBuffer tts_pad_gpu;                   // mapped: 1024 floats (updated per utterance for conditioned models!)
        std::vector<GpuBuffer> adaln_coeffs;     // mapped: 28 x 2048 floats (updated per utterance for conditioned models!)
        GpuBuffer talker_emb_data;
        GpuBuffer talker_emb_scales;
        std::array<GpuBuffer, cp_steps> cp_emb_data;
        std::array<GpuBuffer, cp_steps> cp_emb_scales;

        // Talker scratch (batch=1 decode + batch=prefill_batch prefill)
        // talker_x has 2049 floats so talker_x[2048] holds FRAME_START for GlobalReplay!
        GpuBuffer talker_x;       // mapped: max(prefill_batch * 1024, 2049) floats
        GpuBuffer talker_y;       // device: prefill_batch * 1024 floats
        GpuBuffer q;              // device: prefill_batch * 2048 floats
        GpuBuffer k;              // device: prefill_batch * 1024 floats
        GpuBuffer v;              // device: prefill_batch * 1024 floats
        GpuBuffer projected;      // device: prefill_batch * 2048 floats
        GpuBuffer gate;           // device: prefill_batch * 3072 floats
        GpuBuffer up;             // device: prefill_batch * 3072 floats
        GpuBuffer talker_logits;  // mapped: 3072 floats

        // Code Predictor scratch
        GpuBuffer cp_in_raw;      // device: 2 * talker_hidden floats (only allocated when has_cp_proj == true)
        GpuBuffer cp_x;           // device: 2 * cp_hidden_size floats
        GpuBuffer cp_y;           // device: 2 * cp_hidden_size floats
        GpuBuffer cp_c0;          // device: cp_hidden_size floats
        GpuBuffer cp_logits;      // device: 2048 floats
        GpuBuffer cp_tokens;      // mapped: 16 uint32
        GpuBuffer cp_draws;       // mapped: CpDraws
        GpuBuffer cp_rope;        // device: 16 * Rotary
        std::vector<KvPair> cp_kv;

        // Reusable Talker KV cache + RoPE
        std::size_t kv_capacity = 0;
        std::vector<KvPair> talker_kv;
        GpuBuffer talker_rope;

        // Single reusable command recordings!
        GpuRecording talker_decode_rec;
        GpuRecording talker_split_rec;
        GpuRecording cp_and_talker_rec;
        GpuRecording cp_and_talker_split_rec;
        std::uint32_t split_visible_cap = 0;
        GpuRecording cp_full_rec;
        bool use_local_rope_attn = false;
        bool use_cp_b2_prefill = false;
    };
    mutable std::optional<DeviceState> dev;

    Vec project_text_token(std::uint32_t token_id) const {
        auto& pool = cpu::shared_pool();
        Vec emb = load_row(*text_embedding, token_id);
        Vec h(text_hidden_size);
        cpu::gemv(pool, *text_fc1_w, emb.data(), h.data(), text_fc1_b.data(), false, false);
        for (float& x : h) x = x / (1.0f + std::exp(-x));  // SiLU
        Vec out(talker_hidden);
        cpu::gemv(pool, *text_fc2_w, h.data(), out.data(), text_fc2_b.data(), false, false);
        return out;
    }

    std::uint32_t num_speakers() const noexcept {
        return conditioned ? speaker_embed_table->shape.front() : 9u;
    }

    std::uint32_t num_emotions() const noexcept {
        return emotion_cond ? emotion_cond->num_emotions() : 0u;
    }

    std::uint32_t resolve_speaker_id(std::string_view name) const {
        if (!conditioned) {
            return Qwen3Talker::speaker_id(name.empty() ? std::string_view("ryan") : name);
        }
        if (name.empty()) {
            return 0u;
        }
        const std::uint32_t count = speaker_embed_table->shape.front();
        if (std::all_of(name.begin(), name.end(), [](unsigned char c) { return std::isdigit(c); })) {
            std::uint32_t parsed = 0;
            const auto res = std::from_chars(name.data(), name.data() + name.size(), parsed);
            if (res.ec == std::errc{} && res.ptr == name.data() + name.size() && parsed < count) {
                return parsed;
            }
            throw std::invalid_argument("Speaker ID out of range [0, " + std::to_string(count - 1) + "]: " + std::string(name));
        }
        const auto exact_lower = lower_ascii(name);
        for (const auto& sp : speaker_catalog) {
            if (lower_ascii(sp.name) == exact_lower && sp.id < count) {
                return sp.id;
            }
        }
        const auto norm_key = normalize_lookup_key(name);
        for (const auto& sp : speaker_catalog) {
            if (normalize_lookup_key(sp.name) == norm_key && sp.id < count) {
                return sp.id;
            }
        }
        throw std::invalid_argument("Unsupported speaker: " + std::string(name));
    }

    std::string speaker_name(std::uint32_t id) const {
        for (const auto& sp : speaker_catalog) {
            if (sp.id == id) return sp.name;
        }
        return std::to_string(id);
    }

    Impl(const TensorStore& store, Gpu& device, std::span<const Speaker> speakers)
        : gpu(device),
          text_embedding(&store.at("talker.model.text_embedding.weight")),
          text_fc1_w(&store.at("talker.text_projection.linear_fc1.weight")),
          text_fc1_b(load_row(store.at("talker.text_projection.linear_fc1.bias"))),
          text_fc2_w(&store.at("talker.text_projection.linear_fc2.weight")),
          text_fc2_b(load_row(store.at("talker.text_projection.linear_fc2.bias"))),
          talker_codec_emb(&store.at("talker.model.codec_embedding.weight")),
          talker_codec_head(&store.at("talker.codec_head.weight")),
          talker_hidden(talker_codec_emb->shape.at(1)),
          has_cp_proj(store.contains("talker.code_predictor.small_to_mtp_projection.weight")),
          conditioned(store.contains("speaker_embed.weight")),
          speaker_catalog(speakers.begin(), speakers.end()),
          talker_norm(upload_norm(store, gpu, "talker.model.norm")),
          cp_norm(upload_norm(store, gpu, "talker.code_predictor.model.norm")) {
        for (std::uint32_t i = 0; i < cp_steps; ++i) {
            cp_codec_embs[i] = &store.at("talker.code_predictor.model.codec_embedding." + std::to_string(i) + ".weight");
            cp_lm_heads[i] = &store.at("talker.code_predictor.lm_head." + std::to_string(i) + ".weight");
        }
        if (has_cp_proj) {
            cp_proj_w = &store.at("talker.code_predictor.small_to_mtp_projection.weight");
            cp_proj_b = upload_floats(gpu, load_row(store.at("talker.code_predictor.small_to_mtp_projection.bias")));
        }
        if (conditioned) {
            speaker_embed_table = &store.at("speaker_embed.weight");
            emotion_cond.emplace(store, "emotion_conditioner");
        }
        gpu.upload_batch([&] {
            talker.reserve(talker_layers);
            for (std::uint32_t i = 0; i < talker_layers; ++i) {
                talker.emplace_back(store, gpu, "talker.model.layers." + std::to_string(i));
            }
            if (conditioned) {
                adaln.reserve(talker_layers);
                for (std::uint32_t i = 0; i < talker_layers; ++i) {
                    adaln.emplace_back(store, gpu, "speaker_adaln." + std::to_string(i));
                }
            }
            cp.reserve(cp_layers);
            for (std::uint32_t i = 0; i < cp_layers; ++i) {
                cp.emplace_back(store, gpu, "talker.code_predictor.model.layers." + std::to_string(i));
            }
        });
        talker_inter = talker[0].gate_proj->shape.at(0);
        for (const auto& blk : talker) {
            residual_modes |= gpu.linear_residual_mode(*blk.o_proj);
            residual_modes |= gpu.linear_residual_mode(*blk.down_proj);
        }
        for (const auto& blk : cp) {
            residual_modes |= gpu.linear_residual_mode(*blk.o_proj);
            residual_modes |= gpu.linear_residual_mode(*blk.down_proj);
        }
        tts_bos_embed = project_text_token(tok_tts_bos);
        tts_eos_embed = project_text_token(tok_tts_eos);
        tts_pad_embed = project_text_token(tok_tts_pad);
        role_embeds[0] = project_text_token(tok_im_start);
        role_embeds[1] = project_text_token(tok_assistant);
        role_embeds[2] = project_text_token(tok_newline);
    }

    void ensure_device_state(std::size_t needed_kv_cap) const {
        if (!dev) {
            dev.emplace();
        }
        auto& s = *dev;
        if (!s.weights_prepared) {
            gpu.upload_batch([&] {
                for (const auto& blk : talker) blk.prepare(gpu);
                for (const auto& blk : cp) blk.prepare(gpu);
                gpu.prepare_projection(*talker_codec_head);
                if (has_cp_proj) gpu.prepare_projection(*cp_proj_w);
                for (const Tensor* h : cp_lm_heads) gpu.prepare_projection(*h);
                s.talker_emb_data = gpu.upload(talker_codec_emb->data);
                if (talker_codec_emb->dtype == DType::I8) {
                    s.talker_emb_scales = gpu.upload(std::as_bytes(talker_codec_emb->scales));
                }
                for (std::uint32_t i = 0; i < cp_steps; ++i) {
                    s.cp_emb_data[i] = gpu.upload(cp_codec_embs[i]->data);
                    if (cp_codec_embs[i]->dtype == DType::I8) {
                        s.cp_emb_scales[i] = gpu.upload(std::as_bytes(cp_codec_embs[i]->scales));
                    }
                }
            });
            s.tts_pad_gpu = gpu.allocate_mapped_scratch(talker_hidden * sizeof(float));
            gpu.write(s.tts_pad_gpu, std::as_bytes(std::span(tts_pad_embed)));
            if (conditioned) {
                s.adaln_coeffs.reserve(talker_layers);
                for (std::uint32_t i = 0; i < talker_layers; ++i) {
                    s.adaln_coeffs.push_back(gpu.allocate_mapped_scratch(2u * talker_hidden * sizeof(float)));
                }
            }

            const std::size_t talker_x_floats = std::max<std::size_t>(prefill_batch * talker_hidden, 2049);
            const std::size_t max_inter = std::max(talker_inter, cp_intermediate_size);
            s.talker_x = gpu.allocate_mapped_scratch(talker_x_floats * sizeof(float));
            s.talker_y = gpu.allocate(prefill_batch * talker_hidden * sizeof(float));
            s.q = gpu.allocate(prefill_batch * query_size * sizeof(float));
            s.k = gpu.allocate(prefill_batch * kv_size * sizeof(float));
            s.v = gpu.allocate(prefill_batch * kv_size * sizeof(float));
            s.projected = gpu.allocate(prefill_batch * query_size * sizeof(float));
            s.gate = gpu.allocate(prefill_batch * max_inter * sizeof(float));
            s.up = gpu.allocate(prefill_batch * max_inter * sizeof(float));
            s.talker_logits = gpu.allocate(talker_vocab * sizeof(float), true);

            if (has_cp_proj) {
                s.cp_in_raw = gpu.allocate(2u * talker_hidden * sizeof(float));
            }
            s.cp_x = gpu.allocate(2u * cp_hidden_size * sizeof(float));
            s.cp_y = gpu.allocate(2u * cp_hidden_size * sizeof(float));
            s.cp_c0 = gpu.allocate(cp_hidden_size * sizeof(float));
            s.cp_logits = gpu.allocate(cp_vocab * sizeof(float));
            s.cp_tokens = gpu.allocate_mapped_scratch(codebook_count * sizeof(std::uint32_t));
            s.cp_draws = gpu.allocate_mapped_scratch(sizeof(CpDraws));
            auto cp_rot = make_rotations(codebook_count);
            s.cp_rope = gpu.upload(std::as_bytes(std::span(cp_rot)));
            s.cp_kv.reserve(cp_layers);
            for (std::uint32_t i = 0; i < cp_layers; ++i) {
                s.cp_kv.emplace_back(gpu, codebook_count);
            }
            s.use_local_rope_attn = gpu.supports_local_attention();
            s.use_cp_b2_prefill = s.use_local_rope_attn && gpu.supports_packed_matrix_tiles() &&
                                  (cp[0].q_proj->dtype == DType::F16 || cp[0].q_proj->dtype == DType::I8);
            s.weights_prepared = true;
            build_cp_recording(s);
        }

        if (needed_kv_cap > s.kv_capacity) {
            const std::size_t next_cap = std::max<std::size_t>(needed_kv_cap, 512);
            s.talker_decode_rec = {};
            s.talker_split_rec = {};
            s.cp_and_talker_rec = {};
            s.cp_and_talker_split_rec = {};
            s.split_visible_cap = 0;
            s.talker_kv.clear();
            s.talker_kv.reserve(talker_layers);
            for (std::uint32_t i = 0; i < talker_layers; ++i) {
                s.talker_kv.emplace_back(gpu, next_cap);
            }
            auto rot = make_rotations(next_cap);
            s.talker_rope = gpu.upload(std::as_bytes(std::span(rot)));
            s.kv_capacity = next_cap;
            build_talker_decode_recording(s);
            build_cp_and_talker_recording(s);
        }
    }

    void record_block(const Block& blk, const GpuBuffer& hx, const GpuBuffer& hy,
                      const DeviceState& s, const KvPair& kv, const GpuBuffer& rope,
                      std::uint32_t batch, std::uint32_t start,
                      bool recorded_position, bool fused_local_rope,
                      std::uint32_t split_visible = 0, bool cache_only = false,
                      bool skip_qkv = false) const {
        const std::uint32_t width = blk.o_proj->shape.at(0);
        const std::uint32_t inter = blk.gate_proj->shape.at(0);
        const auto rec_proj = [&](const Tensor& w, const GpuBuffer& in, const GpuBuffer& out) {
            if (batch < 8 || !gpu.try_record_coop_project(w, in, out, batch)) {
                gpu.record_project(w, in, out, batch);
            }
        };
        if (!skip_qkv) {
            if (batch != 1 || !gpu.try_record_norm_qkv(hx, blk.input_norm, *blk.q_proj, *blk.k_proj, *blk.v_proj,
                                                       s.q, s.k, s.v)) {
                gpu_norm(gpu, hx, blk.input_norm, hy, width, batch);
                rec_proj(*blk.q_proj, hy, s.q);
                rec_proj(*blk.k_proj, hy, s.k);
                rec_proj(*blk.v_proj, hy, s.v);
            }
        }
        if (cache_only) {
            dispatch(gpu, "tts_norm_cache.comp",
                     std::array{s.q, s.k, s.v, blk.q_norm, blk.k_norm, kv.keys, kv.values, rope},
                     std::array{start, 1u}, query_heads + kv_heads, batch);
            return;
        }
        if (fused_local_rope && batch == 1 && !recorded_position) {
            dispatch(gpu, "qwen3_local_rope_attention.comp",
                     std::array{s.q, s.k, s.v, blk.q_norm, blk.k_norm, kv.keys, kv.values, rope, s.projected},
                     std::array{start}, query_heads);
        } else {
            if (recorded_position) {
                dispatch(gpu, "tts_norm_cache_position.comp",
                         std::array{s.q, s.k, s.v, blk.q_norm, blk.k_norm, kv.keys, kv.values, rope, s.talker_x},
                         std::array{0u, 1u}, query_heads + kv_heads);
                if (!split_visible ||
                    !gpu.try_record_split_attention(s.q, kv.keys, kv.values, s.up, s.projected,
                                                    split_visible, &s.talker_x)) {
                    dispatch(gpu, "tts_attention_position.comp",
                             std::array{s.q, kv.keys, kv.values, s.projected, s.talker_x},
                             std::array{0u}, query_heads);
                }
            } else {
                dispatch(gpu, "tts_norm_cache.comp",
                         std::array{s.q, s.k, s.v, blk.q_norm, blk.k_norm, kv.keys, kv.values, rope},
                         std::array{start, 1u}, query_heads + kv_heads, batch);
                dispatch(gpu, "tts_attention.comp",
                         std::array{s.q, kv.keys, kv.values, s.projected},
                         std::array{start}, query_heads, batch);
            }
        }
        if (batch != 1 || !residual_modes || !gpu.try_record_linear_residual(*blk.o_proj, s.projected, hx, residual_modes)) {
            rec_proj(*blk.o_proj, s.projected, hy);
            gpu_element(gpu, hx, hy, s.q, width * batch, ElementOp::Add);
        }
        if (batch != 1 || !gpu.try_record_norm_gated(*blk.gate_proj, *blk.up_proj, hx, blk.post_norm, s.gate)) {
            gpu_norm(gpu, hx, blk.post_norm, hy, width, batch);
            rec_proj(*blk.gate_proj, hy, s.gate);
            rec_proj(*blk.up_proj, hy, s.up);
            gpu_element(gpu, s.gate, s.up, hy, inter * batch, ElementOp::SwiGLU);
        }
        if (batch != 1 || !residual_modes || !gpu.try_record_linear_residual(*blk.down_proj, s.gate, hx, residual_modes)) {
            rec_proj(*blk.down_proj, s.gate, hy);
            gpu_element(gpu, hx, hy, s.q, width * batch, ElementOp::Add);
        }
    }

    const GpuBuffer* record_talker_layers(const DeviceState& s, std::uint32_t batch, std::uint32_t start,
                                          bool recorded_position, std::uint32_t split_visible) const {
        const GpuBuffer* cur = &s.talker_x;
        const GpuBuffer* alt = &s.talker_y;
        for (std::uint32_t i = 0; i < talker_layers; ++i) {
            if (conditioned) {
                if (batch == 1 && residual_modes &&
                    gpu.try_record_adaln_norm_qkv(*cur, adaln[i].norm, s.adaln_coeffs[i], talker[i].input_norm,
                                                  *talker[i].q_proj, *talker[i].k_proj, *talker[i].v_proj,
                                                  *alt, s.q, s.k, s.v)) {
                    std::swap(cur, alt);
                    record_block(talker[i], *cur, *alt, s, s.talker_kv[i], s.talker_rope,
                                 1, start, recorded_position, false, split_visible, false, true);
                } else {
                    if (!gpu.try_record_adaln(*cur, adaln[i].norm, s.adaln_coeffs[i], talker_hidden, batch)) {
                        gpu_norm(gpu, *cur, adaln[i].norm, *alt, talker_hidden, batch);
                        dispatch(gpu, "tts_element.comp", std::array{*cur, *alt, s.adaln_coeffs[i]},
                                 std::array{talker_hidden * batch, talker_hidden, 2u},
                                 (talker_hidden * batch + 127u) / 128u);
                    }
                    record_block(talker[i], *cur, *alt, s, s.talker_kv[i], s.talker_rope,
                                 batch, start, recorded_position, false, split_visible, false, false);
                }
            } else {
                record_block(talker[i], *cur, *alt, s, s.talker_kv[i], s.talker_rope,
                             batch, start, recorded_position, false, split_visible, false, false);
            }
        }
        return cur;
    }

    void record_talker_step(const DeviceState& s, std::uint32_t split_visible) const {
        const GpuBuffer* final_x = record_talker_layers(s, 1, 0, true, split_visible);
        const GpuBuffer& past_dst = has_cp_proj ? s.cp_in_raw : s.cp_x;
        gpu_norm(gpu, *final_x, talker_norm, past_dst, talker_hidden, 1);
        gpu.record_project(*talker_codec_head, past_dst, s.talker_logits, 1);
    }

    void record_cp_steps(const DeviceState& s) const {
        const auto emb_fmt = [](const Tensor& t) -> std::uint32_t {
            return t.dtype == DType::F32 ? 1u : t.dtype == DType::I8 ? 2u : 0u;
        };
        const auto& t_scales = s.talker_emb_scales ? s.talker_emb_scales : s.cp_logits;

        bool used_b2 = false;
        if (s.use_cp_b2_prefill) {
            // Write c_0 embedding directly into raw/cp_x[talker_hidden .. 2*talker_hidden-1]
            const GpuBuffer& cp_init_dst = has_cp_proj ? s.cp_in_raw : s.cp_x;
            dispatch(gpu, "qwen3_init_cp.comp",
                     std::array{s.cp_tokens, s.talker_emb_data, t_scales, s.tts_pad_gpu, cp_init_dst, s.talker_x},
                     std::array{talker_hidden, emb_fmt(*talker_codec_emb), talker_hidden}, 1);
            if (has_cp_proj) {
                gpu.record_project(*cp_proj_w, s.cp_in_raw, s.cp_x, 2);
                dispatch(gpu, "tts_element.comp", std::array{s.cp_x, cp_proj_b, s.q},
                         std::array{2u * cp_hidden_size, cp_hidden_size, 4u},
                         (2u * cp_hidden_size + 127u) / 128u);
            }

            // Batch=2 fused prefill across CP layers 0..3 (reads weights ONCE for both pos 0 and pos 1!)
            for (std::uint32_t l = 0; l + 1u < cp_layers; ++l) {
                const auto& blk = cp[l];
                if (!gpu.try_record_norm_qkv_b2(s.cp_x, blk.input_norm, *blk.q_proj, *blk.k_proj, *blk.v_proj,
                                                s.q, s.k, s.v)) {
                    throw std::runtime_error("Unexpected failure in try_record_norm_qkv_b2");
                }
                dispatch(gpu, "qwen3_cp_b2_attn.comp",
                         std::array{s.q, s.k, s.v, blk.q_norm, blk.k_norm,
                                    s.cp_kv[l].keys, s.cp_kv[l].values, s.cp_rope, s.projected, s.cp_x, s.cp_c0},
                         std::array{0u}, query_heads);
                if (!gpu.try_record_linear_residual_b2(*blk.o_proj, s.projected, s.cp_x)) {
                    throw std::runtime_error("Unexpected failure in try_record_linear_residual_b2 (o_proj)");
                }
                if (!gpu.try_record_norm_gated_b2(*blk.gate_proj, *blk.up_proj, s.cp_x, blk.post_norm, s.gate)) {
                    throw std::runtime_error("Unexpected failure in try_record_norm_gated_b2");
                }
                if (!gpu.try_record_linear_residual_b2(*blk.down_proj, s.gate, s.cp_x)) {
                    throw std::runtime_error("Unexpected failure in try_record_linear_residual_b2 (down_proj)");
                }
            }

            // Final CP layer (l = 4): Batch=2 QKV + cache-only for pos 0, batch=1 o_proj + MLP for pos 1 in s.cp_c0!
            {
                const std::uint32_t l = cp_layers - 1u;
                const auto& blk = cp[l];
                if (!gpu.try_record_norm_qkv_b2(s.cp_x, blk.input_norm, *blk.q_proj, *blk.k_proj, *blk.v_proj,
                                                s.q, s.k, s.v)) {
                    throw std::runtime_error("Unexpected failure in try_record_norm_qkv_b2 (final layer)");
                }
                dispatch(gpu, "qwen3_cp_b2_attn.comp",
                         std::array{s.q, s.k, s.v, blk.q_norm, blk.k_norm,
                                    s.cp_kv[l].keys, s.cp_kv[l].values, s.cp_rope, s.projected, s.cp_x, s.cp_c0},
                         std::array{1u}, query_heads);
                if (!residual_modes || !gpu.try_record_linear_residual(*blk.o_proj, s.projected, s.cp_c0, residual_modes)) {
                    gpu.record_project(*blk.o_proj, s.projected, s.cp_y, 1);
                    gpu_element(gpu, s.cp_c0, s.cp_y, s.q, cp_hidden_size, ElementOp::Add);
                }
                if (!gpu.try_record_norm_gated(*blk.gate_proj, *blk.up_proj, s.cp_c0, blk.post_norm, s.gate)) {
                    gpu_norm(gpu, s.cp_c0, blk.post_norm, s.cp_y, cp_hidden_size, 1);
                    gpu.record_project(*blk.gate_proj, s.cp_y, s.gate, 1);
                    gpu.record_project(*blk.up_proj, s.cp_y, s.up, 1);
                    gpu_element(gpu, s.gate, s.up, s.cp_y, cp_intermediate_size, ElementOp::SwiGLU);
                }
                if (!residual_modes || !gpu.try_record_linear_residual(*blk.down_proj, s.gate, s.cp_c0, residual_modes)) {
                    gpu.record_project(*blk.down_proj, s.gate, s.cp_y, 1);
                    gpu_element(gpu, s.cp_c0, s.cp_y, s.q, cp_hidden_size, ElementOp::Add);
                }
            }
            used_b2 = true;
        } else {
            if (has_cp_proj) {
                gpu.record_project(*cp_proj_w, s.cp_in_raw, s.cp_x, 1);
                gpu_element(gpu, s.cp_x, cp_proj_b, s.q, cp_hidden_size, ElementOp::Add);
                dispatch(gpu, "qwen3_init_cp.comp",
                         std::array{s.cp_tokens, s.talker_emb_data, t_scales, s.tts_pad_gpu, s.cp_in_raw, s.talker_x},
                         std::array{talker_hidden, emb_fmt(*talker_codec_emb), 0u}, 1);
                gpu.record_project(*cp_proj_w, s.cp_in_raw, s.cp_c0, 1);
                gpu_element(gpu, s.cp_c0, cp_proj_b, s.q, cp_hidden_size, ElementOp::Add);
            } else {
                dispatch(gpu, "qwen3_init_cp.comp",
                         std::array{s.cp_tokens, s.talker_emb_data, t_scales, s.tts_pad_gpu, s.cp_c0, s.talker_x},
                         std::array{talker_hidden, emb_fmt(*talker_codec_emb), 0u}, 1);
            }
            // Fallback sequential pos 0 (past_hidden)
            for (std::uint32_t l = 0; l < cp_layers; ++l) {
                record_block(cp[l], s.cp_x, s.cp_y, s, s.cp_kv[l], s.cp_rope, 1, 0,
                             false, s.use_local_rope_attn, 0, l + 1u == cp_layers);
            }
        }

        // Step 0 head & sample (pos 1 hidden is already in s.cp_c0 when used_b2 == true)
        for (std::uint32_t step = 0; step < cp_steps; ++step) {
            const GpuBuffer& cur_x = (step == 0) ? s.cp_c0 : s.cp_x;
            const std::uint32_t pos = step + 1;
            if (step > 0 || !used_b2) {
                for (std::uint32_t l = 0; l < cp_layers; ++l) {
                    record_block(cp[l], cur_x, s.cp_y, s, s.cp_kv[l], s.cp_rope, 1, pos, false, s.use_local_rope_attn);
                }
            }
            if (!gpu.try_record_norm_linear(*cp_lm_heads[step], cur_x, cp_norm, s.cp_logits, false, false)) {
                gpu_norm(gpu, cur_x, cp_norm, s.cp_y, cp_hidden_size, 1);
                gpu.record_project(*cp_lm_heads[step], s.cp_y, s.cp_logits, 1);
            }
            const auto& e_scales = s.cp_emb_scales[step] ? s.cp_emb_scales[step] : s.cp_logits;
            const std::uint32_t write_next = (step + 1 < cp_steps) ? 1u : 0u;
            const GpuBuffer& next_dst = has_cp_proj ? s.cp_in_raw : s.cp_x;
            dispatch(gpu, "qwen3_cp_sample_and_embed.comp",
                     std::array{s.cp_logits, s.cp_emb_data[step], e_scales, s.cp_draws, s.cp_tokens, next_dst, s.talker_x},
                     std::array{step, talker_hidden, emb_fmt(*cp_codec_embs[step]), write_next}, 1);
            if (has_cp_proj && write_next) {
                gpu.record_project(*cp_proj_w, s.cp_in_raw, s.cp_x, 1);
                gpu_element(gpu, s.cp_x, cp_proj_b, s.q, cp_hidden_size, ElementOp::Add);
            }
        }
    }

    void build_talker_decode_recording(DeviceState& s) const {
        gpu.begin_reusable(talker_layers * 20 + 16, talker_layers * 160 + 32);
        try {
            record_talker_step(s, 0);
            s.talker_decode_rec = gpu.finish_reusable();
        } catch (...) {
            gpu.cancel();
            throw;
        }
    }

    void build_cp_and_talker_recording(DeviceState& s) const {
        gpu.begin_reusable(codebook_count * cp_layers * 10 + talker_layers * 20 + 160,
                           codebook_count * cp_layers * 96 + talker_layers * 160 + 640);
        try {
            record_cp_steps(s);
            record_talker_step(s, 0);
            s.cp_and_talker_rec = gpu.finish_reusable();
        } catch (...) {
            gpu.cancel();
            throw;
        }
    }

    void ensure_talker_split_recording(DeviceState& s, std::uint32_t visible) const {
        const std::uint32_t bucket = std::min<std::uint32_t>(
            static_cast<std::uint32_t>(s.kv_capacity),
            ((visible + 63u) / 64u) * 64u);
        if (s.talker_split_rec && bucket <= s.split_visible_cap && s.split_visible_cap - bucket < 64u) {
            return;
        }
        s.talker_split_rec = {};
        s.cp_and_talker_split_rec = {};
        gpu.begin_reusable(talker_layers * 20 + 16, talker_layers * 176 + 32);
        try {
            record_talker_step(s, bucket);
            s.talker_split_rec = gpu.finish_reusable();
        } catch (...) {
            gpu.cancel();
            s.talker_split_rec = {};
            s.split_visible_cap = 0;
            return;
        }
        gpu.begin_reusable(codebook_count * cp_layers * 10 + talker_layers * 20 + 160,
                           codebook_count * cp_layers * 96 + talker_layers * 176 + 640);
        try {
            record_cp_steps(s);
            record_talker_step(s, bucket);
            s.cp_and_talker_split_rec = gpu.finish_reusable();
            s.split_visible_cap = bucket;
        } catch (...) {
            gpu.cancel();
            s.cp_and_talker_split_rec = {};
            s.split_visible_cap = bucket;
        }
    }

    void replay_talker_at(DeviceState& s, std::uint32_t pos) const {
        gpu.write(s.talker_x, std::as_bytes(std::span(&pos, 1)), 2048u * sizeof(float));
        if (pos + 1u >= Gpu::split_attention_min_visible) {
            ensure_talker_split_recording(s, pos + 1u);
            if (s.talker_split_rec) {
                gpu.replay(s.talker_split_rec);
                return;
            }
        }
        gpu.replay(s.talker_decode_rec);
    }

    void replay_cp_and_talker_at(DeviceState& s, std::uint32_t next_pos) const {
        gpu.write(s.talker_x, std::as_bytes(std::span(&next_pos, 1)), 2048u * sizeof(float));
        if (next_pos + 1u >= Gpu::split_attention_min_visible) {
            ensure_talker_split_recording(s, next_pos + 1u);
            if (s.cp_and_talker_split_rec) {
                gpu.replay(s.cp_and_talker_split_rec);
                return;
            }
        }
        gpu.replay(s.cp_and_talker_rec);
    }

    void build_cp_recording(DeviceState& s) const {
        gpu.begin_reusable(codebook_count * cp_layers * 10 + 128, codebook_count * cp_layers * 96 + 512);
        try {
            record_cp_steps(s);
            s.cp_full_rec = gpu.finish_reusable();
        } catch (...) {
            gpu.cancel();
            throw;
        }
    }

    std::vector<float> build_prefill_embeddings(std::span<const std::uint32_t> text_tokens,
                                                const Qwen3GenerationOptions& opts,
                                                const Vec* speaker_vec,
                                                const Vec* style_vec) const {
        const auto add_vecs = [&](const Vec& a, const Vec& b) {
            Vec out(talker_hidden);
            for (std::uint32_t i = 0; i < talker_hidden; ++i) out[i] = a[i] + b[i];
            return out;
        };

        const Vec codec_pad_emb = load_row(*talker_codec_emb, codec_pad_id);
        const Vec codec_bos_emb = load_row(*talker_codec_emb, codec_bos_id);
        std::vector<float> embeds;
        const auto push_vec = [&](const Vec& v) { embeds.insert(embeds.end(), v.begin(), v.end()); };

        if (conditioned) {
            const std::uint32_t lang = language_id(opts.language, "");
            std::vector<std::uint32_t> lang_prefix;
            if (lang == 0) {
                lang_prefix = {codec_nothink_id, codec_think_bos_id, codec_think_eos_id};
            } else {
                lang_prefix = {codec_think_id, codec_think_bos_id, lang, codec_think_eos_id};
            }
            const std::size_t total_len = 3 + lang_prefix.size() + 1 + 1 + text_tokens.size() + 1 + 1;
            embeds.reserve(total_len * talker_hidden);

            for (const auto& r : role_embeds) push_vec(r);
            for (std::uint32_t cid : lang_prefix) {
                push_vec(add_vecs(tts_pad_embed, load_row(*talker_codec_emb, cid)));
            }
            // Slot 7: tts_pad + speaker_embed (matches ConditionedQwen3TTS exactly)
            push_vec(add_vecs(tts_pad_embed, *speaker_vec));
            push_vec(add_vecs(tts_bos_embed, codec_pad_emb));
            for (std::uint32_t tid : text_tokens) {
                push_vec(add_vecs(project_text_token(tid), codec_pad_emb));
            }
            push_vec(add_vecs(tts_eos_embed, codec_pad_emb));
            push_vec(add_vecs(tts_pad_embed, codec_bos_emb));

            // MOSS additive speaker + style bias across ALL prefill positions
            for (std::size_t pos = 0; pos < total_len; ++pos) {
                float* row = embeds.data() + pos * talker_hidden;
                for (std::uint32_t c = 0; c < talker_hidden; ++c) {
                    row[c] += (*speaker_vec)[c] + (*style_vec)[c];
                }
            }
            return embeds;
        }

        const std::uint32_t spk = opts.speaker_id.has_value()
                                      ? *opts.speaker_id
                                      : resolve_speaker_id(opts.speaker);
        const std::uint32_t lang = language_id(opts.language, opts.speaker);

        std::vector<std::uint32_t> codec_prefix;
        if (lang == 0) {
            codec_prefix = {codec_nothink_id, codec_think_bos_id, codec_think_eos_id, spk};
        } else {
            codec_prefix = {codec_think_id, codec_think_bos_id, lang, codec_think_eos_id, spk};
        }
        const std::size_t total_len = 3 + codec_prefix.size() + 1 + text_tokens.size() + 1 + 1;
        embeds.reserve(total_len * talker_hidden);

        for (const auto& r : role_embeds) push_vec(r);
        for (std::uint32_t cid : codec_prefix) {
            push_vec(add_vecs(tts_pad_embed, load_row(*talker_codec_emb, cid)));
        }
        push_vec(add_vecs(tts_bos_embed, codec_pad_emb));
        for (std::uint32_t tid : text_tokens) {
            push_vec(add_vecs(project_text_token(tid), codec_pad_emb));
        }
        push_vec(add_vecs(tts_eos_embed, codec_pad_emb));
        push_vec(add_vecs(tts_pad_embed, codec_bos_emb));
        return embeds;
    }

    Qwen3Codes generate(std::span<const std::uint32_t> text_tokens,
                        const Qwen3GenerationOptions& opts) const {
        if (text_tokens.empty()) {
            throw std::invalid_argument("Input text produced no tokens");
        }
        if (opts.max_frames == 0 || opts.max_frames > 4096) {
            throw std::invalid_argument("max_frames must be in [1, 4096]");
        }
        const bool profile = std::getenv("MOSS_PROFILE") != nullptr;
        using Clock = std::chrono::steady_clock;
        const auto now = [&] { return profile ? Clock::now() : Clock::time_point{}; };
        const auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };

        const auto t0 = now();
        Vec speaker_vec;
        Vec style_vec;
        if (conditioned) {
            const std::uint32_t spk_id = opts.speaker_id.has_value()
                                             ? *opts.speaker_id
                                             : resolve_speaker_id(opts.speaker);
            if (spk_id >= speaker_embed_table->shape.front()) {
                throw std::invalid_argument("Speaker ID out of range: " + std::to_string(spk_id));
            }
            if (opts.emotion_id >= emotion_cond->num_emotions()) {
                throw std::invalid_argument("Emotion ID out of range: " + std::to_string(opts.emotion_id));
            }
            speaker_vec = load_row(*speaker_embed_table, spk_id);
            style_vec = emotion_cond->make(opts.emotion_id, opts.energy, opts.style_strength);
        }

        const auto prefill_embeds = build_prefill_embeddings(
            text_tokens, opts, conditioned ? &speaker_vec : nullptr, conditioned ? &style_vec : nullptr);
        const std::uint32_t prompt_len = static_cast<std::uint32_t>(prefill_embeds.size() / talker_hidden);
        ensure_device_state(prompt_len + opts.max_frames + 1);
        auto& s = *dev;

        // Refresh per-utterance GPU conditioning buffers (no command-buffer re-recording needed!)
        if (conditioned) {
            Vec pad_plus_cond(talker_hidden);
            for (std::uint32_t c = 0; c < talker_hidden; ++c) {
                pad_plus_cond[c] = tts_pad_embed[c] + speaker_vec[c] + style_vec[c];
            }
            gpu.write(s.tts_pad_gpu, std::as_bytes(std::span(pad_plus_cond)));
            for (std::uint32_t i = 0; i < talker_layers; ++i) {
                const Vec& cond = (i % 2 == 0) ? speaker_vec : style_vec;
                const Vec coeffs = adaln[i].compute_coeffs(cond);
                gpu.write(s.adaln_coeffs[i], std::as_bytes(std::span(coeffs)));
            }
        }
        const auto t1 = now();

        // Prefill positions [0 .. prompt_len - 2] in batches of prefill_batch (32).
        const std::uint32_t batch_prefix = prompt_len - 1;
        for (std::uint32_t start = 0; start < batch_prefix; start += prefill_batch) {
            const std::uint32_t count = std::min(prefill_batch, batch_prefix - start);
            gpu.write(s.talker_x, std::as_bytes(std::span(prefill_embeds).subspan(
                                      std::size_t{start} * talker_hidden, std::size_t{count} * talker_hidden)));
            gpu.begin();
            try {
                (void)record_talker_layers(s, count, start, false, 0);
                gpu.submit();
            } catch (...) {
                gpu.cancel();
                throw;
            }
        }

        // Run final prefill position [prompt_len - 1] via replay_talker_at:
        gpu.write(s.talker_x, std::as_bytes(std::span(prefill_embeds).subspan(
                                  std::size_t{batch_prefix} * talker_hidden, talker_hidden)));
        replay_talker_at(s, batch_prefix);
        const auto t2 = now();

        std::mt19937_64 rng(opts.seed);
        std::uniform_real_distribution<float> uniform01(0.0f, 1.0f);
        std::vector<float> logits(talker_vocab);
        std::array<std::uint8_t, talker_vocab> seen{};
        std::array<std::uint32_t, codebook_count> frame_tokens{};
        CpDraws draws{};
        draws.temperature = opts.subtalker.temperature;
        draws.top_p = opts.subtalker.top_p;
        draws.top_k = opts.subtalker.top_k;

        Qwen3Codes result;
        result.codes.reserve(std::size_t{opts.max_frames} * codebook_count);

        double decode_ms = 0.0;

        for (std::uint32_t step = 0; step < opts.max_frames; ++step) {
            gpu.read(s.talker_logits, std::as_writable_bytes(std::span(logits)));
            const std::uint32_t c0 = sample_talker_c0(logits, opts.talker, seen, step, rng);
            if (c0 == codec_eos_id) {
                result.ended = true;
                break;
            }
            seen[c0] = 1;
            frame_tokens[0] = c0;

            // Prepare 15 uniform draws for GPU Code Predictor sampling.
            for (std::uint32_t k = 0; k < cp_steps; ++k) {
                draws.uniform_draws[k] = uniform01(rng);
            }
            gpu.write(s.cp_tokens, std::as_bytes(std::span(&c0, 1)));
            gpu.write(s.cp_draws, std::as_bytes(std::span(&draws, 1)));

            // Replay ALL 16 Code Predictor steps + 28-layer Talker decode in ONE SINGLE GPU SUBMIT!
            const auto tstep0 = now();
            if (step + 1 < opts.max_frames) {
                replay_cp_and_talker_at(s, prompt_len + step);
            } else {
                gpu.replay(s.cp_full_rec);
            }
            gpu.read(s.cp_tokens, std::as_writable_bytes(std::span(frame_tokens)));
            decode_ms += ms(tstep0, now());

            for (std::uint32_t k = 0; k < codebook_count; ++k) {
                result.codes.push_back(static_cast<std::int32_t>(frame_tokens[k]));
            }
        }

        if (profile) {
            std::cerr << "[PROFILE:qwen3_talker] frames=" << result.frames()
                      << " prepare=" << ms(t0, t1) << "ms"
                      << " prefill=" << ms(t1, t2) << "ms"
                      << " decode(cp+talker)=" << decode_ms << "ms\n";
        }
        return result;
    }
};

Qwen3Talker::Qwen3Talker(const TensorStore& weights, Gpu& gpu, std::span<const Speaker> speakers)
    : impl_(std::make_unique<Impl>(weights, gpu, speakers)) {}

Qwen3Talker::~Qwen3Talker() = default;

Qwen3Codes Qwen3Talker::generate(std::span<const std::uint32_t> text_tokens,
                                 const Qwen3GenerationOptions& options) const {
    return impl_->generate(text_tokens, options);
}

void Qwen3Talker::release_device_state() const {
    impl_->dev.reset();
}

bool Qwen3Talker::is_conditioned() const noexcept {
    return impl_->conditioned;
}

std::uint32_t Qwen3Talker::num_speakers() const noexcept {
    return impl_->num_speakers();
}

std::uint32_t Qwen3Talker::num_emotions() const noexcept {
    return impl_->num_emotions();
}

std::uint32_t Qwen3Talker::resolve_speaker_id(std::string_view name) const {
    return impl_->resolve_speaker_id(name);
}

std::string Qwen3Talker::speaker_name(std::uint32_t id) const {
    return impl_->speaker_name(id);
}

}  // namespace moss
