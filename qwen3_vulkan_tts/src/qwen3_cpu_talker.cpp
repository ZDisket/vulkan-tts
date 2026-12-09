#include "qwen3_cpu_talker.hpp"

#include "assets.hpp"
#include "cpu_ops.hpp"
#include "half_bulk.hpp"
#include "sampling.hpp"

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
constexpr std::uint32_t half_head = head_size / 2;
constexpr std::uint32_t query_size = query_heads * head_size;  // 2048
constexpr std::uint32_t kv_size = kv_heads * head_size;      // 1024
constexpr std::uint32_t talker_vocab = 3072;
constexpr std::uint32_t cp_vocab = 2048;
constexpr std::uint32_t codebook_count = 16;
constexpr std::uint32_t cp_steps = codebook_count - 1;       // 15
constexpr float attn_scale = 0.08838834764831845f;           // 1 / sqrt(128)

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

struct Rotary {
    std::array<float, half_head> cos;
    std::array<float, half_head> sin;
};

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
        if (std::isalnum(uc)) out.push_back(static_cast<char>(std::tolower(uc)));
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

void load_row_into(const Tensor& tensor, std::uint32_t row, std::span<float> dst) {
    const std::size_t width = dst.size();
    const std::size_t offset = std::size_t{row} * width;
    switch (tensor.dtype) {
    case DType::F16:
        decode_fp16(tensor.data.subspan(offset * sizeof(std::uint16_t), width * sizeof(std::uint16_t)), dst);
        break;
    case DType::F32:
        std::memcpy(dst.data(), tensor.data.data() + offset * sizeof(float), width * sizeof(float));
        break;
    case DType::I8: {
        const float scale = tensor.scales[row];
        for (std::size_t i = 0; i < width; ++i) {
            dst[i] = scale * static_cast<float>(std::bit_cast<std::int8_t>(tensor.data[offset + i]));
        }
        break;
    }
    }
}

Vec linear_f32_cpu(const Tensor& weight, std::span<const float> bias, std::span<const float> input) {
    const std::uint32_t rows = weight.shape.at(0);
    const std::uint32_t cols = weight.shape.at(1);
    Vec out(rows);
    if (weight.dtype == DType::F32) {
        const auto* w = reinterpret_cast<const float*>(weight.data.data());
        for (std::uint32_t r = 0; r < rows; ++r) {
            float acc = bias[r];
            const float* wrow = w + std::size_t{r} * cols;
            for (std::uint32_t c = 0; c < cols; ++c) acc += wrow[c] * input[c];
            out[r] = acc;
        }
    } else {
        auto& pool = cpu::shared_pool();
        cpu::gemv(pool, weight, input.data(), out.data(), bias.data(), false, false);
    }
    return out;
}

std::vector<Rotary> make_rotations(std::size_t count) {
    std::array<float, half_head> freq{};
    for (std::size_t i = 0; i < half_head; ++i) {
        freq[i] = std::pow(1000000.0f, -2.0f * static_cast<float>(i) / static_cast<float>(head_size));
    }
    std::vector<Rotary> rot(count);
    for (std::size_t pos = 0; pos < count; ++pos) {
        for (std::size_t i = 0; i < half_head; ++i) {
            const float angle = static_cast<float>(pos) * freq[i];
            rot[pos].cos[i] = std::cos(angle);
            rot[pos].sin[i] = std::sin(angle);
        }
    }
    return rot;
}

inline void apply_head_norm_rope(float* vec, const float* norm_w, const Rotary& r) noexcept {
    float sum_sq = cpu::dot_f32(vec, vec, head_size);
    const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_size) + 1e-6f);
    alignas(64) float tmp[head_size];
    for (std::uint32_t i = 0; i < head_size; ++i) tmp[i] = vec[i] * inv * norm_w[i];
    for (std::uint32_t i = 0; i < half_head; ++i) {
        const float c = r.cos[i];
        const float s = r.sin[i];
        const float a = tmp[i];
        const float b = tmp[i + half_head];
        vec[i] = a * c - b * s;
        vec[i + half_head] = b * c + a * s;
    }
}

inline void apply_adaln_inplace(float* x, const float* norm_w, const float* coeffs, std::uint32_t width) noexcept {
    const float sum_sq = cpu::dot_f32(x, x, width);
    const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(width) + 1e-6f);
    const float* gamma = coeffs;
    const float* beta = coeffs + width;
    for (std::uint32_t i = 0; i < width; ++i) {
        const float normed = x[i] * inv * norm_w[i];
        x[i] += normed * gamma[i] + beta[i];
    }
}

struct CpuBlock {
    Weights q_proj;
    Weights k_proj;
    Weights v_proj;
    Weights o_proj;
    Weights gate_proj;
    Weights up_proj;
    Weights down_proj;
    Vec input_norm;
    Vec post_norm;
    Vec q_norm;
    Vec k_norm;

    CpuBlock(const TensorStore& store, const std::string& pfx)
        : q_proj(&store.at(pfx + ".self_attn.q_proj.weight")),
          k_proj(&store.at(pfx + ".self_attn.k_proj.weight")),
          v_proj(&store.at(pfx + ".self_attn.v_proj.weight")),
          o_proj(&store.at(pfx + ".self_attn.o_proj.weight")),
          gate_proj(&store.at(pfx + ".mlp.gate_proj.weight")),
          up_proj(&store.at(pfx + ".mlp.up_proj.weight")),
          down_proj(&store.at(pfx + ".mlp.down_proj.weight")),
          input_norm(load_row(store.at(pfx + ".input_layernorm.weight"))),
          post_norm(load_row(store.at(pfx + ".post_attention_layernorm.weight"))),
          q_norm(load_row(store.at(pfx + ".self_attn.q_norm.weight"))),
          k_norm(load_row(store.at(pfx + ".self_attn.k_norm.weight"))) {}
};

struct CpuAdaptiveNorm {
    Vec norm;
    Weights mod_w;
    Vec mod_b;

    CpuAdaptiveNorm(const TensorStore& store, const std::string& pfx)
        : norm(load_row(store.at(pfx + ".norm.weight"))),
          mod_w(&store.at(pfx + ".modulation.weight")),
          mod_b(load_row(store.at(pfx + ".modulation.bias"))) {}

    void compute_coeffs(cpu::ThreadPool& pool, std::span<const float> cond, float* dst) const {
        cpu::gemv(pool, *mod_w, cond.data(), dst, mod_b.data(), false, false);
    }
};

struct CpuEmotionConditioner {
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

    explicit CpuEmotionConditioner(const TensorStore& store, const std::string& pfx = "emotion_conditioner")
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

        Vec gate = linear_f32_cpu(*gate_in_w, gate_in_b, std::span<const float>(&e, 1));
        for (float& v : gate) v = v / (1.0f + std::exp(-v));
        gate = linear_f32_cpu(*gate_out_w, gate_out_b, gate);
        for (float& v : gate) v = 1.0f / (1.0f + std::exp(-v));

        Vec emo = load_row(*emotions, eid);
        for (std::size_t i = 0; i < emo.size(); ++i) emo[i] *= (1.0f + gate[i]);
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

struct CpuKvCache {
    // Head-major layout: [kv_heads][capacity][head_size] in FP16 for contiguous SIMD dot/axpy!
    std::size_t capacity = 0;
    std::vector<std::uint16_t> keys;
    std::vector<std::uint16_t> values;

    void ensure(std::size_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        keys.resize(std::size_t{kv_heads} * capacity * head_size);
        values.resize(std::size_t{kv_heads} * capacity * head_size);
    }

    std::uint16_t* k_ptr(std::uint32_t kh, std::uint32_t pos) noexcept {
        return keys.data() + (std::size_t{kh} * capacity + pos) * head_size;
    }
    std::uint16_t* v_ptr(std::uint32_t kh, std::uint32_t pos) noexcept {
        return values.data() + (std::size_t{kh} * capacity + pos) * head_size;
    }
    const std::uint16_t* k_ptr(std::uint32_t kh, std::uint32_t pos) const noexcept {
        return keys.data() + (std::size_t{kh} * capacity + pos) * head_size;
    }
    const std::uint16_t* v_ptr(std::uint32_t kh, std::uint32_t pos) const noexcept {
        return values.data() + (std::size_t{kh} * capacity + pos) * head_size;
    }
};

std::uint32_t sample_talker_c0(std::span<float> logits, const Sampling& s,
                               std::span<const std::uint8_t> seen, std::uint32_t step,
                               std::mt19937_64& rng) {
    if (s.repetition_penalty != 1.0f) {
        for (std::size_t i = 0; i < logits.size(); ++i) {
            if (seen[i]) {
                logits[i] = logits[i] < 0.0f ? logits[i] * s.repetition_penalty
                                             : logits[i] / s.repetition_penalty;
            }
        }
    }
    for (std::uint32_t i = 2048; i < talker_vocab; ++i) {
        if (i != codec_eos_id) logits[i] = -std::numeric_limits<float>::infinity();
    }
    if (step < 2) logits[codec_eos_id] = -std::numeric_limits<float>::infinity();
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

std::uint32_t sample_cp_token(std::span<float> logits, const Sampling& s, std::mt19937_64& rng) {
    if (s.temperature <= 0.0f || s.top_k == 1) {
        std::uint32_t best = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (std::uint32_t i = 0; i < logits.size(); ++i) {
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

struct CpuQwen3Talker::Impl {
    Weights text_embedding;
    Weights text_fc1_w;
    Vec text_fc1_b;
    Weights text_fc2_w;
    Vec text_fc2_b;
    Weights talker_codec_emb;
    std::array<Weights, cp_steps> cp_codec_embs;
    std::array<Weights, cp_steps> cp_lm_heads;
    Weights talker_codec_head;

    std::uint32_t talker_hidden = cp_hidden_size;
    std::uint32_t talker_inter = cp_intermediate_size;
    bool has_cp_proj = false;
    Weights cp_proj_w = nullptr;
    Vec cp_proj_b;

    bool conditioned = false;
    Weights speaker_embed_table = nullptr;
    std::optional<CpuEmotionConditioner> emotion_cond;
    std::vector<CpuAdaptiveNorm> adaln;
    std::vector<Speaker> speaker_catalog;

    std::vector<CpuBlock> talker;
    Vec talker_norm;
    std::vector<CpuBlock> cp;
    Vec cp_norm;

    Vec tts_bos_embed;
    Vec tts_eos_embed;
    Vec tts_pad_embed;
    std::array<Vec, 3> role_embeds;

    std::vector<Rotary> cp_rope;

    // Persistent scratch & KV caches reused across utterances (zero realloc per call!)
    struct Scratch {
        std::size_t kv_capacity = 0;
        std::vector<CpuKvCache> talker_kv;
        std::vector<Rotary> talker_rope;
        std::vector<CpuKvCache> cp_kv;

        std::array<Vec, talker_layers> adaln_coeffs;
        Vec x;
        Vec normed;
        Vec q;
        Vec k;
        Vec v;
        Vec ctx;
        Vec gate;
        Vec logits;

        // Code Predictor buffers (sized for batch=2 prefill!)
        Vec cp_in_raw; // [2 * talker_hidden] (only used when has_cp_proj)
        Vec cp_x;      // [2 * cp_hidden_size]
        Vec cp_normed; // [2 * cp_hidden_size]
        Vec cp_q;      // [2 * query_size]
        Vec cp_k;      // [2 * kv_size]
        Vec cp_v;      // [2 * kv_size]
        Vec cp_ctx;    // [2 * query_size]
        Vec cp_gate;   // [2 * cp_intermediate_size]
        Vec cp_logits; // [cp_vocab]
        Vec cp_emb_tmp;

        Scratch()
            : talker_kv(talker_layers),
              cp_kv(cp_layers),
              q(query_size),
              k(kv_size),
              v(kv_size),
              ctx(query_size),
              logits(talker_vocab),
              cp_x(2 * cp_hidden_size),
              cp_normed(2 * cp_hidden_size),
              cp_q(2 * query_size),
              cp_k(2 * kv_size),
              cp_v(2 * kv_size),
              cp_ctx(2 * query_size),
              cp_gate(2 * cp_intermediate_size),
              cp_logits(cp_vocab) {
            for (auto& kv : cp_kv) kv.ensure(codebook_count);
        }

        void init(std::uint32_t th, std::uint32_t ti, bool use_cp_proj) {
            x.resize(th);
            normed.resize(th);
            gate.resize(ti);
            cp_emb_tmp.resize(th);
            if (use_cp_proj) cp_in_raw.resize(2 * th);
            for (auto& c : adaln_coeffs) c.resize(2 * th);
        }

        void ensure_kv(std::size_t needed) {
            if (needed <= kv_capacity) return;
            const std::size_t next_cap = std::max<std::size_t>(needed, 512);
            for (auto& kv : talker_kv) kv.ensure(next_cap);
            talker_rope = make_rotations(next_cap);
            kv_capacity = next_cap;
        }
    };
    mutable Scratch sc;

    Vec project_text_token(std::uint32_t token_id) const {
        auto& pool = cpu::shared_pool();
        Vec emb = load_row(*text_embedding, token_id);
        Vec h(text_hidden_size);
        cpu::gemv(pool, *text_fc1_w, emb.data(), h.data(), text_fc1_b.data(), false, false);
        for (float& x : h) x = x / (1.0f + std::exp(-x));
        Vec out(talker_hidden);
        cpu::gemv(pool, *text_fc2_w, h.data(), out.data(), text_fc2_b.data(), false, false);
        return out;
    }

    Vec project_text_tokens_batch(std::span<const std::uint32_t> token_ids) const {
        const std::size_t n = token_ids.size();
        if (n == 0) return {};
        auto& pool = cpu::shared_pool();
        Vec emb(n * text_hidden_size);
        for (std::size_t i = 0; i < n; ++i) {
            load_row_into(*text_embedding, token_ids[i], std::span<float>(emb.data() + i * text_hidden_size, text_hidden_size));
        }
        Vec h(n * text_hidden_size);
        cpu::gemm(pool, *text_fc1_w, emb.data(), h.data(), n, text_fc1_b.data(), false, false);
        pool.parallel_for(h.size(), 256, [&](std::size_t i0, std::size_t i1, std::size_t) {
            for (std::size_t i = i0; i < i1; ++i) h[i] = h[i] / (1.0f + std::exp(-h[i]));
        });
        Vec out(n * talker_hidden);
        cpu::gemm(pool, *text_fc2_w, h.data(), out.data(), n, text_fc2_b.data(), false, false);
        return out;
    }

    Impl(const TensorStore& store, std::span<const Speaker> speakers)
        : text_embedding(&store.at("talker.model.text_embedding.weight")),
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
          talker_norm(load_row(store.at("talker.model.norm.weight"))),
          cp_norm(load_row(store.at("talker.code_predictor.model.norm.weight"))),
          cp_rope(make_rotations(codebook_count)) {
        for (std::uint32_t i = 0; i < cp_steps; ++i) {
            cp_codec_embs[i] = &store.at("talker.code_predictor.model.codec_embedding." + std::to_string(i) + ".weight");
            cp_lm_heads[i] = &store.at("talker.code_predictor.lm_head." + std::to_string(i) + ".weight");
        }
        if (has_cp_proj) {
            cp_proj_w = &store.at("talker.code_predictor.small_to_mtp_projection.weight");
            cp_proj_b = load_row(store.at("talker.code_predictor.small_to_mtp_projection.bias"));
        }
        if (conditioned) {
            speaker_embed_table = &store.at("speaker_embed.weight");
            emotion_cond.emplace(store, "emotion_conditioner");
            adaln.reserve(talker_layers);
            for (std::uint32_t i = 0; i < talker_layers; ++i) {
                adaln.emplace_back(store, "speaker_adaln." + std::to_string(i));
            }
        }
        talker.reserve(talker_layers);
        for (std::uint32_t i = 0; i < talker_layers; ++i) {
            talker.emplace_back(store, "talker.model.layers." + std::to_string(i));
        }
        talker_inter = talker[0].gate_proj->shape.at(0);
        sc.init(talker_hidden, talker_inter, has_cp_proj);
        cp.reserve(cp_layers);
        for (std::uint32_t i = 0; i < cp_layers; ++i) {
            cp.emplace_back(store, "talker.code_predictor.model.layers." + std::to_string(i));
        }
        tts_bos_embed = project_text_token(tok_tts_bos);
        tts_eos_embed = project_text_token(tok_tts_eos);
        tts_pad_embed = project_text_token(tok_tts_pad);
        role_embeds[0] = project_text_token(tok_im_start);
        role_embeds[1] = project_text_token(tok_assistant);
        role_embeds[2] = project_text_token(tok_newline);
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
        if (name.empty()) return 0u;
        const std::uint32_t count = speaker_embed_table->shape.front();
        if (std::all_of(name.begin(), name.end(), [](unsigned char c) { return std::isdigit(c); })) {
            std::uint32_t parsed = 0;
            const auto res = std::from_chars(name.data(), name.data() + name.size(), parsed);
            if (res.ec == std::errc{} && res.ptr == name.data() + name.size() && parsed < count) return parsed;
            throw std::invalid_argument("Speaker ID out of range: " + std::string(name));
        }
        const auto exact_lower = lower_ascii(name);
        for (const auto& sp : speaker_catalog) {
            if (lower_ascii(sp.name) == exact_lower && sp.id < count) return sp.id;
        }
        const auto norm_key = normalize_lookup_key(name);
        for (const auto& sp : speaker_catalog) {
            if (normalize_lookup_key(sp.name) == norm_key && sp.id < count) return sp.id;
        }
        throw std::invalid_argument("Unsupported speaker: " + std::string(name));
    }

    std::string speaker_name(std::uint32_t id) const {
        for (const auto& sp : speaker_catalog) {
            if (sp.id == id) return sp.name;
        }
        return std::to_string(id);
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

        const Vec proj_text = project_text_tokens_batch(text_tokens);

        if (conditioned) {
            const std::uint32_t lang = Qwen3Talker::language_id(opts.language, "");
            std::vector<std::uint32_t> lang_prefix;
            if (lang == 0) lang_prefix = {codec_nothink_id, codec_think_bos_id, codec_think_eos_id};
            else lang_prefix = {codec_think_id, codec_think_bos_id, lang, codec_think_eos_id};
            const std::size_t total_len = 3 + lang_prefix.size() + 1 + 1 + text_tokens.size() + 1 + 1;
            embeds.reserve(total_len * talker_hidden);

            for (const auto& r : role_embeds) push_vec(r);
            for (std::uint32_t cid : lang_prefix) push_vec(add_vecs(tts_pad_embed, load_row(*talker_codec_emb, cid)));
            push_vec(add_vecs(tts_pad_embed, *speaker_vec));
            push_vec(add_vecs(tts_bos_embed, codec_pad_emb));
            for (std::size_t ti = 0; ti < text_tokens.size(); ++ti) {
                const float* tp = proj_text.data() + ti * talker_hidden;
                for (std::uint32_t c = 0; c < talker_hidden; ++c) embeds.push_back(tp[c] + codec_pad_emb[c]);
            }
            push_vec(add_vecs(tts_eos_embed, codec_pad_emb));
            push_vec(add_vecs(tts_pad_embed, codec_bos_emb));

            for (std::size_t pos = 0; pos < total_len; ++pos) {
                float* row = embeds.data() + pos * talker_hidden;
                for (std::uint32_t c = 0; c < talker_hidden; ++c) row[c] += (*speaker_vec)[c] + (*style_vec)[c];
            }
            return embeds;
        }

        const std::uint32_t spk = opts.speaker_id.has_value() ? *opts.speaker_id : resolve_speaker_id(opts.speaker);
        const std::uint32_t lang = Qwen3Talker::language_id(opts.language, opts.speaker);
        std::vector<std::uint32_t> codec_prefix;
        if (lang == 0) codec_prefix = {codec_nothink_id, codec_think_bos_id, codec_think_eos_id, spk};
        else codec_prefix = {codec_think_id, codec_think_bos_id, lang, codec_think_eos_id, spk};
        const std::size_t total_len = 3 + codec_prefix.size() + 1 + text_tokens.size() + 1 + 1;
        embeds.reserve(total_len * talker_hidden);

        for (const auto& r : role_embeds) push_vec(r);
        for (std::uint32_t cid : codec_prefix) push_vec(add_vecs(tts_pad_embed, load_row(*talker_codec_emb, cid)));
        push_vec(add_vecs(tts_bos_embed, codec_pad_emb));
        for (std::size_t ti = 0; ti < text_tokens.size(); ++ti) {
            const float* tp = proj_text.data() + ti * talker_hidden;
            for (std::uint32_t c = 0; c < talker_hidden; ++c) embeds.push_back(tp[c] + codec_pad_emb[c]);
        }
        push_vec(add_vecs(tts_eos_embed, codec_pad_emb));
        push_vec(add_vecs(tts_pad_embed, codec_bos_emb));
        return embeds;
    }

    // Single-token attention + KV cache write (zero-malloc stack scores; inline for short seqs to avoid cross-NUMA barriers!)
    static void run_single_attention(cpu::ThreadPool& pool, const CpuBlock& blk,
                                     float* q, float* k, const float* v, float* ctx,
                                     CpuKvCache& kv, const Rotary& rope, std::uint32_t pos) {
        // 1. QK norm + RoPE + pack K/V to FP16 cache inline (8x128 floats = <0.4us, avoids a full threadpool barrier!)
        for (std::uint32_t kh = 0; kh < kv_heads; ++kh) {
            float* k_vec = k + kh * head_size;
            apply_head_norm_rope(k_vec, blk.k_norm.data(), rope);
            cpu::pack_fp16(std::span<const float>(k_vec, head_size),
                           std::span<std::uint16_t>(kv.k_ptr(kh, pos), head_size));
            cpu::pack_fp16(std::span<const float>(v + kh * head_size, head_size),
                           std::span<std::uint16_t>(kv.v_ptr(kh, pos), head_size));
        }
        const std::uint32_t visible = pos + 1u;
        const auto run_heads = [&](std::size_t h0, std::size_t h1) {
            alignas(64) float stack_scores[512];
            std::vector<float> heap_scores;
            float* scores = stack_scores;
            if (visible > 512u) {
                heap_scores.resize(visible);
                scores = heap_scores.data();
            }
            for (std::size_t h = h0; h < h1; ++h) {
                const std::uint32_t qh = static_cast<std::uint32_t>(h);
                const std::uint32_t kh = qh >> 1u;
                float* q_vec = q + qh * head_size;
                apply_head_norm_rope(q_vec, blk.q_norm.data(), rope);
                float* out = ctx + qh * head_size;
                if (visible == 1u) {
                    cpu::unpack_fp16(std::span<const std::uint16_t>(kv.v_ptr(kh, 0), head_size),
                                     std::span<float>(out, head_size));
                    continue;
                }
                const std::uint16_t* k_base = kv.k_ptr(kh, 0);
                const std::uint16_t* v_base = kv.v_ptr(kh, 0);
                float peak = -std::numeric_limits<float>::infinity();
                for (std::uint32_t t = 0; t < visible; ++t) {
                    const float sc = cpu::dot_f32_f16(q_vec, k_base + std::size_t{t} * head_size, head_size) * attn_scale;
                    scores[t] = sc;
                    if (sc > peak) peak = sc;
                }
                float sum = 0.0f;
                for (std::uint32_t t = 0; t < visible; ++t) {
                    const float w = std::exp(scores[t] - peak);
                    scores[t] = w;
                    sum += w;
                }
                const float inv_sum = 1.0f / sum;
                std::memset(out, 0, head_size * sizeof(float));
                for (std::uint32_t t = 0; t < visible; ++t) {
                    cpu::axpy_f32_f16(out, scores[t] * inv_sum, v_base + std::size_t{t} * head_size, head_size);
                }
            }
        };
        if (visible < 64u) {
            run_heads(0, query_heads);
        } else {
            pool.parallel_for(query_heads, 1, [&](std::size_t h0, std::size_t h1, std::size_t) {
                run_heads(h0, h1);
            });
        }
    }

    // Batched causal prefill across ALL prompt tokens [0..T-1] using register-blocked GEMM!
    void run_talker_prefill(cpu::ThreadPool& pool, Vec& hidden, std::uint32_t T) const {
        Vec normed(std::size_t{T} * talker_hidden);
        Vec q_buf(std::size_t{T} * query_size);
        Vec k_buf(std::size_t{T} * kv_size);
        Vec v_buf(std::size_t{T} * kv_size);
        Vec ctx_buf(std::size_t{T} * query_size);
        Vec gate_buf(std::size_t{T} * talker_inter);
        Vec up_buf(std::size_t{T} * talker_inter);

        for (std::uint32_t l = 0; l < talker_layers; ++l) {
            const auto& blk = talker[l];
            auto& kv = sc.talker_kv[l];

            // 1. Optional AdaLN + input_layernorm (pure FP32 SIMD, parallel across T tokens)
            pool.parallel_for(T, 1, [&](std::size_t t0, std::size_t t1, std::size_t) {
                for (std::size_t t = t0; t < t1; ++t) {
                    float* xr = hidden.data() + t * talker_hidden;
                    float* nr = normed.data() + t * talker_hidden;
                    if (conditioned) {
                        cpu::adaln_rmsnorm_f32(xr, adaln[l].norm.data(), sc.adaln_coeffs[l].data(),
                                               blk.input_norm.data(), nr, talker_hidden, 1e-6f);
                    } else {
                        cpu::rmsnorm_eps(xr, blk.input_norm.data(), nr, talker_hidden, 1e-6f);
                    }
                }
            });

            // 2. Fused batched QKV GEMM
            cpu::gemm_qkv(pool, *blk.q_proj, *blk.k_proj, *blk.v_proj,
                          normed.data(), q_buf.data(), k_buf.data(), v_buf.data(), T);

            // 3. QK norm + RoPE + KV cache write (parallel across T)
            pool.parallel_for(T, 1, [&](std::size_t t0, std::size_t t1, std::size_t) {
                for (std::size_t t = t0; t < t1; ++t) {
                    const auto pos = static_cast<std::uint32_t>(t);
                    const auto& rope = sc.talker_rope[pos];
                    for (std::uint32_t kh = 0; kh < kv_heads; ++kh) {
                        float* k_vec = k_buf.data() + t * kv_size + kh * head_size;
                        apply_head_norm_rope(k_vec, blk.k_norm.data(), rope);
                        cpu::pack_fp16(std::span<const float>(k_vec, head_size),
                                       std::span<std::uint16_t>(kv.k_ptr(kh, pos), head_size));
                        cpu::pack_fp16(std::span<const float>(v_buf.data() + t * kv_size + kh * head_size, head_size),
                                       std::span<std::uint16_t>(kv.v_ptr(kh, pos), head_size));
                    }
                    for (std::uint32_t qh = 0; qh < query_heads; ++qh) {
                        apply_head_norm_rope(q_buf.data() + t * query_size + qh * head_size, blk.q_norm.data(), rope);
                    }
                }
            });

            // 4. Causal attention across all (t, head) pairs in parallel!
            pool.parallel_for(std::size_t{T} * query_heads, 1, [&](std::size_t idx0, std::size_t idx1, std::size_t) {
                std::vector<float> scores(T);
                for (std::size_t idx = idx0; idx < idx1; ++idx) {
                    const std::uint32_t t = static_cast<std::uint32_t>(idx / query_heads);
                    const std::uint32_t qh = static_cast<std::uint32_t>(idx % query_heads);
                    const std::uint32_t kh = qh >> 1u;
                    const float* q_vec = q_buf.data() + std::size_t{t} * query_size + qh * head_size;
                    float* out = ctx_buf.data() + std::size_t{t} * query_size + qh * head_size;
                    const std::uint32_t visible = t + 1u;
                    const std::uint16_t* k_base = kv.k_ptr(kh, 0);
                    const std::uint16_t* v_base = kv.v_ptr(kh, 0);
                    float peak = -std::numeric_limits<float>::infinity();
                    for (std::uint32_t j = 0; j < visible; ++j) {
                        const float s = cpu::dot_f32_f16(q_vec, k_base + std::size_t{j} * head_size, head_size) * attn_scale;
                        scores[j] = s;
                        if (s > peak) peak = s;
                    }
                    float sum = 0.0f;
                    for (std::uint32_t j = 0; j < visible; ++j) {
                        const float w = std::exp(scores[j] - peak);
                        scores[j] = w;
                        sum += w;
                    }
                    const float inv_sum = 1.0f / sum;
                    std::memset(out, 0, head_size * sizeof(float));
                    for (std::uint32_t j = 0; j < visible; ++j) {
                        cpu::axpy_f32_f16(out, scores[j] * inv_sum, v_base + std::size_t{j} * head_size, head_size);
                    }
                }
            });

            // 5. o_proj + residual
            cpu::gemm(pool, *blk.o_proj, ctx_buf.data(), hidden.data(), T, nullptr, true, false);

            // 6. post_norm + MLP (gate, up, SwiGLU, down + residual)
            pool.parallel_for(T, 1, [&](std::size_t t0, std::size_t t1, std::size_t) {
                for (std::size_t t = t0; t < t1; ++t) {
                    cpu::rmsnorm_eps(hidden.data() + t * talker_hidden, blk.post_norm.data(),
                                     normed.data() + t * talker_hidden, talker_hidden, 1e-6f);
                }
            });
            cpu::gemm(pool, *blk.gate_proj, normed.data(), gate_buf.data(), T, nullptr, false, false);
            cpu::gemm(pool, *blk.up_proj, normed.data(), up_buf.data(), T, nullptr, false, false);
            pool.parallel_for(std::size_t{T} * talker_inter, 256, [&](std::size_t i0, std::size_t i1, std::size_t) {
                for (std::size_t i = i0; i < i1; ++i) {
                    const float g = gate_buf[i];
                    gate_buf[i] = (g / (1.0f + std::exp(-g))) * up_buf[i];
                }
            });
            cpu::gemm(pool, *blk.down_proj, gate_buf.data(), hidden.data(), T, nullptr, true, false);
        }

        // Final norm on last prompt token -> past_dst[0..talker_hidden-1] + logits -> sc.logits
        float* past_dst = has_cp_proj ? sc.cp_in_raw.data() : sc.cp_x.data();
        cpu::rmsnorm_eps(hidden.data() + std::size_t{T - 1} * talker_hidden, talker_norm.data(),
                         past_dst, talker_hidden, 1e-6f);
        cpu::gemv(pool, *talker_codec_head, past_dst, sc.logits.data(), nullptr, false, false);
    }

    // Single-token Talker decode at pos (reads sc.x, writes past_dst[0..talker_hidden-1] and sc.logits)
    void run_talker_decode(cpu::ThreadPool& pool, std::uint32_t pos) const {
        const auto& rope = sc.talker_rope[pos];
        for (std::uint32_t l = 0; l < talker_layers; ++l) {
            const auto& blk = talker[l];
            if (conditioned) {
                cpu::adaln_rmsnorm_f32(sc.x.data(), adaln[l].norm.data(), sc.adaln_coeffs[l].data(),
                                       blk.input_norm.data(), sc.normed.data(), talker_hidden, 1e-6f);
            } else {
                cpu::rmsnorm_eps(sc.x.data(), blk.input_norm.data(), sc.normed.data(), talker_hidden, 1e-6f);
            }
            cpu::gemv_qkv(pool, *blk.q_proj, *blk.k_proj, *blk.v_proj,
                          sc.normed.data(), sc.q.data(), sc.k.data(), sc.v.data());
            run_single_attention(pool, blk, sc.q.data(), sc.k.data(), sc.v.data(), sc.ctx.data(),
                                 sc.talker_kv[l], rope, pos);
            cpu::gemv(pool, *blk.o_proj, sc.ctx.data(), sc.x.data(), nullptr, true, false);
            cpu::rmsnorm_eps(sc.x.data(), blk.post_norm.data(), sc.normed.data(), talker_hidden, 1e-6f);
            cpu::gemv_swiglu(pool, *blk.gate_proj, *blk.up_proj, sc.normed.data(), sc.gate.data());
            cpu::gemv(pool, *blk.down_proj, sc.gate.data(), sc.x.data(), nullptr, true, false);
        }
        float* past_dst = has_cp_proj ? sc.cp_in_raw.data() : sc.cp_x.data();
        cpu::rmsnorm_eps(sc.x.data(), talker_norm.data(), past_dst, talker_hidden, 1e-6f);
        cpu::gemv(pool, *talker_codec_head, past_dst, sc.logits.data(), nullptr, false, false);
    }

    // Fused Batch=2 CP prefill ([past_hidden, c0_emb]) + steps 1..14 -> fills frame_tokens[1..15] & accumulates next Talker input in sc.x!
    void run_code_predictor(cpu::ThreadPool& pool, std::uint32_t c0, const Vec& pad_plus_cond,
                            const Sampling& sub_sampling, std::mt19937_64& rng,
                            std::array<std::uint32_t, codebook_count>& frame_tokens) const {
        // Put c0_emb in raw/cp_x[talker_hidden .. 2*talker_hidden-1], init sc.x = pad_plus_cond + c0_emb
        float* c0_dst = (has_cp_proj ? sc.cp_in_raw.data() : sc.cp_x.data()) + talker_hidden;
        load_row_into(*talker_codec_emb, c0, std::span<float>(c0_dst, talker_hidden));
        for (std::uint32_t c = 0; c < talker_hidden; ++c) sc.x[c] = pad_plus_cond[c] + c0_dst[c];
        if (has_cp_proj) {
            cpu::gemm(pool, *cp_proj_w, sc.cp_in_raw.data(), sc.cp_x.data(), 2, cp_proj_b.data(), false, false);
        }

        // Batch=2 prefill across CP layers 0..4 (reads every CP weight ONCE for both pos 0 and pos 1!)
        for (std::uint32_t l = 0; l < cp_layers; ++l) {
            const auto& blk = cp[l];
            auto& kv = sc.cp_kv[l];
            const bool last_layer = (l + 1u == cp_layers);

            cpu::rmsnorm_eps(sc.cp_x.data(), blk.input_norm.data(), sc.cp_normed.data(), cp_hidden_size, 1e-6f);
            cpu::rmsnorm_eps(sc.cp_x.data() + cp_hidden_size, blk.input_norm.data(), sc.cp_normed.data() + cp_hidden_size, cp_hidden_size, 1e-6f);
            cpu::gemm_qkv(pool, *blk.q_proj, *blk.k_proj, *blk.v_proj,
                          sc.cp_normed.data(), sc.cp_q.data(), sc.cp_k.data(), sc.cp_v.data(), 2);

            // Pack K[0], V[0], K[1], V[1] + 2-key attention inline (L1-resident, zero cross-socket barriers!)
            for (std::uint32_t kh = 0; kh < kv_heads; ++kh) {
                float* k0 = sc.cp_k.data() + kh * head_size;
                apply_head_norm_rope(k0, blk.k_norm.data(), cp_rope[0]);
                cpu::pack_fp16(std::span<const float>(k0, head_size), std::span<std::uint16_t>(kv.k_ptr(kh, 0), head_size));
                cpu::pack_fp16(std::span<const float>(sc.cp_v.data() + kh * head_size, head_size),
                               std::span<std::uint16_t>(kv.v_ptr(kh, 0), head_size));

                float* k1 = sc.cp_k.data() + kv_size + kh * head_size;
                apply_head_norm_rope(k1, blk.k_norm.data(), cp_rope[1]);
                cpu::pack_fp16(std::span<const float>(k1, head_size), std::span<std::uint16_t>(kv.k_ptr(kh, 1), head_size));
                cpu::pack_fp16(std::span<const float>(sc.cp_v.data() + kv_size + kh * head_size, head_size),
                               std::span<std::uint16_t>(kv.v_ptr(kh, 1), head_size));
            }
            for (std::uint32_t qh = 0; qh < query_heads; ++qh) {
                const std::uint32_t kh = qh >> 1u;
                float* q1 = sc.cp_q.data() + query_size + qh * head_size;
                apply_head_norm_rope(q1, blk.q_norm.data(), cp_rope[1]);
                const float s0 = cpu::dot_f32_f16(q1, kv.k_ptr(kh, 0), head_size) * attn_scale;
                const float s1 = cpu::dot_f32_f16(q1, kv.k_ptr(kh, 1), head_size) * attn_scale;
                const float peak = std::max(s0, s1);
                const float e0 = std::exp(s0 - peak);
                const float e1 = std::exp(s1 - peak);
                const float inv = 1.0f / (e0 + e1);
                const float w0 = e0 * inv;
                const float w1 = e1 * inv;

                if (!last_layer) {
                    float* out0 = sc.cp_ctx.data() + qh * head_size;
                    cpu::unpack_fp16(std::span<const std::uint16_t>(kv.v_ptr(kh, 0), head_size),
                                     std::span<float>(out0, head_size));
                    float* out1 = sc.cp_ctx.data() + query_size + qh * head_size;
                    std::memset(out1, 0, head_size * sizeof(float));
                    cpu::axpy_f32_f16(out1, w0, kv.v_ptr(kh, 0), head_size);
                    cpu::axpy_f32_f16(out1, w1, kv.v_ptr(kh, 1), head_size);
                } else {
                    float* out1 = sc.cp_ctx.data() + qh * head_size;
                    std::memset(out1, 0, head_size * sizeof(float));
                    cpu::axpy_f32_f16(out1, w0, kv.v_ptr(kh, 0), head_size);
                    cpu::axpy_f32_f16(out1, w1, kv.v_ptr(kh, 1), head_size);
                }
            }

            if (!last_layer) {
                cpu::gemm(pool, *blk.o_proj, sc.cp_ctx.data(), sc.cp_x.data(), 2, nullptr, true, false);
                cpu::rmsnorm_eps(sc.cp_x.data(), blk.post_norm.data(), sc.cp_normed.data(), cp_hidden_size, 1e-6f);
                cpu::rmsnorm_eps(sc.cp_x.data() + cp_hidden_size, blk.post_norm.data(), sc.cp_normed.data() + cp_hidden_size, cp_hidden_size, 1e-6f);
                cpu::gemm_swiglu(pool, *blk.gate_proj, *blk.up_proj, sc.cp_normed.data(), sc.cp_gate.data(), 2);
                cpu::gemm(pool, *blk.down_proj, sc.cp_gate.data(), sc.cp_x.data(), 2, nullptr, true, false);
            } else {
                // Final CP layer only runs o_proj + MLP on pos 1 (sc.cp_x + cp_hidden_size)!
                float* x1 = sc.cp_x.data() + cp_hidden_size;
                cpu::gemv(pool, *blk.o_proj, sc.cp_ctx.data(), x1, nullptr, true, false);
                cpu::rmsnorm_eps(x1, blk.post_norm.data(), sc.cp_normed.data(), cp_hidden_size, 1e-6f);
                cpu::gemv_swiglu(pool, *blk.gate_proj, *blk.up_proj, sc.cp_normed.data(), sc.cp_gate.data());
                cpu::gemv(pool, *blk.down_proj, sc.cp_gate.data(), x1, nullptr, true, false);
            }
        }

        // Step 0 head & sample (c_1) from sc.cp_x[1024..2047]
        for (std::uint32_t step = 0; step < cp_steps; ++step) {
            float* cur_x = (step == 0) ? (sc.cp_x.data() + cp_hidden_size) : sc.cp_x.data();
            if (step > 0) {
                const std::uint32_t pos = step + 1u;
                for (std::uint32_t l = 0; l < cp_layers; ++l) {
                    const auto& blk = cp[l];
                    cpu::rmsnorm_eps(cur_x, blk.input_norm.data(), sc.cp_normed.data(), cp_hidden_size, 1e-6f);
                    cpu::gemv_qkv(pool, *blk.q_proj, *blk.k_proj, *blk.v_proj,
                                  sc.cp_normed.data(), sc.cp_q.data(), sc.cp_k.data(), sc.cp_v.data());
                    run_single_attention(pool, blk, sc.cp_q.data(), sc.cp_k.data(), sc.cp_v.data(), sc.cp_ctx.data(),
                                         sc.cp_kv[l], cp_rope[pos], pos);
                    cpu::gemv(pool, *blk.o_proj, sc.cp_ctx.data(), cur_x, nullptr, true, false);
                    cpu::rmsnorm_eps(cur_x, blk.post_norm.data(), sc.cp_normed.data(), cp_hidden_size, 1e-6f);
                    cpu::gemv_swiglu(pool, *blk.gate_proj, *blk.up_proj, sc.cp_normed.data(), sc.cp_gate.data());
                    cpu::gemv(pool, *blk.down_proj, sc.cp_gate.data(), cur_x, nullptr, true, false);
                }
            }
            cpu::rmsnorm_eps(cur_x, cp_norm.data(), sc.cp_normed.data(), cp_hidden_size, 1e-6f);
            cpu::gemv(pool, *cp_lm_heads[step], sc.cp_normed.data(), sc.cp_logits.data(), nullptr, false, false);
            const std::uint32_t tok = sample_cp_token(sc.cp_logits, sub_sampling, rng);
            frame_tokens[step + 1u] = tok;

            load_row_into(*cp_codec_embs[step], tok, std::span<float>(sc.cp_emb_tmp.data(), talker_hidden));
            if (step + 1u < cp_steps) {
                if (has_cp_proj) {
                    cpu::gemv(pool, *cp_proj_w, sc.cp_emb_tmp.data(), sc.cp_x.data(), cp_proj_b.data(), false, false);
                } else {
                    std::memcpy(sc.cp_x.data(), sc.cp_emb_tmp.data(), cp_hidden_size * sizeof(float));
                }
            }
            for (std::uint32_t c = 0; c < talker_hidden; ++c) sc.x[c] += sc.cp_emb_tmp[c];
        }
    }

    Qwen3Codes generate(std::span<const std::uint32_t> text_tokens,
                        const Qwen3GenerationOptions& opts) const {
        if (text_tokens.empty()) throw std::invalid_argument("Input text produced no tokens");
        if (opts.max_frames == 0 || opts.max_frames > 4096) throw std::invalid_argument("max_frames must be in [1, 4096]");

        const bool profile = std::getenv("MOSS_PROFILE") != nullptr;
        using Clock = std::chrono::steady_clock;
        const auto now = [&] { return profile ? Clock::now() : Clock::time_point{}; };
        const auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };

        auto& pool = cpu::shared_pool();
        const auto t0 = now();

        Vec speaker_vec;
        Vec style_vec;
        Vec pad_plus_cond = tts_pad_embed;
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
            for (std::uint32_t c = 0; c < talker_hidden; ++c) {
                pad_plus_cond[c] = tts_pad_embed[c] + speaker_vec[c] + style_vec[c];
            }
            for (std::uint32_t i = 0; i < talker_layers; ++i) {
                const Vec& cond = (i % 2 == 0) ? speaker_vec : style_vec;
                adaln[i].compute_coeffs(pool, cond, sc.adaln_coeffs[i].data());
            }
        }

        auto prefill_embeds = build_prefill_embeddings(
            text_tokens, opts, conditioned ? &speaker_vec : nullptr, conditioned ? &style_vec : nullptr);
        const std::uint32_t prompt_len = static_cast<std::uint32_t>(prefill_embeds.size() / talker_hidden);
        sc.ensure_kv(prompt_len + opts.max_frames + 1);
        const auto t1 = now();

        run_talker_prefill(pool, prefill_embeds, prompt_len);
        const auto t2 = now();

        std::mt19937_64 rng(opts.seed);
        std::array<std::uint8_t, talker_vocab> seen{};
        std::array<std::uint32_t, codebook_count> frame_tokens{};

        Qwen3Codes result;
        result.codes.reserve(std::size_t{opts.max_frames} * codebook_count);

        double cp_ms = 0.0;
        double talker_ms = 0.0;

        for (std::uint32_t step = 0; step < opts.max_frames; ++step) {
            const std::uint32_t c0 = sample_talker_c0(sc.logits, opts.talker, seen, step, rng);
            if (c0 == codec_eos_id) {
                result.ended = true;
                break;
            }
            seen[c0] = 1;
            frame_tokens[0] = c0;

            const auto tcp0 = now();
            run_code_predictor(pool, c0, pad_plus_cond, opts.subtalker, rng, frame_tokens);
            cp_ms += ms(tcp0, now());

            for (std::uint32_t k = 0; k < codebook_count; ++k) {
                result.codes.push_back(static_cast<std::int32_t>(frame_tokens[k]));
            }

            if (step + 1 < opts.max_frames) {
                const auto tt0 = now();
                run_talker_decode(pool, prompt_len + step);
                talker_ms += ms(tt0, now());
            }
        }

        if (profile) {
            std::cerr << "[PROFILE:qwen3_cpu_talker] isa=" << cpu::isa_name(cpu::detected_isa())
                      << " threads=" << pool.size()
                      << " frames=" << result.frames()
                      << " prepare=" << ms(t0, t1) << "ms"
                      << " prefill=" << ms(t1, t2) << "ms"
                      << " talker=" << talker_ms << "ms"
                      << " cp=" << cp_ms << "ms\n";
        }
        return result;
    }
};

CpuQwen3Talker::CpuQwen3Talker(const TensorStore& weights, std::span<const Speaker> speakers)
    : impl_(std::make_unique<Impl>(weights, speakers)) {}

CpuQwen3Talker::~CpuQwen3Talker() = default;

Qwen3Codes CpuQwen3Talker::generate(std::span<const std::uint32_t> text_tokens,
                                    const Qwen3GenerationOptions& options) const {
    return impl_->generate(text_tokens, options);
}

bool CpuQwen3Talker::is_conditioned() const noexcept { return impl_->conditioned; }
std::uint32_t CpuQwen3Talker::num_speakers() const noexcept { return impl_->num_speakers(); }
std::uint32_t CpuQwen3Talker::num_emotions() const noexcept { return impl_->num_emotions(); }
std::uint32_t CpuQwen3Talker::resolve_speaker_id(std::string_view name) const { return impl_->resolve_speaker_id(name); }
std::string CpuQwen3Talker::speaker_name(std::uint32_t id) const { return impl_->speaker_name(id); }

}  // namespace moss
