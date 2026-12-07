#include "cpu_transformer.hpp"

#include "assets.hpp"
#include "cpu_ops.hpp"
#include "half_bulk.hpp"
#include "prompt_padding.hpp"
#include "sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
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
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace moss {
namespace {

using Vec = std::vector<float>;
using Weights = const Tensor*;

constexpr std::uint32_t hidden_size = 2048;
constexpr std::uint32_t local_size = 1536;
constexpr std::uint32_t global_layers = 28;
constexpr std::uint32_t local_layers = 4;
constexpr std::uint32_t query_heads = 16;
constexpr std::uint32_t kv_heads = 8;
constexpr std::uint32_t head_size = 128;
constexpr std::uint32_t half_head = head_size / 2;
constexpr std::uint32_t query_size = query_heads * head_size;
constexpr std::uint32_t kv_size = kv_heads * head_size;
constexpr std::uint32_t codebook_count = 32;
constexpr std::uint32_t pad_code = 1024;
constexpr std::uint32_t audio_start = 151652;
constexpr std::uint32_t audio_end = 151653;
constexpr std::uint32_t max_context = 40960;
constexpr float attn_scale = 0.08838834764831845f;  // 1 / sqrt(128)

inline float half(float x) noexcept {
    return round_to_fp16(x);
}

inline float silu(float v) noexcept {
    return v / (1.0f + std::exp(-v));
}

void add_half(std::span<float> x, std::span<const float> y) noexcept {
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    round_to_fp16(x);
}

Vec load_vector(const Tensor& tensor, std::uint32_t row = 0) {
    if (tensor.shape.empty() || tensor.shape.size() > 2 ||
        (tensor.shape.size() == 2 && row >= tensor.shape[0])) {
        throw std::runtime_error("Invalid transformer vector or embedding row");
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
        if (std::isfinite(scale)) {
            for (std::size_t i = 0; i < width; ++i) {
                result[i] = scale * std::bit_cast<std::int8_t>(tensor.data[offset + i]);
            }
            round_to_fp16(result);
        } else {
            for (std::size_t i = 0; i < width; ++i) {
                result[i] = half(scale * std::bit_cast<std::int8_t>(tensor.data[offset + i]));
            }
        }
        break;
    }
    }
    return result;
}

void load_vector_into(const Tensor& tensor, std::uint32_t row, std::span<float> dst) {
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
        if (std::isfinite(scale)) {
            for (std::size_t i = 0; i < width; ++i) {
                dst[i] = scale * std::bit_cast<std::int8_t>(tensor.data[offset + i]);
            }
            round_to_fp16(dst);
        } else {
            for (std::size_t i = 0; i < width; ++i) {
                dst[i] = half(scale * std::bit_cast<std::int8_t>(tensor.data[offset + i]));
            }
        }
        break;
    }
    }
}

std::string indexed(std::string_view prefix, std::uint32_t index) {
    return std::string(prefix) + std::to_string(index);
}

void validate_sampling(const Sampling& opts) {
    if (!std::isfinite(opts.temperature) || opts.temperature < 0.0f ||
        !std::isfinite(opts.top_p) || opts.top_p <= 0.0f || opts.top_p > 1.0f ||
        !std::isfinite(opts.repetition_penalty) || opts.repetition_penalty <= 0.0f) {
        throw std::invalid_argument("Temperature must be nonnegative, top-p in (0, 1], and repetition penalty positive");
    }
}

struct CpuDense {
    Weights weights;
    Vec bias;

    CpuDense(const TensorStore& store, const std::string& name)
        : weights(&store.at(name + ".weight")),
          bias(store.contains(name + ".bias") ? load_vector(store.at(name + ".bias")) : Vec{}) {}

    Vec run(cpu::ThreadPool& pool, std::span<const float> x) const {
        Vec y(weights->shape[0]);
        cpu::gemv(pool, *weights, x.data(), y.data(), nullptr, false, false);
        if (bias.empty()) {
            round_to_fp16(y);
        } else {
            for (std::size_t j = 0; j < bias.size(); ++j) {
                y[j] = half(y[j] + bias[j]);
            }
        }
        return y;
    }
};

struct CpuMlp {
    CpuDense gate;
    CpuDense up;
    CpuDense down;

    CpuMlp(const TensorStore& store, const std::string& name)
        : gate(store, name + ".gate_proj"),
          up(store, name + ".up_proj"),
          down(store, name + ".down_proj") {}
};

struct CpuBlock {
    CpuDense query;
    CpuDense key;
    CpuDense value;
    CpuDense attention_out;
    CpuMlp mlp;
    Vec input_norm;
    Vec attention_norm;
    Vec query_norm;
    Vec key_norm;
    std::uint32_t hidden;

    CpuBlock(const TensorStore& store, const std::string& n)
        : query(store, n + ".self_attn.q_proj"),
          key(store, n + ".self_attn.k_proj"),
          value(store, n + ".self_attn.v_proj"),
          attention_out(store, n + ".self_attn.o_proj"),
          mlp(store, n + ".mlp"),
          input_norm(load_vector(store.at(n + ".input_layernorm.weight"))),
          attention_norm(load_vector(store.at(n + ".post_attention_layernorm.weight"))),
          query_norm(load_vector(store.at(n + ".self_attn.q_norm.weight"))),
          key_norm(load_vector(store.at(n + ".self_attn.k_norm.weight"))),
          hidden(query.weights->shape.at(1)) {}
};

struct CpuAdaptiveNorm {
    CpuDense modulation;
    Vec norm;

    CpuAdaptiveNorm(const TensorStore& store, const std::string& name)
        : modulation(store, name + ".modulation"),
          norm(load_vector(store.at(name + ".norm.weight"))) {}
};

struct CpuHead {
    CpuMlp adapter;
    CpuDense logits;
    Vec norm;

    CpuHead(const TensorStore& store, std::uint32_t channel)
        : adapter(store, "local_to_speech_embedding_mlps." + std::to_string(channel)),
          logits(store, "lm_heads." + std::to_string(channel)),
          norm(load_vector(store.at("layer_norm_before_lm_heads." + std::to_string(channel) + ".weight"))) {}
};

struct CpuEmotionConditioner {
    Weights emotions;
    Weights energy_bins;
    Weights interactions;
    CpuDense gate_in;
    CpuDense gate_out;
    CpuDense proj_in;
    CpuDense proj_out;

    explicit CpuEmotionConditioner(const TensorStore& store)
        : CpuEmotionConditioner(store, "model.emotion_conditioner") {}

    Vec make(cpu::ThreadPool& pool, std::uint32_t id, float energy) const {
        energy = half(energy);
        const auto bin = std::min(2u, static_cast<std::uint32_t>(half(energy * 3.0f)));
        auto gate = gate_in.run(pool, std::span<const float>(&energy, 1));
        for (float& v : gate) v = half(silu(v));
        gate = gate_out.run(pool, gate);
        auto combined = load_vector(*emotions, id);
        for (std::size_t i = 0; i < combined.size(); ++i) {
            const float sig = half(1.0f / (1.0f + std::exp(-gate[i])));
            combined[i] = half(combined[i] * half(1.0f + sig));
        }
        const auto energy_emb = load_vector(*energy_bins, bin);
        const auto interaction = load_vector(*interactions, id * 3 + bin);
        combined.insert(combined.end(), energy_emb.begin(), energy_emb.end());
        combined.insert(combined.end(), interaction.begin(), interaction.end());
        auto mapped = proj_in.run(pool, combined);
        for (float& v : mapped) v = half(silu(v));
        return proj_out.run(pool, mapped);
    }

private:
    CpuEmotionConditioner(const TensorStore& store, const std::string& n)
        : emotions(&store.at(n + ".emotion_embedding.weight")),
          energy_bins(&store.at(n + ".energy_bin_embedding.weight")),
          interactions(&store.at(n + ".emotion_energy_embedding.weight")),
          gate_in(store, n + ".energy_gate.0"),
          gate_out(store, n + ".energy_gate.2"),
          proj_in(store, n + ".proj.0"),
          proj_out(store, n + ".proj.2") {}
};

struct RotaryRow {
    std::array<float, half_head> cos;
    std::array<float, half_head> sin;
};

struct RotaryTable {
    std::array<float, half_head> freq{};
    std::vector<RotaryRow> rows;

    RotaryTable() {
        for (std::size_t i = 0; i < half_head; ++i) {
            freq[i] = std::pow(1000000.0f, -2.0f * static_cast<float>(i) / static_cast<float>(head_size));
        }
    }

    void ensure(std::size_t count) {
        const std::size_t old = rows.size();
        if (count <= old) return;
        rows.resize(count);
        for (std::size_t pos = old; pos < count; ++pos) {
            for (std::size_t i = 0; i < half_head; ++i) {
                const float angle = static_cast<float>(pos) * freq[i];
                rows[pos].cos[i] = half(std::cos(angle));
                rows[pos].sin[i] = half(std::sin(angle));
            }
        }
    }
};

// Head-major per-layer FP16 KV cache: [kv_head][pos][head_size] for sequential L1/L2 attention scans!
struct LayerKvCache {
    std::size_t capacity = 0;
    std::vector<std::uint16_t> keys;
    std::vector<std::uint16_t> values;

    void resize(std::size_t cap) {
        capacity = cap;
        keys.resize(kv_heads * cap * head_size);
        values.resize(kv_heads * cap * head_size);
    }

    void ensure(std::size_t cap) {
        if (cap > capacity) resize(cap);
    }

    void shrink_to(std::size_t cap) {
        if (capacity > cap) {
            capacity = cap;
            keys.resize(kv_heads * cap * head_size);
            keys.shrink_to_fit();
            values.resize(kv_heads * cap * head_size);
            values.shrink_to_fit();
        }
    }

    std::uint16_t* k_ptr(std::size_t kh, std::size_t pos) noexcept {
        return keys.data() + (kh * capacity + pos) * head_size;
    }
    const std::uint16_t* k_ptr(std::size_t kh, std::size_t pos) const noexcept {
        return keys.data() + (kh * capacity + pos) * head_size;
    }
    std::uint16_t* v_ptr(std::size_t kh, std::size_t pos) noexcept {
        return values.data() + (kh * capacity + pos) * head_size;
    }
    const std::uint16_t* v_ptr(std::size_t kh, std::size_t pos) const noexcept {
        return values.data() + (kh * capacity + pos) * head_size;
    }
};

inline void apply_rope_head(float* head, const RotaryRow& rot) noexcept {
    for (std::size_t i = 0; i < half_head; ++i) {
        const float lo = head[i];
        const float hi = head[i + half_head];
        const float c = rot.cos[i];
        const float s = rot.sin[i];
        head[i] = half(half(lo * c) - half(hi * s));
        head[i + half_head] = half(half(hi * c) + half(lo * s));
    }
}

void norm_and_cache_token(float* q, const float* k_in, const float* v_in,
                          const float* q_norm, const float* k_norm,
                          LayerKvCache& kv, std::size_t pos, const RotaryRow* rot) noexcept {
    for (std::size_t h = 0; h < query_heads; ++h) {
        float* qh = q + h * head_size;
        cpu::rmsnorm(qh, q_norm, qh, head_size, true, false);
        if (rot) apply_rope_head(qh, *rot);
    }
    alignas(64) std::array<float, head_size> k_tmp;
    for (std::size_t kh = 0; kh < kv_heads; ++kh) {
        cpu::rmsnorm(k_in + kh * head_size, k_norm, k_tmp.data(), head_size, true, false);
        if (rot) apply_rope_head(k_tmp.data(), *rot);
        cpu::pack_fp16(k_tmp, std::span(kv.k_ptr(kh, pos), head_size));
        cpu::pack_fp16(std::span(v_in + kh * head_size, head_size), std::span(kv.v_ptr(kh, pos), head_size));
    }
}

void attend_head(const float* qh, const LayerKvCache& kv, std::size_t kh, std::size_t visible,
                 float* out, float* scores) noexcept {
    float max_score = -std::numeric_limits<float>::infinity();
    for (std::size_t j = 0; j < visible; ++j) {
        const float s = cpu::dot_f32_f16(qh, kv.k_ptr(kh, j), head_size) * attn_scale;
        scores[j] = s;
        if (s > max_score) max_score = s;
    }
    float sum_exp = 0.0f;
    for (std::size_t j = 0; j < visible; ++j) {
        const float p = std::exp(scores[j] - max_score);
        scores[j] = p;
        sum_exp += p;
    }
    const float inv_sum = 1.0f / sum_exp;
    alignas(64) std::array<float, head_size> acc{};
    for (std::size_t j = 0; j < visible; ++j) {
        cpu::axpy_f32_f16(acc.data(), scores[j] * inv_sum, kv.v_ptr(kh, j), head_size);
    }
    round_to_fp16(acc);
    std::memcpy(out, acc.data(), head_size * sizeof(float));
}

void apply_adaln(float* x, const float* norm_w, const float* coeffs, float* tmp) noexcept {
    cpu::rmsnorm(x, norm_w, tmp, hidden_size, false, true);
    for (std::size_t i = 0; i < hidden_size; ++i) {
        const float adapt = half(half(tmp[i] * coeffs[i]) + coeffs[hidden_size + i]);
        x[i] = half(x[i] + adapt);
    }
}

}  // namespace

struct CpuTransformer::Impl {
    Weights speakers;
    CpuEmotionConditioner emotion;
    CpuMlp to_local;
    Vec global_norm;
    Vec local_norm;
    std::vector<CpuBlock> global;
    std::vector<CpuBlock> local;
    std::vector<CpuAdaptiveNorm> adaptations;
    std::vector<CpuHead> heads;
    std::vector<Weights> embeddings;
    std::array<Vec, codebook_count + 1> pad_embeddings;
    std::uint32_t zero_pad_prefix = 0;
    std::uint32_t global_mlp_width = 0;
    std::uint32_t local_mlp_width = 0;

#ifdef __linux__
    // NUMA-first-touched 2 MiB HugePage mirror of the hot local-transformer weights
    // (local_layers + to_local: ~176 MiB INT8 / ~352 MiB FP16, run 33x per frame).
    struct HotMirror {
        void* base = nullptr;
        std::size_t size = 0;
        std::vector<Tensor> tensors;

        HotMirror() = default;
        ~HotMirror() {
            if (base) munmap(base, size);
        }
        HotMirror(const HotMirror&) = delete;
        HotMirror& operator=(const HotMirror&) = delete;
    };
    HotMirror hot_local;

    void stage_hot_local_weights() {
        auto& pool = cpu::shared_pool();
        if (pool.size() <= 1) return;
        constexpr std::size_t page_align = 2u * 1024u * 1024u;  // 2 MiB hugepage boundary
        auto round_up = [](std::size_t v, std::size_t a) { return (v + a - 1) / a * a; };

        std::vector<const Tensor**> slots;
        slots.reserve(3 + local.size() * 7);
        slots.push_back(&to_local.gate.weights);
        slots.push_back(&to_local.up.weights);
        slots.push_back(&to_local.down.weights);
        for (auto& blk : local) {
            slots.push_back(&blk.query.weights);
            slots.push_back(&blk.key.weights);
            slots.push_back(&blk.value.weights);
            slots.push_back(&blk.attention_out.weights);
            slots.push_back(&blk.mlp.gate.weights);
            slots.push_back(&blk.mlp.up.weights);
            slots.push_back(&blk.mlp.down.weights);
        }
        std::vector<std::size_t> offsets(slots.size());
        std::size_t total_bytes = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            offsets[i] = total_bytes;
            total_bytes += round_up((*slots[i])->data.size(), 64);
        }
        total_bytes = round_up(total_bytes, page_align);
        void* mem = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) return;
#ifdef MADV_HUGEPAGE
        (void)madvise(mem, total_bytes, MADV_HUGEPAGE);
#endif
        hot_local.base = mem;
        hot_local.size = total_bytes;
        hot_local.tensors.reserve(slots.size());

        auto* dst_root = static_cast<std::byte*>(mem);
        auto copy_rows = [&](std::byte* dst, const Tensor& src, std::size_t r0, std::size_t r1) {
            const std::size_t row_bytes = src.data.size() / src.shape[0];
            std::memcpy(dst + r0 * row_bytes, src.data.data() + r0 * row_bytes, (r1 - r0) * row_bytes);
        };
        auto stage_single = [&](std::size_t idx) {
            const Tensor& src = **slots[idx];
            std::byte* dst = dst_root + offsets[idx];
            pool.parallel_for(src.shape[0], 4, [&](std::size_t r0, std::size_t r1, std::size_t) {
                copy_rows(dst, src, r0, r1);
            });
            Tensor t = src;
            t.data = std::span<const std::byte>(dst, src.data.size());
            hot_local.tensors.push_back(std::move(t));
            *slots[idx] = &hot_local.tensors.back();
        };

        // Stage to_local (indices 0, 1, 2).
        stage_single(0);
        stage_single(1);
        stage_single(2);
        // Stage each local layer: QKV using exact gemv_qkv sharding, then O/Gate/Up/Down.
        for (std::size_t l = 0; l < local.size(); ++l) {
            const std::size_t base_i = 3 + l * 7;
            const Tensor& wq = **slots[base_i + 0];
            const Tensor& wk = **slots[base_i + 1];
            const Tensor& wv = **slots[base_i + 2];
            std::byte* dq = dst_root + offsets[base_i + 0];
            std::byte* dk = dst_root + offsets[base_i + 1];
            std::byte* dv = dst_root + offsets[base_i + 2];
            const std::size_t qr = wq.shape[0], kr = wk.shape[0], vr = wv.shape[0];
            pool.parallel_for(qr + kr + vr, 4, [&](std::size_t r0, std::size_t r1, std::size_t) {
                if (r0 < qr) copy_rows(dq, wq, r0, std::min(r1, qr));
                if (r1 > qr && r0 < qr + kr) {
                    copy_rows(dk, wk, r0 > qr ? r0 - qr : 0, std::min(r1, qr + kr) - qr);
                }
                if (r1 > qr + kr) {
                    copy_rows(dv, wv, r0 > qr + kr ? r0 - qr - kr : 0, r1 - qr - kr);
                }
            });
            for (int j = 0; j < 3; ++j) {
                Tensor t = **slots[base_i + j];
                t.data = std::span<const std::byte>(dst_root + offsets[base_i + j], t.data.size());
                hot_local.tensors.push_back(std::move(t));
                *slots[base_i + j] = &hot_local.tensors.back();
            }
            for (int j = 3; j < 7; ++j) stage_single(base_i + j);
        }
    }
#endif

    mutable RotaryTable rope;
    mutable std::vector<LayerKvCache> global_kv_pool;
    mutable std::vector<LayerKvCache> local_kv_pool;

    struct CachedGroup {
        Vec embedding;
        std::vector<Vec> coeffs;
    };
    static constexpr std::size_t max_style_cache = 32;
    mutable std::unordered_map<std::uint32_t, CachedGroup> speaker_cache;
    mutable std::unordered_map<std::uint64_t, CachedGroup> style_cache;

    struct Conditioning {
        std::uint32_t speaker_id;
        std::uint32_t emotion_id;
        std::uint32_t energy_bits;
        Vec speaker;
        Vec style;
        std::vector<Vec> coefficients;
    };
    mutable std::optional<Conditioning> last_condition;

    const CachedGroup& cached_speaker(cpu::ThreadPool& pool, std::uint32_t speaker_id) const {
        if (const auto it = speaker_cache.find(speaker_id); it != speaker_cache.end()) {
            return it->second;
        }
        CachedGroup group;
        group.embedding = load_vector(*speakers, speaker_id);
        group.coeffs.reserve((adaptations.size() + 1) / 2);
        for (std::size_t i = 0; i < adaptations.size(); i += 2) {
            group.coeffs.push_back(adaptations[i].modulation.run(pool, group.embedding));
        }
        return speaker_cache.emplace(speaker_id, std::move(group)).first->second;
    }

    const CachedGroup& cached_style(cpu::ThreadPool& pool, std::uint32_t emotion_id,
                                    float energy, std::uint32_t energy_bits) const {
        const std::uint64_t key = (std::uint64_t{emotion_id} << 32) | energy_bits;
        if (const auto it = style_cache.find(key); it != style_cache.end()) {
            return it->second;
        }
        CachedGroup group;
        group.embedding = emotion.make(pool, emotion_id, energy);
        group.coeffs.reserve(adaptations.size() / 2);
        for (std::size_t i = 1; i < adaptations.size(); i += 2) {
            group.coeffs.push_back(adaptations[i].modulation.run(pool, group.embedding));
        }
        if (style_cache.size() >= max_style_cache) {
            style_cache.clear();
        }
        return style_cache.emplace(key, std::move(group)).first->second;
    }

    explicit Impl(const TensorStore& store)
        : speakers(&store.at("model.speaker_embed.weight")),
          emotion(store),
          to_local(store, "speech_embedding_to_local_mlp"),
          global_norm(load_vector(store.at("model.language_model.norm.weight"))),
          local_norm(load_vector(store.at("local_transformer.norm.weight"))) {
        if (global_norm.size() != hidden_size || local_norm.size() != local_size ||
            speakers->shape != std::vector<std::uint32_t>{43, hidden_size}) {
            throw std::runtime_error("Tensor store is incompatible with MOSS-TTS-PNY Gemini epoch 3");
        }
        global.reserve(global_layers);
        adaptations.reserve(global_layers);
        for (std::uint32_t i = 0; i < global_layers; ++i) {
            global.emplace_back(store, indexed("model.language_model.layers.", i));
            global_mlp_width = std::max(global_mlp_width, global.back().mlp.gate.weights->shape.at(0));
            adaptations.emplace_back(store, indexed("model.language_model.speaker_adaln.", i));
        }
        local.reserve(local_layers);
        for (std::uint32_t i = 0; i < local_layers; ++i) {
            local.emplace_back(store, indexed("local_transformer.layers.", i));
            local_mlp_width = std::max(local_mlp_width, local.back().mlp.gate.weights->shape.at(0));
        }
        local_mlp_width = std::max(local_mlp_width, to_local.gate.weights->shape.at(0));
        heads.reserve(codebook_count + 1);
        embeddings.reserve(codebook_count + 1);
        for (std::uint32_t i = 0; i <= codebook_count; ++i) {
            heads.emplace_back(store, i);
            local_mlp_width = std::max(local_mlp_width, heads.back().adapter.gate.weights->shape.at(0));
            embeddings.push_back(&store.at(indexed("model.embedding_list.", i) + ".weight"));
            if (i > 0) pad_embeddings[i] = load_vector(*embeddings.back(), pad_code);
        }
        zero_pad_prefix = leading_positive_zero_pads(std::span(pad_embeddings).subspan(1));
#ifdef __linux__
        stage_hot_local_weights();
#endif
    }

    const Conditioning& condition_for(cpu::ThreadPool& pool, const GenerationOptions& opts) const {
        const float energy = half(opts.energy);
        const auto energy_bits = std::bit_cast<std::uint32_t>(energy);
        const bool same_speaker = last_condition && last_condition->speaker_id == opts.speaker;
        const bool same_style = last_condition && last_condition->emotion_id == opts.emotion &&
                                last_condition->energy_bits == energy_bits;
        if (same_speaker && same_style) return *last_condition;
        const CachedGroup* spk_group = same_speaker ? nullptr : &cached_speaker(pool, opts.speaker);
        const CachedGroup* sty_group = same_style ? nullptr : &cached_style(pool, opts.emotion, energy, energy_bits);
        Conditioning next{opts.speaker, opts.emotion, energy_bits,
                          same_speaker ? Vec{} : spk_group->embedding,
                          same_style ? Vec{} : sty_group->embedding, {}};
        next.coefficients.reserve(adaptations.size());
        for (std::size_t i = 0; i < adaptations.size(); ++i) {
            const bool speaker_layer = (i % 2 == 0);
            if (speaker_layer ? same_speaker : same_style) {
                next.coefficients.push_back(last_condition->coefficients[i]);
                continue;
            }
            next.coefficients.push_back(speaker_layer ? spk_group->coeffs[i / 2] : sty_group->coeffs[i / 2]);
        }
        if (same_speaker) next.speaker.swap(last_condition->speaker);
        if (same_style) next.style.swap(last_condition->style);
        last_condition = std::move(next);
        return *last_condition;
    }

    Vec prompt_embedding(std::uint32_t control, std::uint32_t codebooks,
                         const Vec& speaker, const Vec& style) const {
        auto x = load_vector(*embeddings[0], control);
        for_each_prompt_pad(codebooks, zero_pad_prefix, [&](std::uint32_t i) {
            add_half(x, pad_embeddings[i + 1]);
        });
        add_half(x, speaker);
        add_half(x, style);
        return x;
    }

    GeneratedCodes generate(std::span<const std::uint32_t> prompt, const GenerationOptions& opts) const {
        validate_sampling(opts.audio);
        validate_sampling(opts.text);
        if (prompt.empty() || prompt.back() != audio_start || prompt.size() >= max_context ||
            opts.max_frames == 0 || opts.max_frames > max_context - prompt.size()) {
            throw std::invalid_argument("Invalid synthesis prompt or frame limit");
        }
        if (opts.speaker >= speakers->shape[0] || opts.emotion >= 12 ||
            !std::isfinite(opts.energy) || opts.energy < 0.0f || opts.energy > 1.0f ||
            opts.codebooks < 1 || opts.codebooks > codebook_count) {
            throw std::invalid_argument("Invalid speaker, emotion, energy, or codebook count");
        }

        const bool profile = std::getenv("MOSS_PROFILE") != nullptr;
        using Clock = std::chrono::steady_clock;
        const auto now = [&] { return profile ? Clock::now() : Clock::time_point{}; };
        const auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };

        auto& pool = cpu::shared_pool();
        const auto t_start = now();
        const auto& setup = condition_for(pool, opts);
        const std::size_t prompt_len = prompt.size();
        const std::size_t total_cap = prompt_len + opts.max_frames;
        rope.ensure(total_cap);

        if (global_kv_pool.size() != global_layers) global_kv_pool.resize(global_layers);
        for (auto& kv : global_kv_pool) kv.ensure(total_cap);
        if (local_kv_pool.size() != local_layers) local_kv_pool.resize(local_layers);
        for (auto& kv : local_kv_pool) kv.ensure(opts.codebooks + 1);
        auto& global_kv = global_kv_pool;
        auto& local_kv = local_kv_pool;

        // ---- Prefill (batched AVX-512 / AVX2 GEMM across all prompt tokens) ----
        const auto t_before_prefill = now();
        Vec x_batch(prompt_len * hidden_size);
        for (std::size_t p = 0; p < prompt_len; ++p) {
            auto emb = prompt_embedding(prompt[p], opts.codebooks, setup.speaker, setup.style);
            std::memcpy(x_batch.data() + p * hidden_size, emb.data(), hidden_size * sizeof(float));
        }
        Vec norm_batch(prompt_len * hidden_size);
        Vec q_batch(prompt_len * query_size);
        Vec k_batch(prompt_len * kv_size);
        Vec v_batch(prompt_len * kv_size);
        Vec ctx_batch(prompt_len * query_size);
        Vec gate_batch(prompt_len * global_mlp_width);
        Vec up_batch(prompt_len * global_mlp_width);

        for (std::size_t l = 0; l < global_layers; ++l) {
            const auto& blk = global[l];
            const auto& adaln = adaptations[l];
            const auto& coeffs = setup.coefficients[l];
            const bool last_layer = (l + 1 == global_layers);

            // AdaLN + input_norm across all prompt tokens in parallel.
            pool.parallel_for(prompt_len, 1, [&](std::size_t p0, std::size_t p1, std::size_t) {
                alignas(64) std::array<float, hidden_size> tmp;
                for (std::size_t p = p0; p < p1; ++p) {
                    float* xp = x_batch.data() + p * hidden_size;
                    apply_adaln(xp, adaln.norm.data(), coeffs.data(), tmp.data());
                    cpu::rmsnorm(xp, blk.input_norm.data(), norm_batch.data() + p * hidden_size, hidden_size);
                }
            });

            // Batched Q, K, V GEMM.
            if (last_layer) {
                // Only the last prompt token needs Q on the final layer; all tokens need K, V.
                cpu::gemv(pool, *blk.query.weights, norm_batch.data() + (prompt_len - 1) * hidden_size,
                          q_batch.data() + (prompt_len - 1) * query_size);
            } else {
                cpu::gemm(pool, *blk.query.weights, norm_batch.data(), q_batch.data(), prompt_len);
            }
            cpu::gemm(pool, *blk.key.weights, norm_batch.data(), k_batch.data(), prompt_len);
            cpu::gemm(pool, *blk.value.weights, norm_batch.data(), v_batch.data(), prompt_len);

            // Q/K norm + RoPE + KV cache store in parallel over prompt positions.
            pool.parallel_for(prompt_len, 1, [&](std::size_t p0, std::size_t p1, std::size_t) {
                alignas(64) std::array<float, head_size> k_tmp;
                for (std::size_t p = p0; p < p1; ++p) {
                    const auto& rot = rope.rows[p];
                    if (!last_layer || p + 1 == prompt_len) {
                        float* qp = q_batch.data() + p * query_size;
                        for (std::size_t h = 0; h < query_heads; ++h) {
                            float* qh = qp + h * head_size;
                            cpu::rmsnorm(qh, blk.query_norm.data(), qh, head_size, true, false);
                            apply_rope_head(qh, rot);
                        }
                    }
                    const float* kp = k_batch.data() + p * kv_size;
                    const float* vp = v_batch.data() + p * kv_size;
                    for (std::size_t kh = 0; kh < kv_heads; ++kh) {
                        cpu::rmsnorm(kp + kh * head_size, blk.key_norm.data(), k_tmp.data(), head_size, true, false);
                        apply_rope_head(k_tmp.data(), rot);
                        cpu::pack_fp16(k_tmp, std::span(global_kv[l].k_ptr(kh, p), head_size));
                        cpu::pack_fp16(std::span(vp + kh * head_size, head_size),
                                       std::span(global_kv[l].v_ptr(kh, p), head_size));
                    }
                }
            });

            if (last_layer) {
                // Only compute attention, o_proj, and MLP for the final prompt token!
                const std::size_t last_p = prompt_len - 1;
                pool.parallel_for(query_heads, 1, [&](std::size_t h0, std::size_t h1, std::size_t) {
                    std::vector<float> scores(prompt_len);
                    for (std::size_t h = h0; h < h1; ++h) {
                        attend_head(q_batch.data() + last_p * query_size + h * head_size,
                                    global_kv[l], h / 2, prompt_len,
                                    ctx_batch.data() + last_p * query_size + h * head_size, scores.data());
                    }
                });
                float* x_last = x_batch.data() + last_p * hidden_size;
                cpu::gemv(pool, *blk.attention_out.weights, ctx_batch.data() + last_p * query_size,
                          x_last, nullptr, true, true);
                cpu::rmsnorm(x_last, blk.attention_norm.data(), norm_batch.data(), hidden_size);
                cpu::gemv_swiglu(pool, *blk.mlp.gate.weights, *blk.mlp.up.weights,
                                 norm_batch.data(), gate_batch.data());
                cpu::gemv(pool, *blk.mlp.down.weights, gate_batch.data(), x_last, nullptr, true, true);
            } else {
                // Causal attention across all prompt tokens x 16 heads.
                const std::size_t total_tasks = prompt_len * query_heads;
                pool.parallel_for(total_tasks, 1, [&](std::size_t t0, std::size_t t1, std::size_t) {
                    std::vector<float> scores(prompt_len);
                    for (std::size_t t = t0; t < t1; ++t) {
                        const std::size_t p = t / query_heads;
                        const std::size_t h = t % query_heads;
                        attend_head(q_batch.data() + p * query_size + h * head_size,
                                    global_kv[l], h / 2, p + 1,
                                    ctx_batch.data() + p * query_size + h * head_size, scores.data());
                    }
                });
                cpu::gemm(pool, *blk.attention_out.weights, ctx_batch.data(), x_batch.data(),
                          prompt_len, nullptr, true, true);
                pool.parallel_for(prompt_len, 1, [&](std::size_t p0, std::size_t p1, std::size_t) {
                    for (std::size_t p = p0; p < p1; ++p) {
                        cpu::rmsnorm(x_batch.data() + p * hidden_size, blk.attention_norm.data(),
                                     norm_batch.data() + p * hidden_size, hidden_size);
                    }
                });
                cpu::gemm(pool, *blk.mlp.gate.weights, norm_batch.data(), gate_batch.data(), prompt_len);
                cpu::gemm(pool, *blk.mlp.up.weights, norm_batch.data(), up_batch.data(), prompt_len);
                const std::size_t mlp_w = blk.mlp.gate.weights->shape[0];
                pool.parallel_for(prompt_len, 1, [&](std::size_t p0, std::size_t p1, std::size_t) {
                    for (std::size_t p = p0; p < p1; ++p) {
                        float* g = gate_batch.data() + p * mlp_w;
                        const float* u = up_batch.data() + p * mlp_w;
                        for (std::size_t i = 0; i < mlp_w; ++i) {
                            const float gv = half(g[i]);
                            g[i] = half(half(silu(gv)) * half(u[i]));
                        }
                    }
                });
                cpu::gemm(pool, *blk.mlp.down.weights, gate_batch.data(), x_batch.data(),
                          prompt_len, nullptr, true, true);
            }
        }

        Vec hidden(hidden_size);
        cpu::rmsnorm(x_batch.data() + (prompt_len - 1) * hidden_size, global_norm.data(),
                     hidden.data(), hidden_size);
        const auto t_after_prefill = now();

        // Reusable decode scratch buffers (zero heap allocations in the frame loop).
        const std::size_t max_mlp = std::max(global_mlp_width, local_mlp_width);
        Vec x_cur(hidden_size);
        Vec norm_buf(hidden_size);
        Vec adaln_tmp(hidden_size);
        Vec q_buf(query_size);
        Vec k_buf(kv_size);
        Vec v_buf(kv_size);
        Vec ctx_buf(query_size);
        Vec mlp_buf(max_mlp);
        Vec local_x(local_size);
        Vec proj_buf(hidden_size);
        Vec text_logits(heads[0].logits.weights->shape[0]);
        Vec audio_logits(pad_code + 1);
        Vec feedback(hidden_size);
        Vec frame(hidden_size);
        Vec emb_tmp(hidden_size);

        std::array<std::array<std::uint8_t, pad_code + 1>, codebook_count> seen{};
        std::mt19937_64 rng(opts.seed);

        GeneratedCodes result;
        result.codebooks = opts.codebooks;
        result.codes.reserve(std::size_t{opts.max_frames} * opts.codebooks);
        result.controls.reserve(opts.max_frames);

        double prof_ch0_ms = 0, prof_audio_ms = 0, prof_global_ms = 0;

        auto run_local_channel = [&](const float* input_vec, std::uint32_t channel) -> std::uint32_t {
            // to_local SwiGLU MLP (2048 -> mlp -> 1536, rounded FP16)
            cpu::gemv_swiglu(pool, *to_local.gate.weights, *to_local.up.weights, input_vec, mlp_buf.data());
            cpu::gemv(pool, *to_local.down.weights, mlp_buf.data(), local_x.data(), nullptr, false, true);

            // 4 local transformer layers (no AdaLN, no RoPE, causal over 0..channel)
            const std::size_t visible = channel + 1;
            for (std::uint32_t l = 0; l < local_layers; ++l) {
                const auto& blk = local[l];
                cpu::rmsnorm(local_x.data(), blk.input_norm.data(), norm_buf.data(), local_size);
                cpu::gemv_qkv(pool, *blk.query.weights, *blk.key.weights, *blk.value.weights,
                              norm_buf.data(), q_buf.data(), k_buf.data(), v_buf.data());
                norm_and_cache_token(q_buf.data(), k_buf.data(), v_buf.data(),
                                     blk.query_norm.data(), blk.key_norm.data(),
                                     local_kv[l], channel, nullptr);
                // Local visible <= 33: tiny work, run directly without thread barrier overhead.
                std::array<float, codebook_count + 1> scores{};
                for (std::size_t h = 0; h < query_heads; ++h) {
                    attend_head(q_buf.data() + h * head_size, local_kv[l], h / 2, visible,
                                ctx_buf.data() + h * head_size, scores.data());
                }
                cpu::gemv(pool, *blk.attention_out.weights, ctx_buf.data(), local_x.data(), nullptr, true, true);
                cpu::rmsnorm(local_x.data(), blk.attention_norm.data(), norm_buf.data(), local_size);
                cpu::gemv_swiglu(pool, *blk.mlp.gate.weights, *blk.mlp.up.weights, norm_buf.data(), mlp_buf.data());
                cpu::gemv(pool, *blk.mlp.down.weights, mlp_buf.data(), local_x.data(), nullptr, true, true);
            }

            // local_norm -> head adapter -> head norm -> lm_head
            cpu::rmsnorm(local_x.data(), local_norm.data(), norm_buf.data(), local_size);
            const auto& head = heads[channel];
            cpu::gemv_swiglu(pool, *head.adapter.gate.weights, *head.adapter.up.weights, norm_buf.data(), mlp_buf.data());
            cpu::gemv(pool, *head.adapter.down.weights, mlp_buf.data(), proj_buf.data(), nullptr, false, false);
            cpu::rmsnorm(proj_buf.data(), head.norm.data(), proj_buf.data(), hidden_size, true, true);

            if (channel == 0) {
                cpu::gemv(pool, *head.logits.weights, proj_buf.data(), text_logits.data(), nullptr, false, true);
                return sampling_detail::sample_logits(text_logits, opts.text, rng, {});
            } else {
                cpu::gemv(pool, *head.logits.weights, proj_buf.data(), audio_logits.data(), nullptr, false, true);
                audio_logits[pad_code] = -std::numeric_limits<float>::infinity();
                return sampling_detail::sample_logits(audio_logits, opts.audio, rng, seen[channel - 1]);
            }
        };

        for (std::uint32_t step = 0; step < opts.max_frames; ++step) {
            const auto t0 = now();
            const std::uint32_t control = run_local_channel(hidden.data(), 0);
            const auto t1 = now();
            prof_ch0_ms += ms(t0, t1);
            if (control == audio_end) {
                result.ended = true;
                break;
            }

            const bool following = (step + 1 < opts.max_frames);
            load_vector_into(*embeddings[0], control, feedback);
            if (following) std::memcpy(frame.data(), feedback.data(), hidden_size * sizeof(float));

            const auto t2 = now();
            for (std::uint32_t ch = 1; ch <= opts.codebooks; ++ch) {
                const std::uint32_t token = run_local_channel(feedback.data(), ch);
                result.codes.push_back(static_cast<std::int32_t>(token));
                seen[ch - 1][token] = 1;
                if (ch < opts.codebooks || following) {
                    load_vector_into(*embeddings[ch], token, feedback);
                    if (following) add_half(frame, feedback);
                }
            }
            const auto t3 = now();
            prof_audio_ms += ms(t2, t3);

            result.controls.push_back(control);

            if (following) {
                const auto t4 = now();
                add_half(frame, setup.speaker);
                add_half(frame, setup.style);
                std::memcpy(x_cur.data(), frame.data(), hidden_size * sizeof(float));

                const std::size_t pos = prompt_len + step;
                const std::size_t visible = pos + 1;
                const auto& rot = rope.rows[pos];

                for (std::size_t l = 0; l < global_layers; ++l) {
                    const auto& blk = global[l];
                    apply_adaln(x_cur.data(), adaptations[l].norm.data(),
                                setup.coefficients[l].data(), adaln_tmp.data());
                    cpu::rmsnorm(x_cur.data(), blk.input_norm.data(), norm_buf.data(), hidden_size);
                    cpu::gemv_qkv(pool, *blk.query.weights, *blk.key.weights, *blk.value.weights,
                                  norm_buf.data(), q_buf.data(), k_buf.data(), v_buf.data());
                    norm_and_cache_token(q_buf.data(), k_buf.data(), v_buf.data(),
                                         blk.query_norm.data(), blk.key_norm.data(),
                                         global_kv[l], pos, &rot);
                    if (visible >= 64) {
                        pool.parallel_for(query_heads, 1, [&](std::size_t h0, std::size_t h1, std::size_t) {
                            std::vector<float> scores(visible);
                            for (std::size_t h = h0; h < h1; ++h) {
                                attend_head(q_buf.data() + h * head_size, global_kv[l], h / 2, visible,
                                            ctx_buf.data() + h * head_size, scores.data());
                            }
                        });
                    } else {
                        std::array<float, 64> scores{};
                        for (std::size_t h = 0; h < query_heads; ++h) {
                            attend_head(q_buf.data() + h * head_size, global_kv[l], h / 2, visible,
                                        ctx_buf.data() + h * head_size, scores.data());
                        }
                    }
                    cpu::gemv(pool, *blk.attention_out.weights, ctx_buf.data(), x_cur.data(), nullptr, true, true);
                    cpu::rmsnorm(x_cur.data(), blk.attention_norm.data(), norm_buf.data(), hidden_size);
                    cpu::gemv_swiglu(pool, *blk.mlp.gate.weights, *blk.mlp.up.weights, norm_buf.data(), mlp_buf.data());
                    cpu::gemv(pool, *blk.mlp.down.weights, mlp_buf.data(), x_cur.data(), nullptr, true, true);
                }
                cpu::rmsnorm(x_cur.data(), global_norm.data(), hidden.data(), hidden_size);
                prof_global_ms += ms(t4, now());
            }
        }

        if (profile) {
            std::cerr << "[PROFILE:cpu_gen] isa=" << cpu::isa_name(cpu::detected_isa())
                      << " threads=" << pool.size()
                      << " frames=" << result.frames()
                      << " prefill=" << ms(t_before_prefill, t_after_prefill) << "ms"
                      << " ch0=" << prof_ch0_ms << "ms"
                      << " audio_ch=" << prof_audio_ms << "ms"
                      << " global=" << prof_global_ms << "ms"
                      << " total=" << ms(t_start, now()) << "ms\n";
        }
        if (total_cap > 512) {
            for (auto& kv : global_kv_pool) kv.shrink_to(256);
        }
        return result;
    }
};

CpuTransformer::CpuTransformer(const TensorStore& weights) : impl_(std::make_unique<Impl>(weights)) {}
CpuTransformer::~CpuTransformer() = default;

GeneratedCodes CpuTransformer::generate(std::span<const std::uint32_t> prompt,
                                        const GenerationOptions& options) const {
    return impl_->generate(prompt, options);
}

}  // namespace moss
