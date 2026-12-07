#include "qwen3_decoder.hpp"

#include "assets.hpp"
#include "gpu.hpp"
#include "istftnet3_vocoder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace moss {
namespace {

constexpr std::uint32_t rvq_dim = 512;
constexpr std::uint32_t latent_dim = 1024;
constexpr std::uint32_t pre_hidden = 512;
constexpr std::uint32_t pre_inter = 1024;
constexpr std::uint32_t pre_heads = 16;
constexpr std::uint32_t pre_head_dim = 64;
constexpr std::uint32_t pre_layers = 8;
constexpr std::uint32_t pre_window = 72;
constexpr std::uint32_t chunk_size = 300;
constexpr std::uint32_t left_context_size = 25;

std::uint32_t ceil_div(std::uint32_t a, std::uint32_t b) { return (a + b - 1u) / b; }

template <std::size_t N, class Push>
void dispatch(Gpu& gpu, std::string_view shader, const std::array<GpuBuffer, N>& buffers,
              const Push& push, std::uint32_t x, std::uint32_t y = 1, std::uint32_t z = 1) {
    gpu.dispatch(shader, buffers, std::as_bytes(std::span(&push, 1)), x, y, z);
}

struct DecOpsPush {
    std::uint32_t count;
    std::uint32_t width;
    std::uint32_t mode;
    float eps;
};

struct Conv1dPush {
    std::uint32_t T;
    std::uint32_t cin;
    std::uint32_t cout;
    std::uint32_t kernel;
    std::uint32_t dilation;
    std::uint32_t add_residual;
};

struct ConvTrans1dPush {
    std::uint32_t Tin;
    std::uint32_t cin;
    std::uint32_t cout;
    std::uint32_t kernel;
    std::uint32_t stride;
    std::uint32_t q_offset;
};

struct SnakePush {
    std::uint32_t total;
    std::uint32_t channels;
};

}  // namespace

struct Qwen3Decoder::Impl {
    TensorStore store;
    Gpu& gpu;
    std::array<const Tensor*, codebooks> rvq_tables{};
    std::unique_ptr<IstftNet3Vocoder> istft_vocoder;

    Impl(const std::filesystem::path& asset_dir, Gpu& device, Qwen3VocoderMode vocoder_mode)
        : store(asset_dir / "decoder"), gpu(device) {
        for (std::uint32_t q = 0; q < codebooks; ++q) {
            rvq_tables[q] = &store.at("decoder.rvq.table." + std::to_string(q));
        }
        const bool has_vocoder = std::filesystem::exists(asset_dir / "vocoder.bin") &&
                                 std::filesystem::exists(asset_dir / "vocoder.tsv");
        if (vocoder_mode == Qwen3VocoderMode::IstftNet3 ||
            (vocoder_mode == Qwen3VocoderMode::Auto && has_vocoder)) {
            istft_vocoder = std::make_unique<IstftNet3Vocoder>(asset_dir, gpu);
            if (istft_vocoder->feature_width() != latent_dim) {
                throw std::runtime_error("Qwen3 iSTFTNet3 vocoder expects 1024-channel 50 Hz features");
            }
        }
    }

    std::uint32_t sample_rate() const noexcept {
        return istft_vocoder ? IstftNet3Vocoder::sample_rate : 24000u;
    }

    std::uint32_t samples_per_frame() const noexcept {
        return istft_vocoder ? (IstftNet3Vocoder::samples_per_feature_frame * 4u) : 1920u;
    }

    std::string_view vocoder_name() const noexcept {
        return istft_vocoder ? "istftnet3-48k" : "bigvgan-24k";
    }

    struct SnakeW { GpuBuffer alpha_exp, inv_beta; };
    struct ConvW { GpuBuffer w, b; };
    struct PreLayerW {
        const Tensor *q, *k, *v, *o, *gate, *up, *down;
        GpuBuffer in_norm, post_norm, attn_scale, mlp_scale;
    };
    struct UpStageW {
        ConvW trans, dw, pw1, pw2;
        GpuBuffer norm_w, norm_b, gamma;
    };
    struct ResUnitW {
        SnakeW act1, act2;
        ConvW conv1, conv2;
    };
    struct BigStageW {
        SnakeW snake;
        ConvW up;
        std::array<ResUnitW, 3> res;
    };

    bool weights_cached = false;
    ConvW pre_conv, in_proj, out_proj, conv_in, conv_out;
    GpuBuffer pre_norm_w;
    std::array<PreLayerW, pre_layers> pre_w;
    std::array<UpStageW, 2> up_w;
    std::array<BigStageW, 4> big_w;
    SnakeW snake_out;
    GpuBuffer cached_rope;
    std::uint32_t cached_rope_cap = 0;

    void ensure_weights_and_rope(std::uint32_t T) {
        if (!weights_cached) {
            gpu.upload_batch([&] {
                pre_conv = load_conv("decoder.pre_conv");
                in_proj = load_conv("decoder.pre_transformer.input_proj");
                out_proj = load_conv("decoder.pre_transformer.output_proj");
                pre_norm_w = gpu.resident(store.at("decoder.pre_transformer.norm.weight"));
                for (std::uint32_t i = 0; i < pre_layers; ++i) {
                    const auto pfx = "decoder.pre_transformer.layers." + std::to_string(i);
                    auto& lw = pre_w[i];
                    lw.q = &store.at(pfx + ".self_attn.q_proj.weight");
                    lw.k = &store.at(pfx + ".self_attn.k_proj.weight");
                    lw.v = &store.at(pfx + ".self_attn.v_proj.weight");
                    lw.o = &store.at(pfx + ".self_attn.o_proj.weight");
                    lw.gate = &store.at(pfx + ".mlp.gate_proj.weight");
                    lw.up = &store.at(pfx + ".mlp.up_proj.weight");
                    lw.down = &store.at(pfx + ".mlp.down_proj.weight");
                    for (const Tensor* t : {lw.q, lw.k, lw.v, lw.o, lw.gate, lw.up, lw.down}) gpu.prepare_projection(*t);
                    lw.in_norm = gpu.resident(store.at(pfx + ".input_layernorm.weight"));
                    lw.post_norm = gpu.resident(store.at(pfx + ".post_attention_layernorm.weight"));
                    lw.attn_scale = gpu.resident(store.at(pfx + ".self_attn_layer_scale.scale"));
                    lw.mlp_scale = gpu.resident(store.at(pfx + ".mlp_layer_scale.scale"));
                }
                for (std::uint32_t i = 0; i < 2; ++i) {
                    const auto pfx = "decoder.upsample." + std::to_string(i);
                    up_w[i].trans = load_conv(pfx + ".trans");
                    up_w[i].dw = load_conv(pfx + ".cn.dw");
                    up_w[i].norm_w = gpu.resident(store.at(pfx + ".cn.norm.weight"));
                    up_w[i].norm_b = gpu.resident(store.at(pfx + ".cn.norm.bias"));
                    up_w[i].pw1 = load_conv(pfx + ".cn.pw1");
                    up_w[i].pw2 = load_conv(pfx + ".cn.pw2");
                    up_w[i].gamma = gpu.resident(store.at(pfx + ".cn.gamma"));
                }
                if (!istft_vocoder) {
                    conv_in = load_conv("decoder.conv_in");
                    for (std::uint32_t bi = 0; bi < 4; ++bi) {
                        const auto pfx = "decoder.stage." + std::to_string(bi);
                        big_w[bi].snake = load_snake(pfx + ".snake");
                        big_w[bi].up = load_conv(pfx + ".up");
                        for (std::uint32_t ri = 0; ri < 3; ++ri) {
                            const auto rp = pfx + ".res." + std::to_string(ri);
                            big_w[bi].res[ri].act1 = load_snake(rp + ".act1");
                            big_w[bi].res[ri].conv1 = load_conv(rp + ".conv1");
                            big_w[bi].res[ri].act2 = load_snake(rp + ".act2");
                            big_w[bi].res[ri].conv2 = load_conv(rp + ".conv2");
                        }
                    }
                    snake_out = load_snake("decoder.snake_out");
                    conv_out = load_conv("decoder.conv_out");
                }
            });
            weights_cached = true;
        }
        if (T > cached_rope_cap) {
            const std::uint32_t cap = std::max(T, chunk_size + left_context_size);
            std::vector<float> rope_host(std::size_t{cap} * pre_head_dim);
            std::array<float, pre_head_dim / 2> freq{};
            for (std::uint32_t d = 0; d < pre_head_dim / 2; ++d) {
                freq[d] = std::pow(10000.0f, -2.0f * static_cast<float>(d) / static_cast<float>(pre_head_dim));
            }
            for (std::uint32_t t = 0; t < cap; ++t) {
                for (std::uint32_t d = 0; d < pre_head_dim / 2; ++d) {
                    const float angle = static_cast<float>(t) * freq[d];
                    rope_host[std::size_t{t} * pre_head_dim + d] = std::cos(angle);
                    rope_host[std::size_t{t} * pre_head_dim + pre_head_dim / 2 + d] = std::sin(angle);
                }
            }
            cached_rope = gpu.upload(std::as_bytes(std::span(rope_host)));
            cached_rope_cap = cap;
        }
    }

    SnakeW load_snake(const std::string& pfx) {
        return {gpu.resident(store.at(pfx + ".alpha_exp")),
                gpu.resident(store.at(pfx + ".inv_beta"))};
    }

    ConvW load_conv(const std::string& pfx) {
        return {gpu.resident(store.at(pfx + ".weight")),
                gpu.resident(store.at(pfx + ".bias"))};
    }

    void rec_ops(const GpuBuffer& a, const GpuBuffer& w, const GpuBuffer& aux, const GpuBuffer& dst,
                 std::uint32_t count, std::uint32_t width, std::uint32_t mode, float eps = 1e-5f) {
        const std::array bufs{a, w, aux, dst};
        const DecOpsPush p{count, width, mode, eps};
        if (mode == 0u || mode == 1u) {
            dispatch(gpu, "qwen3_dec_ops.comp", bufs, p, count);
        } else {
            const std::uint32_t elems = (mode == 5u) ? (count * width) : count;
            const std::uint32_t groups = ceil_div(elems, 256u);
            const std::uint32_t gx = std::min(groups, 32768u);
            const std::uint32_t gy = ceil_div(groups, 32768u);
            dispatch(gpu, "qwen3_dec_ops.comp", bufs, p, gx, gy);
        }
    }

    void rec_snake(const GpuBuffer& in, const SnakeW& sw, const GpuBuffer& out,
                   std::uint32_t T, std::uint32_t ch) {
        const std::uint32_t total = T * ch;
        const std::uint32_t groups = ceil_div(total, 256u);
        const std::uint32_t gx = std::min(groups, 32768u);
        const std::uint32_t gy = ceil_div(groups, 32768u);
        dispatch(gpu, "qwen3_snake_beta.comp", std::array{in, sw.alpha_exp, sw.inv_beta, out},
                 SnakePush{total, ch}, gx, gy);
    }

    void rec_pw(const GpuBuffer& in, const ConvW& cw, const GpuBuffer& out,
                std::uint32_t rows, std::uint32_t cin, std::uint32_t cout, std::uint32_t act) {
        const std::array<std::uint32_t, 4> p{rows, cin, cout, act};
        if (gpu.supports_coop_mat_f16() && rows >= 8u && (cin % 32u == 0u) && cout >= 32u) {
            gpu.dispatch("audio_spectral_pointwise_coop.comp", std::array{in, cw.w, cw.b, out},
                         std::as_bytes(std::span(p)), ceil_div(cout, 64u), ceil_div(rows, 64u));
            return;
        }
        gpu.dispatch("audio_spectral_pointwise_vec.comp", std::array{in, cw.w, cw.b, out},
                     std::as_bytes(std::span(p)), ceil_div(cout, 32u), ceil_div(rows, 32u));
    }

    void rec_conv1d(const GpuBuffer& in, const ConvW& cw, const GpuBuffer& out,
                    std::uint32_t T, std::uint32_t cin, std::uint32_t cout,
                    std::uint32_t kernel, std::uint32_t dilation = 1, bool add_res = false) {
        if (gpu.supports_coop_mat_f16() && T >= 8u && (cin % 32u == 0u) && cout >= 32u) {
            const std::uint32_t t_tiles = ceil_div(T, 64u);
            const std::uint32_t gy = std::min(t_tiles, 32768u);
            const std::uint32_t gz = ceil_div(t_tiles, 32768u);
            dispatch(gpu, "qwen3_conv1d_coop.comp", std::array{in, cw.w, cw.b, out},
                     Conv1dPush{T, cin, cout, kernel, dilation, add_res ? 1u : 0u},
                     ceil_div(cout, 64u), gy, gz);
            return;
        }
        const std::uint32_t t_tiles = ceil_div(T, 32u);
        const std::uint32_t gy = std::min(t_tiles, 32768u);
        const std::uint32_t gz = ceil_div(t_tiles, 32768u);
        dispatch(gpu, "qwen3_conv1d.comp", std::array{in, cw.w, cw.b, out},
                 Conv1dPush{T, cin, cout, kernel, dilation, add_res ? 1u : 0u},
                 ceil_div(cout, 32u), gy, gz);
    }

    void rec_conv_trans1d(const GpuBuffer& in, const ConvW& cw, const GpuBuffer& out,
                          std::uint32_t Tin, std::uint32_t cin, std::uint32_t cout,
                          std::uint32_t kernel, std::uint32_t stride) {
        if (gpu.supports_coop_mat_f16() && Tin >= 8u && (cin % 32u == 0u) && cout >= 32u) {
            const std::uint32_t q_tiles = ceil_div(Tin, 64u);
            dispatch(gpu, "qwen3_conv_trans1d_coop.comp", std::array{in, cw.w, cw.b, out},
                     ConvTrans1dPush{Tin, cin, cout, kernel, stride, 0u},
                     ceil_div(cout, 64u), q_tiles, stride);
            return;
        }
        const std::uint32_t q_tiles = ceil_div(Tin, 32u);
        dispatch(gpu, "qwen3_conv_trans1d.comp", std::array{in, cw.w, cw.b, out},
                 ConvTrans1dPush{Tin, cin, cout, kernel, stride, 0u},
                 ceil_div(cout, 32u), q_tiles, stride);
    }

    void rec_proj(const Tensor& w, const GpuBuffer& in, const GpuBuffer& out, std::uint32_t batch) {
        if (!gpu.try_record_coop_project(w, in, out, batch)) {
            gpu.record_project(w, in, out, batch);
        }
    }

    // Run Stage A (RVQ -> pre_conv -> pre_transformer -> upsample[0..1]) -> d_up1 [4T, 1024] on GPU.
    GpuBuffer run_stage_a_device(std::span<const std::int32_t> chunk_codes, std::uint32_t T) {
        std::vector<float> rvq_host(std::size_t{T} * rvq_dim, 0.0f);
        for (std::uint32_t t = 0; t < T; ++t) {
            float* dst = rvq_host.data() + std::size_t{t} * rvq_dim;
            for (std::uint32_t q = 0; q < codebooks; ++q) {
                const std::int32_t code = std::clamp<std::int32_t>(chunk_codes[std::size_t{t} * codebooks + q], 0, 2047);
                const auto* src = reinterpret_cast<const float*>(rvq_tables[q]->data.data()) + static_cast<std::size_t>(code) * rvq_dim;
                for (std::uint32_t c = 0; c < rvq_dim; ++c) dst[c] += src[c];
            }
        }
        ensure_weights_and_rope(T);

        auto d_rvq = gpu.upload(std::as_bytes(std::span(rvq_host)));
        const auto& d_rope = cached_rope;
        auto d_h = gpu.allocate(std::size_t{T} * latent_dim * sizeof(float));
        auto d_x = gpu.allocate(std::size_t{T} * pre_hidden * sizeof(float));
        auto d_n = gpu.allocate(std::size_t{T} * pre_hidden * sizeof(float));
        auto d_upd = gpu.allocate(std::size_t{T} * pre_hidden * sizeof(float));
        auto d_q = gpu.allocate(std::size_t{T} * pre_heads * pre_head_dim * sizeof(float));
        auto d_k = gpu.allocate(std::size_t{T} * pre_heads * pre_head_dim * sizeof(float));
        auto d_v = gpu.allocate(std::size_t{T} * pre_heads * pre_head_dim * sizeof(float));
        auto d_ctx = gpu.allocate(std::size_t{T} * pre_heads * pre_head_dim * sizeof(float));
        auto d_up0 = gpu.allocate(std::size_t{T} * 2u * latent_dim * sizeof(float));
        auto d_up1 = gpu.allocate(std::size_t{T} * 4u * latent_dim * sizeof(float));
        auto d_cn_dw = gpu.allocate(std::size_t{T} * 4u * latent_dim * sizeof(float));
        auto d_cn_ln = gpu.allocate(std::size_t{T} * 4u * latent_dim * sizeof(float));
        auto d_cn_wide = gpu.allocate(std::size_t{T} * 4u * 4096u * sizeof(float));

        gpu.begin();
        try {
            rec_conv1d(d_rvq, pre_conv, d_h, T, rvq_dim, latent_dim, 3, 1, false);
            rec_pw(d_h, in_proj, d_x, T, latent_dim, pre_hidden, 0);
            for (std::uint32_t i = 0; i < pre_layers; ++i) {
                const auto& lw = pre_w[i];
                rec_ops(d_x, lw.in_norm, lw.in_norm, d_n, T, pre_hidden, 0, 1e-5f);
                rec_proj(*lw.q, d_n, d_q, T);
                rec_proj(*lw.k, d_n, d_k, T);
                rec_proj(*lw.v, d_n, d_v, T);
                const std::array<std::uint32_t, 2> rp{T, pre_heads};
                gpu.dispatch("qwen3_dec_rope.comp", std::array{d_q, d_k, d_rope},
                             std::as_bytes(std::span(rp)), pre_heads, T);
                const std::array<std::uint32_t, 3> ap{T, pre_heads, pre_window};
                gpu.dispatch("qwen3_dec_attn.comp", std::array{d_q, d_k, d_v, d_ctx},
                             std::as_bytes(std::span(ap)), pre_heads, T);
                rec_proj(*lw.o, d_ctx, d_upd, T);
                rec_ops(d_upd, lw.attn_scale, lw.attn_scale, d_x, T * pre_hidden, pre_hidden, 2);

                rec_ops(d_x, lw.post_norm, lw.post_norm, d_n, T, pre_hidden, 0, 1e-5f);
                rec_proj(*lw.gate, d_n, d_q, T);
                rec_proj(*lw.up, d_n, d_k, T);
                rec_ops(d_q, d_k, d_k, d_q, T * pre_inter, pre_inter, 4);
                rec_proj(*lw.down, d_q, d_upd, T);
                rec_ops(d_upd, lw.mlp_scale, lw.mlp_scale, d_x, T * pre_hidden, pre_hidden, 2);
            }
            rec_ops(d_x, pre_norm_w, pre_norm_w, d_n, T, pre_hidden, 0, 1e-5f);
            rec_pw(d_n, out_proj, d_h, T, pre_hidden, latent_dim, 0);

            rec_conv_trans1d(d_h, up_w[0].trans, d_up0, T, latent_dim, latent_dim, 2, 2);
            const std::uint32_t T2 = T * 2u;
            rec_ops(d_up0, up_w[0].dw.w, up_w[0].dw.b, d_cn_dw, T2, latent_dim, 5);
            rec_ops(d_cn_dw, up_w[0].norm_w, up_w[0].norm_b, d_cn_ln, T2, latent_dim, 1, 1e-6f);
            rec_pw(d_cn_ln, up_w[0].pw1, d_cn_wide, T2, latent_dim, 4096u, 1);
            rec_pw(d_cn_wide, up_w[0].pw2, d_cn_dw, T2, 4096u, latent_dim, 0);
            rec_ops(d_cn_dw, up_w[0].gamma, up_w[0].gamma, d_up0, T2 * latent_dim, latent_dim, 2);

            rec_conv_trans1d(d_up0, up_w[1].trans, d_up1, T2, latent_dim, latent_dim, 2, 2);
            const std::uint32_t T4 = T * 4u;
            rec_ops(d_up1, up_w[1].dw.w, up_w[1].dw.b, d_cn_dw, T4, latent_dim, 5);
            rec_ops(d_cn_dw, up_w[1].norm_w, up_w[1].norm_b, d_cn_ln, T4, latent_dim, 1, 1e-6f);
            rec_pw(d_cn_ln, up_w[1].pw1, d_cn_wide, T4, latent_dim, 4096u, 1);
            rec_pw(d_cn_wide, up_w[1].pw2, d_cn_dw, T4, 4096u, latent_dim, 0);
            rec_ops(d_cn_dw, up_w[1].gamma, up_w[1].gamma, d_up1, T4 * latent_dim, latent_dim, 2);
            gpu.submit();
        } catch (...) {
            gpu.cancel();
            throw;
        }
        return d_up1;
    }

    std::vector<float> read_device_slice(const GpuBuffer& src, std::uint32_t first_elem, std::uint32_t elem_count) {
        auto d_host = gpu.allocate(std::size_t{elem_count} * sizeof(float), true);
        gpu.begin();
        try {
            rec_ops(src, src, src, d_host, elem_count, first_elem, 7);
            gpu.submit();
        } catch (...) {
            gpu.cancel();
            throw;
        }
        std::vector<float> out(elem_count);
        gpu.read(d_host, std::as_writable_bytes(std::span(out)));
        return out;
    }

    std::vector<float> decode_chunk(std::span<const std::int32_t> chunk_codes, std::uint32_t T) {
        // 1. Host RVQ lookup: [T, 16] -> [T, 512] FP32 (tables stay in host RAM, 0 VRAM!)
        std::vector<float> rvq_host(std::size_t{T} * rvq_dim, 0.0f);
        for (std::uint32_t t = 0; t < T; ++t) {
            float* dst = rvq_host.data() + std::size_t{t} * rvq_dim;
            for (std::uint32_t q = 0; q < codebooks; ++q) {
                const std::int32_t code = std::clamp<std::int32_t>(chunk_codes[std::size_t{t} * codebooks + q], 0, 2047);
                const auto* src = reinterpret_cast<const float*>(rvq_tables[q]->data.data()) + static_cast<std::size_t>(code) * rvq_dim;
                for (std::uint32_t c = 0; c < rvq_dim; ++c) dst[c] += src[c];
            }
        }

        ensure_weights_and_rope(T);

        // --- Stage A: pre_conv + pre_transformer + 2x2 upsample ConvNeXt + conv_in (T -> 4T, 1536 ch) ---
        const bool prof = std::getenv("MOSS_PROFILE") != nullptr;
        const auto tp0 = std::chrono::steady_clock::now();
        GpuBuffer d_stage_x;
        {
            auto d_rvq = gpu.upload(std::as_bytes(std::span(rvq_host)));
            const auto& d_rope = cached_rope;
            auto d_h = gpu.allocate(std::size_t{T} * latent_dim * sizeof(float));
            auto d_x = gpu.allocate(std::size_t{T} * pre_hidden * sizeof(float));
            auto d_n = gpu.allocate(std::size_t{T} * pre_hidden * sizeof(float));
            auto d_upd = gpu.allocate(std::size_t{T} * pre_hidden * sizeof(float));
            auto d_q = gpu.allocate(std::size_t{T} * pre_heads * pre_head_dim * sizeof(float));
            auto d_k = gpu.allocate(std::size_t{T} * pre_heads * pre_head_dim * sizeof(float));
            auto d_v = gpu.allocate(std::size_t{T} * pre_heads * pre_head_dim * sizeof(float));
            auto d_ctx = gpu.allocate(std::size_t{T} * pre_heads * pre_head_dim * sizeof(float));
            auto d_up0 = gpu.allocate(std::size_t{T} * 2u * latent_dim * sizeof(float));
            auto d_up1 = gpu.allocate(std::size_t{T} * 4u * latent_dim * sizeof(float));
            auto d_cn_dw = gpu.allocate(std::size_t{T} * 4u * latent_dim * sizeof(float));
            auto d_cn_ln = gpu.allocate(std::size_t{T} * 4u * latent_dim * sizeof(float));
            auto d_cn_wide = gpu.allocate(std::size_t{T} * 4u * 4096u * sizeof(float));
            d_stage_x = gpu.allocate(std::size_t{T} * 4u * 1536u * sizeof(float));

            gpu.begin();
            try {
                // pre_conv: [T, 512] -> [T, 1024]
                rec_conv1d(d_rvq, pre_conv, d_h, T, rvq_dim, latent_dim, 3, 1, false);
                // pre_transformer.input_proj: [T, 1024] -> [T, 512]
                rec_pw(d_h, in_proj, d_x, T, latent_dim, pre_hidden, 0);
                // 8 pre_transformer layers
                for (std::uint32_t i = 0; i < pre_layers; ++i) {
                    const auto& lw = pre_w[i];
                    rec_ops(d_x, lw.in_norm, lw.in_norm, d_n, T, pre_hidden, 0, 1e-5f);
                    rec_proj(*lw.q, d_n, d_q, T);
                    rec_proj(*lw.k, d_n, d_k, T);
                    rec_proj(*lw.v, d_n, d_v, T);
                    const std::array<std::uint32_t, 2> rp{T, pre_heads};
                    gpu.dispatch("qwen3_dec_rope.comp", std::array{d_q, d_k, d_rope},
                                 std::as_bytes(std::span(rp)), pre_heads, T);
                    const std::array<std::uint32_t, 3> ap{T, pre_heads, pre_window};
                    gpu.dispatch("qwen3_dec_attn.comp", std::array{d_q, d_k, d_v, d_ctx},
                                 std::as_bytes(std::span(ap)), pre_heads, T);
                    rec_proj(*lw.o, d_ctx, d_upd, T);
                    rec_ops(d_upd, lw.attn_scale, lw.attn_scale, d_x, T * pre_hidden, pre_hidden, 2);

                    rec_ops(d_x, lw.post_norm, lw.post_norm, d_n, T, pre_hidden, 0, 1e-5f);
                    rec_proj(*lw.gate, d_n, d_q, T);
                    rec_proj(*lw.up, d_n, d_k, T);
                    rec_ops(d_q, d_k, d_k, d_q, T * pre_inter, pre_inter, 4);  // SwiGLU
                    rec_proj(*lw.down, d_q, d_upd, T);
                    rec_ops(d_upd, lw.mlp_scale, lw.mlp_scale, d_x, T * pre_hidden, pre_hidden, 2);
                }
                rec_ops(d_x, pre_norm_w, pre_norm_w, d_n, T, pre_hidden, 0, 1e-5f);
                rec_pw(d_n, out_proj, d_h, T, pre_hidden, latent_dim, 0);

                // Upsample stage 0 (T -> 2T) + ConvNeXt
                rec_conv_trans1d(d_h, up_w[0].trans, d_up0, T, latent_dim, latent_dim, 2, 2);
                const std::uint32_t T2 = T * 2u;
                rec_ops(d_up0, up_w[0].dw.w, up_w[0].dw.b, d_cn_dw, T2, latent_dim, 5);
                rec_ops(d_cn_dw, up_w[0].norm_w, up_w[0].norm_b, d_cn_ln, T2, latent_dim, 1, 1e-6f);
                rec_pw(d_cn_ln, up_w[0].pw1, d_cn_wide, T2, latent_dim, 4096u, 1);  // GELU
                rec_pw(d_cn_wide, up_w[0].pw2, d_cn_dw, T2, 4096u, latent_dim, 0);
                rec_ops(d_cn_dw, up_w[0].gamma, up_w[0].gamma, d_up0, T2 * latent_dim, latent_dim, 2);

                // Upsample stage 1 (2T -> 4T) + ConvNeXt
                rec_conv_trans1d(d_up0, up_w[1].trans, d_up1, T2, latent_dim, latent_dim, 2, 2);
                const std::uint32_t T4 = T * 4u;
                rec_ops(d_up1, up_w[1].dw.w, up_w[1].dw.b, d_cn_dw, T4, latent_dim, 5);
                rec_ops(d_cn_dw, up_w[1].norm_w, up_w[1].norm_b, d_cn_ln, T4, latent_dim, 1, 1e-6f);
                rec_pw(d_cn_ln, up_w[1].pw1, d_cn_wide, T4, latent_dim, 4096u, 1);  // GELU
                rec_pw(d_cn_wide, up_w[1].pw2, d_cn_dw, T4, 4096u, latent_dim, 0);
                rec_ops(d_cn_dw, up_w[1].gamma, up_w[1].gamma, d_up1, T4 * latent_dim, latent_dim, 2);

                // BigVGAN conv_in: [4T, 1024] -> [4T, 1536]
                rec_conv1d(d_up1, conv_in, d_stage_x, T4, latent_dim, 1536u, 7, 1, false);
                gpu.submit();
            } catch (...) {
                gpu.cancel();
                throw;
            }
        }
        // All Stage A temporary buffers freed immediately!

        // --- Stage B: BigVGAN Stages 0 & 1 (full chunk: 4T -> 32T -> 160T) ---
        constexpr std::array<std::uint32_t, 4> rates{8, 5, 4, 3};
        constexpr std::array<std::uint32_t, 5> dims{1536, 768, 384, 192, 96};
        constexpr std::array<std::uint32_t, 3> dilations{1, 3, 9};
        std::uint32_t cur_T = T * 4u;

        auto run_big_stage = [&](GpuBuffer& x_buf, std::uint32_t& t_len, std::uint32_t bi) {
            const std::uint32_t in_c = dims[bi];
            const std::uint32_t out_c = dims[bi + 1];
            const std::uint32_t rate = rates[bi];
            const std::uint32_t next_T = t_len * rate;

            GpuBuffer d_next = gpu.allocate(std::size_t{next_T} * out_c * sizeof(float));
            {
                auto d_sn = gpu.allocate(std::size_t{t_len} * in_c * sizeof(float));
                gpu.begin();
                try {
                    rec_snake(x_buf, big_w[bi].snake, d_sn, t_len, in_c);
                    rec_conv_trans1d(d_sn, big_w[bi].up, d_next, t_len, in_c, out_c, 2u * rate, rate);
                    gpu.submit();
                } catch (...) {
                    gpu.cancel();
                    throw;
                }
            }
            x_buf = std::move(d_next);
            t_len = next_T;

            {
                auto d_t1 = gpu.allocate(std::size_t{t_len} * out_c * sizeof(float));
                auto d_t2 = gpu.allocate(std::size_t{t_len} * out_c * sizeof(float));
                gpu.begin();
                try {
                    for (std::uint32_t ri = 0; ri < 3; ++ri) {
                        const auto& ru = big_w[bi].res[ri];
                        rec_snake(x_buf, ru.act1, d_t1, t_len, out_c);
                        rec_conv1d(d_t1, ru.conv1, d_t2, t_len, out_c, out_c, 7, dilations[ri], false);
                        rec_snake(d_t2, ru.act2, d_t1, t_len, out_c);
                        rec_conv1d(d_t1, ru.conv2, x_buf, t_len, out_c, out_c, 1, 1, true);
                    }
                    gpu.submit();
                } catch (...) {
                    gpu.cancel();
                    throw;
                }
            }
        };

        // Run Stages 0 & 1 (peak <= 3 * 76 MiB for 325 frames).
        const auto tpA = std::chrono::steady_clock::now();
        run_big_stage(d_stage_x, cur_T, 0);
        const auto tpB0 = std::chrono::steady_clock::now();
        run_big_stage(d_stage_x, cur_T, 1);
        const auto tpB1 = std::chrono::steady_clock::now();

        // --- Stage C: Bit-Exact Tiled Stages 2 & 3 + Final ConvOut (160T -> 1920T) ---
        // Combined causal receptive field of Stage 2 (rate 4, k=8, dil 1/3/9) + Stage 3 (rate 3, k=6, dil 1/3/9)
        // + conv_out (k=7) is 28 Stage-2 input samples; halo = 32 is 100% mathematically bit-exact!
        // Tiling keeps Stage 3 activation VRAM bounded (~130 MiB) instead of ~720 MiB on long audio!
        constexpr std::uint32_t tile_s2 = 9600u;   // 9600 * 12 = 115,200 samples (4.8 s) per tile
        constexpr std::uint32_t halo_s2 = 32u;
        constexpr std::uint32_t s2_to_wav = 4u * 3u;  // 12 samples per Stage-2 input step
        const std::uint32_t s2_total = cur_T;

        if (s2_total <= tile_s2) {
            run_big_stage(d_stage_x, cur_T, 2);
            run_big_stage(d_stage_x, cur_T, 3);
            std::vector<float> wav(cur_T);
            auto d_sn = gpu.allocate(std::size_t{cur_T} * 96u * sizeof(float));
            auto d_wav = gpu.allocate(std::size_t{cur_T} * sizeof(float), true);
            gpu.begin();
            try {
                rec_snake(d_stage_x, snake_out, d_sn, cur_T, 96u);
                rec_conv1d(d_sn, conv_out, d_wav, cur_T, 96u, 1u, 7, 1, false);
                rec_ops(d_wav, d_wav, d_wav, d_wav, cur_T, 1u, 6);
                gpu.submit();
            } catch (...) {
                gpu.cancel();
                throw;
            }
            gpu.read(d_wav, std::as_writable_bytes(std::span(wav)));
            return wav;
        }

        // Slice Stage-1 output directly on GPU into tiles of tile_s2 + halo_s2!
        std::vector<float> wav;
        wav.reserve(std::size_t{s2_total} * s2_to_wav);
        for (std::uint32_t t0 = 0; t0 < s2_total; t0 += tile_s2) {
            const std::uint32_t t1 = std::min(t0 + tile_s2, s2_total);
            const std::uint32_t ctx = std::min(t0, halo_s2);
            const std::uint32_t src_start = t0 - ctx;
            std::uint32_t tile_len = t1 - src_start;

            GpuBuffer d_tile = gpu.allocate(std::size_t{tile_len} * 384u * sizeof(float));
            gpu.begin();
            try {
                rec_ops(d_stage_x, d_stage_x, d_stage_x, d_tile,
                        tile_len * 384u, src_start * 384u, 7);
                gpu.submit();
            } catch (...) {
                gpu.cancel();
                throw;
            }
            run_big_stage(d_tile, tile_len, 2);
            run_big_stage(d_tile, tile_len, 3);
            std::vector<float> tile_wav(tile_len);
            {
                auto d_sn = gpu.allocate(std::size_t{tile_len} * 96u * sizeof(float));
                auto d_wav = gpu.allocate(std::size_t{tile_len} * sizeof(float), true);
                gpu.begin();
                try {
                    rec_snake(d_tile, snake_out, d_sn, tile_len, 96u);
                    rec_conv1d(d_sn, conv_out, d_wav, tile_len, 96u, 1u, 7, 1, false);
                    rec_ops(d_wav, d_wav, d_wav, d_wav, tile_len, 1u, 6);
                    gpu.submit();
                } catch (...) {
                    gpu.cancel();
                    throw;
                }
                gpu.read(d_wav, std::as_writable_bytes(std::span(tile_wav)));
            }
            const std::size_t drop = std::size_t{ctx} * s2_to_wav;
            wav.insert(wav.end(), tile_wav.begin() + static_cast<std::ptrdiff_t>(drop), tile_wav.end());
        }
        if (prof) {
            const auto tpC = std::chrono::steady_clock::now();
            const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::cerr << "[PROFILE:qwen3_chunk] T=" << T
                      << " stageA=" << ms(tp0, tpA) << "ms stageB0=" << ms(tpA, tpB0)
                      << "ms stageB1=" << ms(tpB0, tpB1) << "ms stageC=" << ms(tpB1, tpC) << "ms\n";
        }
        return wav;
    }

    std::vector<float> decode(std::span<const std::int32_t> codes, std::size_t frames) {
        if (!frames || codes.size() != frames * codebooks) {
            throw std::invalid_argument("Invalid Qwen3-TTS code array dimensions");
        }
        const bool profile = std::getenv("MOSS_PROFILE") != nullptr;
        const auto t0 = std::chrono::steady_clock::now();

        if (istft_vocoder) {
            std::vector<float> out;
            if (frames <= chunk_size) {
                const auto T = static_cast<std::uint32_t>(frames);
                const auto T4 = T * 4u;
                auto d_up1 = run_stage_a_device(codes, T);
                const auto tpA = std::chrono::steady_clock::now();
                if (auto wav = istft_vocoder->try_vocode_device(d_up1, T4)) {
                    out = std::move(*wav);
                } else {
                    auto host_feats = read_device_slice(d_up1, 0u, T4 * latent_dim);
                    out = istft_vocoder->vocode(host_feats);
                }
                if (profile) {
                    const auto t1 = std::chrono::steady_clock::now();
                    const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                    std::cerr << "[PROFILE:qwen3_istftnet3] frames=" << frames << " samples=" << out.size()
                              << " stageA=" << ms(t0, tpA) << "ms vocoder=" << ms(tpA, t1)
                              << "ms total=" << ms(t0, t1) << "ms\n";
                }
                return out;
            }
            // Multi-chunk Stage A feature extraction (chunk_size=300, left_context=25, matching extract_qwen3_50hz.py)
            std::vector<float> all_feats;
            all_feats.reserve(frames * 4u * latent_dim);
            std::size_t start = 0;
            while (start < frames) {
                const std::size_t end = std::min(start + chunk_size, frames);
                const std::size_t ctx = (start > left_context_size) ? left_context_size : start;
                const std::size_t c_begin = start - ctx;
                const std::uint32_t c_len = static_cast<std::uint32_t>(end - c_begin);
                auto d_up1 = run_stage_a_device(codes.subspan(c_begin * codebooks, std::size_t{c_len} * codebooks), c_len);
                const std::uint32_t keep_frames = static_cast<std::uint32_t>(end - start) * 4u;
                const std::uint32_t drop_frames = static_cast<std::uint32_t>(ctx) * 4u;
                auto chunk_feats = read_device_slice(d_up1, drop_frames * latent_dim, keep_frames * latent_dim);
                all_feats.insert(all_feats.end(), chunk_feats.begin(), chunk_feats.end());
                start = end;
            }
            const auto tpA = std::chrono::steady_clock::now();
            out = istft_vocoder->vocode(all_feats);
            if (profile) {
                const auto t1 = std::chrono::steady_clock::now();
                const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                std::cerr << "[PROFILE:qwen3_istftnet3] frames=" << frames << " samples=" << out.size()
                          << " stageA=" << ms(t0, tpA) << "ms vocoder=" << ms(tpA, t1)
                          << "ms total=" << ms(t0, t1) << "ms\n";
            }
            return out;
        }

        std::vector<float> out;
        out.reserve(frames * samples_per_frame());
        std::size_t start = 0;
        while (start < frames) {
            const std::size_t end = std::min(start + chunk_size, frames);
            const std::size_t ctx = (start > left_context_size) ? left_context_size : start;
            const std::size_t c_begin = start - ctx;
            const std::uint32_t c_len = static_cast<std::uint32_t>(end - c_begin);
            auto chunk_wav = decode_chunk(codes.subspan(c_begin * codebooks, std::size_t{c_len} * codebooks), c_len);
            const std::size_t drop = ctx * samples_per_frame();
            out.insert(out.end(), chunk_wav.begin() + static_cast<std::ptrdiff_t>(drop), chunk_wav.end());
            start = end;
        }
        if (profile) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::cerr << "[PROFILE:qwen3_decoder] frames=" << frames << " samples=" << out.size()
                      << " total=" << ms << "ms\n";
        }
        return out;
    }
};

Qwen3Decoder::Qwen3Decoder(const std::filesystem::path& asset_dir, Gpu& gpu, Qwen3VocoderMode vocoder_mode)
    : impl_(std::make_unique<Impl>(asset_dir, gpu, vocoder_mode)) {}

Qwen3Decoder::~Qwen3Decoder() = default;

std::uint32_t Qwen3Decoder::sample_rate() const noexcept { return impl_->sample_rate(); }
std::uint32_t Qwen3Decoder::samples_per_frame() const noexcept { return impl_->samples_per_frame(); }
std::string_view Qwen3Decoder::vocoder_name() const noexcept { return impl_->vocoder_name(); }

std::vector<float> Qwen3Decoder::decode(std::span<const std::int32_t> codes, std::size_t frames) {
    return impl_->decode(codes, frames);
}

}  // namespace moss
