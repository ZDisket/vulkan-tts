#include "qwen3_cpu_decoder.hpp"

#include "assets.hpp"
#include "cpu_istftnet3_vocoder.hpp"
#include "cpu_ops.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace moss {
namespace {

using Vec = std::vector<float>;

constexpr std::uint32_t rvq_dim = 512;
constexpr std::uint32_t latent_dim = 1024;
constexpr std::uint32_t pre_hidden = 512;
constexpr std::uint32_t pre_inter = 1024;
constexpr std::uint32_t pre_heads = 16;
constexpr std::uint32_t pre_head_dim = 64;
constexpr std::uint32_t pre_half_head = pre_head_dim / 2;
constexpr std::uint32_t pre_layers = 8;
constexpr std::uint32_t pre_window = 72;
constexpr std::uint32_t chunk_size = 300;
constexpr std::uint32_t left_context_size = 25;

const float* f32_ptr(const Tensor& t) {
    if (t.dtype != DType::F32) throw std::runtime_error("Expected F32 decoder tensor");
    return reinterpret_cast<const float*>(t.data.data());
}

// Pre-sliced AND pre-packed Conv1d weight: [K] of PackedMatF32 [Cout, Cin]
// so ALL K taps accumulate in SIMD registers in ONE dispatch with ZERO weight packing!
struct Conv1dW {
    std::uint32_t cin = 0;
    std::uint32_t cout = 0;
    std::uint32_t kernel = 0;
    std::vector<cpu::PackedMatF32> taps;  // [K], pre-packed for AVX-512 / AVX2
    std::vector<Vec> raw_taps;            // only populated when cout == 1 (for dot_f32 conv_out)
    const float* bias = nullptr;

    void load(const TensorStore& store, const std::string& pfx) {
        const auto& wt = store.at(pfx + ".weight");
        const auto& bt = store.at(pfx + ".bias");
        bias = f32_ptr(bt);
        const float* src = f32_ptr(wt);
        if (wt.shape.size() == 2) {
            cout = wt.shape[0];
            cin = wt.shape[1];
            kernel = 1;
            taps.resize(1);
            taps[0] = cpu::pack_mat_f32(src, cout, cin);
        } else {
            // Stored as [Cout, K, Cin]
            cout = wt.shape[0];
            kernel = wt.shape[1];
            cin = wt.shape[2];
            Vec tmp(std::size_t{cout} * cin);
            taps.resize(kernel);
            if (cout == 1u) raw_taps.resize(kernel);
            for (std::uint32_t k = 0; k < kernel; ++k) {
                for (std::uint32_t co = 0; co < cout; ++co) {
                    std::memcpy(tmp.data() + std::size_t{co} * cin,
                                src + (std::size_t{co} * kernel + k) * cin,
                                std::size_t{cin} * sizeof(float));
                }
                if (cout == 1u) raw_taps[k] = tmp;
                taps[k] = cpu::pack_mat_f32(tmp.data(), cout, cin);
            }
        }
    }
};

// Pre-rearranged AND pre-packed ConvTranspose1d weight:
// [num_taps] of PackedMatF32 [stride * Cout, Cin] so ALL stride phases & taps run in ONE fused dispatch!
struct ConvTrans1dW {
    std::uint32_t cin = 0;
    std::uint32_t cout = 0;
    std::uint32_t kernel = 0;
    std::uint32_t stride = 0;
    std::uint32_t num_taps = 0;
    std::vector<cpu::PackedMatF32> taps;  // [num_taps], each [stride * Cout, Cin] pre-packed
    std::vector<std::size_t> shifts;      // [0, 1, ..., num_taps - 1]
    Vec bias_rep;                         // [stride * Cout]

    void load(const TensorStore& store, const std::string& pfx, std::uint32_t s) {
        const auto& wt = store.at(pfx + ".weight");
        const auto& bt = store.at(pfx + ".bias");
        // Stored as [Cout, K, Cin]
        cout = wt.shape[0];
        kernel = wt.shape[1];
        cin = wt.shape[2];
        stride = s;
        num_taps = kernel / stride;
        const float* src = f32_ptr(wt);
        const float* bsrc = f32_ptr(bt);

        bias_rep.resize(std::size_t{stride} * cout);
        for (std::uint32_t ph = 0; ph < stride; ++ph) {
            std::memcpy(bias_rep.data() + std::size_t{ph} * cout, bsrc, std::size_t{cout} * sizeof(float));
        }

        const std::size_t out_cols = std::size_t{stride} * cout;
        Vec tmp(out_cols * cin);
        taps.resize(num_taps);
        shifts.resize(num_taps);
        for (std::uint32_t m = 0; m < num_taps; ++m) {
            shifts[m] = m;
            for (std::uint32_t ph = 0; ph < stride; ++ph) {
                const std::uint32_t ki = ph + m * stride;
                for (std::uint32_t co = 0; co < cout; ++co) {
                    std::memcpy(tmp.data() + (std::size_t{ph} * cout + co) * cin,
                                src + (std::size_t{co} * kernel + ki) * cin,
                                std::size_t{cin} * sizeof(float));
                }
            }
            taps[m] = cpu::pack_mat_f32(tmp.data(), out_cols, cin);
        }
    }
};

struct SnakeW {
    const float* alpha_exp = nullptr;
    const float* inv_beta = nullptr;

    void load(const TensorStore& store, const std::string& pfx) {
        alpha_exp = f32_ptr(store.at(pfx + ".alpha_exp"));
        inv_beta = f32_ptr(store.at(pfx + ".inv_beta"));
    }
};

struct LinearW {
    std::uint32_t cin = 0;
    std::uint32_t cout = 0;
    cpu::PackedMatF32 packed;
    const float* b = nullptr;

    void load(const TensorStore& store, const std::string& pfx) {
        const auto& wt = store.at(pfx + ".weight");
        cout = wt.shape[0];
        cin = wt.shape[1];
        packed = cpu::pack_mat_f32(f32_ptr(wt), cout, cin);
        b = f32_ptr(store.at(pfx + ".bias"));
    }
};

void run_conv1d(cpu::ThreadPool& pool, const float* x, const Conv1dW& cw, float* y,
                std::uint32_t T, std::uint32_t dilation = 1, bool add_res = false) {
    std::array<std::size_t, 16> shifts_buf{};
    for (std::uint32_t k = 0; k < cw.kernel; ++k) {
        shifts_buf[k] = std::size_t{cw.kernel - 1u - k} * dilation;
    }
    cpu::conv_taps_packed_f32(pool, x, cw.taps,
                              std::span<const std::size_t>(shifts_buf.data(), cw.kernel),
                              y, T, cw.bias, add_res);
}

void run_conv_trans1d(cpu::ThreadPool& pool, const float* x, const ConvTrans1dW& cw, float* y, std::uint32_t Tin) {
    cpu::conv_taps_packed_f32(pool, x, cw.taps, cw.shifts, y, Tin, cw.bias_rep.data(), false);
}

void run_linear_packed(cpu::ThreadPool& pool, const float* x, const LinearW& lw, float* y, std::uint32_t T) {
    const std::size_t zero_shift = 0;
    cpu::conv_taps_packed_f32(pool, x, std::span<const cpu::PackedMatF32>(&lw.packed, 1),
                              std::span<const std::size_t>(&zero_shift, 1), y, T, lw.b, false);
}

// Causal depthwise Conv1d (k=7, stride=1, dilation=1): input [T, C], weight [C, 7], bias [C]
// Pre-transposed weight [7, C] for contiguous SIMD vector FMA across channels!
struct Depthwise7W {
    std::uint32_t ch = 0;
    std::array<Vec, 7> w_taps;
    const float* bias = nullptr;

    void load(const TensorStore& store, const std::string& pfx) {
        const auto& wt = store.at(pfx + ".weight");
        ch = wt.shape[0];
        const float* src = f32_ptr(wt);
        bias = f32_ptr(store.at(pfx + ".bias"));
        for (std::uint32_t k = 0; k < 7; ++k) {
            w_taps[k].resize(ch);
            for (std::uint32_t c = 0; c < ch; ++c) w_taps[k][c] = src[std::size_t{c} * 7 + k];
        }
    }
};

void run_depthwise7(cpu::ThreadPool& pool, const float* x, const Depthwise7W& dw, float* y, std::uint32_t T) {
    const std::uint32_t C = dw.ch;
    pool.parallel_for(T, 8, [&](std::size_t t0, std::size_t t1, std::size_t) {
        for (std::size_t t = t0; t < t1; ++t) {
            float* dst = y + t * C;
            std::memcpy(dst, dw.bias, std::size_t{C} * sizeof(float));
            for (std::uint32_t k = 0; k < 7; ++k) {
                const std::int64_t tin = static_cast<std::int64_t>(t) - static_cast<std::int64_t>(6u - k);
                if (tin >= 0) {
                    cpu::fma_vec_f32(dst, x + static_cast<std::size_t>(tin) * C, dw.w_taps[k].data(), C);
                }
            }
        }
    });
}

}  // namespace

struct CpuQwen3Decoder::Impl {
    TensorStore store;
    std::array<const Tensor*, codebooks> rvq_tables{};

    Conv1dW pre_conv;
    LinearW in_proj;
    LinearW out_proj;
    const float* pre_norm_w = nullptr;

    struct PreLayerW {
        const Tensor *q, *k, *v, *o, *gate, *up, *down;
        const float *in_norm, *post_norm, *attn_scale, *mlp_scale;
    };
    std::array<PreLayerW, pre_layers> pre_w;

    struct UpStageW {
        ConvTrans1dW trans;
        Depthwise7W dw;
        const float *norm_w, *norm_b, *gamma;
        LinearW pw1, pw2;
    };
    std::array<UpStageW, 2> up_w;

    Conv1dW conv_in;
    struct ResUnitW {
        SnakeW act1, act2;
        Conv1dW conv1, conv2;
    };
    struct BigStageW {
        SnakeW snake;
        ConvTrans1dW up;
        std::array<ResUnitW, 3> res;
    };
    std::array<BigStageW, 4> big_w;
    SnakeW snake_out;
    Conv1dW conv_out;

    Vec pre_rope;  // [(chunk_size + left_context_size) * pre_head_dim]
    std::unique_ptr<CpuIstftNet3Vocoder> istft_vocoder;

    Impl(const std::filesystem::path& asset_dir, Qwen3VocoderMode vocoder_mode)
        : store(asset_dir / "decoder") {
        for (std::uint32_t q = 0; q < codebooks; ++q) {
            rvq_tables[q] = &store.at("decoder.rvq.table." + std::to_string(q));
        }
        const bool has_vocoder = std::filesystem::exists(asset_dir / "vocoder.bin") &&
                                 std::filesystem::exists(asset_dir / "vocoder.tsv");
        if (vocoder_mode == Qwen3VocoderMode::IstftNet3 ||
            (vocoder_mode == Qwen3VocoderMode::Auto && has_vocoder)) {
            istft_vocoder = std::make_unique<CpuIstftNet3Vocoder>(asset_dir);
            if (istft_vocoder->feature_width() != latent_dim) {
                throw std::runtime_error("Qwen3 CPU iSTFTNet3 vocoder expects 1024-channel 50 Hz features");
            }
        }
        pre_conv.load(store, "decoder.pre_conv");
        in_proj.load(store, "decoder.pre_transformer.input_proj");
        out_proj.load(store, "decoder.pre_transformer.output_proj");
        pre_norm_w = f32_ptr(store.at("decoder.pre_transformer.norm.weight"));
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
            lw.in_norm = f32_ptr(store.at(pfx + ".input_layernorm.weight"));
            lw.post_norm = f32_ptr(store.at(pfx + ".post_attention_layernorm.weight"));
            lw.attn_scale = f32_ptr(store.at(pfx + ".self_attn_layer_scale.scale"));
            lw.mlp_scale = f32_ptr(store.at(pfx + ".mlp_layer_scale.scale"));
        }
        for (std::uint32_t i = 0; i < 2; ++i) {
            const auto pfx = "decoder.upsample." + std::to_string(i);
            up_w[i].trans.load(store, pfx + ".trans", 2);
            up_w[i].dw.load(store, pfx + ".cn.dw");
            up_w[i].norm_w = f32_ptr(store.at(pfx + ".cn.norm.weight"));
            up_w[i].norm_b = f32_ptr(store.at(pfx + ".cn.norm.bias"));
            up_w[i].pw1.load(store, pfx + ".cn.pw1");
            up_w[i].pw2.load(store, pfx + ".cn.pw2");
            up_w[i].gamma = f32_ptr(store.at(pfx + ".cn.gamma"));
        }
        if (!istft_vocoder) {
            conv_in.load(store, "decoder.conv_in");
            constexpr std::array<std::uint32_t, 4> rates{8, 5, 4, 3};
            for (std::uint32_t bi = 0; bi < 4; ++bi) {
                const auto pfx = "decoder.stage." + std::to_string(bi);
                big_w[bi].snake.load(store, pfx + ".snake");
                big_w[bi].up.load(store, pfx + ".up", rates[bi]);
                for (std::uint32_t ri = 0; ri < 3; ++ri) {
                    const auto rp = pfx + ".res." + std::to_string(ri);
                    big_w[bi].res[ri].act1.load(store, rp + ".act1");
                    big_w[bi].res[ri].conv1.load(store, rp + ".conv1");
                    big_w[bi].res[ri].act2.load(store, rp + ".act2");
                    big_w[bi].res[ri].conv2.load(store, rp + ".conv2");
                }
            }
            snake_out.load(store, "decoder.snake_out");
            conv_out.load(store, "decoder.conv_out");
        }

        // Precompute RoPE for pre_transformer (theta = 10000, head_dim = 64)
        const std::uint32_t rope_cap = chunk_size + left_context_size;
        pre_rope.resize(std::size_t{rope_cap} * pre_head_dim);
        std::array<float, pre_half_head> freq{};
        for (std::uint32_t d = 0; d < pre_half_head; ++d) {
            freq[d] = std::pow(10000.0f, -2.0f * static_cast<float>(d) / static_cast<float>(pre_head_dim));
        }
        for (std::uint32_t t = 0; t < rope_cap; ++t) {
            for (std::uint32_t d = 0; d < pre_half_head; ++d) {
                const float angle = static_cast<float>(t) * freq[d];
                pre_rope[std::size_t{t} * pre_head_dim + d] = std::cos(angle);
                pre_rope[std::size_t{t} * pre_head_dim + pre_half_head + d] = std::sin(angle);
            }
        }
    }

    struct StageScratch {
        Vec sn;
        Vec next;
        Vec t1;
        Vec t2;
    };

    void run_big_stage(cpu::ThreadPool& pool, Vec& x, std::uint32_t& t_len, std::uint32_t bi,
                       StageScratch& sc) const {
        constexpr std::array<std::uint32_t, 4> rates{8, 5, 4, 3};
        constexpr std::array<std::uint32_t, 5> dims{1536, 768, 384, 192, 96};
        constexpr std::array<std::uint32_t, 3> dilations{1, 3, 9};
        const std::uint32_t in_c = dims[bi];
        const std::uint32_t out_c = dims[bi + 1];
        const std::uint32_t rate = rates[bi];
        const std::uint32_t next_T = t_len * rate;

        sc.sn.resize(std::size_t{t_len} * in_c);
        cpu::snake_beta_f32(pool, x.data(), big_w[bi].snake.alpha_exp, big_w[bi].snake.inv_beta, sc.sn.data(), t_len, in_c);

        sc.next.resize(std::size_t{next_T} * out_c);
        run_conv_trans1d(pool, sc.sn.data(), big_w[bi].up, sc.next.data(), t_len);
        std::swap(x, sc.next);
        t_len = next_T;

        const std::size_t elems = std::size_t{t_len} * out_c;
        sc.t1.resize(elems);
        sc.t2.resize(elems);
        for (std::uint32_t ri = 0; ri < 3; ++ri) {
            const auto& ru = big_w[bi].res[ri];
            cpu::snake_beta_f32(pool, x.data(), ru.act1.alpha_exp, ru.act1.inv_beta, sc.t1.data(), t_len, out_c);
            run_conv1d(pool, sc.t1.data(), ru.conv1, sc.t2.data(), t_len, dilations[ri], false);
            cpu::snake_beta_f32(pool, sc.t2.data(), ru.act2.alpha_exp, ru.act2.inv_beta, sc.t1.data(), t_len, out_c);
            run_conv1d(pool, sc.t1.data(), ru.conv2, x.data(), t_len, 1, true);
        }
    }

    void run_final_conv_out(cpu::ThreadPool& pool, const Vec& stage3_out, std::uint32_t T,
                            Vec& sn_buf, Vec& wav) const {
        constexpr std::uint32_t ch = 96;
        sn_buf.resize(std::size_t{T} * ch);
        cpu::snake_beta_f32(pool, stage3_out.data(), snake_out.alpha_exp, snake_out.inv_beta, sn_buf.data(), T, ch);
        wav.resize(T);
        const float bias = conv_out.bias[0];
        pool.parallel_for(T, 64, [&](std::size_t t0, std::size_t t1, std::size_t) {
            for (std::size_t t = t0; t < t1; ++t) {
                float acc = bias;
                for (std::uint32_t k = 0; k < 7; ++k) {
                    const std::int64_t tin = static_cast<std::int64_t>(t) - static_cast<std::int64_t>(6u - k);
                    if (tin >= 0) {
                        acc += cpu::dot_f32(sn_buf.data() + static_cast<std::size_t>(tin) * ch,
                                            conv_out.raw_taps[k].data(), ch);
                    }
                }
                wav[t] = std::clamp(acc, -1.0f, 1.0f);
            }
        });
    }

    std::uint32_t sample_rate() const noexcept {
        return istft_vocoder ? CpuIstftNet3Vocoder::sample_rate : 24000u;
    }

    std::uint32_t samples_per_frame() const noexcept {
        return istft_vocoder ? (CpuIstftNet3Vocoder::samples_per_feature_frame * 4u) : 1920u;
    }

    std::string_view vocoder_name() const noexcept {
        return istft_vocoder ? "istftnet3-48k" : "bigvgan-24k";
    }

    Vec run_stage_a_features(std::span<const std::int32_t> chunk_codes, std::uint32_t T) const {
        auto& pool = cpu::shared_pool();

        // 1. RVQ lookup [T, 16] -> [T, 512]
        Vec rvq(std::size_t{T} * rvq_dim, 0.0f);
        pool.parallel_for(T, 4, [&](std::size_t t0, std::size_t t1, std::size_t) {
            for (std::size_t t = t0; t < t1; ++t) {
                float* dst = rvq.data() + t * rvq_dim;
                for (std::uint32_t q = 0; q < codebooks; ++q) {
                    const std::int32_t code = std::clamp<std::int32_t>(chunk_codes[t * codebooks + q], 0, 2047);
                    const auto* src = reinterpret_cast<const float*>(rvq_tables[q]->data.data()) +
                                      static_cast<std::size_t>(code) * rvq_dim;
                    cpu::axpy_f32(dst, 1.0f, src, rvq_dim);
                }
            }
        });

        // 2. pre_conv [T, 512] -> [T, 1024] + pre_transformer input_proj [T, 1024] -> [T, 512]
        Vec h(std::size_t{T} * latent_dim);
        run_conv1d(pool, rvq.data(), pre_conv, h.data(), T, 1, false);

        Vec x(std::size_t{T} * pre_hidden);
        run_linear_packed(pool, h.data(), in_proj, x.data(), T);

        // 3. 8 pre_transformer layers (heads=16, head_dim=64, sliding window=72)
        constexpr std::uint32_t qkv_dim = pre_heads * pre_head_dim;  // 1024
        Vec n(std::size_t{T} * pre_hidden);
        Vec upd(std::size_t{T} * pre_hidden);
        Vec q_buf(std::size_t{T} * qkv_dim);
        Vec k_buf(std::size_t{T} * qkv_dim);
        Vec v_buf(std::size_t{T} * qkv_dim);
        Vec ctx_buf(std::size_t{T} * qkv_dim);
        Vec gate_buf(std::size_t{T} * pre_inter);
        Vec up_buf(std::size_t{T} * pre_inter);

        for (std::uint32_t i = 0; i < pre_layers; ++i) {
            const auto& lw = pre_w[i];
            pool.parallel_for(T, 4, [&](std::size_t t0, std::size_t t1, std::size_t) {
                for (std::size_t t = t0; t < t1; ++t) {
                    cpu::rmsnorm_eps(x.data() + t * pre_hidden, lw.in_norm, n.data() + t * pre_hidden, pre_hidden, 1e-5f);
                }
            });
            cpu::gemm_qkv(pool, *lw.q, *lw.k, *lw.v, n.data(), q_buf.data(), k_buf.data(), v_buf.data(), T);

            // Apply 1D RoPE (head_dim=64, half-split) to Q and K
            pool.parallel_for(T, 4, [&](std::size_t t0, std::size_t t1, std::size_t) {
                for (std::size_t t = t0; t < t1; ++t) {
                    const float* rcos = pre_rope.data() + t * pre_head_dim;
                    const float* rsin = rcos + pre_half_head;
                    for (std::uint32_t hd = 0; hd < pre_heads; ++hd) {
                        float* qp = q_buf.data() + t * qkv_dim + hd * pre_head_dim;
                        float* kp = k_buf.data() + t * qkv_dim + hd * pre_head_dim;
                        for (std::uint32_t d = 0; d < pre_half_head; ++d) {
                            const float c = rcos[d], s = rsin[d];
                            const float q0 = qp[d], q1 = qp[d + pre_half_head];
                            qp[d] = q0 * c - q1 * s;
                            qp[d + pre_half_head] = q1 * c + q0 * s;
                            const float k0 = kp[d], k1 = kp[d + pre_half_head];
                            kp[d] = k0 * c - k1 * s;
                            kp[d + pre_half_head] = k1 * c + k0 * s;
                        }
                    }
                }
            });

            // Causal sliding-window attention (window=72, scale=0.125)
            pool.parallel_for(std::size_t{T} * pre_heads, 4, [&](std::size_t idx0, std::size_t idx1, std::size_t) {
                std::array<float, pre_window> scores{};
                for (std::size_t idx = idx0; idx < idx1; ++idx) {
                    const std::uint32_t t = static_cast<std::uint32_t>(idx / pre_heads);
                    const std::uint32_t hd = static_cast<std::uint32_t>(idx % pre_heads);
                    const std::uint32_t start = (t + 1u > pre_window) ? (t + 1u - pre_window) : 0u;
                    const std::uint32_t cnt = t - start + 1u;
                    const float* qp = q_buf.data() + std::size_t{t} * qkv_dim + hd * pre_head_dim;
                    float peak = -std::numeric_limits<float>::infinity();
                    for (std::uint32_t u = 0; u < cnt; ++u) {
                        const float* kp = k_buf.data() + std::size_t{start + u} * qkv_dim + hd * pre_head_dim;
                        const float sc = cpu::dot_f32(qp, kp, pre_head_dim) * 0.125f;
                        scores[u] = sc;
                        if (sc > peak) peak = sc;
                    }
                    float sum = 0.0f;
                    for (std::uint32_t u = 0; u < cnt; ++u) {
                        const float w = std::exp(scores[u] - peak);
                        scores[u] = w;
                        sum += w;
                    }
                    const float inv = 1.0f / sum;
                    float* out = ctx_buf.data() + std::size_t{t} * qkv_dim + hd * pre_head_dim;
                    std::memset(out, 0, pre_head_dim * sizeof(float));
                    for (std::uint32_t u = 0; u < cnt; ++u) {
                        const float* vp = v_buf.data() + std::size_t{start + u} * qkv_dim + hd * pre_head_dim;
                        cpu::axpy_f32(out, scores[u] * inv, vp, pre_head_dim);
                    }
                }
            });

            cpu::gemm(pool, *lw.o, ctx_buf.data(), upd.data(), T, nullptr, false, false);
            pool.parallel_for(T, 4, [&](std::size_t t0, std::size_t t1, std::size_t) {
                for (std::size_t t = t0; t < t1; ++t) {
                    cpu::fma_vec_f32(x.data() + t * pre_hidden, upd.data() + t * pre_hidden, lw.attn_scale, pre_hidden);
                    cpu::rmsnorm_eps(x.data() + t * pre_hidden, lw.post_norm, n.data() + t * pre_hidden, pre_hidden, 1e-5f);
                }
            });
            cpu::gemm(pool, *lw.gate, n.data(), gate_buf.data(), T, nullptr, false, false);
            cpu::gemm(pool, *lw.up, n.data(), up_buf.data(), T, nullptr, false, false);
            pool.parallel_for(std::size_t{T} * pre_inter, 256, [&](std::size_t i0, std::size_t i1, std::size_t) {
                for (std::size_t j = i0; j < i1; ++j) {
                    const float g = gate_buf[j];
                    gate_buf[j] = (g / (1.0f + std::exp(-g))) * up_buf[j];
                }
            });
            cpu::gemm(pool, *lw.down, gate_buf.data(), upd.data(), T, nullptr, false, false);
            pool.parallel_for(T, 4, [&](std::size_t t0, std::size_t t1, std::size_t) {
                for (std::size_t t = t0; t < t1; ++t) {
                    cpu::fma_vec_f32(x.data() + t * pre_hidden, upd.data() + t * pre_hidden, lw.mlp_scale, pre_hidden);
                }
            });
        }

        pool.parallel_for(T, 4, [&](std::size_t t0, std::size_t t1, std::size_t) {
            for (std::size_t t = t0; t < t1; ++t) {
                cpu::rmsnorm_eps(x.data() + t * pre_hidden, pre_norm_w, n.data() + t * pre_hidden, pre_hidden, 1e-5f);
            }
        });
        run_linear_packed(pool, n.data(), out_proj, h.data(), T);

        // 4. Two 2x Upsample + ConvNeXt stages (T -> 2T -> 4T)
        Vec up_cur = std::move(h);
        std::uint32_t cur_T = T;
        for (std::uint32_t ui = 0; ui < 2; ++ui) {
            const std::uint32_t next_T = cur_T * 2u;
            Vec up_next(std::size_t{next_T} * latent_dim);
            run_conv_trans1d(pool, up_cur.data(), up_w[ui].trans, up_next.data(), cur_T);

            Vec cn_dw(std::size_t{next_T} * latent_dim);
            run_depthwise7(pool, up_next.data(), up_w[ui].dw, cn_dw.data(), next_T);

            Vec cn_ln(std::size_t{next_T} * latent_dim);
            pool.parallel_for(next_T, 4, [&](std::size_t t0, std::size_t t1, std::size_t) {
                for (std::size_t t = t0; t < t1; ++t) {
                    cpu::layernorm_f32(cn_dw.data() + t * latent_dim, up_w[ui].norm_w, up_w[ui].norm_b,
                                       cn_ln.data() + t * latent_dim, latent_dim, 1e-6f);
                }
            });

            Vec cn_wide(std::size_t{next_T} * 4096u);
            cpu::gemm_packed_f32_fused(pool, cn_ln.data(), up_w[ui].pw1.packed, cn_wide.data(),
                                       next_T, up_w[ui].pw1.b, true);
            cpu::gemm_packed_f32_fused(pool, cn_wide.data(), up_w[ui].pw2.packed, nullptr,
                                       next_T, up_w[ui].pw2.b, false,
                                       nullptr, up_w[ui].gamma, up_next.data());

            up_cur = std::move(up_next);
            cur_T = next_T;
        }
        return up_cur;
    }

    Vec decode_chunk(std::span<const std::int32_t> chunk_codes, std::uint32_t T) const {
        auto& pool = cpu::shared_pool();
        const bool prof = std::getenv("MOSS_PROFILE") != nullptr;
        const auto tp0 = std::chrono::steady_clock::now();
        Vec up_cur = run_stage_a_features(chunk_codes, T);
        std::uint32_t cur_T = T * 4u;

        // 5. BigVGAN conv_in: [4T, 1024] -> [4T, 1536]
        Vec stage_x(std::size_t{cur_T} * 1536u);
        run_conv1d(pool, up_cur.data(), conv_in, stage_x.data(), cur_T, 1, false);
        up_cur.clear();
        const auto tpA = std::chrono::steady_clock::now();

        // 6. BigVGAN Stages 0 & 1 (4T -> 32T -> 160T)
        StageScratch big_sc;
        run_big_stage(pool, stage_x, cur_T, 0, big_sc);
        const auto tpB0 = std::chrono::steady_clock::now();
        run_big_stage(pool, stage_x, cur_T, 1, big_sc);
        const auto tpB1 = std::chrono::steady_clock::now();

        // 7. Cache-resident Time-Tiled Stages 2 & 3 + conv_out (160T -> 1920T)
        // Receptive field of Stage 2 + Stage 3 + conv_out is 28 Stage-2 frames; halo=32 is 100% bit-exact!
        // Reuse persistent StageScratch across all tiles -> zero multi-MB allocations or page faults!
        constexpr std::uint32_t tile_s2 = 1024u;
        constexpr std::uint32_t halo_s2 = 32u;
        constexpr std::uint32_t s2_to_wav = 12u;
        const std::uint32_t s2_total = cur_T;

        Vec wav;
        wav.reserve(std::size_t{s2_total} * s2_to_wav);
        StageScratch tile_sc;
        Vec tile;
        Vec tile_wav;
        for (std::uint32_t t0 = 0; t0 < s2_total; t0 += tile_s2) {
            const std::uint32_t t1 = std::min(t0 + tile_s2, s2_total);
            const std::uint32_t ctx = std::min(t0, halo_s2);
            const std::uint32_t src_start = t0 - ctx;
            std::uint32_t tile_len = t1 - src_start;

            tile.resize(std::size_t{tile_len} * 384u);
            std::memcpy(tile.data(), stage_x.data() + std::size_t{src_start} * 384u, tile.size() * sizeof(float));
            run_big_stage(pool, tile, tile_len, 2, tile_sc);
            run_big_stage(pool, tile, tile_len, 3, tile_sc);
            run_final_conv_out(pool, tile, tile_len, tile_sc.sn, tile_wav);

            const std::size_t drop = std::size_t{ctx} * s2_to_wav;
            wav.insert(wav.end(), tile_wav.begin() + static_cast<std::ptrdiff_t>(drop), tile_wav.end());
        }

        if (prof) {
            const auto tpC = std::chrono::steady_clock::now();
            const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::cerr << "[PROFILE:qwen3_cpu_chunk] T=" << T
                      << " stageA=" << ms(tp0, tpA) << "ms stageB0=" << ms(tpA, tpB0)
                      << "ms stageB1=" << ms(tpB0, tpB1) << "ms stageC=" << ms(tpB1, tpC) << "ms\n";
        }
        return wav;
    }

    Vec decode(std::span<const std::int32_t> codes, std::size_t frames) const {
        if (!frames || codes.size() != frames * codebooks) {
            throw std::invalid_argument("Invalid Qwen3-TTS code array dimensions");
        }
        const bool profile = std::getenv("MOSS_PROFILE") != nullptr;
        const auto t0 = std::chrono::steady_clock::now();

        if (istft_vocoder) {
            Vec all_feats;
            all_feats.reserve(frames * 4u * latent_dim);
            std::size_t start = 0;
            while (start < frames) {
                const std::size_t end = std::min(start + chunk_size, frames);
                const std::size_t ctx = (start > left_context_size) ? left_context_size : start;
                const std::size_t c_begin = start - ctx;
                const std::uint32_t c_len = static_cast<std::uint32_t>(end - c_begin);
                auto chunk_feats = run_stage_a_features(codes.subspan(c_begin * codebooks, std::size_t{c_len} * codebooks), c_len);
                const std::size_t drop = ctx * 4u * latent_dim;
                all_feats.insert(all_feats.end(), chunk_feats.begin() + static_cast<std::ptrdiff_t>(drop), chunk_feats.end());
                start = end;
            }
            const auto tpA = std::chrono::steady_clock::now();
            auto out = istft_vocoder->vocode(all_feats);
            if (profile) {
                const auto t1 = std::chrono::steady_clock::now();
                const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                std::cerr << "[PROFILE:qwen3_cpu_istftnet3] isa=" << cpu::isa_name(cpu::detected_isa())
                          << " frames=" << frames << " samples=" << out.size()
                          << " stageA=" << ms(t0, tpA) << "ms vocoder=" << ms(tpA, t1)
                          << "ms total=" << ms(t0, t1) << "ms\n";
            }
            return out;
        }

        Vec out;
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
            std::cerr << "[PROFILE:qwen3_cpu_decoder] isa=" << cpu::isa_name(cpu::detected_isa())
                      << " frames=" << frames << " samples=" << out.size()
                      << " total=" << ms << "ms\n";
        }
        return out;
    }
};

CpuQwen3Decoder::CpuQwen3Decoder(const std::filesystem::path& asset_dir, Qwen3VocoderMode vocoder_mode)
    : impl_(std::make_unique<Impl>(asset_dir, vocoder_mode)) {}

CpuQwen3Decoder::~CpuQwen3Decoder() = default;

std::uint32_t CpuQwen3Decoder::sample_rate() const noexcept { return impl_->sample_rate(); }
std::uint32_t CpuQwen3Decoder::samples_per_frame() const noexcept { return impl_->samples_per_frame(); }
std::string_view CpuQwen3Decoder::vocoder_name() const noexcept { return impl_->vocoder_name(); }

std::vector<float> CpuQwen3Decoder::decode(std::span<const std::int32_t> codes, std::size_t frames) {
    return impl_->decode(codes, frames);
}

}  // namespace moss
