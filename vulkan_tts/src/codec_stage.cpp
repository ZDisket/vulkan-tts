#include "codec_stage.hpp"

#include "assets.hpp"
#include "cpu_codec_projection.hpp"
#include "gpu.hpp"

#include <algorithm>
#include <array>
#include <vector>

namespace moss {
namespace {

struct Layer {
    const Tensor* qkv;
    const Tensor* out;
    const Tensor* up;
    const Tensor* down;
    const Tensor* norm1;
    const Tensor* bias1;
    const Tensor* scale1;
    const Tensor* norm2;
    const Tensor* bias2;
    const Tensor* scale2;
};

struct Affine {
    GpuBuffer weight;
    GpuBuffer bias;
    GpuBuffer scale;
};

bool matrix_shape(const Tensor& t, std::uint32_t rows, std::uint32_t cols) {
    return t.shape.size() == 2 && t.shape[0] == rows && t.shape[1] == cols;
}

bool vector_shape(const Tensor& t, std::uint32_t width) {
    return t.dtype == DType::F16 && t.shape.size() == 1 && t.shape[0] == width;
}

std::uint32_t groups(std::uint32_t elements) { return (elements + 127) / 128; }

template<std::size_t B, std::size_t P>
void dispatch(Gpu& gpu, std::string_view shader, const std::array<GpuBuffer, B>& buffers,
              const std::array<std::uint32_t, P>& params, std::uint32_t x, std::uint32_t y = 1) {
    gpu.dispatch(shader, buffers, std::as_bytes(std::span(params)), x, y);
}

}  // namespace

bool run_codec_stage(Gpu& gpu, const TensorStore& codec, const std::string& prefix,
                     CodecStageShape shape, std::span<float> state, std::span<const float> sine,
                     std::span<const float> cosine, const GpuBuffer& gelu_table,
                     std::optional<bool>* native_weight_validity) {
    const auto [frames, count, width, heads, context] = shape;
    const auto limit = gpu.max_storage_bytes();
    const auto& first_up = codec.at(prefix + ".transformer.layers.0.linear1.weight");
    const auto inner = first_up.shape.at(0);
    const std::size_t intermediate_bytes = std::size_t{frames} * std::max(inner, 3 * width) * sizeof(float);
    if (intermediate_bytes > limit || state.size_bytes() > limit) return false;

    std::vector<Layer> layers;
    layers.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto name = prefix + ".transformer.layers." + std::to_string(i);
        const auto q = name + ".self_attn.in_projs.0";
        const auto o = name + ".self_attn.out_projs.0";
        const auto up = name + ".linear1";
        const auto down = name + ".linear2";
        if (codec.contains(q + ".bias") || codec.contains(o + ".bias") ||
            codec.contains(up + ".bias") || codec.contains(down + ".bias")) return false;
        Layer layer{&codec.at(q + ".weight"), &codec.at(o + ".weight"),
                    &codec.at(up + ".weight"), &codec.at(down + ".weight"),
                    &codec.at(name + ".norm1.weight"), &codec.at(name + ".norm1.bias"),
                    &codec.at(name + ".layer_scale_1.scale"), &codec.at(name + ".norm2.weight"),
                    &codec.at(name + ".norm2.bias"), &codec.at(name + ".layer_scale_2.scale")};
        if (!matrix_shape(*layer.qkv, 3 * width, width) || !matrix_shape(*layer.out, width, width) ||
            !matrix_shape(*layer.up, inner, width) || !matrix_shape(*layer.down, width, inner)) return false;
        for (const Tensor* matrix : {layer.qkv, layer.out, layer.up, layer.down}) {
            if (matrix->data.size() > limit) return false;
        }
        for (const Tensor* v : {layer.norm1, layer.bias1, layer.scale1, layer.norm2, layer.bias2, layer.scale2}) {
            if (!vector_shape(*v, width)) return false;
        }
        layers.push_back(layer);
    }

    std::vector<std::array<Affine, 2>> affine;
    affine.reserve(count);
    gpu.upload_batch([&] {
        for (const auto& layer : layers) {
            for (const auto* matrix : {layer.qkv, layer.out, layer.up, layer.down}) gpu.prepare_projection(*matrix);
            affine.push_back({
                Affine{gpu.resident(*layer.norm1), gpu.resident(*layer.bias1), gpu.resident(*layer.scale1)},
                Affine{gpu.resident(*layer.norm2), gpu.resident(*layer.bias2), gpu.resident(*layer.scale2)}});
        }
    });

    std::vector<float> workspace;
    std::optional<Gpu::CpuPrefillScope> workers;
    // The measured batches above 50 are in the final codec stage.
    const bool native_stage = frames <= 50 || prefix == "decoder.4";
    if (native_weight_validity && width == 768 && inner == 3072 && native_stage && gpu.supports_cpu_codec_native(frames)) {
        auto& weight_validity = *native_weight_validity;
        if (!weight_validity.has_value()) {
            weight_validity = std::ranges::all_of(layers, [](const Layer& layer) {
                return std::ranges::all_of(std::array{layer.qkv, layer.out, layer.up, layer.down}, [](const Tensor* w) {
                    return w->dtype == DType::F16 && cpu_codec::finite_weights(w->data);
                });
            });
        }
        if (*weight_validity) {
            try {
                workspace.resize(std::size_t{inner} * cpu_codec::workspace_pitch);
                workers.emplace(gpu, frames);
            } catch (const std::bad_alloc&) {
                workspace.clear();
            }
        }
    }

    std::vector<float> rotary(sine.size() * 2);
    for (std::size_t i = 0; i < sine.size(); ++i) {
        rotary[2 * i] = cosine[i];
        rotary[2 * i + 1] = sine[i];
    }
    const auto rotations = gpu.upload(std::as_bytes(std::span(rotary)));
    // Resident residuals are read repeatedly by every normalization and skip
    // connection. Only the final result needs to be visible to the host.
    const auto residual = gpu.upload(std::as_bytes(state));
    const auto result = residual.host_visible() ? residual : gpu.allocate(state.size_bytes(), true);
    const auto projected = gpu.allocate(state.size_bytes());
    const auto attention = gpu.allocate(state.size_bytes());
    const auto intermediate = gpu.allocate(intermediate_bytes);
    const std::array width_param{width};
    const auto apply_norm = [&](const Affine& a) {
        dispatch(gpu, "codec_norm.comp", std::array{residual, a.weight, a.bias, projected}, width_param, frames);
    };
    const auto add_residual = [&](const Affine& a, const GpuBuffer& destination) {
        dispatch(gpu, "codec_residual.comp", std::array{residual, projected, a.scale, destination}, width_param, groups(width), frames);
    };
    GpuBuffer projection_flag;
    if (prefix == "decoder.0" && frames >= 8 && frames < Gpu::tiled_projection_min_batch &&
        width == 1280 && inner == 5120 && gpu.supports_codec_paired_projection()) {
        try {
            constexpr std::uint32_t clear = 0;
            projection_flag = gpu.allocate(sizeof(clear), true);
            gpu.write(projection_flag, std::as_bytes(std::span(&clear, 1)));
        } catch (const GpuResourceUnavailable&) {
            projection_flag = {};
        } catch (const GpuAllocationLimit&) {
            projection_flag = {};
        } catch (const std::bad_alloc&) {
            projection_flag = {};
        }
    }
    const auto record_stage = [&](const GpuBuffer& flag) {
        const auto project = [&](const Tensor& weights, const GpuBuffer& input, const GpuBuffer& output) {
            if (!workspace.empty() && gpu.try_run_cpu_codec_projection(weights, input, output, frames, workspace)) return;
            if (gpu.try_record_coop_project(weights, input, output, frames)) return;
            if (!flag || !gpu.try_record_codec_paired_projection(weights, input, output, frames, flag)) {
                gpu.record_project(weights, input, output, frames);
            }
        };
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto& layer = layers[i];
            apply_norm(affine[i][0]);
            project(*layer.qkv, projected, intermediate);
            dispatch(gpu, "codec_rope.comp", std::array{intermediate, rotations}, std::array{width, 0u},
                     groups(width / 2), frames);
            dispatch(gpu, "audio_attention.comp", std::array{intermediate, attention},
                     std::array{frames, width, heads, context}, heads, frames);
            dispatch(gpu, "codec_rope.comp", std::array{attention, rotations}, std::array{width, 1u},
                     groups(width / 2), frames);
            project(*layer.out, attention, projected);
            add_residual(affine[i][0], residual);
            apply_norm(affine[i][1]);
            project(*layer.up, projected, intermediate);
            dispatch(gpu, "codec_gelu.comp", std::array{intermediate, gelu_table}, std::array{inner, frames},
                     groups(inner), frames);
            project(*layer.down, intermediate, projected);
            add_residual(affine[i][1], i + 1 == count ? result : residual);
        }
        gpu.submit();
    };
    const auto submit_stage = [&](const GpuBuffer& flag) {
        try {
            record_stage(flag);
        } catch (...) {
            gpu.cancel();
            throw;
        }
    };
    // The optional sticky flag is read after the stage fence and before
    // copying a result into the caller's state.
    gpu.begin();
    submit_stage(projection_flag);
    if (projection_flag) {
        std::uint32_t exceptional = 0;
        gpu.read(projection_flag, std::as_writable_bytes(std::span(&exceptional, 1)));
        if (exceptional) {
            // Restore the only live input to the stage. Each scratch buffer's
            // producer overwrites its full consumed range before it is read.
            gpu.begin_with_storage_write(residual, std::as_bytes(state));
            submit_stage({});
        }
    }
    gpu.read(result, std::as_writable_bytes(state));
    return true;
}

}  // namespace moss
