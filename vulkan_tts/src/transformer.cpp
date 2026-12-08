#include "transformer.hpp"

#include "assets.hpp"
#include "cpu_ops.hpp"
#include "gpu.hpp"
#include "half_bulk.hpp"
#include "prompt_padding.hpp"
#include "sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE__)
#include <xmmintrin.h>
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
constexpr std::uint32_t query_size = query_heads * head_size;
constexpr std::uint32_t kv_size = kv_heads * head_size;
constexpr std::uint32_t codebook_count = 32;
constexpr std::uint32_t pad_code = 1024;
constexpr std::uint32_t audio_start = 151652;
constexpr std::uint32_t audio_end = 151653;
constexpr std::uint32_t max_context = 40960;
constexpr std::uint32_t prefill_batch = 32;
constexpr std::size_t maximum_prefill_batch = 256;
constexpr std::size_t layer_order_min_positions = 768;
constexpr std::size_t layer_order_max_positions = (32u * 1024u * 1024u) / (hidden_size * sizeof(float));
constexpr std::size_t shared_layer_max_positions = (128u * 1024u * 1024u) / (hidden_size * sizeof(float));
constexpr std::size_t prewarm_min_prompt = 512;
constexpr std::uint32_t channel_dispatch_capacity = 96;
constexpr std::uint32_t channel_descriptor_capacity = 576;
constexpr std::size_t local_reuse_reserve = 64u * 1024u * 1024u;
constexpr std::size_t audio_feedback_limit = 128u * 1024u * 1024u;
constexpr auto full_audio_sampler = "tts_sample_audio_full.comp";
constexpr float epsilon = 1e-6f;

float half(float x) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    const auto abs = bits & 0x7fffffffU;
    if (abs >= 0x477ff000U) {
        return abs > 0x7f800000U ? x : std::copysign(std::numeric_limits<float>::infinity(), x);
    }
    if (abs >= 0x38800000U) {
        const auto rounded = (bits + 0xfffU + ((bits >> 13) & 1U)) & ~0x1fffU;
        return std::bit_cast<float>(rounded);
    }
    // Binary16 subnormals all lie on the same 2^-24 grid.
    const float scaled = std::abs(x) * 16777216.0f;
    auto nearest = static_cast<std::uint32_t>(scaled);
    const float fraction = scaled - static_cast<float>(nearest);
    if (fraction > 0.5f || (fraction == 0.5f && (nearest & 1U))) {
        ++nearest;
    }
    return std::copysign(static_cast<float>(nearest) * 0x1p-24f, x);
}

void round_half(std::span<float> values) {
    round_to_fp16(values);
}

float silu(float value) {
    return value / (1.0f + std::exp(-value));
}

void add(std::span<float> x, std::span<const float> y) {
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] += y[i];
    }
    round_half(x);
}

Vec values(const Tensor& tensor, std::uint32_t row = 0) {
    if (tensor.shape.empty() || tensor.shape.size() > 2 ||
        (tensor.shape.size() == 2 && row >= tensor.shape[0])) {
        throw std::runtime_error("Invalid transformer vector or embedding row");
    }
    const std::size_t width = tensor.shape.back();
    const std::size_t offset = row * width;
    Vec result(width);
    switch (tensor.dtype) {
    case DType::F16: {
        decode_fp16(tensor.data.subspan(offset * sizeof(std::uint16_t), width * sizeof(std::uint16_t)), result);
        break;
    }
    case DType::F32:
        std::memcpy(result.data(), tensor.data.data() + offset * sizeof(float), width * sizeof(float));
        break;
    case DType::I8: {
        const float scale = tensor.scales[row];
        if (std::isfinite(scale)) {
            for (std::size_t i = 0; i < width; ++i) {
                result[i] = scale * std::bit_cast<std::int8_t>(tensor.data[offset + i]);
            }
            round_half(result);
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

struct Dense {
    Weights weights;
    Vec bias;

    Dense(const TensorStore& store, const std::string& name)
        : weights(&store.at(name + ".weight")),
          bias(store.contains(name + ".bias") ? values(store.at(name + ".bias")) : Vec{}) {}

    Vec run(Gpu& gpu, std::span<const float> x, std::uint32_t batch = 1) const {
        auto y = gpu.project(*weights, x, batch);
        if (bias.empty()) {
            round_half(y);
        } else {
            for (std::uint32_t i = 0; i < batch; ++i) {
                for (std::size_t j = 0; j < bias.size(); ++j) {
                    float& value = y[i * bias.size() + j];
                    value = half(value + bias[j]);
                }
            }
        }
        return y;
    }

    Vec run_cpu(std::span<const float> x) const {
        const std::size_t rows = weights->shape.at(0);
        const std::size_t cols = weights->shape.at(1);
        if (x.size() != cols) {
            throw std::invalid_argument("Invalid CPU dense projection input size");
        }
        Vec y(rows);
        cpu::gemv(cpu::shared_pool(), *weights, x.data(), y.data(), nullptr, false, false);
        if (bias.empty()) {
            round_half(y);
        } else {
            for (std::size_t j = 0; j < bias.size(); ++j) {
                y[j] = half(y[j] + bias[j]);
            }
        }
        return y;
    }
};

struct Mlp {
    Dense gate;
    Dense up;
    Dense down;

    Mlp(const TensorStore& store, const std::string& name)
        : gate(store, name + ".gate_proj"), up(store, name + ".up_proj"),
          down(store, name + ".down_proj") {}


};

struct Rotary {
    std::array<float, head_size / 2> cos;
    std::array<float, head_size / 2> sin;
};

void fill_rotations(std::span<std::byte> destination, std::size_t first) {
    static const std::array<float, head_size / 2> frequency = [] {
        std::array<float, head_size / 2> f{};
        for (std::size_t i = 0; i < f.size(); ++i) {
            f[i] = std::pow(1000000.0f, -2.0f * static_cast<float>(i) / head_size);
        }
        return f;
    }();
    constexpr std::size_t cache_cap = 4096;
    static std::mutex cache_mutex;
    static std::vector<Rotary> cache;

    const std::size_t count = destination.size() / sizeof(Rotary);
    const std::size_t end = first + count;
    const std::size_t cached_end = std::min(end, cache_cap);
    std::size_t copied = 0;
    if (first < cached_end) {
        std::lock_guard lock(cache_mutex);
        if (cache.size() < cached_end) {
            const std::size_t old = cache.size();
            cache.resize(cached_end);
            for (std::size_t pos = old; pos < cached_end; ++pos) {
                for (std::size_t i = 0; i < frequency.size(); ++i) {
                    const float angle = static_cast<float>(pos) * frequency[i];
                    cache[pos].cos[i] = half(std::cos(angle));
                    cache[pos].sin[i] = half(std::sin(angle));
                }
            }
        }
        copied = cached_end - first;
        std::memcpy(destination.data(), cache.data() + first, copied * sizeof(Rotary));
    }
    for (std::size_t row = copied; row < count; ++row) {
        Rotary rotation;
        for (std::size_t i = 0; i < frequency.size(); ++i) {
            const float angle = static_cast<float>(first + row) * frequency[i];
            rotation.cos[i] = half(std::cos(angle));
            rotation.sin[i] = half(std::sin(angle));
        }
        std::memcpy(destination.data() + row * sizeof(Rotary), &rotation, sizeof(rotation));
    }
}

template <std::size_t N, std::size_t P>
void dispatch(Gpu& gpu, std::string_view shader, const std::array<GpuBuffer, N>& buffers,
              const std::array<std::uint32_t, P>& push, std::uint32_t x, std::uint32_t y = 1) {
    gpu.dispatch(shader, buffers, std::as_bytes(std::span(push)), x, y);
}

GpuBuffer upload_floats(Gpu& gpu, std::span<const float> values) {
    return gpu.upload(std::as_bytes(values));
}

GpuBuffer norm_weights(const TensorStore& store, Gpu& gpu, const std::string& name) {
    return upload_floats(gpu, values(store.at(name + ".weight")));
}

void gpu_norm(Gpu& gpu, const GpuBuffer& input, const GpuBuffer& norm, const GpuBuffer& output,
              std::uint32_t width, std::uint32_t rows, bool round_input = false, bool half_variance = false) {
    dispatch(gpu, "tts_norm.comp", std::array{input, norm, output},
             std::array{width, std::uint32_t(round_input), std::uint32_t(half_variance)}, rows);
}

enum class Operation : std::uint32_t { Add, SwiGLU, Condition, Round };

void element(Gpu& gpu, const GpuBuffer& a, const GpuBuffer& b, const GpuBuffer& aux,
             std::uint32_t count, Operation mode, std::uint32_t width = 0) {
    dispatch(gpu, "tts_element.comp", std::array{a, b, aux},
             std::array{count, width, static_cast<std::uint32_t>(mode)}, (count + 127) / 128);
}

struct Scratch {
    GpuBuffer x;
    GpuBuffer y;
    GpuBuffer q;
    GpuBuffer k;
    GpuBuffer v;
    GpuBuffer gate;
    GpuBuffer up;
    GpuBuffer projected;
    GpuBuffer logits;
    std::uint32_t residual_modes = 0;
    bool fused_local_attention;
    std::string_view attention_shader = "tts_attention.comp";

    explicit Scratch(Gpu& gpu, std::uint32_t rows = prefill_batch, std::uint32_t mlp_width = 8960,
                     bool expanded_prefill = false)
        : x(gpu.allocate_mapped_scratch(rows * hidden_size * sizeof(float))),
          y(gpu.allocate(rows * hidden_size * sizeof(float), !expanded_prefill)),
          fused_local_attention(gpu.supports_local_attention()) {
        const auto width = std::max({mlp_width, query_size, kv_size});
        const auto bytes = std::size_t{rows} * width * sizeof(float);
        gate = gpu.allocate(bytes);
        up = gpu.allocate(bytes);
        projected = gpu.allocate(rows * hidden_size * sizeof(float), !expanded_prefill);
        // Cache packing and attention finish reading Q and V before the MLP writes either buffer.
        q = gate;
        v = up;
        if (expanded_prefill) {
            // Global attention consumes packed keys before writing its output.
            static_assert(hidden_size >= kv_size);
            k = projected;
        } else {
            // Fused local attention reads K in the same dispatch that writes projected.
            k = gpu.allocate(rows * kv_size * sizeof(float));
            logits = gpu.allocate((pad_code + 1) * sizeof(float), true);
        }
    }

    // Expanded prompt scratch needs one host-readable row after the last layer.
    // The mapped input can hold that result once its embeddings have been consumed.
    const GpuBuffer& global_output() const { return y.host_visible() ? y : x; }
};

// Keep the original projection kernel for the final group of prompt positions.
std::size_t tiled_prompt_rows(std::size_t remaining) {
    const auto tail = remaining % prefill_batch;
    if (remaining > prefill_batch && tail < Gpu::tiled_projection_min_batch) return remaining - tail;
    return remaining;
}

// A recording belongs to one request and one set of global KV buffers.
struct GlobalReplay {
    GpuRecording commands;
    bool enabled;

    template<class Record>
    bool run(Gpu& gpu, const Scratch& scratch, std::uint32_t start, Record record) {
        if (!enabled) return false;
        if (start + 1 >= Gpu::split_attention_min_visible) {
            commands = {};
            enabled = false;
            return false;
        }
        try {
            if (!commands) {
                gpu.begin_optional_reusable(global_layers * 24 + 1, global_layers * 96 + 3);
                record(true);
                commands = gpu.finish_reusable();
            }
            gpu.write(scratch.x, std::as_bytes(std::span(&start, 1)), hidden_size * sizeof(float));
            gpu.replay(commands);
            return true;
        } catch (const GpuResourceUnavailable&) {
            // A rejected capture or submit has not written any global cache rows.
        } catch (const GpuAllocationLimit&) {
        } catch (const std::bad_alloc&) {
        } catch (...) {
            gpu.cancel();
            throw;
        }
        gpu.cancel();
        commands = {};
        enabled = false;
        return false;
    }
};

struct FixedGlobalReplay {
    GpuRecording commands;
    bool enabled;
    std::uint32_t captured_groups = 0;

    template<class Record>
    bool run(Gpu& gpu, const Scratch& scratch, std::uint32_t start, Record record) {
        try {
            const auto groups = start / 16 + 1;
            if (groups != captured_groups) commands = {};
            if (!commands) {
                if (gpu.device_local_headroom() < local_reuse_reserve) {
                    enabled = false;
                    return false;
                }
                gpu.begin_optional_reusable(global_layers * 24 + 1, global_layers * 112 + 3);
                record(groups * 16);
                commands = gpu.finish_reusable();
                captured_groups = groups;
            }
            gpu.write(scratch.x, std::as_bytes(std::span(&start, 1)), hidden_size * sizeof(float));
            gpu.replay(commands);
            return true;
        } catch (const GpuResourceUnavailable&) {
            // No compute work can have executed on this recoverable path.
        } catch (const GpuAllocationLimit&) {
        } catch (const std::bad_alloc&) {
        } catch (...) {
            gpu.cancel();
            throw;
        }
        gpu.cancel();
        commands = {};
        enabled = false;
        return false;
    }
};

struct KeysValues {
    GpuBuffer keys;
    GpuBuffer values;

    KeysValues(GpuBuffer k, GpuBuffer v) : keys(std::move(k)), values(std::move(v)) {}

    KeysValues(Gpu& gpu, std::size_t capacity)
        : keys(gpu.allocate(capacity * kv_size * sizeof(std::uint16_t))),
          values(gpu.allocate(capacity * kv_size * sizeof(std::uint16_t))) {}
};

struct GlobalHistory {
    enum class InitialLayout { Default, SharedLayerPair, FixedShortTail };
    static constexpr std::size_t row_bytes = kv_size * sizeof(std::uint16_t);
    std::size_t limit;
    std::size_t allocated;
    std::vector<Rotary> rotations;
    GpuBuffer rope;
    std::vector<KeysValues> layers;
    bool shared_layers;

    static GlobalHistory create(Gpu& gpu, std::size_t prompt, std::size_t max_frames, bool share, DType projection_type, const Tensor& text_output) {
        // Only frames with a successor append a global position.
        const auto capacity = prompt + max_frames - 1;
        const auto initial = std::min(capacity, std::max<std::size_t>(96, prompt));
        const auto maximum_bytes = std::uint64_t{capacity} * row_bytes * (2 * global_layers + 1);
        constexpr std::size_t ample_reserve = 256u * 1024u * 1024u;
        if (share && gpu.supports_packed_matrix_tiles()) {
            const auto available = gpu.device_local_headroom();
            const bool full_fits = available >= maximum_bytes + ample_reserve;
            if (prompt <= layer_order_max_positions) {
                if (full_fits) return GlobalHistory(gpu, capacity, capacity, InitialLayout::SharedLayerPair);
            } else {
                // Ordinary prefill may still need the complete text projection after KV allocation.
                const auto text_bytes = std::uint64_t{text_output.data.size()} + text_output.scales.size_bytes();
                const bool pressure = available < maximum_bytes + ample_reserve + text_bytes;
                // One-frame prefill retains one physical KV pair and one FP32 activation per row.
                const auto working_bytes = std::uint64_t{capacity} *
                    (2 * row_bytes + sizeof(Rotary) + hidden_size * sizeof(float));
                if ((projection_type == DType::I8 || pressure) && available >= working_bytes + ample_reserve) {
                    return GlobalHistory(gpu, capacity, capacity, InitialLayout::SharedLayerPair);
                }
            }
        }
        if (capacity < 512 || initial == capacity) return GlobalHistory(gpu, capacity, capacity);

        constexpr std::size_t reserve = 64u * 1024u * 1024u;
        const auto available = gpu.device_local_headroom();
        // With ample headroom, a short tail can fit from the start. This avoids copying all
        // 28 layers after the first frame. A one-frame cap never needs that next position.
        const auto tail = capacity - initial;
        const bool short_tail = tail && tail < 64 && gpu.supports_packed_matrix_tiles() &&
                                available >= maximum_bytes + ample_reserve;
        if (short_tail || available < maximum_bytes + reserve) {
            // Near the heap limit the eager layout avoids a transient extra buffer during growth.
            try {
                return GlobalHistory(gpu, capacity, capacity, short_tail ? InitialLayout::FixedShortTail : InitialLayout::Default);
            } catch (const GpuOutOfMemory&) {
            } catch (const GpuAllocationLimit&) {
                if (!short_tail) throw;
            } catch (const std::bad_alloc&) {
            }
        }
        return GlobalHistory(gpu, initial, capacity);
    }

    GlobalHistory(Gpu& gpu, std::size_t initial, std::size_t capacity, InitialLayout layout = InitialLayout::Default)
        : limit(capacity), allocated(initial), shared_layers(layout == InitialLayout::SharedLayerPair) {
        upload_rotations(gpu, allocated);
        layers.reserve(global_layers);
        if (shared_layers) {
            layers.emplace_back(gpu, allocated);
            layers.resize(global_layers, layers.front());
            return;
        }
        // All layers of a fixed-size cache are released together. Keep each
        // memory block bounded and finish with individual buffers if needed.
        const bool group = layout == InitialLayout::FixedShortTail ||
            (initial == capacity && capacity < 512 && gpu.supports_packed_matrix_tiles() &&
             gpu.device_local_headroom() >= (320u << 20));
        if (group) {
            const auto bytes = allocated * row_bytes;
            const auto layers_per_block = Gpu::maximum_storage_group_bytes / (2 * bytes);
            while (layers_per_block && layers.size() < global_layers) {
                const auto count = std::min(layers_per_block, global_layers - layers.size());
                auto grouped = gpu.try_allocate_storage_group(bytes, 2 * count);
                if (grouped.empty()) break;
                for (std::size_t i = 0; i < count; ++i) {
                    layers.emplace_back(std::move(grouped[2 * i]), std::move(grouped[2 * i + 1]));
                }
            }
        }
        allocate_remaining_layers(gpu);
    }

    void upload_rotations(Gpu& gpu, std::size_t count) {
        static_assert(sizeof(Rotary) == head_size * sizeof(float));
        static_assert(max_context * sizeof(Rotary) <= Gpu::storage_write_capacity);
        const auto first = rotations.size();
        if (count == limit) {
            // The final layout will never grow. Write its suffix directly into
            // Vulkan storage and retain the old prefix only until upload succeeds.
            rope = gpu.upload_generated(count * sizeof(Rotary), [&](std::span<std::byte> target) {
                const auto prefix = first * sizeof(Rotary);
                if (prefix) std::memcpy(target.data(), rotations.data(), prefix);
                fill_rotations(target.subspan(prefix), first);
            });
            std::vector<Rotary>{}.swap(rotations);
            return;
        }
        rotations.resize(count);
        fill_rotations(std::as_writable_bytes(std::span(rotations).subspan(first)), first);
        rope = gpu.upload(std::as_bytes(std::span(rotations)));
    }

    void allocate_remaining_layers(Gpu& gpu) {
        // Drop aliases of the first pair when restoring full storage after prefill.
        if (shared_layers) layers.erase(layers.begin() + 1, layers.end());
        while (layers.size() < global_layers) layers.emplace_back(gpu, allocated);
        shared_layers = false;
    }

    void ensure_position(Gpu& gpu, std::size_t position) {
        if (position < allocated) return;
        const auto next = std::min(limit, std::max(position + 1, 2 * allocated));
        // Migrate one buffer at a time so the transient allocation is bounded.
        for (auto& layer : layers) {
            layer.keys = gpu.grow_storage(layer.keys, allocated * row_bytes, next * row_bytes);
            layer.values = gpu.grow_storage(layer.values, allocated * row_bytes, next * row_bytes);
        }
        upload_rotations(gpu, next);
        allocated = next;
    }
};

void prefill_projects(Gpu& gpu, std::span<const ProjectionTarget> targets, const GpuBuffer& input, std::uint32_t batch) {
    if (batch > 1 && gpu.try_run_cpu_prefill(targets, input, batch)) return;
    if (batch >= 8 && gpu.supports_coop_mat_f16()) {
        for (const auto& t : targets) {
            if (!gpu.try_record_coop_project(t.weights, input, t.output, batch)) {
                gpu.record_project(t.weights, input, t.output, batch);
            }
        }
        return;
    }
    if (targets.size() == 1) gpu.record_project(targets[0].weights, input, targets[0].output, batch);
    else gpu.record_independent_projects(targets, input, batch);
}

struct Block {
    Dense query;
    Dense key;
    Dense value;
    Dense attention_out;
    Mlp mlp;
    GpuBuffer input_norm;
    GpuBuffer attention_norm;
    GpuBuffer query_norm;
    GpuBuffer key_norm;
    std::uint32_t hidden;

    Block(const TensorStore& store, Gpu& gpu, const std::string& n)
        : query(store, n + ".self_attn.q_proj"), key(store, n + ".self_attn.k_proj"),
          value(store, n + ".self_attn.v_proj"), attention_out(store, n + ".self_attn.o_proj"),
          mlp(store, n + ".mlp"), input_norm(norm_weights(store, gpu, n + ".input_layernorm")),
          attention_norm(norm_weights(store, gpu, n + ".post_attention_layernorm")),
          query_norm(norm_weights(store, gpu, n + ".self_attn.q_norm")),
          key_norm(norm_weights(store, gpu, n + ".self_attn.k_norm")),
          hidden(query.weights->shape.at(1)) {}

    void visit_projections(const auto& visit) const {
        for (const auto* dense : {&query, &key, &value, &attention_out, &mlp.gate, &mlp.up, &mlp.down}) {
            visit(*dense->weights);
        }
    }

    bool has_fused_cache_shape() const {
        return query.weights->shape[0] == query_size && key.weights->shape[0] == kv_size &&
               value.weights->shape[0] == kv_size && query_norm.size() == head_size * sizeof(float) &&
               key_norm.size() == head_size * sizeof(float);
    }

    void record(Gpu& gpu, const Scratch& s, std::uint32_t batch, const KeysValues& cache,
                std::uint32_t start, const GpuBuffer& rope, bool use_rope, bool cache_only = false,
                bool recorded_position = false, std::uint32_t fixed_attention_limit = 0,
                bool qkv_already_done = false, const GpuBuffer* hidden_override = nullptr,
                const GpuBuffer* temp_override = nullptr) const {
        const auto& hx = hidden_override ? *hidden_override : s.x;
        const auto& hy = temp_override ? *temp_override : s.y;
        if (!qkv_already_done) {
            if (batch != 1 || !gpu.try_record_norm_qkv(hx, input_norm, *query.weights, *key.weights, *value.weights, s.q, s.k, s.v)) {
                gpu_norm(gpu, hx, input_norm, hy, hidden, batch);
                prefill_projects(gpu, std::array{ProjectionTarget{*query.weights, s.q},
                                                            ProjectionTarget{*key.weights, s.k},
                                                            ProjectionTarget{*value.weights, s.v}}, hy, batch);
            }
        }
        const bool local_attended = s.fused_local_attention && batch == 1 && !use_rope && !cache_only &&
                                    !recorded_position && has_fused_cache_shape() &&
            gpu.try_record_local_attention(std::array{s.q, s.k, s.v, query_norm, key_norm, cache.keys, cache.values, s.projected}, start);
        if (!local_attended) {
            if (recorded_position) {
                dispatch(gpu, "tts_norm_cache_position.comp",
                         std::array{s.q, s.k, s.v, query_norm, key_norm, cache.keys, cache.values, rope, s.x},
                         std::array{0u, 1u}, query_heads + kv_heads);
            } else if (gpu.is_cpu() && has_fused_cache_shape() &&
                       gpu.try_record_cpu_norm_cache(std::array{s.q, s.k, s.v, query_norm, key_norm, cache.keys, cache.values, rope},
                                                     batch, start, use_rope)) {
                // Query normalization and the packed KV cache share one dispatch.
            } else if (gpu.supports_attention_cache_fusion() && has_fused_cache_shape()) {
                dispatch(gpu, "tts_norm_cache.comp",
                         std::array{s.q, s.k, s.v, query_norm, key_norm, cache.keys, cache.values, rope},
                         std::array{start, std::uint32_t(use_rope)}, query_heads + kv_heads, batch);
            } else {
                gpu_norm(gpu, s.q, query_norm, s.q, head_size, batch * query_heads, true);
                gpu_norm(gpu, s.k, key_norm, s.k, head_size, batch * kv_heads, true);
                dispatch(gpu, "tts_cache.comp", std::array{s.q, s.k, s.v, cache.keys, cache.values, rope},
                         std::array{batch, start, std::uint32_t(use_rope)}, use_rope ? 8 : 2, batch);
            }
            if (cache_only) return;
            // The MLP may reuse the up-projection scratch once attention has consumed the scores.
            if (fixed_attention_limit) {
                const auto capacity = static_cast<std::uint32_t>(cache.keys.size() / GlobalHistory::row_bytes);
                const auto visible = std::min(capacity, fixed_attention_limit);
                if (!gpu.try_record_split_attention(s.q, cache.keys, cache.values, s.up, s.projected, visible, &s.x)) {
                    throw GpuResourceUnavailable("Split attention cannot be recorded for fixed-grid replay");
                }
            } else if (recorded_position) {
                dispatch(gpu, "tts_attention_position.comp", std::array{s.q, cache.keys, cache.values, s.projected, s.x},
                         std::array{0u}, query_heads);
            } else if (use_rope && (batch > 1 || start >= Gpu::cpu_attention_min_visible - 1) && gpu.is_cpu() &&
                       gpu.try_record_cpu_attention(s.q, cache.keys, cache.values, s.projected, start, batch)) {
                // Use subgroup attention during software prefill and long-context decoding.
            } else if (!use_rope || batch != 1 ||
                !gpu.try_record_split_attention(s.q, cache.keys, cache.values, s.up, s.projected, start + 1)) {
                dispatch(gpu, s.attention_shader, std::array{s.q, cache.keys, cache.values, s.projected},
                         std::array{start}, query_heads, batch);
            }
        }
        const bool residual_epilogue = batch == 1 && s.residual_modes;
        if (!residual_epilogue || !gpu.try_record_linear_residual(*attention_out.weights, s.projected, hx, s.residual_modes)) {
            prefill_projects(gpu, std::array{ProjectionTarget{*attention_out.weights, hy}}, s.projected, batch);
            element(gpu, hx, hy, s.q, hidden * batch, Operation::Add);
        }
        if (batch != 1 || !gpu.try_record_norm_gated(*mlp.gate.weights, *mlp.up.weights, hx, attention_norm, s.gate)) {
            gpu_norm(gpu, hx, attention_norm, hy, hidden, batch);
            record_mlp_activation(gpu, mlp, s, hy, batch);
        }
        if (!residual_epilogue || !gpu.try_record_linear_residual(*mlp.down.weights, s.gate, hx, s.residual_modes)) {
            prefill_projects(gpu, std::array{ProjectionTarget{*mlp.down.weights, s.projected}}, s.gate, batch);
            element(gpu, hx, s.projected, s.q, hidden * batch, Operation::Add);
        }
    }

    static void record_mlp_activation(Gpu& gpu, const Mlp& mlp, const Scratch& s, const GpuBuffer& input,
                                      std::uint32_t batch) {
        if (batch != 1 || !gpu.try_record_gated_projection(*mlp.gate.weights, *mlp.up.weights, input, s.gate)) {
            prefill_projects(gpu, std::array{ProjectionTarget{*mlp.gate.weights, s.gate},
                                                        ProjectionTarget{*mlp.up.weights, s.up}}, input, batch);
            element(gpu, s.gate, s.up, input, mlp.gate.weights->shape[0] * batch, Operation::SwiGLU);
        }
    }

    static void record_mlp(Gpu& gpu, const Mlp& mlp, const Scratch& s, const GpuBuffer& input,
                           const GpuBuffer& output, std::uint32_t batch) {
        record_mlp_activation(gpu, mlp, s, input, batch);
        prefill_projects(gpu, std::array{ProjectionTarget{*mlp.down.weights, output}}, s.gate, batch);
    }
};

struct AdaptiveNorm {
    Dense modulation;
    GpuBuffer norm;

    AdaptiveNorm(const TensorStore& store, Gpu& gpu, const std::string& name)
        : modulation(store, name + ".modulation"), norm(norm_weights(store, gpu, name + ".norm")) {}

    void record(Gpu& gpu, const Scratch& s, const GpuBuffer& coeffs, std::uint32_t batch) const {
        if (!gpu.try_record_adaln(s.x, norm, coeffs, hidden_size, batch)) {
            gpu_norm(gpu, s.x, norm, s.y, hidden_size, batch, false, true);
            element(gpu, s.x, s.y, coeffs, hidden_size * batch, Operation::Condition, hidden_size);
        }
    }
};

struct EmotionConditioner {
    Weights emotions;
    Weights energy_bins;
    Weights interactions;
    Dense gate_in;
    Dense gate_out;
    Dense proj_in;
    Dense proj_out;

    explicit EmotionConditioner(const TensorStore& store)
        : EmotionConditioner(store, "model.emotion_conditioner") {}

    Vec make(std::uint32_t id, float energy) const {
        energy = half(energy);
        const auto bin = std::min(2U, static_cast<std::uint32_t>(half(energy * 3.0f)));
        auto gate = gate_in.run_cpu(std::span<const float>(&energy, 1));
        for (float& v : gate) {
            v = half(silu(v));
        }
        gate = gate_out.run_cpu(gate);
        auto combined = values(*emotions, id);
        for (std::size_t i = 0; i < combined.size(); ++i) {
            const float sigmoid = half(1.0f / (1.0f + std::exp(-gate[i])));
            combined[i] = half(combined[i] * half(1.0f + sigmoid));
        }
        const auto energy_emb = values(*energy_bins, bin);
        const auto interaction = values(*interactions, id * 3 + bin);
        combined.insert(combined.end(), energy_emb.begin(), energy_emb.end());
        combined.insert(combined.end(), interaction.begin(), interaction.end());
        auto mapped = proj_in.run_cpu(combined);
        for (float& v : mapped) {
            v = half(silu(v));
        }
        return proj_out.run_cpu(mapped);
    }

private:
    EmotionConditioner(const TensorStore& store, const std::string& n)
        : emotions(&store.at(n + ".emotion_embedding.weight")),
          energy_bins(&store.at(n + ".energy_bin_embedding.weight")),
          interactions(&store.at(n + ".emotion_energy_embedding.weight")),
          gate_in(store, n + ".energy_gate.0"), gate_out(store, n + ".energy_gate.2"),
          proj_in(store, n + ".proj.0"), proj_out(store, n + ".proj.2") {}
};

// Each workgroup selects the first maximum after the same FP16 rounding used
// by Dense::run. Ordered group winners fit in a small mapped readback buffer.
struct GreedyText {
    struct Winner {
        float score;
        std::uint32_t id;
    };
    static_assert(sizeof(Winner) == 8);
    std::vector<Tensor> slices;
    std::vector<Winner> winners;
    GpuBuffer logits;
    GpuBuffer partials;
    bool finite_only;

    static std::uint32_t groups(std::uint32_t rows) { return rows / 1024u + (rows % 1024u != 0); }

    GreedyText(Gpu& gpu, const Tensor& weights, std::uint32_t slice_rows, bool finite) : finite_only(finite) {
        const auto rows = weights.shape.front();
        const auto row_bytes = weights.data.size() / rows;
        std::size_t group_count = 0;
        for (std::uint32_t row = 0; row < rows;) {
            const auto count = std::min(slice_rows, rows - row);
            const auto scales = weights.scales.empty() ? weights.scales : weights.scales.subspan(row, count);
            slices.push_back({weights.dtype, {count, weights.shape[1]},
                              weights.data.subspan(row * row_bytes, count * row_bytes), scales,
                              weights.read_only_mapping, weights.mapping_owner});
            group_count += groups(count);
            row += count;
        }
        winners.resize(group_count);
        logits = gpu.allocate(std::size_t{slice_rows} * sizeof(float));
        partials = gpu.allocate(group_count * sizeof(Winner), true);
        gpu.upload_batch([&] {
            for (const auto& slice : slices) gpu.prepare_projection(slice);
        });
    }

    void record(Gpu& gpu, const GpuBuffer& input) const {
        std::uint32_t first_row = 0, first_group = 0;
        for (const auto& slice : slices) {
            const auto rows = slice.shape.front();
            gpu.record_project(slice, input, logits);
            dispatch(gpu, finite_only ? "tts_greedy_finite.comp" : "tts_greedy.comp", std::array{logits, partials},
                     std::array{rows, first_row, first_group}, groups(rows));
            first_row += rows;
            first_group += groups(rows);
        }
    }

    std::uint32_t read(Gpu& gpu) {
        gpu.read(partials, std::as_writable_bytes(std::span(winners)));
        auto best = winners.front();
        for (const auto& candidate : winners) {
            if (candidate.score > best.score) best = candidate;
        }
        if (finite_only && best.id == UINT32_MAX) throw std::runtime_error("Transformer produced no valid samples");
        return best.id;
    }
};

struct AudioDraws {
    std::uint32_t top_k;
    float temperature;
    float top_p;
    float repetition_penalty;
    std::array<std::array<std::uint32_t, 2>, codebook_count> values{};
};
static_assert(offsetof(AudioDraws, values) == 16 && sizeof(AudioDraws) == 272);

using AudioSeenBits = std::array<std::array<std::uint32_t, pad_code / 32>, codebook_count>;

struct RepetitionDraws {
    AudioDraws draws;
    AudioSeenBits seen;
};
static_assert(offsetof(RepetitionDraws, seen) == 272 && sizeof(RepetitionDraws) == 4368);

struct AudioVerification {
    GpuBuffer draws;
    GpuBuffer saved_logits;
    Vec host_logits;
};

struct DeviceAudio {
    static constexpr std::uint32_t channels_per_recording = 16;
    GpuBuffer tokens;
    std::vector<GpuRecording> programs;
    std::optional<AudioVerification> verification;

    template<class ReplayFirst>
    void run(Gpu& gpu, const GpuBuffer& input, std::span<const float> feedback,
             std::span<std::uint32_t> output, ReplayFirst&& replay_first) const {
        gpu.write(input, std::as_bytes(feedback));
        replay_first(programs.front());
        for (const auto& program : std::span(programs).subspan(1)) gpu.replay(program);
        gpu.read(tokens, std::as_writable_bytes(output));
    }

    template<class ReplayFirst>
    bool verify(Gpu& gpu, const GpuBuffer& input, std::span<const float> feedback,
                std::span<std::uint32_t> output, const Sampling& options, std::mt19937_64& rng,
                std::span<const std::array<std::uint8_t, pad_code + 1>> seen, const AudioSeenBits* seen_bits,
                ReplayFirst&& replay_first) {
        auto& state = *verification;
        AudioDraws draws{options.top_k, options.temperature, options.top_p, options.repetition_penalty};
        auto preview = rng;
        for (auto& value : std::span(draws.values).first(output.size())) {
            const auto bits = preview() >> 11;
            value = {static_cast<std::uint32_t>(bits), static_cast<std::uint32_t>(bits >> 32)};
        }
        if (seen_bits) {
            const RepetitionDraws inputs{draws, *seen_bits};
            gpu.write(state.draws, std::as_bytes(std::span(&inputs, 1)));
        } else {
            gpu.write(state.draws, std::as_bytes(std::span(&draws, 1)));
        }
        auto checked = rng;
        constexpr std::size_t row_size = pad_code + 1;
        const auto verify_rows = [&](std::size_t first, std::size_t end) {
            for (auto i = first; i < end; ++i) {
                if (output[i] >= pad_code) return false;
                auto row = std::span(state.host_logits).subspan(i * row_size, row_size);
                round_to_fp16(row);
                row[pad_code] = -std::numeric_limits<float>::infinity();
                if (sampling_detail::sample_logits(row, options, checked, seen[i]) != output[i]) return false;
            }
            return true;
        };
        const auto read_rows = [&](std::size_t first, std::size_t end) {
            const auto count = end - first;
            auto logits = std::span(state.host_logits).subspan(first * row_size, count * row_size);
            gpu.read(tokens, std::as_writable_bytes(output.subspan(first, count)), first * sizeof(output[0]));
            gpu.read(state.saved_logits, std::as_writable_bytes(logits), first * row_size * sizeof(float));
        };

        // Each recording writes a consecutive group of channels. Finish all
        // mapped reads for its group before submitting any later writes.
        gpu.write(input, std::as_bytes(feedback));
        replay_first(programs.front());
        std::size_t first = 0;
        std::size_t end = std::min<std::size_t>(channels_per_recording, output.size());
        read_rows(first, end);
        for (std::size_t group = 1; group < programs.size(); ++group) {
            bool matches;
            gpu.replay(programs[group], [&] { matches = verify_rows(first, end); });
            if (!matches) return false;
            first = end;
            end = std::min(first + channels_per_recording, output.size());
            read_rows(first, end);
        }
        if (!verify_rows(first, end)) return false;
        rng = checked;
        return true;
    }
};

struct Head {
    Mlp adapter;
    Dense logits;
    GpuBuffer norm;

    Head(const TensorStore& store, Gpu& gpu, std::uint32_t channel)
        : adapter(store, "local_to_speech_embedding_mlps." + std::to_string(channel)),
          logits(store, "lm_heads." + std::to_string(channel)),
          norm(norm_weights(store, gpu, "layer_norm_before_lm_heads." + std::to_string(channel))) {}

    void visit_projections(const auto& visit, bool audio) const {
        visit(*adapter.gate.weights);
        visit(*adapter.up.weights);
        visit(*adapter.down.weights);
        if (audio) {
            visit(*logits.weights);
        }
    }

    void record(Gpu& gpu, const Scratch& s, bool audio, const GpuBuffer* pre_norm = nullptr) const {
        if (pre_norm && gpu.try_record_norm_gated(*adapter.gate.weights, *adapter.up.weights, s.x, *pre_norm, s.gate)) {
            gpu.record_project(*adapter.down.weights, s.gate, s.projected, 1);
        } else {
            if (pre_norm) gpu_norm(gpu, s.x, *pre_norm, s.y, local_size, 1);
            Block::record_mlp(gpu, adapter, s, s.y, s.projected, 1);
        }
        if (audio) {
            if (!gpu.try_record_norm_linear(*logits.weights, s.projected, norm, s.logits, true, true)) {
                gpu_norm(gpu, s.projected, norm, s.projected, hidden_size, 1, true, true);
                gpu.record_project(*logits.weights, s.projected, s.logits);
            }
        } else {
            gpu_norm(gpu, s.projected, norm, s.projected, hidden_size, 1, true, true);
        }
    }

    Vec read(Gpu& gpu, const Scratch& s, bool audio) const {
        if (!audio) {
            Vec x(hidden_size);
            gpu.read(s.projected, std::as_writable_bytes(std::span(x)));
            return logits.run(gpu, x);
        }
        Vec result(pad_code + 1);
        gpu.read(s.logits, std::as_writable_bytes(std::span(result)));
        round_half(result);
        result[pad_code] = -std::numeric_limits<float>::infinity();
        return result;
    }
};

void validate_sampling(const Sampling& opts) {
    if (!std::isfinite(opts.temperature) || opts.temperature < 0.0f ||
        !std::isfinite(opts.top_p) || opts.top_p <= 0.0f || opts.top_p > 1.0f ||
        !std::isfinite(opts.repetition_penalty) || opts.repetition_penalty <= 0.0f) {
        throw std::invalid_argument("Temperature must be nonnegative, top-p in (0, 1], and repetition penalty positive");
    }
}

std::string indexed(std::string_view prefix, std::uint32_t index) {
    return std::string(prefix) + std::to_string(index);
}

enum class WinnerMode { Host, Greedy, FiniteTopOne, VerifiedSampling, VerifiedFullRanking, VerifiedRepetition };

bool verified_audio(WinnerMode mode) {
    return mode == WinnerMode::VerifiedSampling || mode == WinnerMode::VerifiedFullRanking ||
           mode == WinnerMode::VerifiedRepetition;
}

bool nearest_audio_rounding() {
    if (std::fegetround() != FE_TONEAREST) return false;
#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE__)
    return (_mm_getcsr() & _MM_ROUND_MASK) == _MM_ROUND_NEAREST;
#else
    return true;
#endif
}

WinnerMode winner_mode(const Sampling& sampling, bool can_capture, bool uses_history) {
    if (!can_capture) return WinnerMode::Host;
    if (sampling.temperature == 0.0f) return WinnerMode::Greedy;
    if (sampling.top_k == 1 && (!uses_history || sampling.repetition_penalty == 1.0f)) {
        return WinnerMode::FiniteTopOne;
    }
    return WinnerMode::Host;
}

}  // namespace

struct Gpu::TransformerLocalState {
    struct Graph {
        std::uint32_t codebooks;
        WinnerMode text;
        WinnerMode audio;
        std::uint32_t residual_modes;
        bool operator==(const Graph&) const = default;
    };

    const void* owner;
    Graph graph;
    Scratch scratch;
    std::vector<KeysValues> cache;
    std::vector<GpuRecording> channels;
    std::optional<GreedyText> text;
    std::optional<DeviceAudio> audio;

    TransformerLocalState(Gpu& gpu, const void* transformer, Graph key, std::size_t layers)
        : owner(transformer), graph(key), scratch(gpu), channels(key.codebooks + 1) {
        cache.reserve(layers);
        for (std::size_t i = 0; i < layers; ++i) {
            cache.emplace_back(gpu, key.codebooks + 1);
        }
    }
};

struct Gpu::TransformerAudioEmbeddings {
    struct Entry {
        GpuBuffer data;
        GpuBuffer scales;
    };
    const void* owner = nullptr;
    std::array<Entry, codebook_count> tables;
};

struct Transformer::Impl {
    using LocalState = Gpu::TransformerLocalState;
    using AudioEmbedding = Gpu::TransformerAudioEmbeddings::Entry;

    Gpu& gpu;
    Weights speakers;
    EmotionConditioner emotion;
    Mlp to_local;
    GpuBuffer global_norm;
    GpuBuffer local_norm;
    std::vector<Block> global;
    std::uint32_t global_mlp_width = 0;
    std::uint32_t linear_residual_modes = 0;
    std::vector<Block> local;
    std::vector<AdaptiveNorm> adaptations;
    std::vector<Head> heads;
    std::vector<Weights> embeddings;
    std::array<Vec, codebook_count + 1> pad_embeddings;
    std::uint32_t zero_pad_prefix = 0;

    std::array<AudioEmbedding, codebook_count>& audio_embedding_tables() {
        auto& slot = gpu.retained_audio_embeddings();
        if (!slot || slot->owner != this) {
            slot = std::make_shared<Gpu::TransformerAudioEmbeddings>();
            slot->owner = this;
        }
        return slot->tables;
    }

    struct CachedGroup {
        Vec embedding;
        std::vector<Vec> coeffs;
    };
    static constexpr std::size_t max_style_cache = 32;
    std::unordered_map<std::uint32_t, CachedGroup> speaker_cache;
    std::unordered_map<std::uint64_t, CachedGroup> style_cache;

    const CachedGroup& cached_speaker(std::uint32_t speaker_id) {
        if (const auto it = speaker_cache.find(speaker_id); it != speaker_cache.end()) {
            return it->second;
        }
        CachedGroup group;
        group.embedding = values(*speakers, speaker_id);
        group.coeffs.reserve((adaptations.size() + 1) / 2);
        for (std::size_t i = 0; i < adaptations.size(); i += 2) {
            group.coeffs.push_back(adaptations[i].modulation.run_cpu(group.embedding));
        }
        return speaker_cache.emplace(speaker_id, std::move(group)).first->second;
    }

    const CachedGroup& cached_style(std::uint32_t emotion_id, float energy, std::uint32_t energy_bits) {
        const std::uint64_t key = (std::uint64_t{emotion_id} << 32) | energy_bits;
        if (const auto it = style_cache.find(key); it != style_cache.end()) {
            return it->second;
        }
        CachedGroup group;
        group.embedding = emotion.make(emotion_id, energy);
        group.coeffs.reserve(adaptations.size() / 2);
        for (std::size_t i = 1; i < adaptations.size(); i += 2) {
            group.coeffs.push_back(adaptations[i].modulation.run_cpu(group.embedding));
        }
        if (style_cache.size() >= max_style_cache) {
            style_cache.clear();
        }
        return style_cache.emplace(key, std::move(group)).first->second;
    }

    struct Conditioning {
        std::uint32_t speaker_id;
        std::uint32_t emotion_id;
        std::uint32_t energy_bits;
        Vec speaker;
        Vec style;
        std::vector<GpuBuffer> coefficients;
    };
    std::optional<Conditioning> last_condition;

    const Conditioning& condition_for(const GenerationOptions& opts) {
        const float energy = half(opts.energy);
        const auto energy_bits = std::bit_cast<std::uint32_t>(energy);
        const bool same_speaker = last_condition && last_condition->speaker_id == opts.speaker;
        const bool same_style = last_condition && last_condition->emotion_id == opts.emotion &&
                                last_condition->energy_bits == energy_bits;
        if (same_speaker && same_style) {
            return *last_condition;
        }
        const CachedGroup* spk_group = same_speaker ? nullptr : &cached_speaker(opts.speaker);
        const CachedGroup* sty_group = same_style ? nullptr : &cached_style(opts.emotion, energy, energy_bits);
        Conditioning next{opts.speaker, opts.emotion, energy_bits,
                          same_speaker ? Vec{} : spk_group->embedding,
                          same_style ? Vec{} : sty_group->embedding, {}};
        next.coefficients.reserve(adaptations.size());
        gpu.upload_batch([&] {
            for (std::size_t i = 0; i < adaptations.size(); ++i) {
                const bool speaker_layer = i % 2 == 0;
                if (speaker_layer ? same_speaker : same_style) {
                    next.coefficients.push_back(last_condition->coefficients[i]);
                    continue;
                }
                const auto& vec = speaker_layer ? spk_group->coeffs[i / 2] : sty_group->coeffs[i / 2];
                next.coefficients.push_back(upload_floats(gpu, vec));
            }
        });
        // All replacement coefficients are ready. Move the unchanged host row
        // at commit so a failed projection or upload leaves the old entry valid.
        if (same_speaker) next.speaker.swap(last_condition->speaker);
        if (same_style) next.style.swap(last_condition->style);
        last_condition = std::move(next);
        return *last_condition;
    }

    Impl(const TensorStore& store, Gpu& device)
        : gpu(device), speakers(&store.at("model.speaker_embed.weight")), emotion(store),
          to_local(store, "speech_embedding_to_local_mlp"),
          global_norm(norm_weights(store, gpu, "model.language_model.norm")),
          local_norm(norm_weights(store, gpu, "local_transformer.norm")) {
        if (global_norm.size() != hidden_size * sizeof(float) || local_norm.size() != local_size * sizeof(float) ||
            speakers->shape != std::vector<std::uint32_t>{43, hidden_size}) {
            throw std::runtime_error("Tensor store is incompatible with MOSS-TTS-PNY Gemini epoch 3");
        }
        gpu.upload_batch([&] {
            for (std::uint32_t i = 0; i < global_layers; ++i) {
                global.emplace_back(store, gpu, indexed("model.language_model.layers.", i));
                const auto& mlp = global.back().mlp;
                global_mlp_width = std::max({global_mlp_width, mlp.gate.weights->shape.at(0),
                                              mlp.up.weights->shape.at(0)});
                adaptations.emplace_back(store, gpu, indexed("model.language_model.speaker_adaln.", i));
            }
            for (std::uint32_t i = 0; i < local_layers; ++i) {
                local.emplace_back(store, gpu, indexed("local_transformer.layers.", i));
            }
            for (std::uint32_t i = 0; i <= codebook_count; ++i) {
                heads.emplace_back(store, gpu, i);
                embeddings.push_back(&store.at(indexed("model.embedding_list.", i) + ".weight"));
                if (i > 0) {
                    pad_embeddings[i] = values(*embeddings.back(), pad_code);
                }
            }
        });
        zero_pad_prefix = leading_positive_zero_pads(std::span(pad_embeddings).subspan(1));
        for (const auto* blocks : {&global, &local}) {
            for (const auto& block : *blocks) {
                linear_residual_modes |= gpu.linear_residual_mode(*block.attention_out.weights);
                linear_residual_modes |= gpu.linear_residual_mode(*block.mlp.down.weights);
            }
        }
    }

    ~Impl() {
        auto& retained = gpu.retained_transformer_state();
        if (retained && retained->owner == this) retained.reset();
        auto& audio_emb = gpu.retained_audio_embeddings();
        if (audio_emb && audio_emb->owner == this) audio_emb.reset();
    }

    Vec prompt_embedding(std::uint32_t control, std::uint32_t codebooks, const Vec& speaker, const Vec& style) const {
        auto x = values(*embeddings[0], control);
        for_each_prompt_pad(codebooks, zero_pad_prefix, [&](std::uint32_t i) {
            add(x, pad_embeddings[i + 1]);
        });
        add(x, speaker);
        add(x, style);
        return x;
    }

    void visit_projections(std::uint32_t codebooks, const auto& visit) const {
        for (const auto& block : global) block.visit_projections(visit);
        for (const auto& block : local) block.visit_projections(visit);
        visit(*to_local.gate.weights);
        visit(*to_local.up.weights);
        visit(*to_local.down.weights);
        for (std::uint32_t i = 0; i <= codebooks; ++i) heads[i].visit_projections(visit, i != 0);
    }

    bool supports_audio_feedback(const Tensor& tensor, bool verified_sampling) const {
        if (tensor.shape.size() != 2 || tensor.shape[0] != pad_code + 1 ||
            tensor.shape[1] != hidden_size || tensor.data.size() > gpu.max_storage_bytes()) return false;
        if (!verified_sampling || tensor.dtype == DType::F16) return true;
        return tensor.dtype == DType::I8 && std::ranges::all_of(tensor.scales, [](float scale) {
            return std::isnormal(scale) && scale > 0.0f;
        });
    }

    std::uint32_t cold_feedback_frame_cap() const {
        return embeddings[1]->dtype == DType::I8 ? 16u : 4u;
    }

    std::optional<PipelineRequest> prewarm_full_sampler(std::size_t prompt, const GenerationOptions& options,
                                                        WinnerMode audio) const {
        if (options.codebooks != codebook_count || options.audio.top_k != 0 ||
            audio != WinnerMode::VerifiedFullRanking || options.max_frames <= cold_feedback_frame_cap()) {
            return std::nullopt;
        }
        const auto payload = [](const Tensor& tensor) {
            return std::uint64_t{tensor.data.size()} + tensor.scales.size_bytes();
        };
        std::uint64_t feedback_bytes = 0;
        for (const Tensor* tensor : std::span(embeddings).subspan(1, codebook_count - 1)) {
            if (!supports_audio_feedback(*tensor, true)) return std::nullopt;
            feedback_bytes += payload(*tensor);
        }
        if (feedback_bytes > audio_feedback_limit) return std::nullopt;
        const auto positions = std::uint64_t{prompt} + options.max_frames - 1;
        const auto cache_bytes = positions * (2 * global_layers * GlobalHistory::row_bytes + sizeof(Rotary));
        const auto verification_bytes = codebook_count * (pad_code + 1) * sizeof(float);
        const std::uint64_t later_projections = payload(*heads.front().logits.weights);
        // Ordinary upload prewarm already reserves the verified graph's 128 MiB safety margin.
        const auto additional = feedback_bytes + verification_bytes + later_projections + cache_bytes + local_reuse_reserve;
        if (additional > std::numeric_limits<std::size_t>::max()) return std::nullopt;
        return PipelineRequest{full_audio_sampler, 7, 3 * sizeof(std::uint32_t), static_cast<std::size_t>(additional)};
    }

    void prepare(std::size_t prompt, const GenerationOptions& options, WinnerMode audio) const {
        const auto codebooks = options.codebooks;
        const auto stage = [&] {
            gpu.upload_batch([&] {
                visit_projections(codebooks, [&](const Tensor& tensor) { gpu.prepare_projection(tensor); });
            });
        };
        const bool short_prompt = prompt < prewarm_min_prompt;
        const auto uses_local_attention = [&] {
            const bool reduced_prompt = short_prompt && codebooks == 7;
            return (codebooks == codebook_count || reduced_prompt) && options.max_frames > 4 &&
                   gpu.supports_local_attention() &&
                   std::ranges::all_of(local, &Block::has_fused_cache_shape);
        };
        const bool prewarm_local = short_prompt && uses_local_attention();
        if ((short_prompt && !prewarm_local) || !gpu.can_prewarm_pipelines()) {
            stage();
            return;
        }

        const auto stage_with_shaders = [&](std::span<const PipelineRequest> shaders) {
            std::vector<const Tensor*> weights;
            try {
                weights.reserve((global.size() + local.size()) * 7 + 6 + codebooks * 4);
                visit_projections(codebooks, [&](const Tensor& tensor) { weights.push_back(&tensor); });
            } catch (const std::bad_alloc&) {
                stage();
                return;
            }
            gpu.prepare_projections(weights, shaders);
        };
        constexpr auto word = sizeof(std::uint32_t);
        const auto width = std::min(maximum_prefill_batch, tiled_prompt_rows(prompt));
        const auto sampler = prewarm_local && width < 128 ? prewarm_full_sampler(prompt, options, audio)
                                                          : std::nullopt;
        if (prewarm_local) {
            const std::array local_shader{PipelineRequest{"tts_local_norm_attention.comp", 8, word}};
            bool already_compiled = false;
            try {
                already_compiled = gpu.prepare_cached_pipelines(local_shader);
            } catch (const GpuResourceUnavailable&) {
            } catch (const GpuAllocationLimit&) {
            } catch (const std::bad_alloc&) {
            }
            if (already_compiled) {
                if (sampler) stage_with_shaders(std::span(&*sampler, 1));
                else stage();
                return;
            }
        }

        const auto& first = global.front();
        const bool fused_cache = gpu.supports_attention_cache_fusion() && first.has_fused_cache_shape();
        std::array<PipelineRequest, 8> requests{
            PipelineRequest{"tts_norm.comp", 3, 3 * word},
            PipelineRequest{"tts_element.comp", 3, 3 * word},
            PipelineRequest{short_prompt ? "tts_attention.comp" : "tts_attention_prefill_nvidia.comp", 4, word},
            fused_cache ? PipelineRequest{"tts_norm_cache.comp", 8, 2 * word}
                        : PipelineRequest{"tts_cache.comp", 6, 3 * word}};
        std::size_t count = 4;

        const auto& query = *first.query.weights;
        if ((query.dtype == DType::F16 || query.dtype == DType::I8) &&
            query.shape[0] % 32 == 0 && query.shape[1] % 32 == 0) {
            for (std::size_t remaining = prompt; remaining > 0;) {
                const auto batch = std::min(width, tiled_prompt_rows(remaining));
                // The smaller kernel will be used for this tail or for 32-row fallback batches.
                if (batch >= Gpu::tiled_projection_min_batch && batch < 128) {
                    requests[count++] = {query.dtype == DType::F16 ? "matmul_nvidia_f16.comp"
                                                                    : "matmul_nvidia_i8.comp", 4, 4 * word};
                    break;
                }
                remaining -= batch;
            }
        }

        const auto& local_query = *local.front().query.weights;
        const auto columns = local_query.shape[1];
        if (local_query.dtype == DType::F16 && columns % 256 == 0) {
            requests[count++] = {"linear_nvidia_f16.comp", 4, 4 * word};
        } else if (local_query.dtype == DType::I8 && columns % 128 == 0) {
            requests[count++] = {columns % 512 == 0 ? "linear_nvidia_i8.comp" : "linear_nvidia_i8_tail.comp",
                                 4, 4 * word};
        }

        // Compile the first large matrix and the local attention pipeline while copying weights.
        const auto first_matrix = gpu.prefill_projection_shader(query, static_cast<std::uint32_t>(width));
        const auto requested = std::span(requests).first(count);
        if (!first_matrix.empty() && (!sampler ||
            std::ranges::find(requested, first_matrix, &PipelineRequest::shader) == requested.end())) {
            requests[count++] = {first_matrix, 4, 4 * word};
        }
        if (uses_local_attention()) requests[count++] = {"tts_local_norm_attention.comp", 8, word};
        if (sampler && count < requests.size()) requests[count++] = *sampler;
        stage_with_shaders(std::span(requests).first(count));
    }

    void record_global_layer(std::size_t layer, const Scratch& s, std::uint32_t batch, const KeysValues& cache,
                             const GpuBuffer& condition, const GpuBuffer& rope, std::uint32_t start,
                             bool cache_only, bool recorded_position = false, std::uint32_t fixed_attention_limit = 0) const {
        adaptations[layer].record(gpu, s, condition, batch);
        global[layer].record(gpu, s, batch, cache, start, rope, true, cache_only, recorded_position, fixed_attention_limit);
    }

    void record_global_forward(const Scratch& s, std::uint32_t batch, std::span<const KeysValues> cache,
                               std::span<const GpuBuffer> condition, const GpuBuffer& rope, std::uint32_t start,
                               bool cache_only, bool recorded_position, std::uint32_t fixed_attention_limit = 0) const {
        const GpuBuffer* cur = &s.x;
        const GpuBuffer* alt = &s.y;
        for (std::size_t i = 0; i < global.size(); ++i) {
            const bool last_cache_only = cache_only && i + 1 == global.size();
            if (batch == 1 && s.residual_modes &&
                gpu.try_record_adaln_norm_qkv(*cur, adaptations[i].norm, condition[i], global[i].input_norm,
                                              *global[i].query.weights, *global[i].key.weights, *global[i].value.weights,
                                              *alt, s.q, s.k, s.v)) {
                std::swap(cur, alt);
                global[i].record(gpu, s, 1, cache[i], start, rope, true, last_cache_only,
                                 recorded_position, fixed_attention_limit, true, cur, alt);
            } else {
                if (cur != &s.x) {
                    if (!gpu.try_record_adaln(*cur, adaptations[i].norm, condition[i], hidden_size, batch)) {
                        gpu_norm(gpu, *cur, adaptations[i].norm, *alt, hidden_size, batch, false, true);
                        element(gpu, *cur, *alt, condition[i], hidden_size * batch, Operation::Condition, hidden_size);
                    }
                    global[i].record(gpu, s, batch, cache[i], start, rope, true, last_cache_only,
                                     recorded_position, fixed_attention_limit, false, cur, alt);
                } else {
                    record_global_layer(i, s, batch, cache[i], condition[i], rope, start,
                                        last_cache_only, recorded_position, fixed_attention_limit);
                }
            }
        }
        if (!cache_only) {
            const auto& out = s.global_output();
            gpu_norm(gpu, *cur, global_norm, out, hidden_size, batch);
        }
    }

    Vec global_forward(std::span<const float> x, const Scratch& s, std::span<const KeysValues> cache,
                       std::span<const GpuBuffer> condition, const GpuBuffer& rope, std::uint32_t start,
                       bool cache_only = false, GlobalReplay* replay = nullptr,
                       GpuRecording* prepared = nullptr, FixedGlobalReplay* fixed_replay = nullptr) const {
        const auto batch = static_cast<std::uint32_t>(x.size() / hidden_size);
        gpu.write(s.x, std::as_bytes(x));
        const auto record = [&](bool recorded_position) {
            record_global_forward(s, batch, cache, condition, rope, start, cache_only, recorded_position);
        };
        if (prepared) {
            try {
                gpu.replay(*prepared);
            } catch (const GpuResourceUnavailable&) {
                // The reusable submit was rejected before it could write cache rows.
                // A wait error after submission has a different exception type.
                *prepared = {};
                prepared = nullptr;
            }
        }
        const auto record_fixed = [&](std::uint32_t fixed_attention_limit) {
            record_global_forward(s, batch, cache, condition, rope, start, cache_only, true, fixed_attention_limit);
        };
        const bool fixed_submitted = fixed_replay && fixed_replay->run(gpu, s, start, record_fixed);
        if (!prepared && !fixed_submitted && (!replay || !replay->run(gpu, s, start, record))) {
            gpu.begin();
            try {
                record(false);
                gpu.submit();
            } catch (...) {
                gpu.cancel();
                throw;
            }
        }
        if (cache_only) return {};
        Vec result(hidden_size);
        gpu.read(s.global_output(), std::as_writable_bytes(std::span(result)), (batch - 1) * hidden_size * sizeof(float));
        return result;
    }

    std::optional<Vec> prefill_layer_order(std::span<const std::uint32_t> prompt, std::uint32_t codebooks,
                                           const Conditioning& setup, const GlobalHistory& history,
                                           const Scratch& scratch, const Scratch& base_scratch, Vec& embeddings) const {
        constexpr std::size_t row_bytes = hidden_size * sizeof(float);
        constexpr auto tile_width = maximum_prefill_batch;
        const auto limit = history.shared_layers ? shared_layer_max_positions : layer_order_max_positions;
        if (prompt.size() < layer_order_min_positions || prompt.size() > limit ||
            history.allocated < prompt.size() ||
            gpu.device_local_headroom() < local_reuse_reserve + prompt.size() * row_bytes) {
            return std::nullopt;
        }
        bool int8 = true;
        bool fp16 = history.shared_layers;
        for (const auto& block : global) {
            block.visit_projections([&](const Tensor& weight) {
                int8 &= weight.dtype == DType::I8;
                fp16 &= weight.dtype == DType::F16;
            });
        }
        if (!int8 && !fp16) return std::nullopt;

        struct Tile {
            std::uint32_t first;
            std::uint32_t count;
            GpuBuffer activation;
        };
        std::vector<Tile> tiles;
        try {
            tiles.reserve((prompt.size() + tile_width - 1) / tile_width + 1);
            gpu.upload_batch([&] {
                for (std::size_t first = 0; first < prompt.size();) {
                    const auto count = std::min(tile_width, tiled_prompt_rows(prompt.size() - first));
                    embeddings.clear();
                    for (const auto control : prompt.subspan(first, count)) {
                        auto row = prompt_embedding(control, codebooks, setup.speaker, setup.style);
                        embeddings.insert(embeddings.end(), row.begin(), row.end());
                    }
                    auto activation = gpu.upload(std::as_bytes(std::span(embeddings)));
                    tiles.push_back({static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(count),
                                     std::move(activation)});
                    first += count;
                }
            });
        } catch (const GpuResourceUnavailable&) {
            return std::nullopt;
        } catch (const GpuAllocationLimit&) {
            if (!fp16 && prompt.size() <= layer_order_max_positions) throw;
            return std::nullopt;
        } catch (const std::bad_alloc&) {
            return std::nullopt;
        }

        // Bound the number of tiles recorded together by the original four-layer workload.
        constexpr auto group_tile_budget = 4 * layer_order_max_positions / tile_width;
        const auto layers_per_submission = prompt.size() <= layer_order_max_positions ? std::size_t{4}
            : std::clamp<std::size_t>(group_tile_budget / tiles.size(), 1, 4);
        const auto record_group = [&](std::size_t first) {
            gpu.begin();
            try {
                for (std::size_t layer = first; layer < std::min(global.size(), first + layers_per_submission); ++layer) {
                    const bool final_layer = layer + 1 == global.size();
                    // Each tile writes this layer's KV entries before a later tile attends to them.
                    for (const auto& tile : tiles) {
                        // FP16 retains the ordinary scratch and attention path for a short tail.
                        auto buffers = fp16 && tile.count <= prefill_batch ? base_scratch : scratch;
                        buffers.x = tile.activation;
                        const bool last = tile.first + tile.count == prompt.size();
                        record_global_layer(layer, buffers, tile.count, history.layers[layer], setup.coefficients[layer],
                                            history.rope, tile.first, final_layer && !last);
                        if (final_layer && last) {
                            gpu_norm(gpu, buffers.x, global_norm, scratch.global_output(), hidden_size, tile.count);
                        }
                    }
                }
            } catch (...) {
                gpu.cancel();
                throw;
            }
        };
        // Recover before any layer has written the prompt's KV history.
        try {
            record_group(0);
        } catch (const GpuResourceUnavailable&) {
            return std::nullopt;
        } catch (const std::bad_alloc&) {
            return std::nullopt;
        }
        for (std::size_t first = 0; first < global.size(); first += layers_per_submission) {
            try {
                if (first) record_group(first);
                gpu.submit();
            } catch (...) {
                gpu.cancel();
                throw;
            }
        }

        Vec hidden(hidden_size);
        gpu.read(scratch.global_output(), std::as_writable_bytes(std::span(hidden)), (tiles.back().count - 1) * row_bytes);
        return hidden;
    }

    Vec prefill(std::span<const std::uint32_t> prompt, std::uint32_t codebooks, const Conditioning& setup,
                GlobalHistory& history, const Scratch& scratch) const {
        Gpu::CpuPrefillScope workers(gpu, prompt.size(), true);
        const auto wanted = std::min(maximum_prefill_batch, tiled_prompt_rows(prompt.size()));
        std::optional<Scratch> expanded;
        Vec batch_embeddings;
        // Gate temporary storage on budget and the measured packed Vulkan matrix path.
        const std::size_t scratch_row_bytes =
            (3 * hidden_size + 2 * std::size_t{std::max({global_mlp_width, query_size, kv_size})}) * sizeof(float);
        const auto prepare_expanded = [&] {
            if (wanted > prefill_batch && gpu.supports_packed_matrix_tiles() &&
                gpu.device_local_headroom() >= local_reuse_reserve + wanted * scratch_row_bytes) {
                try {
                    expanded.emplace(gpu, static_cast<std::uint32_t>(wanted), global_mlp_width, true);
                    expanded->residual_modes = scratch.residual_modes;
                    batch_embeddings.reserve(wanted * hidden_size);
                    if (prompt.size() >= prewarm_min_prompt) expanded->attention_shader = gpu.prepare_prefill_attention_shader();
                } catch (const GpuResourceUnavailable&) {
                    expanded.reset();
                } catch (const GpuAllocationLimit&) {
                    expanded.reset();
                } catch (const std::bad_alloc&) {
                    expanded.reset();
                }
            }
        };
        prepare_expanded();
        auto max_batch = expanded ? wanted : prefill_batch;
        Vec hidden;
        batch_embeddings.reserve(std::min(max_batch, prompt.size()) * hidden_size);
        if (expanded && max_batch == maximum_prefill_batch) {
            if (auto result = prefill_layer_order(prompt, codebooks, setup, history, *expanded, scratch, batch_embeddings)) {
                return std::move(*result);
            }
        }
        if (history.shared_layers && std::min(max_batch, tiled_prompt_rows(prompt.size())) < prompt.size()) {
            // Position-major prefill needs every earlier tile in each layer.
            // Restore the normal allocation order before its first submission.
            const bool had_expanded = expanded.has_value();
            expanded.reset();
            history.allocate_remaining_layers(gpu);
            if (had_expanded) prepare_expanded();
            max_batch = expanded ? wanted : prefill_batch;
        }
        const auto regular_prefill = [&] {
            for (std::size_t i = 0; i < prompt.size();) {
                const auto count = std::min(max_batch, tiled_prompt_rows(prompt.size() - i));
                batch_embeddings.clear();
                for (const auto control : prompt.subspan(i, count)) {
                    auto x = prompt_embedding(control, codebooks, setup.speaker, setup.style);
                    batch_embeddings.insert(batch_embeddings.end(), x.begin(), x.end());
                }
                const auto& buffers = count > prefill_batch ? *expanded : scratch;
                hidden = global_forward(batch_embeddings, buffers, history.layers, setup.coefficients,
                                        history.rope, static_cast<std::uint32_t>(i), i + count < prompt.size());
                i += count;
            }
        };
        regular_prefill();
        // Every position writes its own KV rows before the matching causal reads.
        // Repeat before drawing any tokens if the optional shader produced exceptional output.
        if (workers.retry_batched_attention()) regular_prefill();
        return hidden;
    }

    void record_local_channel(const Scratch& s, std::span<const KeysValues> cache,
                              const GpuBuffer& rope, std::uint32_t channel) const {
        Block::record_mlp_activation(gpu, to_local, s, s.y, 1);
        if (!gpu.try_record_linear_round(*to_local.down.weights, s.gate, s.x)) {
            gpu.record_project(*to_local.down.weights, s.gate, s.x, 1);
            element(gpu, s.x, s.y, s.q, local_size, Operation::Round);
        }
        for (std::uint32_t i = 0; i < local.size(); ++i) {
            local[i].record(gpu, s, 1, cache[i], channel, rope, false);
        }
        heads[channel].record(gpu, s, channel != 0, &local_norm);
    }

    WinnerMode audio_mode(const GenerationOptions& options) const {
        const auto& sampling = options.audio;
        // At smaller channel counts, the host verification and upload costs
        // outweigh most of the saved local submissions.
        if (options.codebooks >= 12 && std::isnormal(sampling.temperature) &&
            sampling.temperature > 0.0f &&
            gpu.supports_packed_matrix_tiles() && gpu.supports_attention_cache_fusion() &&
            nearest_audio_rounding()) {
            if (sampling.repetition_penalty == 1.0f) {
                if (sampling.top_k >= 2 && sampling.top_k <= 8) return WinnerMode::VerifiedSampling;
                if ((sampling.top_k == 0 || sampling.top_k > 8) && gpu.supports_audio_sampling_shuffle()) {
                    return WinnerMode::VerifiedFullRanking;
                }
            } else if (options.codebooks == codebook_count && gpu.supports_audio_sampling_shuffle(true) &&
                       sampling.repetition_penalty >= 0x1p-100f && sampling.repetition_penalty <= 0x1p100f) {
                // Scaling nonzero binary16 scores within this interval keeps
                // them finite and normal in binary32 for the packed sort key.
                return WinnerMode::VerifiedRepetition;
            }
        }
        return winner_mode(sampling, options.codebooks > 1, true);
    }

    std::optional<DeviceAudio> prepare_device_audio(const Scratch& s, std::span<const KeysValues> cache,
                                                     const GpuBuffer& rope, std::uint32_t channels, WinnerMode mode) {
        constexpr std::size_t mib = 1024u * 1024u;
        const bool verified_sampling = verified_audio(mode);
        const bool repetition = mode == WinnerMode::VerifiedRepetition;
        const auto control_bytes = repetition ? sizeof(RepetitionDraws) : sizeof(AudioDraws);
        const auto* sampler = mode == WinnerMode::VerifiedFullRanking ? full_audio_sampler : "tts_sample_audio.comp";
        if (repetition) sampler = "tts_sample_audio_repetition.comp";
        // The verified graph also retains a full frame of logits and its recordings.
        const auto reserve = verified_sampling ? 128 * mib : 32 * mib;
        const auto available = gpu.device_local_headroom();
        if (channels < 2 || available < reserve) return std::nullopt;

        auto& audio_embeddings = audio_embedding_tables();
        std::size_t bytes = 0;
        std::size_t feedback_payload = 0;
        for (std::uint32_t channel = 1; channel < channels; ++channel) {
            const auto& tensor = *embeddings[channel];
            if (!supports_audio_feedback(tensor, verified_sampling)) return std::nullopt;
            const auto payload = tensor.data.size() + tensor.scales.size_bytes();
            if (verified_sampling) feedback_payload += payload;
            if (!audio_embeddings[channel].data) bytes += payload;
        }
        const auto capture_bytes = std::size_t{channels} * (pad_code + 1) * sizeof(float);
        const auto verification_bytes = capture_bytes + (repetition ? control_bytes : 0);
        if (bytes > available - reserve ||
            (verified_sampling && (feedback_payload > audio_feedback_limit ||
                                   verification_bytes > available - reserve - bytes))) return std::nullopt;

        DeviceAudio plan;
        auto next_embeddings = audio_embeddings;
        try {
            plan.tokens = gpu.allocate_mapped_scratch(channels * sizeof(std::uint32_t));
            auto recording_scratch = s;
            if (verified_sampling) {
                auto& state = plan.verification.emplace();
                state.draws = gpu.allocate_mapped_scratch(control_bytes);
                state.saved_logits = gpu.allocate(capture_bytes, true);
                state.host_logits.resize(capture_bytes / sizeof(float));
                recording_scratch.logits = gpu.allocate((pad_code + 1) * sizeof(float));
            }
            gpu.upload_batch([&] {
                for (std::uint32_t channel = 1; channel < channels; ++channel) {
                    auto& uploaded = next_embeddings[channel];
                    if (uploaded.data) continue;
                    const auto& tensor = *embeddings[channel];
                    uploaded.data = gpu.upload(tensor.data);
                    if (tensor.dtype == DType::I8) {
                        uploaded.scales = gpu.upload(std::as_bytes(tensor.scales));
                    }
                }
            });
            // Split the capture to stay within the reusable recording's dispatch capacity.
            // With fused NVIDIA shaders, all 32 non-verified channels fit in a single submission.
            const std::uint32_t channels_per_recording =
                (!verified_sampling && gpu.supports_packed_matrix_tiles()) ? 32u : DeviceAudio::channels_per_recording;
            const std::uint32_t per_channel_dispatches =
                (!verified_sampling && gpu.supports_packed_matrix_tiles()) ? 64u : channel_dispatch_capacity;
            for (std::uint32_t start = 1; start <= channels; start += channels_per_recording) {
                const auto end = std::min(channels + 1, start + channels_per_recording);
                gpu.begin_reusable(per_channel_dispatches * (end - start),
                                   channel_descriptor_capacity * (end - start));
                for (std::uint32_t channel = start; channel < end; ++channel) {
                    record_local_channel(recording_scratch, cache, rope, channel);
                    const bool feedback = channel < channels;
                    const auto& embedding = next_embeddings[feedback ? channel : 0];
                    const auto type = embeddings[channel]->dtype;
                    const std::uint32_t format = type == DType::F32 ? 1u : type == DType::I8 ? 2u : 0u;
                    const auto& logits = recording_scratch.logits;
                    const auto& weight = embedding.data ? embedding.data : logits;
                    const auto& scale = embedding.scales ? embedding.scales : logits;
                    const std::array params{channel - 1, feedback ? hidden_size : 0u, format};
                    if (verified_sampling) {
                        const auto& state = *plan.verification;
                        dispatch(gpu, sampler,
                                 std::array{logits, plan.tokens, s.y, weight, scale, state.saved_logits, state.draws},
                                 params, 1);
                    } else {
                        dispatch(gpu, mode == WinnerMode::FiniteTopOne ? "tts_greedy_audio_finite.comp" : "tts_greedy_audio.comp",
                                 std::array{logits, plan.tokens, s.y, weight, scale}, params, 1);
                    }
                }
                plan.programs.push_back(gpu.finish_reusable());
            }
        } catch (const GpuResourceUnavailable&) {
            gpu.cancel();
            return std::nullopt;
        } catch (const GpuAllocationLimit&) {
            gpu.cancel();
            return std::nullopt;
        } catch (const std::bad_alloc&) {
            gpu.cancel();
            return std::nullopt;
        } catch (...) {
            gpu.cancel();
            throw;
        }
        // Retain feedback tables in GPU-managed cache across mode/codebook switches
        // when ample VRAM headroom remains; clear_resident/OOM releases them automatically.
        if (!verified_sampling || gpu.device_local_headroom() >= local_reuse_reserve) {
            audio_embeddings = std::move(next_embeddings);
        }
        return plan;
    }

    template<class ReplayChannel>
    std::uint32_t channel_token(std::span<const float> hidden, const Scratch& s, std::span<const KeysValues> cache,
                                const GpuBuffer& rope, std::uint32_t channel, GpuRecording& program,
                                std::optional<GreedyText>& greedy_text, const Sampling& options, std::mt19937_64& rng,
                                std::span<const std::uint8_t> seen, ReplayChannel&& replay_channel) const {
        const bool audio = channel != 0;
        auto* text = !audio && greedy_text ? &*greedy_text : nullptr;
        gpu.write(s.y, std::as_bytes(hidden));
        if (!program) {
            // Each channel has fixed matrices, KV slots and dispatch shapes throughout
            // the utterance. Only the feedback vector and cache contents change.
            const auto record = [&] {
                const auto extra_slices = text ? static_cast<std::uint32_t>(text->slices.size() - 1) : 0u;
                gpu.begin_reusable(channel_dispatch_capacity + 2 * extra_slices,
                                   channel_descriptor_capacity + 6 * extra_slices);
                try {
                    record_local_channel(s, cache, rope, channel);
                    if (text) text->record(gpu, s.projected);
                    program = gpu.finish_reusable();
                } catch (...) {
                    gpu.cancel();
                    throw;
                }
            };
            try {
                record();
            } catch (const GpuResourceUnavailable&) {
                if (!text) throw;
            } catch (const std::bad_alloc&) {
                if (!text) throw;
            }
            if (!program) {
                greedy_text.reset();
                text = nullptr;
                record();
            }
        }
        replay_channel(program);
        if (text) {
            const auto winner = text->read(gpu);
            if (text->finite_only) (void)rng();
            return winner;
        }
        auto logits = heads[channel].read(gpu, s, audio);
        return sampling_detail::sample_logits(logits, options, rng, seen);
    }

    GeneratedCodes generate(std::span<const std::uint32_t> prompt, const GenerationOptions& opts,
                            const FrameNotification& notification) {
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

        const auto& text_head = heads.front().logits;
        const auto rows = text_head.weights->shape.front();
        const auto slice_rows = gpu.vector_projection_rows(*text_head.weights);
        // The fixed text head spans at most five 128 MiB Vulkan storage ranges.
        // Keep larger or software-device split requests on the regular projection.
        const bool capture_text = slice_rows == rows ||
                                  (!gpu.is_cpu() && slice_rows && (rows - 1) / slice_rows < 5);
        auto residual_modes = linear_residual_modes;
        if (residual_modes && opts.max_frames == 1) {
            // The measured single-frame setup cost outweighs the saved dispatches
            // when the epilogue would need to build a new pipeline.
            residual_modes &= gpu.cached_linear_residual_modes();
        }
        const LocalState::Graph graph{
            opts.codebooks,
            winner_mode(opts.text, text_head.bias.empty() && capture_text, false),
            audio_mode(opts),
            residual_modes
        };
        auto& retained = gpu.retained_transformer_state();
        auto reused = std::move(retained);
        if (reused) {
            if (reused->owner != this || reused->graph.codebooks != graph.codebooks ||
                reused->graph.audio != graph.audio || gpu.device_local_headroom() < local_reuse_reserve) {
                reused.reset();
            } else {
                if (reused->graph.residual_modes != graph.residual_modes) {
                    for (auto& channel : reused->channels) channel = {};
                    reused->audio.reset();
                    reused->graph.residual_modes = graph.residual_modes;
                }
                if (reused->graph.text != graph.text) {
                    // Only channel zero binds the text head. The other recordings
                    // still have the same scratch buffers and local cache shape.
                    reused->channels.front() = GpuRecording{};
                    reused->text.reset();
                    reused->graph.text = graph.text;
                }
            }
        }

        const bool profile = std::getenv("MOSS_PROFILE") != nullptr;
        using ProfClock = std::chrono::steady_clock;
        const auto prof_now = [&] { return profile ? ProfClock::now() : ProfClock::time_point{}; };
        const auto prof_ms = [](ProfClock::time_point a, ProfClock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto t_start = prof_now();
        prepare(prompt.size(), opts, graph.audio);
        const auto t_after_prepare = prof_now();
        std::optional<LocalState> transient;
        auto& state = reused ? *reused : transient.emplace(gpu, this, graph, local.size());
        state.scratch.residual_modes = graph.residual_modes;
        const auto& scratch = state.scratch;
        if (graph.text != WinnerMode::Host && !state.text) {
            try {
                state.text.emplace(gpu, *text_head.weights, slice_rows, graph.text == WinnerMode::FiniteTopOne);
                state.channels.front() = GpuRecording{};
            } catch (const GpuResourceUnavailable&) {
                state.text.reset();
            } catch (const std::bad_alloc&) {
                state.text.reset();
            }
        }
        const auto& setup = condition_for(opts);
        const auto& speaker = setup.speaker;
        const auto& style = setup.style;
        const auto& condition = setup.coefficients;

        // A single prefill tile or a layer-major prompt consumes one layer's entire
        // cache before the next layer writes it. One-frame requests have no later global pass.
        const auto positions = prompt.size();
        const bool single_tile = positions <= maximum_prefill_batch && tiled_prompt_rows(positions) == positions;
        const auto dtype = global.front().query.weights->dtype;
        const bool layer_order = positions >= layer_order_min_positions && positions <= shared_layer_max_positions &&
                                 (dtype == DType::I8 || dtype == DType::F16);
        auto history = GlobalHistory::create(gpu, positions, opts.max_frames, opts.max_frames == 1 && (single_tile || layer_order), dtype, *text_head.weights);
        // Local cache dispatches require a valid readonly binding even with rotation disabled.
        const auto& local_rope = local_norm;
        bool try_device_audio = graph.audio != WinnerMode::Host && !state.audio;
        if (try_device_audio && verified_audio(graph.audio)) {
            // Short caps and first-use reduced graphs have too few saved
            // submissions to consistently repay a fresh feedback-table upload.
            const auto& tables = audio_embedding_tables();
            const auto feedback_tables = std::span(tables).subspan(1, opts.codebooks - 1);
            const bool defer_upload = opts.max_frames <= cold_feedback_frame_cap() ||
                                      (opts.codebooks < codebook_count && !reused);
            if (defer_upload && !std::ranges::all_of(feedback_tables, [](const auto& table) {
                    return static_cast<bool>(table.data);
                })) {
                try_device_audio = false;
            }
        }
        const bool packed_hardware = gpu.supports_packed_matrix_tiles();
#ifdef _WIN32
        const bool verified_overlap = false;
#else
        const bool verified_overlap = verified_audio(graph.audio) && opts.codebooks == codebook_count && packed_hardware;
#endif
        const bool host_overlap = packed_hardware && opts.audio.temperature > 0.0f &&
                                  (opts.codebooks == 4 || opts.codebooks == 8);
        // The sampled paths without channel overlap can reuse a command buffer
        // while regular attention is active. Leave room for eight global steps.
        const bool sampled_replay = packed_hardware && opts.audio.temperature > 0.0f &&
            !verified_overlap && !host_overlap && opts.max_frames > 8 &&
            prompt.size() + 8 < Gpu::split_attention_min_visible;
        GlobalReplay replay{{}, (graph.audio == WinnerMode::Greedy || sampled_replay) && opts.max_frames >= 3 &&
                                   prompt.size() + 2 < Gpu::split_attention_min_visible &&
                                   gpu.supports_global_replay() && gpu.device_local_headroom() >= local_reuse_reserve &&
                                   std::ranges::all_of(global, &Block::has_fused_cache_shape) &&
                                   (!sampled_replay || gpu.prepare_regular_attention_replay(static_cast<bool>(reused)))};
        const bool greedy_overlap = graph.audio == WinnerMode::Greedy && opts.codebooks == codebook_count && packed_hardware;
        const bool reduced_greedy = graph.audio == WinnerMode::Greedy && opts.codebooks < codebook_count;
        const bool sampled_fixed = std::isnormal(opts.audio.temperature) && opts.audio.temperature > 0.0f &&
            !verified_overlap && (!host_overlap || graph.audio == WinnerMode::FiniteTopOne);
        const bool fixed_grid = (reduced_greedy || sampled_fixed) &&
            opts.max_frames > 1 && prompt.size() + opts.max_frames > Gpu::split_attention_min_visible &&
            gpu.supports_fixed_attention_replay() &&
            std::ranges::all_of(global, &Block::has_fused_cache_shape);
        FixedGlobalReplay fixed_replay{{}, fixed_grid};
        bool overlap_available = true;
        GpuRecording next_global;
        const auto t_before_prefill = prof_now();
        auto hidden = prefill(prompt, opts.codebooks, setup, history, scratch);
        const auto t_after_prefill = prof_now();
        double prof_ch0_ms = 0, prof_audio_ms = 0, prof_fb_ms = 0, prof_global_ms = 0;

        std::array<std::array<std::uint8_t, pad_code + 1>, codebook_count> seen{};
        std::optional<AudioSeenBits> seen_bits;
        if (graph.audio == WinnerMode::VerifiedRepetition) seen_bits.emplace();
        const auto remember = [&](std::uint32_t channel, std::uint32_t token) {
            seen[channel][token] = 1;
            if (seen_bits) (*seen_bits)[channel][token / 32] |= std::uint32_t{1} << (token % 32);
        };
        std::mt19937_64 rng(opts.seed);
        GeneratedCodes result;
        result.codebooks = opts.codebooks;
        result.codes.reserve(static_cast<std::size_t>(opts.max_frames) * opts.codebooks);
        result.controls.reserve(opts.max_frames);
        const auto replay_channel = [&](const GpuRecording& channel) { gpu.replay(channel); };
        for (std::uint32_t step = 0; step < opts.max_frames; ++step) {
            // Each position is written before this frame's attention reads it.
            const auto t0 = prof_now();
            const auto control = channel_token(hidden, scratch, state.cache, local_rope, 0, state.channels[0],
                                               state.text, opts.text, rng, {}, replay_channel);
            const auto t1 = prof_now();
            prof_ch0_ms += prof_ms(t0, t1);
            if (control == audio_end) {
                // The reference discards the codec slots on the EOS frame.
                result.ended = true;
                break;
            }
            if (try_device_audio) {
                state.audio = prepare_device_audio(scratch, state.cache, local_rope, opts.codebooks, graph.audio);
                if (state.audio && !state.audio->verification) {
                    for (auto& previous : std::span(state.channels).subspan(1)) previous = GpuRecording{};
                }
                try_device_audio = false;
            }
            const auto t2 = prof_now();
            const bool following = step + 1 < opts.max_frames;
            const auto position = static_cast<std::uint32_t>(prompt.size()) + step;
            auto feedback = values(*embeddings[0], control);
            Vec frame = following ? feedback : Vec{};
            std::array<std::uint32_t, codebook_count> tokens;
            auto output = std::span(tokens).first(opts.codebooks);
            bool use_device_tokens = false;
            bool global_recorded = false;
            const auto can_overlap = [&] { return overlap_available && following && position < history.allocated && !global_recorded; };
            const auto record_with_audio = [&](const GpuRecording& audio) {
                // The next cache position and all bindings are known. Its input is written
                // only after exact host verification or ordinary audio sampling completes.
                gpu.replay_and_record(audio, next_global, global_layers * 24 + 1, global_layers * 144 + 3, [&] {
                    record_global_forward(scratch, 1, history.layers, condition, history.rope, position, false, false);
                });
                global_recorded = static_cast<bool>(next_global);
                if (!global_recorded) overlap_available = false;
            };
            if (state.audio) {
                if (state.audio->verification) {
                    try {
                        const auto first_replay = [&](const GpuRecording& audio) {
                            if (verified_overlap && can_overlap()) record_with_audio(audio);
                            else gpu.replay(audio);
                        };
                        use_device_tokens = state.audio->verify(gpu, scratch.y, feedback, output, opts.audio, rng,
                                                                seen, seen_bits ? &*seen_bits : nullptr, first_replay);
                    } catch (const GpuResourceUnavailable&) {
                        // Only pre-submit resource failures or completed readback
                        // errors reach here. Failed waits propagate.
                        state.audio.reset();
                        overlap_available = false;
                        if (!global_recorded) next_global = {};
                    }
                } else {
                    const auto first_replay = [&](const GpuRecording& audio) {
                        if (greedy_overlap && position + 1 >= Gpu::split_attention_min_visible && can_overlap()) {
                            if (!next_global && gpu.device_local_headroom() < local_reuse_reserve) overlap_available = false;
                            if (overlap_available) {
                                // Retire the short-position recording at its original visible-key boundary.
                                if (replay.enabled) {
                                    replay.commands = {};
                                    replay.enabled = false;
                                }
                                record_with_audio(audio);
                                return;
                            }
                        }
                        gpu.replay(audio);
                    };
                    state.audio->run(gpu, scratch.y, feedback, output, first_replay);
                    use_device_tokens = true;
                }
            }
            const auto t3 = prof_now();
            prof_audio_ms += prof_ms(t2, t3);
            // Accumulate the next global frame in channel order, retaining each binary16 rounding.
            if (use_device_tokens) {
                // Every positive-temperature draw advances the generator, even with one candidate.
                if (graph.audio == WinnerMode::FiniteTopOne) {
                    if (std::ranges::find(output, UINT32_MAX) != output.end()) {
                        throw std::runtime_error("Transformer produced no valid samples");
                    }
                    rng.discard(opts.codebooks);
                }
                for (std::uint32_t i = 0; i < output.size(); ++i) {
                    result.codes.push_back(static_cast<std::int32_t>(output[i]));
                    if (verified_audio(graph.audio)) remember(i, output[i]);
                    if (following) add(frame, values(*embeddings[i + 1], output[i]));
                }
            } else {
                // A rejected draft leaves channel zero intact. Replay rewrites
                // each audio KV slot before attending to its causal prefix.
                for (std::uint32_t channel = 1; channel <= opts.codebooks; ++channel) {
                    const auto replay_host_channel = [&](const GpuRecording& audio) {
                        if (channel == 1 && host_overlap && !state.audio && can_overlap()) {
                            if (!next_global && gpu.device_local_headroom() < local_reuse_reserve) overlap_available = false;
                            if (overlap_available) {
                                record_with_audio(audio);
                                return;
                            }
                        }
                        gpu.replay(audio);
                    };
                    const auto token = channel_token(feedback, scratch, state.cache, local_rope, channel,
                                                     state.channels[channel], state.text, opts.audio, rng, seen[channel - 1],
                                                     replay_host_channel);
                    result.codes.push_back(static_cast<std::int32_t>(token));
                    remember(channel - 1, token);
                    if (channel < opts.codebooks || following) {
                        feedback = values(*embeddings[channel], token);
                        if (following) add(frame, feedback);
                    }
                }
            }
            result.controls.push_back(control);
            if (result.frames() == notification.frame_count && notification.callback) notification.callback();
            if (following) {
                add(frame, speaker);
                add(frame, style);
                const bool fixed_position = position + 1 >= Gpu::split_attention_min_visible;
                // Finite device winners can use fixed replay at four or eight codebooks.
                // Keep the original host overlap if optional audio recording failed.
                const bool fixed_audio = !host_overlap || use_device_tokens;
                const bool fixed_step = fixed_position && fixed_audio && !global_recorded;
                // Short remaining runs cannot usually recover the first shader compile.
                if (fixed_replay.enabled && fixed_step && opts.max_frames - step - 1 <= 16u &&
                    !gpu.fixed_attention_replay_ready()) {
                    fixed_replay.enabled = false;
                }
                const bool use_fixed = fixed_replay.enabled && fixed_step;
                if (use_fixed) replay = {};
                if (position >= history.allocated) {
                    replay.commands = {};
                    next_global = {};
                    fixed_replay.commands = {};
                }
                const auto t4 = prof_now();
                prof_fb_ms += prof_ms(t3, t4);
                history.ensure_position(gpu, position);
                hidden = global_forward(frame, scratch, history.layers, condition, history.rope, position, false,
                                        &replay, global_recorded ? &next_global : nullptr,
                                        use_fixed ? &fixed_replay : nullptr);
                prof_global_ms += prof_ms(t4, prof_now());
                if (global_recorded && !next_global) overlap_available = false;
                if (!overlap_available && next_global) next_global = {};
            }
        }
        // Only park one idle graph, with room left for the next workload. CPU
        // Vulkan and hardware without budget reporting free it at request end.
        if (gpu.device_local_headroom() >= local_reuse_reserve) {
            try {
                retained = reused ? std::move(reused) : std::make_shared<LocalState>(std::move(*transient));
            } catch (const std::bad_alloc&) {
                // Keep the completed result if the optional cache owner cannot be allocated.
            }
        }
        if (profile) {
            std::cerr << "[PROFILE:gen] frames=" << result.frames()
                      << " prepare=" << prof_ms(t_start, t_after_prepare) << "ms"
                      << " prefill=" << prof_ms(t_before_prefill, t_after_prefill) << "ms"
                      << " ch0=" << prof_ch0_ms << "ms"
                      << " audio_ch=" << prof_audio_ms << "ms"
                      << " fb=" << prof_fb_ms << "ms"
                      << " global=" << prof_global_ms << "ms\n";
        }
        return result;
    }
};

Transformer::Transformer(const TensorStore& weights, Gpu& gpu) : impl_(std::make_unique<Impl>(weights, gpu)) {}
Transformer::~Transformer() = default;

GeneratedCodes Transformer::generate(std::span<const std::uint32_t> prompt, const GenerationOptions& options) const {
    return generate(prompt, options, {});
}

GeneratedCodes Transformer::generate(std::span<const std::uint32_t> prompt, const GenerationOptions& options,
                                     const FrameNotification& notification) const {
    return impl_->generate(prompt, options, notification);
}

}  // namespace moss
