#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace moss {

struct Tensor;
class Transformer;

class GpuResourceUnavailable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Device memory allocation count has been exhausted.
class GpuAllocationLimit : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class GpuOutOfMemory : public GpuResourceUnavailable {
public:
    using GpuResourceUnavailable::GpuResourceUnavailable;
};

enum class DevicePreference { Auto, Gpu, Cpu };

struct DeviceInfo {
    std::string name;
    bool cpu = false;
    bool hardware_gpu = false;
    bool discrete_gpu = false;
    std::uint64_t vram_bytes = 0;
};

class GpuBuffer {
public:
    GpuBuffer() = default;
    explicit operator bool() const noexcept { return static_cast<bool>(impl_); }
    std::size_t size() const noexcept;
    bool host_visible() const noexcept;

private:
    struct Impl;
    explicit GpuBuffer(std::shared_ptr<Impl> impl);
    std::shared_ptr<Impl> impl_;
    friend class Gpu;
};

struct ProjectionTarget {
    const Tensor& weights;
    const GpuBuffer& output;
};

struct PipelineRequest {
    std::string_view shader;
    std::size_t buffers;
    std::size_t push_bytes;
    // Optional projection-upload prewarm needs this headroom beyond ordinary staging.
    std::size_t additional_upload_headroom = 0;
};

enum class PipelinePrewarmUse { VocoderFrontend, CodecProjection };

// Owns a compiled sequence and its bound buffers. May be replayed synchronously
// on the Gpu that captured it while the sequence's buffer layout remains valid.
class GpuRecording {
public:
    GpuRecording();
    ~GpuRecording();
    GpuRecording(GpuRecording&&) noexcept;
    GpuRecording& operator=(GpuRecording&&) noexcept;
    GpuRecording(const GpuRecording&) = delete;
    GpuRecording& operator=(const GpuRecording&) = delete;
    explicit operator bool() const noexcept { return static_cast<bool>(impl_); }

private:
    struct Impl;
    explicit GpuRecording(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend class Gpu;
};

// Single-queue Vulkan compute session. Calls on one session are serialized by the caller.
// Shader-facing tensor storage uses little-endian packed words and FP32 activations.
class Gpu {
public:
    explicit Gpu(std::filesystem::path shader_dir, DevicePreference preference = DevicePreference::Auto);
    ~Gpu();
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;

    static std::vector<DeviceInfo> devices();
    std::string device_name() const;
    bool is_cpu() const noexcept;
    // Keep the worker group and batched attention eligibility for one prompt on supported software devices.
    class CpuPrefillScope {
    public:
        CpuPrefillScope(Gpu& gpu, std::size_t positions, bool guard_attention = false);
        ~CpuPrefillScope();
        // Call after the final prefill submission has completed.
        bool retry_batched_attention();
        CpuPrefillScope(const CpuPrefillScope&) = delete;
        CpuPrefillScope& operator=(const CpuPrefillScope&) = delete;
    private:
        Gpu& gpu_;
        bool owns_team_ = false;
        GpuBuffer previous_attention_flag_;
    };
    bool supports_compute_group(std::uint32_t x, std::uint32_t y = 1, std::uint32_t z = 1) const noexcept;
    bool supports_storage_bindings(std::uint32_t count) const noexcept;
    bool supports_attention_cache_fusion() const noexcept;
    bool supports_local_attention() const noexcept;
    bool supports_cpu_norm_cache() const noexcept;
    bool supports_global_replay() const noexcept;
    bool prepare_regular_attention_replay(bool look_up_cached);
    bool supports_packed_matrix_tiles() const noexcept;
    bool supports_coop_mat_f16() const noexcept;
    std::string_view prefill_projection_shader(const Tensor& weights, std::uint32_t batch) const noexcept;
    // Select the fixed-tile shader only after its optional pipeline was obtained.
    std::string_view prepare_prefill_attention_shader();
    bool supports_audio_sampling_shuffle(bool cache_scores = false) const noexcept;
    static constexpr std::uint32_t split_attention_min_visible = 128;
    static constexpr std::uint32_t tiled_projection_min_batch = 16;
    std::size_t max_storage_bytes() const;
    std::size_t max_allocation_bytes() const noexcept;
    // Current device-local budget margin for ordinary storage buffers, or zero
    // if the driver cannot report it.
    std::size_t device_local_headroom() const;

    // Weights are cached by address. The Tensor's backing storage must remain valid
    // for the lifetime of this Gpu or until clear_resident() is called.
    GpuBuffer resident(const Tensor& tensor);
    void clear_resident();
    // Retain cached slices of this source mapping while reserving device space for the next phase.
    bool retain_resident(std::span<const std::byte> source, std::size_t required_headroom);
    std::vector<float> project(const Tensor& weights, std::span<const float> input, std::uint32_t batch = 1);
    void project(const Tensor& weights, std::span<const float> input, std::span<float> output,
                 std::uint32_t batch = 1);
    std::vector<std::vector<float>> project_many(std::span<const Tensor* const> weights,
                                                 std::span<const float> input, std::uint32_t batch = 1);
    // Maximum row count for one slice of a single-vector projection, matching project().
    std::uint32_t vector_projection_rows(const Tensor& weights) const;
    void prepare_projection(const Tensor& weights);
    bool can_prewarm_pipelines() const noexcept;
    // Stage projection weights while optionally compiling the caller's required shaders.
    void prepare_projections(std::span<const Tensor* const> weights, std::span<const PipelineRequest> shaders);
    // Loads already compiled pipeline handles when the driver supports cache-only creation.
    bool prepare_cached_pipelines(std::span<const PipelineRequest> shaders);
    // A bounded job owns its result until a successful poll or the final join.
    void start_pipeline_prewarm(std::span<const PipelineRequest> shaders);
    void start_pipeline_prewarm(std::span<const PipelineRequest> shaders, PipelinePrewarmUse use);
    bool poll_pipeline_prewarm();
    void finish_pipeline_prewarm();
    void finish_pipeline_prewarm(PipelinePrewarmUse use);
    bool supports_cpu_gated_projection() const noexcept;
    // Fuses the two single-vector projections and their SwiGLU consumer when supported.
    bool try_record_gated_projection(const Tensor& gate, const Tensor& up,
                                     const GpuBuffer& input, const GpuBuffer& output);
    // Identify packed single-vector residual variants and their available pipelines.
    std::uint32_t linear_residual_mode(const Tensor& weights) const noexcept;
    std::uint32_t cached_linear_residual_modes() const noexcept;
    bool try_record_linear_residual(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& residual,
                                    std::uint32_t modes = ~0u);
    bool try_record_linear_round(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& output);
    bool try_record_norm_qkv(const GpuBuffer& input, const GpuBuffer& norm_weight,
                             const Tensor& q, const Tensor& k, const Tensor& v,
                             const GpuBuffer& out_q, const GpuBuffer& out_k, const GpuBuffer& out_v);
    bool try_record_norm_qkv_b2(const GpuBuffer& input, const GpuBuffer& norm_weight,
                                const Tensor& q, const Tensor& k, const Tensor& v,
                                const GpuBuffer& out_q, const GpuBuffer& out_k, const GpuBuffer& out_v);
    bool try_record_linear_residual_b2(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& residual);
    bool try_record_norm_gated_b2(const Tensor& gate, const Tensor& up,
                                  const GpuBuffer& input, const GpuBuffer& norm_weight, const GpuBuffer& output);
    bool try_record_adaln_norm_qkv(const GpuBuffer& input, const GpuBuffer& adaln_norm, const GpuBuffer& coeffs,
                                   const GpuBuffer& input_norm, const Tensor& q, const Tensor& k, const Tensor& v,
                                   const GpuBuffer& out_x, const GpuBuffer& out_q, const GpuBuffer& out_k, const GpuBuffer& out_v);
    bool try_record_norm_gated(const Tensor& gate, const Tensor& up,
                               const GpuBuffer& input, const GpuBuffer& norm_weight, const GpuBuffer& output);
    bool try_record_norm_linear(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& norm_weight,
                                const GpuBuffer& output, bool round_input = false, bool half_variance = false);
    bool try_record_adaln(const GpuBuffer& x, const GpuBuffer& norm_weight, const GpuBuffer& coeffs,
                          std::uint32_t width, std::uint32_t batch);
    bool try_record_local_attention(std::span<const GpuBuffer, 8> bindings, std::uint32_t channel);
    bool try_record_cpu_norm_cache(std::span<const GpuBuffer, 8> bindings, std::uint32_t batch,
                                   std::uint32_t start, bool rope);
    static constexpr std::uint32_t cpu_attention_min_visible = 1024;
    static constexpr std::uint32_t cpu_attention_max_visible = 4097;
    bool supports_cpu_attention() const noexcept;
    bool try_record_cpu_attention(const GpuBuffer& query, const GpuBuffer& keys, const GpuBuffer& values,
                                  const GpuBuffer& output, std::uint32_t start, std::uint32_t batch);
    // Parallel score pass for one global token. Scratch is no longer needed after the consumer.
    bool try_record_split_attention(const GpuBuffer& query, const GpuBuffer& keys, const GpuBuffer& values,
                                    const GpuBuffer& scratch, const GpuBuffer& output, std::uint32_t visible,
                                    const GpuBuffer* position = nullptr);
    bool supports_fixed_attention_replay() const;
    bool fixed_attention_replay_ready() const noexcept;
    // A software-device prefill group may submit the current immediate recording to read its input.
    // Returns with a recording open. A false result leaves the caller's command buffer untouched.
    bool try_run_cpu_prefill(std::span<const ProjectionTarget> projections, const GpuBuffer& input,
                             std::uint32_t batch);
    bool supports_cpu_codec_native(std::uint32_t batch) const noexcept;
    // Requires validated immutable finite FP16 weights. A successful call leaves a recording open.
    bool try_run_cpu_codec_projection(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& output,
                                      std::uint32_t batch, std::span<float> workspace);
    bool supports_codec_paired_projection() const noexcept;
    bool try_record_codec_paired_projection(const Tensor& weights, const GpuBuffer& input,
                                            const GpuBuffer& output, std::uint32_t batch, const GpuBuffer& flag);
    void record_project(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& output,
                        std::uint32_t batch = 1);
    bool try_record_coop_project(const Tensor& weights, const GpuBuffer& input, const GpuBuffer& output,
                                 std::uint32_t batch);
    // Projections share a read-only input. Cross-projection aliases use the
    // ordinary serial order. A projection's output must not alias its reads.
    void record_independent_projects(std::span<const ProjectionTarget> projections,
                                     const GpuBuffer& input, std::uint32_t batch = 1);

    GpuBuffer allocate(std::size_t bytes, bool host_visible = false);
    // Bind independent, device-only buffers to disjoint ranges of one allocation when possible.
    static constexpr std::size_t maximum_storage_group_bytes = 64u * 1024u * 1024u;
    std::vector<GpuBuffer> try_allocate_storage_group(std::size_t bytes, std::size_t count);
    // Preserve the requested prefix in a larger device storage allocation.
    GpuBuffer grow_storage(const GpuBuffer& previous, std::size_t copy_bytes, std::size_t new_bytes);
    // Prefer coherent host-mapped device memory for small write-heavy scratch.
    GpuBuffer allocate_mapped_scratch(std::size_t bytes);
    // Return an empty buffer when device-local host mapping is unavailable.
    GpuBuffer try_allocate_device_mapped_scratch(std::size_t bytes);
    GpuBuffer upload(std::span<const std::byte> bytes);
    // Generate one aligned storage block directly in its mapping or in the upload slab.
    GpuBuffer upload_generated(std::size_t bytes, const std::function<void(std::span<std::byte>)>& fill);
    // Pack independent uploads into bounded staging batches. Uploads are
    // visible to compute when this function returns, or before recording in
    // the callback. Discard handles produced by a failed callback.
    void upload_batch(const std::function<void()>& load);
    // Batch uploads within the current staging slab. Returns false without
    // calling load when a reusable slab is unavailable.
    bool upload_batch_existing_staging(const std::function<void()>& load);
    void write(const GpuBuffer& buffer, std::span<const std::byte> bytes, std::size_t offset = 0);
    void read(const GpuBuffer& buffer, std::span<std::byte> bytes, std::size_t offset = 0);

    // A recording retains its buffer handles through synchronous submit(). Shader
    // storage dependencies are inserted between dispatches and before host readback.
    void begin();
    static constexpr std::size_t storage_write_capacity = 32u * 1024u * 1024u;
    // Write a 4-byte-aligned prefix of existing storage and open an immediate
    // recording with the transfer, if needed, before subsequent compute work.
    void begin_with_storage_write(const GpuBuffer& buffer, std::span<const std::byte> bytes);
    void dispatch(std::string_view shader, std::span<const GpuBuffer> buffers,
                  std::span<const std::byte> push, std::uint32_t x, std::uint32_t y = 1, std::uint32_t z = 1);
    void dispatch_resident_audio_convolution(std::span<const GpuBuffer> buffers, std::span<const std::byte> push,
                                    std::uint32_t x, std::uint32_t y, std::uint32_t z,
                                    std::uint32_t feature_rows);
    void submit();

    // Record once, then replay the same bindings and push constants. Mapped
    // input contents may change between replays. finish_reusable does not submit.
    void begin_reusable(std::uint32_t max_dispatches, std::uint32_t max_storage_descriptors = 0);
    void begin_optional_reusable(std::uint32_t max_dispatches, std::uint32_t max_storage_descriptors);
    GpuRecording finish_reusable();
    void replay(const GpuRecording& recording);
    // Run independent host work while the queue executes. The callback may
    // access its host copies only. The recording is drained before return or throw.
    template<class HostWork>
    void replay(const GpuRecording& recording, HostWork&& host_work) {
        enqueue_replay(recording);
        try {
            host_work();
        } catch (...) {
            finish_replay();
            throw;
        }
        finish_replay();
    }
    void cancel() noexcept;

private:
    void enqueue_replay(const GpuRecording& recording);
    void finish_replay();
    void begin_reusable_capture(std::uint32_t capacity, std::uint32_t storage_descriptors, bool optional_descriptors);
    void begin_overlap_recording(GpuRecording& slot, std::uint32_t capacity, std::uint32_t descriptors);
    void finish_overlap_replay();
    // Only record commands into a separate idle pool during the audio replay.
    // The caller must keep both recordings and all their bindings alive until the fence drains.
    template<class Record>
    void replay_and_record(const GpuRecording& audio, GpuRecording& next, std::uint32_t capacity,
                           std::uint32_t descriptors, Record&& record) {
        if (&audio == &next) throw std::invalid_argument("Overlapped recordings must use separate command pools");
        enqueue_replay(audio);
        std::exception_ptr failure;
        try {
            begin_overlap_recording(next, capacity, descriptors);
            record();
            next = finish_reusable();
        } catch (...) {
            cancel();
            failure = std::current_exception();
        }
        finish_overlap_replay();
        if (!failure) return;
        next = {};
        try {
            std::rethrow_exception(failure);
        } catch (const GpuResourceUnavailable&) {
        } catch (const GpuAllocationLimit&) {
        } catch (const std::bad_alloc&) {
        }
    }
    struct TransformerLocalState;
    struct TransformerAudioEmbeddings;
    std::shared_ptr<TransformerLocalState>& retained_transformer_state() noexcept;
    std::shared_ptr<TransformerAudioEmbeddings>& retained_audio_embeddings() noexcept;
    GpuBuffer allocate_buffer(std::size_t bytes, bool host_visible, bool prefer_device_local);
    void submit_staging_copy(const GpuBuffer& destination, std::size_t offset, std::size_t bytes);
    GpuBuffer upload_buffer(std::span<const std::byte> bytes, const Tensor* source);
    enum class DescriptorAllocation { Required, Optional };
    void dispatch_compute(std::string_view shader, std::span<const GpuBuffer> buffers,
                          std::span<const std::byte> push, std::uint32_t x, std::uint32_t y, std::uint32_t z,
                          bool after_producer, DescriptorAllocation allocation = DescriptorAllocation::Required,
                          std::uint32_t feature_rows = 0);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend class Transformer;
};

}  // namespace moss
