#pragma once

#include "assets.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

namespace moss::cpu {

enum class Isa { Scalar, Avx2, Avx512 };

Isa detected_isa() noexcept;
std::string_view isa_name(Isa isa) noexcept;

// Persistent low-latency thread pool with brief active spin before parking.
class ThreadPool {
public:
    explicit ThreadPool(std::size_t thread_count = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t size() const noexcept { return threads_.size() + 1; }

    template <class Fn>
    void run(std::size_t work_items, Fn&& fn) {
        const std::size_t max_threads = size();
        if (work_items <= 1 || max_threads <= 1) {
            fn(0, 1);
            return;
        }
        const std::size_t active = work_items < max_threads ? work_items : max_threads;
        dispatch(active, [&fn](std::size_t tid, std::size_t count) { fn(tid, count); });
    }

    // Static contiguous sharding aligned to chunk_align (best for cache affinity).
    template <class Fn>
    void parallel_for(std::size_t count, std::size_t chunk_align, Fn&& fn) {
        if (count == 0) return;
        const std::size_t chunks = (count + chunk_align - 1) / chunk_align;
        run(chunks, [&](std::size_t tid, std::size_t nthreads) {
            const std::size_t c0 = (chunks * tid) / nthreads;
            const std::size_t c1 = (chunks * (tid + 1)) / nthreads;
            const std::size_t start = c0 * chunk_align;
            const std::size_t end = (c1 * chunk_align < count) ? (c1 * chunk_align) : count;
            if (start < end) fn(start, end, tid);
        });
    }

    // Dynamic work-stealing sharding in chunks of chunk_size (resilient to OS preemption).
    template <class Fn>
    void parallel_for_dynamic(std::size_t count, std::size_t chunk_size, Fn&& fn) {
        if (count == 0) return;
        const std::size_t chunks = (count + chunk_size - 1) / chunk_size;
        if (chunks <= 1 || size() <= 1) {
            fn(0, count, 0);
            return;
        }
        std::atomic<std::size_t> next{0};
        run(chunks, [&](std::size_t tid, std::size_t) {
            for (;;) {
                const std::size_t c = next.fetch_add(1, std::memory_order_relaxed);
                if (c >= chunks) break;
                const std::size_t start = c * chunk_size;
                const std::size_t end = (start + chunk_size < count) ? (start + chunk_size) : count;
                fn(start, end, tid);
            }
        });
    }

private:
    struct Task {
        void (*invoke)(void*, std::size_t, std::size_t) = nullptr;
        void* ctx = nullptr;
        std::size_t active_threads = 1;
    };

    template <class Fn>
    void dispatch(std::size_t active, Fn&& fn) {
        using F = std::remove_reference_t<Fn>;
        current_task_.invoke = [](void* ptr, std::size_t tid, std::size_t n) {
            (*static_cast<F*>(ptr))(tid, n);
        };
        current_task_.ctx = &fn;
        current_task_.active_threads = active;
        done_count_.store(0, std::memory_order_relaxed);
        const std::uint64_t next_gen = generation_.load(std::memory_order_relaxed) + 1;
        generation_.store(next_gen, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard lock(mutex_);
            cv_.notify_all();
        }
        fn(0, active);
        const std::size_t workers = threads_.size();
        std::size_t spins = 0;
        while (done_count_.load(std::memory_order_acquire) < workers) {
            if (++spins < 2048) {
                spin_pause();
            } else {
                std::this_thread::yield();
            }
        }
    }

    void worker_loop(std::size_t tid);
    static void spin_pause() noexcept;

    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::atomic<std::uint64_t> generation_{0};
    std::atomic<std::size_t> done_count_{0};
    std::atomic<std::size_t> sleeping_{0};
    std::atomic<bool> stop_{false};
    Task current_task_{};
};

ThreadPool& shared_pool();

void pack_fp16(std::span<const float> src, std::span<std::uint16_t> dst) noexcept;
void unpack_fp16(std::span<const std::uint16_t> src, std::span<float> dst) noexcept;

void rmsnorm(const float* x, const float* w, float* out, std::size_t cols,
             bool round_input = false, bool half_variance = false) noexcept;

void rmsnorm_eps(const float* x, const float* w, float* out, std::size_t cols, float eps) noexcept;

// Fused AdaRMSNorm (in-place on x) + subsequent RMSNorm (into normed) in pure FP32 SIMD.
void adaln_rmsnorm_f32(float* x, const float* adaln_norm, const float* coeffs,
                       const float* in_norm, float* normed, std::size_t cols, float eps) noexcept;

void layernorm_f32(const float* x, const float* w, const float* b, float* out,
                   std::size_t cols, float eps = 1e-5f) noexcept;

void gemv(ThreadPool& pool, const Tensor& w, const float* x, float* y,
          const float* bias = nullptr, bool add_residual = false, bool round_fp16 = false);

void gemv_qkv(ThreadPool& pool, const Tensor& wq, const Tensor& wk, const Tensor& wv,
              const float* x, float* q, float* k, float* v);

void gemm_qkv(ThreadPool& pool, const Tensor& wq, const Tensor& wk, const Tensor& wv,
              const float* x, float* q, float* k, float* v, std::size_t m);

void gemv_swiglu(ThreadPool& pool, const Tensor& w_gate, const Tensor& w_up,
                 const float* x, float* out);

void gemm_swiglu(ThreadPool& pool, const Tensor& w_gate, const Tensor& w_up,
                 const float* x, float* out, std::size_t m);

void gemm(ThreadPool& pool, const Tensor& w, const float* x, float* y, std::size_t m,
          const float* bias = nullptr, bool add_residual = false, bool round_fp16 = false);

void gemm_f32(ThreadPool& pool, const float* a, const float* b, float* c,
              std::size_t m, std::size_t n, std::size_t k,
              const float* bias = nullptr, bool add_to_c = false);

// Vectorized SnakeBeta activation: y[t,c] = x[t,c] + sin^2(x[t,c] * alpha_exp[c]) * inv_beta[c]
void snake_beta_f32(ThreadPool& pool, const float* x, const float* alpha_exp, const float* inv_beta,
                    float* y, std::size_t T, std::size_t ch);

float dot_f32_f16(const float* a, const std::uint16_t* b_f16, std::size_t n) noexcept;
void axpy_f32_f16(float* dst, float scale, const std::uint16_t* v_f16, std::size_t n) noexcept;
float dot_f32(const float* a, const float* b, std::size_t n) noexcept;
void axpy_f32(float* dst, float scale, const float* src, std::size_t n) noexcept;

// Vectorized elementwise helpers for Vocoder depthwise conv, GELU & GRN.
void gelu_f32(float* data, std::size_t n) noexcept;
void fma_vec_f32(float* dst, const float* a, const float* b, std::size_t n) noexcept;
void accum_sq_f32(float* acc, const float* x, std::size_t n) noexcept;
void grn_apply_f32(float* x, const float* scale, const float* beta, std::size_t n) noexcept;

// Fused FP32 GEMM for Vocoder ConvNeXt blocks:
// - If apply_gelu: applies gelu_f32 to each L2-resident output tile before writing.
// - If out_sum_sq != nullptr: accumulates sum of squares per output channel across all rows.
// - If residual_dst != nullptr && out_scale != nullptr: computes residual_dst[m,n] += out[m,n] * out_scale[n]
//   without needing a separate output buffer C (c may be nullptr in that mode).
void gemm_f32_fused(ThreadPool& pool, const float* a, const float* b, float* c,
                    std::size_t m, std::size_t n, std::size_t k,
                    const float* bias, bool apply_gelu, float* out_sum_sq = nullptr,
                    const float* out_scale = nullptr, float* residual_dst = nullptr);

// Pre-packed FP32 weight matrix [n_blocks][k][nr] for zero-pack, zero-alloc GEMM/Conv1d/ConvTranspose1d.
struct PackedMatF32 {
    std::size_t n = 0;
    std::size_t k = 0;
    std::size_t nr = 1;
    std::size_t n_blocks = 0;
    std::vector<float> data;

    const float* block(std::size_t b) const noexcept { return data.data() + b * k * nr; }
};

PackedMatF32 pack_mat_f32(const float* src_nk, std::size_t n, std::size_t k);

// Fused multi-tap pre-packed FP32 convolution / GEMM:
//   y[t, :] = (add_to_c ? y[t, :] : 0) + (bias ? bias[:] : 0)
//             + sum_{p: t >= shifts[p]} x[t - shifts[p], :] @ taps[p]^T
// Accumulates all taps in SIMD registers before writing y ONCE (zero weight packing, single barrier!).
void conv_taps_packed_f32(ThreadPool& pool, const float* x,
                          std::span<const PackedMatF32> taps,
                          std::span<const std::size_t> shifts,
                          float* y, std::size_t T,
                          const float* bias = nullptr, bool add_to_c = false);

// Pre-packed variant of gemm_f32_fused (zero runtime weight packing!).
void gemm_packed_f32_fused(ThreadPool& pool, const float* a, const PackedMatF32& bp, float* c,
                           std::size_t m, const float* bias, bool apply_gelu,
                           float* out_sum_sq = nullptr, const float* out_scale = nullptr,
                           float* residual_dst = nullptr);

}  // namespace moss::cpu
