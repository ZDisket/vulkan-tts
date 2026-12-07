#include "assets.hpp"
#include "gpu.hpp"
#include "transformer.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

enum class Fault { None, Pool, Buffer, Allocation, TextLayout, GateLayout, GateSet, Map, GroupBinding, DeviceLost };
Fault next_fault = Fault::None;
std::atomic<unsigned> buffer_creations = 0;
unsigned queue_drains = 0;
unsigned wait_failures = 0;
unsigned drain_failures = 0;
unsigned fence_queries_not_ready = 0;
unsigned audio_pools_until_failure = 0;
unsigned local_pool_creations = 0;
unsigned local_pool_destructions = 0;
unsigned lookahead_pool_creations = 0;
unsigned lookahead_pool_failures = 0;
bool lookahead_pool_failure = false;
unsigned short_replay_pool_attempts = 0;
bool fail_short_replay_pool = false;
unsigned fixed_pool_creations = 0;
unsigned fixed_pool_failures = 0;
bool fixed_pool_failure = false;
unsigned attention_sets_until_oom = 0;
VkResult optional_set_fault = VK_SUCCESS;
std::set<VkDescriptorPool> live_local_pools;
std::set<VkDescriptorPool> live_lookahead_pools;
std::set<VkDescriptorPool> live_fixed_pools;
std::optional<VkDeviceSize> reported_headroom;
// Leave room for saved local recordings while forcing ordinary audio sampling.
constexpr VkDeviceSize host_audio_headroom = 96u * 1024u * 1024u;
VkDeviceSize targeted_allocation_bytes = 0;
unsigned matching_allocations = 0;
unsigned fail_from_match = 0;
std::optional<VkResult> one_shot_allocation_fault;
unsigned failed_group_binding_index = 0;
unsigned group_bindings = 0;

bool take(Fault fault) {
    if (next_fault != fault) return false;
    next_fault = Fault::None;
    return true;
}

template <typename Handle>
Handle poisoned_handle() {
    if constexpr (std::is_pointer_v<Handle>) {
        return reinterpret_cast<Handle>(std::uintptr_t{1});
    } else {
        return static_cast<Handle>(1);
    }
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void test_text_mode_transitions(moss::Gpu& gpu, const moss::TensorStore& model, moss::Transformer& transformer,
                               std::span<const std::uint32_t> prompt, const moss::GenerationOptions& sampled_audio) {
    auto finite = sampled_audio;
    finite.text = {0.7f, 0.92f, 1, 1.0f};
    auto host = finite;
    host.text.top_k = 9;
    auto unrestricted = host;
    unrestricted.text.top_k = 0;
    const std::array modes{sampled_audio, finite, host, unrestricted, sampled_audio};
    std::array<moss::GeneratedCodes, modes.size()> reference;
    reported_headroom = 0;
    for (std::size_t i = 0; i < modes.size(); ++i) {
        reference[i] = transformer.generate(prompt, modes[i]);
        require(live_local_pools.empty(), "Low budget left a saved local recording");
    }
    reported_headroom = host_audio_headroom;

    const auto exact = [&](const moss::GeneratedCodes& actual, std::size_t index) {
        const auto& expected = reference[index];
        require(actual.codes == expected.codes && actual.controls == expected.controls &&
                    actual.ended == expected.ended,
                "Local text mode change altered the seeded output");
    };
    const auto capture_count = [&](moss::Transformer& engine, std::size_t index, unsigned expected) {
        const auto before = local_pool_creations;
        exact(engine.generate(prompt, modes[index]), index);
        require(local_pool_creations - before == expected && live_local_pools.size() == 33,
                "Local text mode change saved the wrong recordings");
    };
    capture_count(transformer, 0, 33);
    capture_count(transformer, 1, 1);
    capture_count(transformer, 2, 1);
    capture_count(transformer, 3, 0);
    capture_count(transformer, 4, 1);

    next_fault = Fault::Pool;
    capture_count(transformer, 1, 1);
    require(next_fault == Fault::None, "Text-only recording fault was not reached");
    capture_count(transformer, 1, 1); // The finite-one recording can be retried independently.

    auto fewer_codebooks = modes[1];
    fewer_codebooks.codebooks = 4;
    const auto before = local_pool_creations;
    const auto smaller = transformer.generate(prompt, fewer_codebooks);
    require(smaller.codebooks == 4 && local_pool_creations - before == 5 && live_local_pools.size() == 5,
            "Changing codebooks with the same text and audio modes reused the old shape");
    capture_count(transformer, 1, 33);

    reported_headroom = 0;
    exact(transformer.generate(prompt, modes[2]), 2);
    require(live_local_pools.empty(), "Low budget retained unaffected audio recordings");
    reported_headroom = host_audio_headroom;
    capture_count(transformer, 2, 33);
    {
        moss::Transformer other(model, gpu);
        capture_count(other, 2, 33);
    }
    require(live_local_pools.empty(), "A destroyed owner left saved local recordings");
    capture_count(transformer, 0, 33);
    reported_headroom.reset();
}

void test_verified_audio_mode_transitions(moss::Gpu& gpu, moss::Transformer& transformer,
                                          std::span<const std::uint32_t> prompt, moss::GenerationOptions options) {
    if (!gpu.supports_packed_matrix_tiles() || !gpu.supports_attention_cache_fusion() ||
        !gpu.supports_audio_sampling_shuffle() || gpu.device_local_headroom() <= 128u * 1024u * 1024u) return;

    options.audio = {0.8f, 0.92f, 4, 1.0f};
    auto full = options;
    full.audio.top_k = 0;
    const std::array modes{options, full};
    std::array<moss::GeneratedCodes, modes.size()> reference;
    const auto pools_without_budget = lookahead_pool_creations;
    reported_headroom = 0;
    for (std::size_t i = 0; i < modes.size(); ++i) {
        reference[i] = transformer.generate(prompt, modes[i]);
        require(live_local_pools.empty(), "Low budget retained recordings during the ordinary audio comparison");
    }
    reported_headroom.reset();
    require(lookahead_pool_creations == pools_without_budget && live_lookahead_pools.empty(),
            "Ordinary audio allocated a global lookahead recording");

    // The earlier greedy requests already uploaded the feedback tables.
    for (const auto mode : {0u, 1u, 0u}) {
        const auto check = [&](unsigned created, unsigned destroyed) {
            const auto before_create = local_pool_creations;
            const auto before_destroy = local_pool_destructions;
            const auto before_lookahead = lookahead_pool_creations;
            const auto actual = transformer.generate(prompt, modes[mode]);
            const auto& expected = reference[mode];
            require(actual.codes == expected.codes && actual.controls == expected.controls &&
                        actual.ended == expected.ended,
                    "Verified audio graph switch changed seeded output");
            require(local_pool_creations - before_create == created &&
                        local_pool_destructions - before_destroy == destroyed && live_local_pools.size() == 3,
                    "Verified audio graph switch retained or rebuilt the wrong recordings");
            require(lookahead_pool_creations == before_lookahead + 1 && live_lookahead_pools.empty(),
                    "Verified audio did not allocate and release one global lookahead pool");
        };
        check(3, static_cast<unsigned>(live_local_pools.size()));
        check(0, 0);
    }
    auto longer = options;
    longer.max_frames = 4;
    const auto expected = transformer.generate(prompt, longer);
    const auto failures_before = lookahead_pool_failures;
    lookahead_pool_failure = true;
    const auto recovered = transformer.generate(prompt, longer);
    lookahead_pool_failure = false;
    require(lookahead_pool_failures == failures_before + 1 && live_lookahead_pools.empty() &&
                recovered.codes == expected.codes && recovered.controls == expected.controls && recovered.ended == expected.ended,
            "Persistent global lookahead pool allocation failure repeated or changed verified audio");

    auto single_frame = options;
    single_frame.max_frames = 1;
    const auto pools_before_cap = lookahead_pool_creations;
    static_cast<void>(transformer.generate(prompt, single_frame));
    require(lookahead_pool_creations == pools_before_cap && live_lookahead_pools.empty(),
            "One-frame cap allocated a global lookahead recording");

    // A 17-channel request crosses the 16-channel recording boundary.
    // The original greedy request has already staged these feedback tables.
    for (const auto count : {12u, 17u}) {
        options.codebooks = count;
        reported_headroom = 0;
        const auto expected = transformer.generate(prompt, options);
        reported_headroom.reset();
        const auto actual = transformer.generate(prompt, options);
        require(actual.codebooks == count && actual.codes == expected.codes &&
                    actual.controls == expected.controls && actual.ended == expected.ended,
                "Reduced verified audio changed the seeded result");
        require(live_local_pools.size() == 1 + (count + 15) / 16,
                "Reduced verified audio retained the wrong number of recordings");
        require(lookahead_pool_creations == pools_before_cap && live_lookahead_pools.empty(),
                "Reduced verified audio allocated a global lookahead recording");
    }
}

void test_ordinary_audio_lookahead(moss::Gpu& gpu, moss::Transformer& transformer,
                                  std::span<const std::uint32_t> prompt, moss::GenerationOptions options) {
    if (!gpu.supports_packed_matrix_tiles() || gpu.device_local_headroom() < 128u * 1024u * 1024u) return;

    const auto equal = [](const moss::GeneratedCodes& actual, const moss::GeneratedCodes& expected) {
        return actual.codebooks == expected.codebooks && actual.codes == expected.codes &&
               actual.controls == expected.controls && actual.ended == expected.ended;
    };
    options.audio = {0.8f, 0.92f, 24, 1.08f};
    options.max_frames = 4;
    for (const auto channels : {4u, 8u}) {
        options.codebooks = channels;
        const auto pools_before = lookahead_pool_creations;
        reported_headroom = 0;
        const auto expected = transformer.generate(prompt, options);
        reported_headroom.reset();
        require(lookahead_pool_creations == pools_before && live_lookahead_pools.empty(),
                "Ordinary audio with zero headroom allocated an optional lookahead pool");
        require(equal(transformer.generate(prompt, options), expected) &&
                    lookahead_pool_creations == pools_before + 1 && live_lookahead_pools.empty(),
                "Ordinary audio lookahead changed tokens or retained its pool");

        const auto failures_before = lookahead_pool_failures;
        lookahead_pool_failure = true;
        const auto fallback = transformer.generate(prompt, options);
        lookahead_pool_failure = false;
        require(equal(fallback, expected) && lookahead_pool_failures == failures_before + 1 && live_lookahead_pools.empty(),
                "Ordinary audio retried the failed lookahead or changed sampled tokens");
    }

    const auto pools_before = lookahead_pool_creations;
    options.max_frames = 1;
    static_cast<void>(transformer.generate(prompt, options));
    options.max_frames = 2;
    // This positive, finite penalty selects ordinary audio even with 32 channels.
    options.audio.repetition_penalty = 0x1p101f;
    for (const auto channels : {3u, 5u, 7u, 9u, 32u}) {
        options.codebooks = channels;
        static_cast<void>(transformer.generate(prompt, options));
    }
    options.codebooks = 8;
    options.audio.temperature = 0.0f;
    static_cast<void>(transformer.generate(prompt, options));
    require(lookahead_pool_creations == pools_before && live_lookahead_pools.empty(),
            "An ineligible codebook count, one-frame cap or greedy request allocated host lookahead");
}

void test_long_greedy_lookahead(moss::Gpu& gpu, moss::Transformer& transformer, const moss::Tokenizer& tokenizer,
                                moss::GenerationOptions options) {
    if (!gpu.supports_packed_matrix_tiles() || gpu.device_local_headroom() < 128u * 1024u * 1024u) return;

    std::string text;
    for (unsigned i = 0; i < 44; ++i) text += "The library is open. ";
    const auto prompt = tokenizer.prompt(text);
    options.codebooks = 32;
    options.max_frames = 4;
    options.audio = {0.0f, 1.0f, 0, 1.0f};
    require(prompt.size() >= moss::Gpu::split_attention_min_visible && prompt.size() + options.max_frames <= 512,
            "Long greedy lookahead fixture spans an unexpected cache regime");
    const auto equal = [](const moss::GeneratedCodes& actual, const moss::GeneratedCodes& expected) {
        return actual.codebooks == expected.codebooks && actual.codes == expected.codes &&
               actual.controls == expected.controls && actual.ended == expected.ended;
    };

    const auto pools_before = lookahead_pool_creations;
    reported_headroom = 0;
    const auto expected = transformer.generate(prompt, options);
    reported_headroom.reset();
    require(expected.frames() == options.max_frames && !expected.ended && lookahead_pool_creations == pools_before &&
                live_lookahead_pools.empty(),
            "Greedy lookahead ran without headroom or the capped fixture ended early");
    require(equal(transformer.generate(prompt, options), expected) &&
                lookahead_pool_creations == pools_before + 1 && live_lookahead_pools.empty(),
            "Long greedy lookahead changed codes or retained its pool");

    const auto failures_before = lookahead_pool_failures;
    lookahead_pool_failure = true;
    const auto fallback = transformer.generate(prompt, options);
    lookahead_pool_failure = false;
    require(equal(fallback, expected) && lookahead_pool_failures == failures_before + 1 && live_lookahead_pools.empty(),
            "Long greedy lookahead retried a persistent pool failure or changed codes");

    const auto successful_pools = lookahead_pool_creations;
    options.max_frames = 1;
    static_cast<void>(transformer.generate(prompt, options));
    options.max_frames = 4;
    options.codebooks = 8;
    static_cast<void>(transformer.generate(prompt, options));
    options.codebooks = 32;
    options.audio = {0.8f, 0.92f, 1, 1.0f};
    static_cast<void>(transformer.generate(prompt, options));
    options.audio = {0.0f, 1.0f, 0, 1.0f};
    static_cast<void>(transformer.generate(tokenizer.prompt("The library is open."), options));
    require(lookahead_pool_creations == successful_pools && live_lookahead_pools.empty(),
            "A one-frame, reduced, finite top-one or short greedy request allocated long greedy lookahead");
}

void test_fixed_greedy_replay(moss::Gpu& gpu, moss::Transformer& transformer, const moss::Tokenizer& tokenizer,
                              moss::GenerationOptions options) {
    if (!gpu.supports_fixed_attention_replay() || gpu.device_local_headroom() < 128u * 1024u * 1024u) return;

    std::string text;
    for (unsigned i = 0; i < 44; ++i) text += "The library is open. ";
    const auto prompt = tokenizer.prompt(text);
    options.codebooks = 7;
    options.max_frames = 32;
    options.audio = {0.0f, 1.0f, 0, 1.0f};
    require(prompt.size() >= moss::Gpu::split_attention_min_visible && prompt.size() + options.max_frames <= 512,
            "Fixed greedy replay fixture spans an unexpected cache regime");
    const auto equal = [](const moss::GeneratedCodes& actual, const moss::GeneratedCodes& expected) {
        return actual.codebooks == expected.codebooks && actual.codes == expected.codes &&
               actual.controls == expected.controls && actual.ended == expected.ended;
    };

    const auto before = fixed_pool_creations;
    options.max_frames = 16;
    const auto first_short = transformer.generate(prompt, options);
    require(first_short.frames() == options.max_frames && fixed_pool_creations == before &&
                !gpu.fixed_attention_replay_ready(),
            "A short cold request compiled the fixed attention pipelines");
    std::string late_text;
    for (unsigned i = 0; i < 36; ++i) late_text += "The library is open. ";
    const auto late_prompt = tokenizer.prompt(late_text);
    require(late_prompt.size() + 5 < moss::Gpu::split_attention_min_visible,
            "Cold crossing fixture did not start below the split boundary");
    options.max_frames = static_cast<std::uint32_t>(moss::Gpu::split_attention_min_visible - late_prompt.size() + 11);
    const auto crossed = transformer.generate(late_prompt, options);
    require(crossed.frames() == options.max_frames && fixed_pool_creations == before &&
                !gpu.fixed_attention_replay_ready(),
            "A late cold crossing compiled the fixed attention pipelines");

    options.max_frames = 32;
    reported_headroom = 0;
    const auto expected = transformer.generate(prompt, options);
    reported_headroom.reset();
    require(expected.frames() == options.max_frames && !expected.ended && fixed_pool_creations == before,
            "Fixed greedy replay ran without headroom or the capped fixture ended early");

    const auto groups = (prompt.size() + options.max_frames - 2) / 16 - prompt.size() / 16 + 1;
    require(equal(transformer.generate(prompt, options), expected) && fixed_pool_creations == before + groups &&
                live_fixed_pools.empty() && gpu.fixed_attention_replay_ready(),
            "Fixed greedy replay changed tokens, used the wrong grid groups or retained its pool");

    const auto failures = fixed_pool_failures;
    fixed_pool_failure = true;
    const auto fallback = transformer.generate(prompt, options);
    fixed_pool_failure = false;
    require(equal(fallback, expected) && fixed_pool_failures == failures + 1 && live_fixed_pools.empty(),
            "Fixed greedy replay retried persistent pool failure or changed tokens");

    options.max_frames = 16;
    const auto warm_groups = (prompt.size() + options.max_frames - 2) / 16 - prompt.size() / 16 + 1;
    require(equal(transformer.generate(prompt, options), first_short) &&
                fixed_pool_creations == before + groups + warm_groups && live_fixed_pools.empty(),
            "A short warm request failed to reuse the ready fixed attention pipelines");

    for (const auto top_k : {0u, 1u}) {
        options.audio = {0.8f, 0.92f, top_k, 1.0f};
        const auto before_sampling = fixed_pool_creations;
        const auto failed_before = fixed_pool_failures;
        fixed_pool_failure = true;
        const auto ordinary = transformer.generate(prompt, options);
        fixed_pool_failure = false;
        require(ordinary.frames() == options.max_frames && fixed_pool_creations == before_sampling &&
                    fixed_pool_failures == failed_before + 1 &&
                    equal(transformer.generate(prompt, options), ordinary) &&
                    fixed_pool_creations == before_sampling + warm_groups && live_fixed_pools.empty(),
                "Warm sampled fixed replay changed tokens or failed to reuse the position pipelines");
    }

    options.audio = {0.0f, 1.0f, 0, 1.0f};
    const auto created = fixed_pool_creations;
    options.max_frames = 1;
    static_cast<void>(transformer.generate(prompt, options));
    options.max_frames = 4;
    options.codebooks = 32;
    static_cast<void>(transformer.generate(prompt, options));
    options.audio = {0.8f, 0.92f, 0, 1.0f};
    for (const auto count : {4u, 8u}) {
        options.codebooks = count;
        static_cast<void>(transformer.generate(prompt, options));
    }
    require(fixed_pool_creations == created && live_fixed_pools.empty(),
            "A one-frame, full-codebook greedy or overlapped sampled request allocated fixed greedy replay");
}

void test_sampled_global_replay(moss::Gpu& gpu, moss::Transformer& transformer,
                                std::span<const std::uint32_t> prompt, moss::GenerationOptions options) {
    if (!gpu.supports_global_replay() || !gpu.supports_packed_matrix_tiles() ||
        gpu.device_local_headroom() < (512u << 20)) return;
    options.codebooks = 7;
    options.audio = {0.8f, 0.92f, 0, 1.0f};
    options.max_frames = 12;
    // A preceding greedy request prepares both regular position-reading shaders,
    // including on a driver with an empty pipeline cache.
    auto prime = options;
    prime.audio.temperature = 0.0f;
    static_cast<void>(transformer.generate(prompt, prime));
    unsigned attempts = short_replay_pool_attempts;
    const auto expected = transformer.generate(prompt, options);
    require(short_replay_pool_attempts == ++attempts, "Sampled global replay did not record once");
    fail_short_replay_pool = true;
    const auto recovered = transformer.generate(prompt, options);
    fail_short_replay_pool = false;
    require(short_replay_pool_attempts == ++attempts && recovered.codes == expected.codes &&
                recovered.controls == expected.controls && recovered.ended == expected.ended,
            "Rejected sampled global replay changed output or retried within the request");
    options.max_frames = 8;
    static_cast<void>(transformer.generate(prompt, options));
    require(short_replay_pool_attempts == attempts, "A short cap recorded sampled global replay");
}

void test_grouped_cache_recovery(moss::Gpu& gpu, moss::Transformer& transformer,
                                 std::span<const std::uint32_t> prompt, moss::GenerationOptions options) {
    if (!gpu.supports_packed_matrix_tiles() || gpu.device_local_headroom() < (512u << 20)) return;
    options.max_frames = 4;
    const auto bytes = (prompt.size() + options.max_frames - 1) * 1024 * sizeof(std::uint16_t);
    if (gpu.try_allocate_storage_group(bytes, 56).empty()) return;
    const auto expected = transformer.generate(prompt, options);
    next_fault = Fault::GroupBinding;
    const auto recovered = transformer.generate(prompt, options);
    require(next_fault == Fault::None, "Grouped cache binding fault was not reached");
    require(recovered.codes == expected.codes && recovered.controls == expected.controls &&
                recovered.ended == expected.ended, "Separate cache fallback changed generation");
}

void test_one_frame_cache(moss::Gpu& gpu, moss::Transformer& transformer, const moss::Tokenizer& tokenizer,
                          moss::GenerationOptions options, bool long_fp16 = false) {
    constexpr std::uint64_t mib = 1024 * 1024;
    const auto required = (long_fp16 ? 2048 : 512) * mib;
    if (!gpu.supports_packed_matrix_tiles() || gpu.device_local_headroom() < required) return;
    std::string text;
    for (unsigned i = 0; i < (long_fp16 ? 1000u : 200u); ++i) text += "The library is open. ";
    const auto prompt = tokenizer.prompt(text);
    if (long_fp16) require(prompt.size() > 4096 && prompt.size() <= 16384, "Expected an extended prompt fixture");
    else require(prompt.size() >= 768 && prompt.size() <= 4096, "Expected a layer-major prefill fixture");
    options.max_frames = 1;
    options.audio = {0.8f, 0.92f, 0, 1.0f};
    const auto run = [&](VkDeviceSize headroom) {
        reported_headroom = headroom;
        targeted_allocation_bytes = prompt.size() * 1024u * sizeof(std::uint16_t);
        matching_allocations = 0;
        fail_from_match = std::numeric_limits<unsigned>::max();
        auto generated = transformer.generate(prompt, options);
        targeted_allocation_bytes = 0;
        reported_headroom.reset();
        return std::pair{std::move(generated), matching_allocations};
    };
    const auto [previous, ordinary] = run((long_fp16 ? 4096 : 256) * mib);
    const auto [current, shared] = run((long_fp16 ? 512 : 1024) * mib);
    require(ordinary >= 56 && shared >= 2 && shared + 54 == ordinary,
            "One-frame prefill did not reuse its two KV buffers across the global layers");
    require(previous.frames() == 1 && previous.codes == current.codes && previous.controls == current.controls &&
                previous.ended == current.ended, "Single-frame cache sharing changed synthesis");
}

void test_short_tail_cache(moss::Gpu& gpu, moss::Transformer& transformer, const moss::Tokenizer& tokenizer,
                           moss::GenerationOptions options) {
    if (!gpu.supports_packed_matrix_tiles() || gpu.device_local_headroom() < 512u * 1024u * 1024u) return;
    std::string text;
    for (unsigned i = 0; i < 110; ++i) text += "The library is open. ";
    const auto prompt = tokenizer.prompt(text);
    require(prompt.size() > 512 && prompt.size() < 1000, "Short-tail fixture requires a long prompt");
    options.max_frames = 3;
    options.audio = {0.0f, 1.0f, 0, 1.0f};
    reported_headroom = 256u * 1024u * 1024u;
    const auto expected = transformer.generate(prompt, options);
    require(expected.frames() == options.max_frames, "Short-tail fixture ended before cache growth");
    // A failure on the second block keeps the first block alive. The remaining
    // layers use individual allocations without changing any generation rows.
    const auto bytes = (prompt.size() + options.max_frames - 1) * 1024u * sizeof(std::uint16_t);
    const auto per_block = moss::Gpu::maximum_storage_group_bytes / (2 * bytes);
    reported_headroom = 1024u * 1024u * 1024u;
    if (per_block && per_block < 28 && !gpu.try_allocate_storage_group(bytes, 2 * per_block).empty()) {
        failed_group_binding_index = 2;
        group_bindings = 0;
        const auto partial = transformer.generate(prompt, options);
        failed_group_binding_index = 0;
        require(group_bindings == 2 && partial.codes == expected.codes && partial.controls == expected.controls &&
                    partial.ended == expected.ended, "Partial grouped cache recovery changed generation");
    }


    reported_headroom = 1024u * 1024u * 1024u;
    for (const auto status : {VK_ERROR_OUT_OF_DEVICE_MEMORY, VK_ERROR_TOO_MANY_OBJECTS}) {
        // Exercise the per-layer allocator retry even when the driver allows grouping.
        failed_group_binding_index = 1;
        group_bindings = 0;
        targeted_allocation_bytes = (prompt.size() + options.max_frames - 1) * 1024u * sizeof(std::uint16_t);
        matching_allocations = 0;
        fail_from_match = 5;
        one_shot_allocation_fault = status;
        const auto actual = transformer.generate(prompt, options);
        failed_group_binding_index = 0;
        require(!one_shot_allocation_fault && matching_allocations == 5,
                "The short-tail cache did not attempt its full initial layout");
        require(actual.codes == expected.codes && actual.controls == expected.controls && actual.ended == expected.ended,
                "Short-tail cache recovery changed generation");
    }
    reported_headroom.reset();
}

void test_conditioning_updates(moss::Transformer& transformer, std::span<const std::uint32_t> prompt,
                               const moss::GenerationOptions& base) {
    auto different = base;
    different.speaker = 7;
    different.emotion = 1;
    different.energy = 0.85f;
    std::array changes{base, base, base};
    changes[0].speaker = 35;
    changes[1].emotion = 3;
    changes[2].energy = 0.35f;

    const auto generate_with_allocation_count = [&](const moss::GenerationOptions& options, unsigned fault_at) {
        // One modulation upload contains 2 x 2048 FP32 coefficients.
        targeted_allocation_bytes = 4096 * sizeof(float);
        matching_allocations = 0;
        fail_from_match = fault_at;
        try {
            auto codes = transformer.generate(prompt, options);
            targeted_allocation_bytes = 0;
            return std::pair{std::move(codes), matching_allocations};
        } catch (...) {
            targeted_allocation_bytes = 0;
            throw;
        }
    };
    const auto exact = [](const moss::GeneratedCodes& actual, const moss::GeneratedCodes& reference) {
        return actual.controls == reference.controls && actual.codes == reference.codes &&
               actual.ended == reference.ended;
    };

    const auto unchanged = transformer.generate(prompt, base);
    constexpr auto no_failure = std::numeric_limits<unsigned>::max();
    for (const auto& update : changes) {
        // Force both groups to rebuild, then reach the same target by changing only one key.
        static_cast<void>(transformer.generate(prompt, different));
        const auto [expected, full_allocations] = generate_with_allocation_count(update, no_failure);
        static_cast<void>(transformer.generate(prompt, base));
        const auto [actual, partial_allocations] = generate_with_allocation_count(update, no_failure);
        require(full_allocations == partial_allocations + 14, "One control change did not reuse half the modulation buffers");
        require(exact(actual, expected), "A partial conditioning update changed the generated codes");

        static_cast<void>(transformer.generate(prompt, base));
        try {
            static_cast<void>(generate_with_allocation_count(update, 3));
            require(false, "Expected conditioning update allocation failure");
        } catch (const moss::GpuOutOfMemory&) {
            require(matching_allocations == 3, "Conditioning fault was not reached after two successful allocations");
        }
        require(exact(transformer.generate(prompt, base), unchanged), "Failed update damaged the previous conditioning");
        require(exact(transformer.generate(prompt, update), expected), "Conditioning retry changed the generated codes");
    }
    require(exact(transformer.generate(prompt, base), unchanged), "Returning to earlier controls changed the generated codes");
}

void test_cpu_gate_retry(moss::Gpu& gpu, moss::DType precision) {
    if (!gpu.supports_cpu_gated_projection()) return;

    constexpr std::uint32_t rows = 8960, columns = 1536;
    const bool fp16 = precision == moss::DType::F16;
    const auto size = std::size_t{rows} * columns;
    std::vector<std::uint16_t> gate_half(fp16 ? size : 0), up_half(gate_half.size());
    std::vector<std::int8_t> gate_byte(fp16 ? 0 : size), up_byte(gate_byte.size());
    std::vector<float> scales(fp16 ? 0 : rows, 0.03125f);
    for (std::uint32_t row = 0; row < rows; ++row) {
        const auto gate_index = std::size_t{row} * columns + row % columns;
        const auto up_index = std::size_t{row} * columns + (row + 1u) % columns;
        if (fp16) {
            gate_half[gate_index] = 0x3400;
            up_half[up_index] = 0x3800;
        } else {
            gate_byte[gate_index] = 8;
            up_byte[up_index] = 16;
        }
    }
    const moss::Tensor gate{precision, {rows, columns},
        fp16 ? std::as_bytes(std::span(gate_half)) : std::as_bytes(std::span(gate_byte)), scales};
    const moss::Tensor up{precision, {rows, columns},
        fp16 ? std::as_bytes(std::span(up_half)) : std::as_bytes(std::span(up_byte)), scales};
    gpu.prepare_projection(gate);
    gpu.prepare_projection(up);
    const auto input = gpu.allocate(columns * sizeof(float), true);
    const auto output = gpu.allocate(rows * sizeof(float), true);
    const auto scratch = gpu.allocate(rows * sizeof(float));
    std::array<float, columns> ones;
    ones.fill(1.f);
    const std::array<float, columns> zeros{};
    const auto source = gpu.upload(std::as_bytes(std::span(ones)));

    const auto capture = [&](Fault failure) {
        gpu.begin_reusable(4, 14);
        const std::array produce{columns, 0u, 0u};
        gpu.dispatch("tts_element.comp", std::array{input, source, source},
                     std::as_bytes(std::span(produce)), columns / 128u);
        next_fault = failure;
        const bool fused = gpu.try_record_gated_projection(gate, up, input, output);
        require(fused == (!fp16 || failure == Fault::None) && next_fault == Fault::None,
                "Software gate capture did not recover from an injected resource failure");
        if (!fused) {
            gpu.record_independent_projects(std::array{moss::ProjectionTarget{gate, output},
                                                       moss::ProjectionTarget{up, scratch}}, input);
            const std::array activate{rows, 0u, 1u};
            gpu.dispatch("tts_element.comp", std::array{output, scratch, source},
                         std::as_bytes(std::span(activate)), (rows + 127u) / 128u);
        }
        return gpu.finish_reusable();
    };
    const auto replay = [&](const moss::GpuRecording& recording) {
        gpu.write(input, std::as_bytes(std::span(zeros)));
        gpu.replay(recording);
        std::vector<std::uint32_t> result(rows);
        gpu.read(output, std::as_writable_bytes(std::span(result)));
        return result;
    };
    const auto failed_layout = capture(Fault::GateLayout);
    const auto failed_descriptor = capture(Fault::GateSet);
    const auto retried = capture(Fault::None);
    const auto expected = replay(failed_layout);
    require(std::ranges::none_of(expected, [](std::uint32_t value) { return value == 0; }),
            "Earlier producer command was lost during optional gate capture");
    require(replay(failed_descriptor) == expected && replay(retried) == expected,
            "Software gate capture recovery changed its raw projection");
    gpu.clear_resident();
}

#if defined(__x86_64__) || defined(_M_X64)
void test_cpu_compact_gate_scales(moss::Gpu& gpu, const moss::TensorStore& model) {
    if (!gpu.supports_cpu_gated_projection()) return;
    for (const auto* name : {"speech_embedding_to_local_mlp", "local_to_speech_embedding_mlps.0",
                             "model.language_model.layers.0.mlp"}) {
        const std::string prefix(name);
        const auto& gate = model.at(prefix + ".gate_proj.weight");
        const auto& up = model.at(prefix + ".up_proj.weight");
        const auto rows = gate.shape[0], cols = gate.shape[1];
        std::vector<float> input_data(cols);
        for (std::uint32_t i = 0; i < cols; ++i) input_data[i] = static_cast<float>(static_cast<int>(i % 61) - 30) / 32.0f;
        const auto input = gpu.upload(std::as_bytes(std::span(input_data)));
        const auto output = gpu.allocate(rows * sizeof(float), true);
        const auto scratch = gpu.allocate(rows * sizeof(float));

        const auto run = [&](const moss::Tensor& a, const moss::Tensor& b, bool attempt, bool expect_fused) {
            gpu.prepare_projection(a);
            gpu.prepare_projection(b);
            gpu.begin();
            const bool fused = attempt && gpu.try_record_gated_projection(a, b, input, output);
            require(fused == expect_fused, "Unexpected compact CPU routing for real INT8 scales");
            if (!fused) {
                const std::array projections{moss::ProjectionTarget{a, output}, moss::ProjectionTarget{b, scratch}};
                gpu.record_independent_projects(projections, input);
                const std::array activate{a.shape[0], 0u, 1u};
                gpu.dispatch("tts_element.comp", std::array{output, scratch, input},
                             std::as_bytes(std::span(activate)), a.shape[0] / 128 + (a.shape[0] % 128 != 0));
            }
            gpu.submit();
            std::vector<std::uint32_t> result(a.shape[0]);
            gpu.read(output, std::as_writable_bytes(std::span(result)));
            return result;
        };
        const auto original = run(gate, up, false, false);
        require(original == run(gate, up, true, true), "A real compact CPU INT8 gate changed output");

        const auto test_scale = [&](std::uint32_t bits, bool expect_fused) {
            auto probe = gate;
            std::vector<float> scales(gate.scales.begin(), gate.scales.end());
            scales.front() = std::bit_cast<float>(bits);
            probe.scales = scales;
            const auto expected = run(probe, up, false, false);
            require(expected == run(probe, up, true, expect_fused),
                    "Compact CPU INT8 scale fallback changed original output bits");
            gpu.clear_resident();
        };
        test_scale(0x80000001u, true);
        test_scale(0xff830abcu, false);
        test_scale(0x7f800000u, false);

        for (const auto [near_rows, near_cols] : {std::pair{rows - 4, cols}, std::pair{rows, cols - 4}}) {
            const auto reshape = [&](moss::Tensor t) {
                t.shape = {near_rows, near_cols};
                t.data = t.data.first(std::size_t{near_rows} * near_cols);
                t.scales = t.scales.first(near_rows);
                return t;
            };
            const auto near_gate = reshape(gate), near_up = reshape(up);
            const auto expected = run(near_gate, near_up, false, false);
            require(expected == run(near_gate, near_up, true, false),
                    "A neighboring CPU gate geometry changed the stock result");
            gpu.clear_resident();
        }
    }
}
#endif

void test_resident_retention(moss::Gpu& gpu) {
    const std::array<float, 6> values{};
    const auto upload = [&](std::span<const float> slice) {
        const moss::Tensor tensor{moss::DType::F32, {static_cast<std::uint32_t>(slice.size())},
                                  std::as_bytes(slice), {}};
        const auto before = buffer_creations.load();
        static_cast<void>(gpu.resident(tensor));
        return buffer_creations.load() != before;
    };
    const auto all = std::span(values);
    const auto kept = all.subspan(2, 2);
    const auto before = all.subspan(1, 2);
    const auto after = all.subspan(3, 2);
    for (auto slice : {kept, before, after}) require(upload(slice), "Expected initial resident upload");
    require(gpu.retain_resident(std::as_bytes(kept), 0), "Discarded an entire retained mapping");
    require(!upload(kept), "Reloaded a fully contained slice");
    require(upload(before) && upload(after), "Kept a slice crossing the source boundary");
    require(!gpu.retain_resident(std::as_bytes(kept), std::numeric_limits<std::size_t>::max()),
            "Kept resident weights under an unsatisfiable reserve");
    require(upload(kept), "Failed to reload a slice released under pressure");
    gpu.clear_resident();
}

void test_cpu_norm_cache_retry(moss::Gpu& gpu) {
    if (!gpu.supports_cpu_norm_cache()) return;
    constexpr std::uint32_t width = 128, query_heads = 16, key_heads = 8;
    constexpr auto query_count = width * query_heads;
    constexpr auto cache_count = width * key_heads;
    const auto upload = [&](const auto& data) { return gpu.upload(std::as_bytes(std::span(data))); };
    const auto ones = upload(std::vector<float>(query_count, 1.0f));
    const auto norm = upload(std::vector<float>(width, 1.0f));
    const auto values = upload(std::vector<float>(cache_count, -0.25f));
    const auto run = [&](std::optional<VkResult> fault) {
        const auto query = upload(std::vector<float>(query_count));
        const auto key = upload(std::vector<float>(cache_count, 0.5f));
        const auto keys = gpu.allocate(cache_count * sizeof(std::uint16_t));
        const auto cache_values = gpu.allocate(cache_count * sizeof(std::uint16_t));
        const std::array bindings{query, key, values, norm, norm, keys, cache_values, norm};
        gpu.begin_reusable(4, 15);
        constexpr std::array add{query_count, 0u, 0u};
        gpu.dispatch("tts_element.comp", std::array{query, ones, ones}, std::as_bytes(std::span(add)), query_heads);
        bool fused = false;
        if (fault) {
            optional_set_fault = *fault;
            fused = gpu.try_record_cpu_norm_cache(bindings, 1, 0, false);
            require(fused == (*fault == VK_SUCCESS) && optional_set_fault == VK_SUCCESS,
                    "CPU norm/cache descriptor fault did not reach the optional recording");
        }
        if (!fused) {
            constexpr std::array normalize{width, 1u, 0u}, cache{1u, 0u, 0u};
            gpu.dispatch("tts_norm.comp", std::array{query, norm, query}, std::as_bytes(std::span(normalize)), query_heads);
            gpu.dispatch("tts_norm.comp", std::array{key, norm, key}, std::as_bytes(std::span(normalize)), key_heads);
            gpu.dispatch("tts_cache.comp", std::array{query, key, values, keys, cache_values, norm},
                         std::as_bytes(std::span(cache)), 2);
        }
        gpu.replay(gpu.finish_reusable());
        const auto read = [&](const moss::GpuBuffer& buffer) {
            std::vector<std::uint32_t> result(buffer.size() / sizeof(std::uint32_t));
            gpu.read(buffer, std::as_writable_bytes(std::span(result)));
            return result;
        };
        return std::array{read(query), read(keys), read(cache_values)};
    };
    const auto reference = run(std::nullopt);
    require(reference[0].front() != 0, "Norm/cache test did not execute the earlier producer");
    for (const auto fault : {VK_ERROR_OUT_OF_POOL_MEMORY, VK_ERROR_FRAGMENTED_POOL, VK_ERROR_OUT_OF_HOST_MEMORY, VK_SUCCESS}) {
        require(run(fault) == reference, "CPU norm/cache descriptor fallback or retry changed raw output");
    }
}

void test_cpu_attention_retry(moss::Gpu& gpu) {
    if (!gpu.supports_cpu_attention()) return;
    constexpr auto visible = moss::Gpu::cpu_attention_min_visible;
    constexpr unsigned head_count = 16, query_count = head_count * 128;
    const std::array<float, query_count> zeros{};
    std::array<float, query_count> producer;
    producer.fill(0.25f);
    std::vector<std::uint32_t> cache(visible * 512, 0x30003400u);
    const auto source = gpu.upload(std::as_bytes(std::span(producer)));
    const auto keys = gpu.upload(std::as_bytes(std::span(cache)));
    for (unsigned i = 0; i < cache.size(); i += 2) cache[i] = 0x38002c00u;
    const auto values = gpu.upload(std::as_bytes(std::span(cache)));
    const auto run = [&](std::optional<VkResult> fault) {
        const auto q = gpu.upload(std::as_bytes(std::span(zeros)));
        const auto output = gpu.allocate(sizeof(float) * query_count, true);
        gpu.begin_reusable(2, 7);
        constexpr std::array add{query_count, 1u, 0u};
        gpu.dispatch("tts_element.comp", std::array{q, source, source}, std::as_bytes(std::span(add)), head_count);
        bool accelerated = false;
        if (fault) {
            optional_set_fault = *fault;
            accelerated = gpu.try_record_cpu_attention(q, keys, values, output, visible - 1, 1);
            require(accelerated == (*fault == VK_SUCCESS) && optional_set_fault == VK_SUCCESS,
                    "Long CPU attention did not consume the optional descriptor failure");
        }
        if (!accelerated) {
            constexpr std::array push{visible - 1};
            gpu.dispatch("tts_attention.comp", std::array{q, keys, values, output}, std::as_bytes(std::span(push)), head_count);
        }
        gpu.replay(gpu.finish_reusable());
        std::array<float, query_count> query{};
        gpu.read(q, std::as_writable_bytes(std::span(query)));
        require(query == producer, "Long CPU attention lost an earlier producer during descriptor recovery");
        std::array<std::uint32_t, query_count> result{};
        gpu.read(output, std::as_writable_bytes(std::span(result)));
        return result;
    };
    const auto reference = run(std::nullopt);
    for (const auto fault : {VK_ERROR_OUT_OF_POOL_MEMORY, VK_ERROR_FRAGMENTED_POOL, VK_ERROR_OUT_OF_HOST_MEMORY, VK_SUCCESS}) {
        require(run(fault) == reference, "Long CPU attention fallback or retry changed output");
    }
}

void test_split_attention_retry(moss::Gpu& gpu) {
    if (gpu.is_cpu()) return;
    constexpr std::uint32_t visible = 273, heads = 16, width = 128;
    const std::array<float, heads * width> query{};
    const std::vector<std::uint32_t> keys(visible * heads * width / 4, 0);
    const std::vector<std::uint32_t> values(keys.size(), 0x34003400u);
    const auto q = gpu.upload(std::as_bytes(std::span(query)));
    const auto k = gpu.upload(std::as_bytes(std::span(keys)));
    const auto v = gpu.upload(std::as_bytes(std::span(values)));
    const auto scratch = gpu.allocate(visible * heads * sizeof(float));
    const auto output = gpu.allocate(query.size() * sizeof(float), true);
    const auto split = [&] { return gpu.try_record_split_attention(q, k, v, scratch, output, visible); };
    gpu.begin();
    const bool supported = split();
    gpu.cancel();
    if (!supported) return;

    const auto exact = [&] {
        std::array<float, heads * width> samples{};
        gpu.read(output, std::as_writable_bytes(std::span(samples)));
        require(std::ranges::all_of(samples, [](float value) { return value == 0.25f; }),
                "Attention recovery changed output");
    };

    gpu.begin();
    attention_sets_until_oom = 2;
    require(!split() && attention_sets_until_oom == 0, "Second attention descriptor failure did not fall back");
    const std::array push{visible - 1};
    gpu.dispatch("tts_attention.comp", std::array{q, k, v, output}, std::as_bytes(std::span(push)), heads);
    gpu.submit();
    exact();

    gpu.begin();
    require(split(), "Split attention did not retry after a pre-submit descriptor failure");
    gpu.submit();
    exact();
}

}  // namespace

extern "C" {

decltype(vkCreateDescriptorPool) __real_vkCreateDescriptorPool;
decltype(vkDestroyDescriptorPool) __real_vkDestroyDescriptorPool;
decltype(vkCreateDescriptorSetLayout) __real_vkCreateDescriptorSetLayout;
decltype(vkDestroyDescriptorSetLayout) __real_vkDestroyDescriptorSetLayout;
decltype(vkAllocateDescriptorSets) __real_vkAllocateDescriptorSets;
decltype(vkBindBufferMemory2) __real_vkBindBufferMemory2;
decltype(vkCreateBuffer) __real_vkCreateBuffer;
decltype(vkDestroyBuffer) __real_vkDestroyBuffer;
decltype(vkAllocateMemory) __real_vkAllocateMemory;
decltype(vkMapMemory) __real_vkMapMemory;
decltype(vkGetPhysicalDeviceMemoryProperties2) __real_vkGetPhysicalDeviceMemoryProperties2;
decltype(vkGetFenceStatus) __real_vkGetFenceStatus;
decltype(vkWaitForFences) __real_vkWaitForFences;
decltype(vkQueueWaitIdle) __real_vkQueueWaitIdle;

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkCreateDescriptorPool(
    VkDevice device, const VkDescriptorPoolCreateInfo* info, const VkAllocationCallbacks* alloc, VkDescriptorPool* pool) {
    const bool local_pool = info->maxSets >= 96 && info->maxSets < 2048 &&
                            (info->maxSets <= 104 || info->maxSets % 96 == 0);
    const bool audio_pool_failure = local_pool && info->maxSets > 96 && audio_pools_until_failure &&
                                    --audio_pools_until_failure == 0;
    const bool lookahead_pool = info->maxSets == 28 * 24 + 1 && info->poolSizeCount == 1 &&
                                info->pPoolSizes[0].descriptorCount == 28 * 144 + 3;
    const bool lookahead_failed = lookahead_pool && lookahead_pool_failure;
    if (lookahead_failed) ++lookahead_pool_failures;
    if (info->maxSets == 28 * 24 + 1 && info->poolSizeCount == 1 &&
        info->pPoolSizes[0].descriptorCount == 28 * 96 + 3) {
        ++short_replay_pool_attempts;
        if (fail_short_replay_pool) {
            *pool = poisoned_handle<VkDescriptorPool>();
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
    }
    const bool fixed_pool = info->maxSets == 28 * 24 + 1 && info->poolSizeCount == 1 &&
                            info->pPoolSizes[0].descriptorCount == 28 * 112 + 3;
    const bool fixed_failed = fixed_pool && fixed_pool_failure;
    if (fixed_failed) ++fixed_pool_failures;
    if (take(Fault::Pool) || audio_pool_failure || lookahead_failed || fixed_failed) {
        *pool = poisoned_handle<VkDescriptorPool>();
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const auto result = __real_vkCreateDescriptorPool(device, info, alloc, pool);
    if (result == VK_SUCCESS && local_pool) {
        ++local_pool_creations;
        live_local_pools.insert(*pool);
    }
    if (result == VK_SUCCESS && lookahead_pool) {
        ++lookahead_pool_creations;
        live_lookahead_pools.insert(*pool);
    }
    if (result == VK_SUCCESS && fixed_pool) {
        ++fixed_pool_creations;
        live_fixed_pools.insert(*pool);
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL __wrap_vkDestroyDescriptorPool(
    VkDevice device, VkDescriptorPool pool, const VkAllocationCallbacks* alloc) {
    if (pool == poisoned_handle<VkDescriptorPool>()) std::abort();
    local_pool_destructions += live_local_pools.erase(pool) != 0;
    live_lookahead_pools.erase(pool);
    live_fixed_pools.erase(pool);
    __real_vkDestroyDescriptorPool(device, pool, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkCreateDescriptorSetLayout(
    VkDevice device, const VkDescriptorSetLayoutCreateInfo* info, const VkAllocationCallbacks* alloc,
    VkDescriptorSetLayout* layout) {
    if ((info->bindingCount == 2 && take(Fault::TextLayout)) ||
        (info->bindingCount == 6 && take(Fault::GateLayout))) {
        *layout = poisoned_handle<VkDescriptorSetLayout>();
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    return __real_vkCreateDescriptorSetLayout(device, info, alloc, layout);
}

VKAPI_ATTR void VKAPI_CALL __wrap_vkDestroyDescriptorSetLayout(
    VkDevice device, VkDescriptorSetLayout layout, const VkAllocationCallbacks* alloc) {
    if (layout == poisoned_handle<VkDescriptorSetLayout>()) std::abort();
    __real_vkDestroyDescriptorSetLayout(device, layout, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkAllocateDescriptorSets(
    VkDevice device, const VkDescriptorSetAllocateInfo* info, VkDescriptorSet* sets) {
    if (optional_set_fault != VK_SUCCESS) {
        *sets = poisoned_handle<VkDescriptorSet>();
        return std::exchange(optional_set_fault, VK_SUCCESS);
    }
    if (take(Fault::GateSet) || (attention_sets_until_oom && --attention_sets_until_oom == 0)) {
        *sets = poisoned_handle<VkDescriptorSet>();
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    return __real_vkAllocateDescriptorSets(device, info, sets);
}

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkBindBufferMemory2(
    VkDevice device, std::uint32_t count, const VkBindBufferMemoryInfo* bindings) {
    if (failed_group_binding_index && ++group_bindings == failed_group_binding_index) {
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    if (count == 56 && take(Fault::GroupBinding)) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    return __real_vkBindBufferMemory2(device, count, bindings);
}

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkCreateBuffer(
    VkDevice device, const VkBufferCreateInfo* info, const VkAllocationCallbacks* alloc, VkBuffer* buffer) {
    ++buffer_creations;
    if (take(Fault::Buffer)) {
        *buffer = poisoned_handle<VkBuffer>();
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    return __real_vkCreateBuffer(device, info, alloc, buffer);
}

VKAPI_ATTR void VKAPI_CALL __wrap_vkDestroyBuffer(
    VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* alloc) {
    if (buffer == poisoned_handle<VkBuffer>()) std::abort();
    __real_vkDestroyBuffer(device, buffer, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkAllocateMemory(
    VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* alloc, VkDeviceMemory* memory) {
    const bool targeted = targeted_allocation_bytes && info->allocationSize >= targeted_allocation_bytes &&
                          info->allocationSize - targeted_allocation_bytes < 65536 &&
                          ++matching_allocations >= fail_from_match;
    if (targeted && one_shot_allocation_fault) {
        const auto status = *one_shot_allocation_fault;
        one_shot_allocation_fault.reset();
        targeted_allocation_bytes = 0;
        *memory = poisoned_handle<VkDeviceMemory>();
        return status;
    }
    if (take(Fault::Allocation) || targeted) {
        *memory = poisoned_handle<VkDeviceMemory>();
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    return __real_vkAllocateMemory(device, info, alloc, memory);
}

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkMapMemory(
    VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags,
    void** data) {
    if (take(Fault::Map)) return VK_ERROR_MEMORY_MAP_FAILED;
    return __real_vkMapMemory(device, memory, offset, size, flags, data);
}

VKAPI_ATTR void VKAPI_CALL __wrap_vkGetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice device, VkPhysicalDeviceMemoryProperties2* properties) {
    __real_vkGetPhysicalDeviceMemoryProperties2(device, properties);
    if (!reported_headroom) return;
    for (auto* next = static_cast<VkBaseOutStructure*>(properties->pNext); next; next = next->pNext) {
        if (next->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) continue;
        auto* budget = reinterpret_cast<VkPhysicalDeviceMemoryBudgetPropertiesEXT*>(next);
        for (std::uint32_t heap = 0; heap < properties->memoryProperties.memoryHeapCount; ++heap) {
            budget->heapBudget[heap] = budget->heapUsage[heap] + *reported_headroom;
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkWaitForFences(
    VkDevice device, std::uint32_t count, const VkFence* fences, VkBool32 all, std::uint64_t timeout) {
    if (wait_failures) {
        --wait_failures;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    const auto result = __real_vkWaitForFences(device, count, fences, all, timeout);
    if (result == VK_SUCCESS && take(Fault::DeviceLost)) return VK_ERROR_DEVICE_LOST;
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkQueueWaitIdle(VkQueue queue) {
    ++queue_drains;
    if (drain_failures) {
        --drain_failures;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    return __real_vkQueueWaitIdle(queue);
}

VKAPI_ATTR VkResult VKAPI_CALL __wrap_vkGetFenceStatus(VkDevice device, VkFence fence) {
    if (fence_queries_not_ready) {
        --fence_queries_not_ready;
        return VK_NOT_READY;
    }
    return __real_vkGetFenceStatus(device, fence);
}

}  // extern "C"

int main(int argc, char** argv) {
    try {
        const bool fp16_cache = argc == 5 && std::string_view(argv[2]) == "gpu" &&
                                std::string_view(argv[4]) == "fp16-layer-cache";
        if (argc != 2 && argc != 4 && !fp16_cache) return 2;
        const auto preference = argc >= 4 && std::string_view(argv[2]) == "gpu" ? moss::DevicePreference::Gpu
                                                                               : moss::DevicePreference::Cpu;
        moss::Gpu gpu(argv[1], preference);
        if (fp16_cache) {
            const std::filesystem::path assets(argv[3]);
            const moss::TensorStore model(assets / "tts-f16");
            const moss::Tokenizer tokenizer(assets);
            moss::Transformer transformer(model, gpu);
            test_one_frame_cache(gpu, transformer, tokenizer, {});
            test_one_frame_cache(gpu, transformer, tokenizer, {}, true);
            std::cout << "FP16 one-frame cache checks passed on " << gpu.device_name() << '\n';
            return 0;
        }

        next_fault = Fault::Pool;
        try {
            gpu.begin_reusable(1);
            require(false, "Expected descriptor pool allocation failure");
        } catch (const moss::GpuOutOfMemory&) {
            require(next_fault == Fault::None, "Descriptor pool allocation fault was not reached");
        }

        next_fault = Fault::Buffer;
        try {
            static_cast<void>(gpu.allocate(sizeof(float)));
            require(false, "Expected buffer allocation failure");
        } catch (const moss::GpuOutOfMemory&) {
            require(next_fault == Fault::None, "Buffer allocation fault was not reached");
        }

        next_fault = Fault::Map;
        try {
            static_cast<void>(gpu.allocate(sizeof(float), true));
            require(false, "Expected host mapping failure");
        } catch (const moss::GpuResourceUnavailable&) {
            require(next_fault == Fault::None, "Host mapping fault was not reached");
        }
        require(gpu.allocate(sizeof(float), true).host_visible(), "Host mapping retry did not succeed");
        test_split_attention_retry(gpu);
        test_cpu_gate_retry(gpu, moss::DType::F16);
        test_cpu_gate_retry(gpu, moss::DType::I8);
        test_resident_retention(gpu);
        test_cpu_norm_cache_retry(gpu);
        test_cpu_attention_retry(gpu);

        gpu.begin_reusable(1);
        const auto recording = gpu.finish_reusable();
        const auto verify_wait_failure = [&](unsigned expected_drains) {
            try {
                gpu.replay(recording);
                require(false, "Expected fence wait failure");
            } catch (const moss::GpuResourceUnavailable&) {
                throw std::runtime_error("A submitted fence error triggered a resource fallback");
            } catch (const std::runtime_error& error) {
                require(!wait_failures && !drain_failures && !fence_queries_not_ready &&
                            queue_drains == expected_drains,
                        "The failed wait did not confirm submission completion");
                require(std::string_view(error.what()).find("Wait for Vulkan replay") != std::string_view::npos,
                        "The Vulkan wait failure was lost");
            }
            gpu.replay(recording);
        };
        wait_failures = 1;
        verify_wait_failure(1);
        wait_failures = 2;
        drain_failures = 2;
        fence_queries_not_ready = 2;
        verify_wait_failure(3);

        unsigned host_calls = 0;
        const auto host_failure = [&] {
            ++host_calls;
            throw std::range_error("Host verification failed");
        };
        try {
            gpu.replay(recording, host_failure);
            require(false, "Expected host verification error");
        } catch (const std::range_error& error) {
            require(std::string_view(error.what()) == "Host verification failed" && host_calls == 1,
                    "Replay lost the host exception");
        }
        gpu.replay(recording, [&] { ++host_calls; });
        require(host_calls == 2, "Replay after the host exception did not run");

        // The optional asset-backed run proves the greedy text capture retries a host route
        // before any failed recording can submit work or consume sampling state.
        if (argc == 4) {
            const std::filesystem::path assets(argv[3]);
            const moss::TensorStore model(assets / "tts-int8");
#if defined(__x86_64__) || defined(_M_X64)
            test_cpu_compact_gate_scales(gpu, model);
#endif
            const moss::Tokenizer tokenizer(assets);
            moss::Transformer transformer(model, gpu);
            moss::GenerationOptions options;
            options.max_frames = 2;
            options.audio.temperature = 0;
            const auto prompt = tokenizer.prompt("The library is open.");
            next_fault = Fault::TextLayout;
            const auto fallback = transformer.generate(prompt, options);
            require(next_fault == Fault::None, "Greedy text fault was not reached");
            const auto reference = transformer.generate(prompt, options);
            const auto check_codes = [&](const moss::GeneratedCodes& actual, const char* context) {
                require(actual.codes == reference.codes && actual.controls == reference.controls &&
                            actual.ended == reference.ended,
                        context);
            };
            check_codes(fallback, "Greedy text capture fallback changed generated codes");
            if (gpu.supports_packed_matrix_tiles() && gpu.device_local_headroom() > 128u * 1024u * 1024u) {
                targeted_allocation_bytes = prompt.size() * 2048 * sizeof(float);
                matching_allocations = 0;
                fail_from_match = 2;
                check_codes(transformer.generate(prompt, options), "Expanded prompt scratch fallback changed codes");
                targeted_allocation_bytes = 0;
                require(matching_allocations >= 2, "The optional larger prompt scratch fault was not reached");
            }
            if (gpu.supports_global_replay() && gpu.device_local_headroom() > 128u * 1024u * 1024u) {
                auto longer = options;
                longer.max_frames = 3;
                const auto expected = transformer.generate(prompt, longer);
                const auto existing_locals = local_pool_creations;
                next_fault = Fault::Pool;
                const auto actual = transformer.generate(prompt, longer);
                require(actual.codes == expected.codes && actual.controls == expected.controls && actual.ended == expected.ended,
                        "Global recording allocation fallback changed codes");
                require(next_fault == Fault::None && existing_locals == local_pool_creations,
                        "The failed global recording unexpectedly recaptured the local model");
            }
            const auto previous_pool_creations = local_pool_creations;
            check_codes(transformer.generate(prompt, options), "Local capture reuse changed generated codes");
            require(live_local_pools.size() == 3 && local_pool_creations == previous_pool_creations,
                    "The next request did not reuse its local recordings");

            test_verified_audio_mode_transitions(gpu, transformer, prompt, options);
            reported_headroom = host_audio_headroom;
            options.audio.temperature = 0.8f;
            const auto sampled = transformer.generate(prompt, options);
            const auto sampled_pool_creations = local_pool_creations;
            const auto sampled_again = transformer.generate(prompt, options);
            require(sampled.codes == sampled_again.codes && sampled.controls == sampled_again.controls &&
                        sampled.ended == sampled_again.ended,
                    "Local capture reuse changed seeded audio codes");
            require(live_local_pools.size() == 33 && local_pool_creations == sampled_pool_creations,
                    "Switching to ordinary sampling retained the wrong local recordings");
            reported_headroom.reset();
            options.audio.temperature = 0.0f;

            options.codebooks = 1;
            static_cast<void>(transformer.generate(prompt, options));
            require(live_local_pools.size() == 2, "A different codebook count retained obsolete recordings");
            options.codebooks = 32;
            audio_pools_until_failure = 2;
            const auto audio_fallback = transformer.generate(prompt, options);
            require(!audio_pools_until_failure, "The second greedy audio pool allocation was not reached");
            check_codes(audio_fallback, "Partial greedy audio capture fallback changed generated codes");
            check_codes(transformer.generate(prompt, options), "Retrying device audio changed generated codes");
            require(live_local_pools.size() == 3, "Device audio retained old host recordings");

            reported_headroom = 0;
            check_codes(transformer.generate(prompt, options), "Transient low-budget generation changed codes");
            require(live_local_pools.empty(), "Low budget retained a local recording");
            reported_headroom.reset();
            check_codes(transformer.generate(prompt, options), "Recapturing after low budget changed generated codes");
            require(live_local_pools.size() == 3, "Recovered budget did not retain the local recordings");
            next_fault = Fault::Allocation;
            require(static_cast<bool>(gpu.allocate(sizeof(float))), "Buffer allocation retry failed");
            require(next_fault == Fault::None && live_local_pools.empty(),
                    "Buffer allocation retry left an idle local recording");
            check_codes(transformer.generate(prompt, options), "Recapturing after allocation retry changed codes");
            gpu.clear_resident();
            require(live_local_pools.empty(), "Clearing resident weights left stale local recordings");
            check_codes(transformer.generate(prompt, options), "Recapturing after a resident clear changed codes");
            require(live_local_pools.size() == 3, "Recapturing after a resident clear did not retain recordings");

            test_conditioning_updates(transformer, prompt, options);
            test_ordinary_audio_lookahead(gpu, transformer, prompt, options);
            test_long_greedy_lookahead(gpu, transformer, tokenizer, options);
            test_fixed_greedy_replay(gpu, transformer, tokenizer, options);
            test_short_tail_cache(gpu, transformer, tokenizer, options);
            test_one_frame_cache(gpu, transformer, tokenizer, options);
            test_grouped_cache_recovery(gpu, transformer, prompt, options);
            test_sampled_global_replay(gpu, transformer, prompt, options);

            // Under a tight reported budget, failure partway through the eager KV
            // allocation must release the partial cache and permit normal growth.
            constexpr unsigned positions = 1537;
            options.max_frames = positions - static_cast<unsigned>(prompt.size());
            const auto before_pressure = transformer.generate(prompt, options);
            reported_headroom = 0;
            targeted_allocation_bytes = (positions - 1) * 1024u * sizeof(std::uint16_t);
            matching_allocations = 0;
            fail_from_match = 5;
            const auto after_pressure = transformer.generate(prompt, options);
            targeted_allocation_bytes = 0;
            reported_headroom.reset();
            require(matching_allocations >= 5, "The partial global cache allocation fault was not reached");
            require(after_pressure.codes == before_pressure.codes && after_pressure.controls == before_pressure.controls &&
                        after_pressure.ended == before_pressure.ended, "Global cache memory retry changed generation");

            // A failed optional recording must leave the same random stream for later channels.
            auto one = options;
            one.max_frames = 3;
            one.text = {0.4f, 0.92f, 1, 1.0f};
            one.audio = {0.8f, 0.92f, 6, 1.0f};
            next_fault = Fault::TextLayout;
            const auto host_text = transformer.generate(prompt, one);
            require(next_fault == Fault::None, "Finite text pipeline layout fault was not reached");
            const auto device_text = transformer.generate(prompt, one);
            require(host_text.codes == device_text.codes &&
                        host_text.controls == device_text.controls && host_text.ended == device_text.ended,
                    "Finite text fallback changed seeded audio");
            one.text.top_k = 4;
            one.audio.top_k = 1;
            audio_pools_until_failure = 2;
            const auto host_audio = transformer.generate(prompt, one);
            const auto device_audio = transformer.generate(prompt, one);
            require(!audio_pools_until_failure && host_audio.codes == device_audio.codes &&
                        host_audio.controls == device_audio.controls && host_audio.ended == device_audio.ended,
                    "Finite audio fallback changed seeded generation");
            // Keep the cold finite-text pipeline fault above ahead of this test's warm captures.
            auto sampled_modes = options;
            sampled_modes.max_frames = 2;
            sampled_modes.audio.temperature = 0.8f;
            test_text_mode_transitions(gpu, model, transformer, prompt, sampled_modes);
        }
        require(live_local_pools.empty(), "Transformer destruction left stale local recordings");

        next_fault = Fault::DeviceLost;
        try {
            gpu.replay(recording, host_failure);
            require(false, "Expected device loss");
        } catch (const moss::GpuResourceUnavailable&) {
            throw std::runtime_error("Device loss triggered a resource fallback");
        } catch (const std::runtime_error& error) {
            require(next_fault == Fault::None && queue_drains == 3 && host_calls == 3,
                    "Device loss during host verification mishandled the submitted recording");
            require(std::string_view(error.what()).find("Vulkan status -4") != std::string_view::npos,
                    "The Vulkan device loss status was lost");
        }
        std::cout << "Vulkan fault recovery passed on " << gpu.device_name() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
