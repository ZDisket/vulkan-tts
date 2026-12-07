#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <new>
#include <span>
#include <system_error>
#include <thread>

namespace moss {

inline unsigned host_worker_limit(unsigned maximum = 4) {
    return std::min(maximum, std::thread::hardware_concurrency());
}

// All ranges finish before returning. If a worker cannot start, the caller
// takes its slice and any remaining slices.
template<std::size_t MaxWorkers = 4, class Index, class Function>
void parallel_ranges(Index count, std::size_t workers, Function process) {
    static_assert(MaxWorkers >= 2);
    if (workers < 2) {
        process(Index{0}, count);
        return;
    }
    std::array<std::jthread, MaxWorkers - 1> jobs;
    workers = std::min(workers, jobs.size() + 1);
    const auto slice = count / static_cast<Index>(workers);
    Index begin = 0;
    for (auto& job : std::span(jobs).first(workers - 1)) {
        try {
            job = std::jthread(process, begin, begin + slice);
        } catch (const std::system_error&) {
            break;
        } catch (const std::bad_alloc&) {
            break;
        }
        begin += slice;
    }
    process(begin, count);
}

}  // namespace moss
