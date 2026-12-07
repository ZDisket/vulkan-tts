#pragma once

#include <array>
#include <cfenv>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>

namespace moss::cpu_prefill {

// One software-device prompt owns the team. Each job and all its buffers
// remain in the calling thread's scope until every assigned row is complete.
class WorkerTeam {
public:
    explicit WorkerTeam(unsigned workers) {
        have_environment_ = std::fegetenv(&environment_) == 0;
        for (; helpers_ + 1 < workers && helpers_ < threads_.size(); ++helpers_) {
            try {
                threads_[helpers_] = std::jthread([this, index = helpers_] { worker(index); });
            } catch (const std::system_error&) {
                break;
            } catch (const std::bad_alloc&) {
                break;
            }
        }
    }

    ~WorkerTeam() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        // The thread array is destroyed first, while both condition variables live.
    }

    template<class Task>
    void run(unsigned count, Task& task) {
        if (helpers_ == 0) {
            task(0, count);
            return;
        }
        const unsigned slice = count / (helpers_ + 1);
        {
            std::lock_guard lock(mutex_);
            task_ = &task;
            invoke_ = [](void* context, unsigned first, unsigned end) {
                (*static_cast<Task*>(context))(first, end);
            };
            slice_ = slice;
            remaining_ = helpers_;
            error_ = nullptr;
            ++generation_;
        }
        ready_.notify_all();
        try {
            task(helpers_ * slice, count);
        } catch (...) {
            std::lock_guard lock(mutex_);
            error_ = std::current_exception();
        }
        std::unique_lock lock(mutex_);
        finished_.wait(lock, [this] { return remaining_ == 0; });
        if (error_) std::rethrow_exception(error_);
    }

private:
    void worker(unsigned index) {
        if (have_environment_) std::fesetenv(&environment_);
        unsigned previous = 0;
        std::unique_lock lock(mutex_);
        for (;;) {
            ready_.wait(lock, [&] { return stopping_ || generation_ != previous; });
            if (stopping_) return;
            previous = generation_;
            const auto first = index * slice_;
            const auto end = first + slice_;
            const auto invoke = invoke_;
            void* const task = task_;
            lock.unlock();
            std::exception_ptr error;
            try {
                invoke(task, first, end);
            } catch (...) {
                error = std::current_exception();
            }
            lock.lock();
            if (error && !error_) error_ = error;
            if (--remaining_ == 0) finished_.notify_one();
        }
    }

    std::mutex mutex_;
    std::condition_variable ready_, finished_;
    std::fenv_t environment_{};
    bool have_environment_ = false;
    bool stopping_ = false;
    unsigned generation_ = 0;
    unsigned helpers_ = 0;
    unsigned slice_ = 0;
    unsigned remaining_ = 0;
    std::exception_ptr error_;
    void* task_ = nullptr;
    void (*invoke_)(void*, unsigned, unsigned) = nullptr;
    std::array<std::jthread, 7> threads_;
};

}  // namespace moss::cpu_prefill
