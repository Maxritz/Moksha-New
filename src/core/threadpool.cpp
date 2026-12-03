// MOKSHA — worker pool implementation (C++20 atomic wait = futex/event based).
#include "core/threadpool.h"

#include "pal/pal.h"

namespace moksha {
namespace {
thread_local bool t_in_task = false;

struct TaskScope {
    TaskScope() { t_in_task = true; }
    ~TaskScope() { t_in_task = false; }
};
}  // namespace

bool ThreadPool::init(u32 total_threads) {
    shutdown();
    if (total_threads == 0) total_threads = 1;
    if (total_threads > kMaxThreads) total_threads = kMaxThreads;
    n_ = total_threads;
    n_workers_ = total_threads - 1;
    stop_.store(false);
    seq_.store(0);
    for (u32 i = 0; i < n_workers_; ++i) {
        threads_[i] = std::thread([this, i] { loop(i + 1); });
    }
    return true;
}

void ThreadPool::shutdown() {
    if (n_workers_ == 0) {
        n_ = 1;
        return;
    }
    stop_.store(true);
    seq_.fetch_add(1);
    seq_.notify_all();
    for (u32 i = 0; i < n_workers_; ++i) {
        if (threads_[i].joinable()) threads_[i].join();
    }
    n_workers_ = 0;
    n_ = 1;
    stop_.store(false);
}

void ThreadPool::loop(u32 id) {
    u32 seen = seq_.load(std::memory_order_acquire);
    while (!stop_.load(std::memory_order_relaxed)) {
        if (seq_.load(std::memory_order_acquire) == seen) {
            for (u32 spin = 0; spin < 2000; ++spin) {
                if (seq_.load(std::memory_order_relaxed) != seen) break;
                pal::cpu_relax();
            }
            while (seq_.load(std::memory_order_acquire) == seen &&
                   !stop_.load(std::memory_order_relaxed)) {
                seq_.wait(seen, std::memory_order_acquire);
            }
            continue;
        }
        seen = seq_.load(std::memory_order_acquire);
        for (;;) {
            const u32 i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count_) break;
            {
                TaskScope scope;
                fn_(ctx_, i, id);
            }
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                remaining_.notify_all();
            }
        }
    }
}

void ThreadPool::run(TaskFn fn, void* ctx, u32 count) {
    if (count == 0 || fn == nullptr) return;
    if (t_in_task || n_workers_ == 0) {
        // Re-entrant or single-threaded: execute inline, still deterministic.
        TaskScope scope;
        for (u32 i = 0; i < count; ++i) fn(ctx, i, 0);
        return;
    }
    fn_ = fn;
    ctx_ = ctx;
    count_ = count;
    next_.store(0, std::memory_order_relaxed);
    remaining_.store(count, std::memory_order_relaxed);
    seq_.fetch_add(1, std::memory_order_release);
    seq_.notify_all();

    {
        TaskScope scope;
        for (;;) {
            const u32 i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count_) break;
            fn(ctx, i, 0);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                remaining_.notify_all();
            }
        }
    }
    for (u32 spin = 0; spin < 4000; ++spin) {
        if (remaining_.load(std::memory_order_acquire) == 0) return;
        pal::cpu_relax();
    }
    u32 v = remaining_.load(std::memory_order_acquire);
    while (v != 0) {
        remaining_.wait(v, std::memory_order_acquire);
        v = remaining_.load(std::memory_order_acquire);
    }
}

}  // namespace moksha
