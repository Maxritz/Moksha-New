// MOKSHA — worker pool implementation (spin-wait + lock-free task grab).
#include "core/threadpool.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define MOKSHA_PAUSE() _mm_pause()
#else
#define MOKSHA_PAUSE() ((void)0)
#endif

namespace moksha {
namespace {
thread_local bool t_in_task = false;

struct TaskScope {
    TaskScope() { t_in_task = true; }
    ~TaskScope() { t_in_task = false; }
};

inline u32 gen_of(u64 state) { return static_cast<u32>(state >> 32); }
inline u32 idx_of(u64 state) { return static_cast<u32>(state); }
}  // namespace

bool ThreadPool::init(u32 total_threads) {
    shutdown();
    if (total_threads == 0) total_threads = 1;
    if (total_threads > kMaxThreads) total_threads = kMaxThreads;
    n_ = total_threads;
    n_workers_ = total_threads - 1;
    stop_.store(false, std::memory_order_release);
    state_.store(0, std::memory_order_relaxed);
    remaining_.store(0, std::memory_order_relaxed);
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
    stop_.store(true, std::memory_order_release);
    cv_.notify_all();
    for (u32 i = 0; i < n_workers_; ++i) {
        if (threads_[i].joinable()) threads_[i].join();
    }
    n_workers_ = 0;
    n_ = 1;
    stop_.store(false, std::memory_order_release);
}

void ThreadPool::loop(u32 id) {
    u32 seen = 0;
    for (;;) {
        // Spin-wait for a new generation; fall back to futex sleep.
        u64 st = state_.load(std::memory_order_acquire);
        int spins = 0;
        while (gen_of(st) == seen && !stop_.load(std::memory_order_acquire)) {
            if (spins < kSpinMax) {
                MOKSHA_PAUSE();
                ++spins;
                st = state_.load(std::memory_order_relaxed);
            } else {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] {
                    return stop_.load(std::memory_order_acquire) ||
                           gen_of(state_.load(std::memory_order_acquire)) != seen;
                });
                break;
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        st = state_.load(std::memory_order_acquire);
        seen = gen_of(st);
        TaskFn fn = fn_;
        void* ctx = ctx_;
        const u32 count = count_;
        // Drain this generation's tasks. The CAS validates the generation, so
        // a new dispatch can never hand us a foreign task.
        for (;;) {
            u64 cur = state_.load(std::memory_order_relaxed);
            if (gen_of(cur) != seen) break;   // a newer generation owns the pool
            const u32 idx = idx_of(cur);
            if (idx >= count) break;          // this generation is exhausted
            if (!state_.compare_exchange_weak(cur, cur + 1, std::memory_order_relaxed))
                continue;
            {
                TaskScope scope;
                fn(ctx, idx, id);
            }
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(m_);
                done_cv_.notify_all();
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

    // Publish the job, then bump the generation (release) so workers that
    // observe it also observe fn_/ctx_/count_.
    fn_ = fn;
    ctx_ = ctx;
    count_ = count;
    remaining_.store(count, std::memory_order_relaxed);
    const u64 cur = state_.load(std::memory_order_relaxed);
    const u32 gen = gen_of(cur) + 1;
    state_.store((static_cast<u64>(gen) << 32), std::memory_order_release);
    cv_.notify_all();  // wake any sleeping workers

    // The caller participates, grabbing tasks with the same CAS protocol.
    {
        TaskScope scope;
        for (;;) {
            u64 c = state_.load(std::memory_order_relaxed);
            if (gen_of(c) != gen) break;
            const u32 idx = idx_of(c);
            if (idx >= count) break;
            if (!state_.compare_exchange_weak(c, c + 1, std::memory_order_relaxed)) continue;
            fn(ctx, idx, 0);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) break;
        }
    }

    // Wait for completion: spin briefly (workers are usually still draining),
    // then futex.
    int spins = 0;
    while (remaining_.load(std::memory_order_acquire) != 0) {
        if (spins < kSpinMax) {
            MOKSHA_PAUSE();
            ++spins;
        } else {
            std::unique_lock<std::mutex> lk(m_);
            done_cv_.wait(lk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
            break;
        }
    }
}

}  // namespace moksha
