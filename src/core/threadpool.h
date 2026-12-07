// MOKSHA — persistent asymmetric worker pool.
//
// Workers spin-wait on a generation counter (bounded, then futex sleep), so
// back-to-back dispatches during decode wake in ~100ns instead of paying a
// futex round-trip (~10us) per dispatch. Task grabbing is lock-free: a packed
// 64-bit atomic holds (generation << 32) | next_index, and workers CAS-grab
// only tasks belonging to their own generation, so a slow worker can never
// steal a task from the next dispatch. The caller participates in every
// parallel_for, so a 2-thread machine still gets two workers without a
// dedicated scheduler thread.
#ifndef MOKSHA_CORE_THREADPOOL_H
#define MOKSHA_CORE_THREADPOOL_H

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "core/types.h"

namespace moksha {

class ThreadPool {
  public:
    // Task receives its global index and the worker id (0 = caller).
    using TaskFn = void (*)(void* ctx, u32 index, u32 worker);

    ThreadPool() = default;
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ~ThreadPool() { shutdown(); }

    // total_threads includes the calling thread.
    bool init(u32 total_threads);
    void shutdown();
    void run(TaskFn fn, void* ctx, u32 count);
    u32 size() const { return n_; }

  private:
    static constexpr u32 kMaxThreads = 64;
    // Bounded spin before futex sleep. Decode dispatches arrive every
    // ~100us-2ms; ~5000 PAUSEs (~30-60us) covers back-to-back GEMVs in the
    // same layer without burning power between tokens.
    static constexpr int kSpinMax = 5000;
    void loop(u32 id);

    std::thread threads_[kMaxThreads];
    u32 n_ = 1;
    u32 n_workers_ = 0;

    std::mutex m_;
    std::condition_variable cv_;       // workers: a new generation is ready
    std::condition_variable done_cv_;  // caller: remaining_ reached 0
    // Packed dispatch state: high 32 bits = generation, low 32 = next index.
    std::atomic<u64> state_{0};
    std::atomic<u32> remaining_{0};
    std::atomic<bool> stop_{false};

    // Published by the caller before the generation bump (release); read by
    // workers after observing the new generation (acquire).
    TaskFn fn_ = nullptr;
    void* ctx_ = nullptr;
    u32 count_ = 0;
};

}  // namespace moksha

#endif  // MOKSHA_CORE_THREADPOOL_H
