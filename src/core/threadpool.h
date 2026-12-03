// MOKSHA — persistent asymmetric worker pool.
//
// Workers spin briefly on a sequence counter, then block in a futex wait. The
// caller participates in every parallel_for, so a 2-thread machine still gets
// two workers without a dedicated scheduler thread.
#ifndef MOKSHA_CORE_THREADPOOL_H
#define MOKSHA_CORE_THREADPOOL_H

#include <atomic>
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
    void loop(u32 id);

    std::thread threads_[kMaxThreads];
    u32 n_ = 1;
    u32 n_workers_ = 0;
    std::atomic<u32> seq_{0};
    std::atomic<u32> next_{0};
    std::atomic<u32> remaining_{0};
    std::atomic<bool> stop_{false};
    TaskFn fn_ = nullptr;
    void* ctx_ = nullptr;
    u32 count_ = 0;
};

}  // namespace moksha

#endif  // MOKSHA_CORE_THREADPOOL_H
