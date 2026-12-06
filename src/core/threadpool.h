// MOKSHA — persistent asymmetric worker pool.
//
// Workers block on a condition variable; the caller participates in every
// parallel_for, so a 2-thread machine still gets two workers without a
// dedicated scheduler thread.
#ifndef MOKSHA_CORE_THREADPOOL_H
#define MOKSHA_CORE_THREADPOOL_H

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
    void loop(u32 id);

    std::thread threads_[kMaxThreads];
    u32 n_ = 1;
    u32 n_workers_ = 0;

    std::mutex m_;
    std::condition_variable cv_;       // workers: a new generation is ready
    std::condition_variable done_cv_;  // caller: remaining_ reached 0
    u32 gen_ = 0;
    u32 next_ = 0;
    u32 remaining_ = 0;
    bool stop_ = false;

    TaskFn fn_ = nullptr;
    void* ctx_ = nullptr;
    u32 count_ = 0;
};

}  // namespace moksha

#endif  // MOKSHA_CORE_THREADPOOL_H