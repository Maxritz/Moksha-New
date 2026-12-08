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

    // Synchronisation trap, MOKSHA_TRACE only: what the dispatch that just
    // returned actually spent, summed over workers rather than averaged.
    //   utilisation = busy_s / (wall_s * threads)
    // Near 100% means every thread was inside a task for the whole dispatch, so a
    // shortfall in throughput is per-thread behaviour (memory latency, cache
    // contention) and restructuring the dispatch cannot help. Well under 100%
    // means threads were parked, spinning on the generation counter, or waiting
    // at the completion barrier -- that is dispatch structure, and it is where a
    // reshape pays. Both are taken from one steady_clock read per task, so the
    // numbers carry roughly a 100 ns quantum per task.
    struct Timing {
        f64 wall_s = 0;
        f64 busy_s = 0;
        u32 tasks = 0;
        u32 threads = 0;
    };
    const Timing& last_timing() const { return timing_; }

    // Print what every thread in the pool is doing right now. Called by
    // test_pool_stress's monitor so a hang explains itself instead of wedging
    // the run; callable from a debugger too.
    void dump_stall() const;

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

    // Per-thread diagnostic state, indexed by worker id (0 = caller).
    // 0 = parked, 1 = inside a task, 2 = caller waiting for completion.
    std::atomic<u32> wstate_[kMaxThreads]{};
    std::atomic<u32> widx_[kMaxThreads]{};

    // Per-worker busy seconds for the dispatch in flight, indexed like wstate_
    // (0 = caller). Written only by its owner and read after remaining_ reaches
    // zero, so the fetch_sub's release pairs with the caller's acquire.
    f64 busy_[kMaxThreads]{};
    Timing timing_{};
    bool instrument_ = false;

    // Job descriptor, double-buffered by generation parity. A worker resolving
    // generation g reads slot (g & 1); the caller only rewrites that slot for
    // g+2, so the worker can never observe the half-written fields of g+1.
    // A single (fields, job_gen_) pair is NOT enough: the caller writes the
    // fields before bumping job_gen_, so a worker could read job_gen_ = g,
    // then read count_ already holding count(g+1), then re-read job_gen_ and
    // still see g -- a torn snapshot that looks self-consistent. That let a
    // worker run one index past the end of g and decrement the next
    // generation's remaining_ (underflow -> its caller waits forever).
    struct JobSlot {
        TaskFn fn = nullptr;
        void* ctx = nullptr;
        u32 count = 0;
    };
    JobSlot slots_[2];
    std::atomic<u32> job_gen_{0};
};

}  // namespace moksha

#endif  // MOKSHA_CORE_THREADPOOL_H
