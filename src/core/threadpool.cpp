// MOKSHA — worker pool implementation (spin-wait + lock-free task grab).
#include "core/threadpool.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define MOKSHA_PAUSE() _mm_pause()
#else
#define MOKSHA_PAUSE() ((void)0)
#endif

namespace moksha {
namespace {
thread_local bool t_in_task = false;

// Marks "this thread is inside a dispatch". Must SAVE AND RESTORE, not clear:
// a task that dispatches inline nests a second scope, and clearing the flag on
// the inner scope's exit would leave the enclosing drain loop marked as outside
// a task. The next nested dispatch from that loop would then take the full
// path and re-enter run() on a thread that is already mid-drain, resetting
// remaining_ under the outer loop and underflowing it (the caller then waits
// for a counter that can never reach 0).
struct TaskScope {
    const bool prev_;
    TaskScope() : prev_(t_in_task) { t_in_task = true; }
    ~TaskScope() { t_in_task = prev_; }
};

inline u32 gen_of(u64 state) { return static_cast<u32>(state >> 32); }
inline u32 idx_of(u64 state) { return static_cast<u32>(state); }

// Stall watchdog. Unset (the default) costs one cached branch per dispatch;
// set MOKSHA_POOL_WDT_MS to a millisecond value to make a wedged dispatch dump
// every thread's state instead of hanging silently. MOKSHA_POOL_WDT_EXIT=1
// additionally turns the stall into exit code 3, so a hang fails a test run
// fast rather than burning a 240s timeout.
int wdt_interval_ms() {
    static const int v = [] {
        const char* s = std::getenv("MOKSHA_POOL_WDT_MS");
        return s ? std::atoi(s) : 0;
    }();
    return v;
}
bool wdt_exit_on_stall() {
    static const bool v = std::getenv("MOKSHA_POOL_WDT_EXIT") != nullptr;
    return v;
}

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
    job_gen_.store(0, std::memory_order_relaxed);
    for (JobSlot& s : slots_) {
        s.fn = nullptr;
        s.ctx = nullptr;
        s.count = 0;
    }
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
        // Take the job descriptor together with the generation it belongs to.
        // state_ alone is not enough: the caller overwrites fn_/ctx_/count_ for
        // the NEXT generation before bumping state_, so a straggler that read
        // state_ = g and only then read count_ would pair g's index space with
        // g+1's count, grab one index past the end of g, and decrement the next
        // generation's remaining_ (underflow -> its caller waits forever).
        // job_gen_ is published after the fields; re-reading it rejects a
        // snapshot that was torn by a newer dispatch.
        u32 gen_snap;
        TaskFn fn;
        void* ctx;
        u32 count;
        for (;;) {
            gen_snap = job_gen_.load(std::memory_order_acquire);
            const JobSlot& slot = slots_[gen_snap & 1u];
            fn = slot.fn;
            ctx = slot.ctx;
            count = slot.count;
            if (job_gen_.load(std::memory_order_acquire) == gen_snap) break;
        }
        if (gen_snap == seen) continue;  // spurious wakeup, nothing new
        seen = gen_snap;
        // Drain this generation's tasks. The CAS validates the generation, so
        // a new dispatch can never hand us a foreign task.
        for (;;) {
            u64 cur = state_.load(std::memory_order_relaxed);
            if (gen_of(cur) != seen) break;   // a newer generation owns the pool
            const u32 idx = idx_of(cur);
            if (idx >= count) break;          // this generation is exhausted
            if (!state_.compare_exchange_weak(cur, cur + 1, std::memory_order_relaxed))
                continue;
            widx_[id].store(idx, std::memory_order_relaxed);
            wstate_[id].store(1, std::memory_order_release);
            {
                TaskScope scope;
                fn(ctx, idx, id);
            }
            wstate_[id].store(0, std::memory_order_release);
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
    // observe it also observe fn_/ctx_/count_. job_gen_ is stored between the
    // fields and state_ so a worker can validate its snapshot against the
    // generation the fields belong to.
    const u64 cur = state_.load(std::memory_order_relaxed);
    const u32 gen = gen_of(cur) + 1;
    JobSlot& slot = slots_[gen & 1u];
    slot.fn = fn;
    slot.ctx = ctx;
    slot.count = count;
    remaining_.store(count, std::memory_order_relaxed);
    job_gen_.store(gen, std::memory_order_release);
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
    // then futex. With the watchdog armed we must not futex (we could not check
    // it while blocked), so we poll instead.
    const int wdt_ms = wdt_interval_ms();
    int spins = 0;
    u32 last_rem = remaining_.load(std::memory_order_acquire);
    auto t_last = std::chrono::steady_clock::now();
    wstate_[0].store(2, std::memory_order_release);
    while (remaining_.load(std::memory_order_acquire) != 0) {
        if (wdt_ms > 0) {
            const u32 r = remaining_.load(std::memory_order_acquire);
            const auto now = std::chrono::steady_clock::now();
            if (r != last_rem) {
                last_rem = r;
                t_last = now;
            } else if (std::chrono::duration_cast<std::chrono::milliseconds>(now - t_last).count() >=
                       wdt_ms) {
                dump_stall();
                if (wdt_exit_on_stall()) {
                    std::fflush(stderr);
                    std::_Exit(3);
                }
                t_last = now;
            }
            // Timed futex, not a sleep loop: a worker's notify still wakes us
            // immediately, and the timeout only exists so the stall check can
            // run while blocked (a hard sleep made every dispatch pay 200us).
            std::unique_lock<std::mutex> lk(m_);
            done_cv_.wait_for(lk, std::chrono::milliseconds(2),
                              [&] { return remaining_.load(std::memory_order_acquire) == 0; });
            continue;
        }
        if (spins < kSpinMax) {
            MOKSHA_PAUSE();
            ++spins;
        } else {
            std::unique_lock<std::mutex> lk(m_);
            done_cv_.wait(lk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
            break;
        }
    }
    wstate_[0].store(0, std::memory_order_release);
}

void ThreadPool::dump_stall() const {
    const u64 st = state_.load(std::memory_order_acquire);
    const u32 rem = remaining_.load(std::memory_order_acquire);
    std::fprintf(stderr,
                 "\n[pool-stall] gen=%u job_gen=%u grabbed=%u of count=%u remaining=%u workers=%u\n",
                 gen_of(st), job_gen_.load(std::memory_order_acquire), idx_of(st),
                 slots_[job_gen_.load(std::memory_order_acquire) & 1u].count, rem, n_workers_);
    for (u32 i = 0; i <= n_workers_ && i < kMaxThreads; ++i) {
        const u32 s = wstate_[i].load(std::memory_order_acquire);
        const u32 ix = widx_[i].load(std::memory_order_acquire);
        const char* what = s == 1 ? "IN-TASK" : (s == 2 ? "CALLER-WAIT" : "parked");
        std::fprintf(stderr, "  t%02u %-11s idx=%u\n", i, what, ix);
    }
    std::fflush(stderr);
}

}  // namespace moksha
