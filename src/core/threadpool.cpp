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

// A completion decrement that observes 0 means the count was under-run: a task
// was accounted twice, or one generation's task was counted against the next.
// The caller's wait can then never finish, so turn that into an immediate, loud
// failure at the decrement instead of a hang that only a timeout reveals.
[[noreturn]] inline void on_underflow(u32 id) {
    std::fprintf(stderr, "[pool-underflow] thread=%u: remaining_ went below zero", id);
    std::fputc(10, stderr);
    std::fflush(stderr);
    std::_Exit(4);
}

inline u32 gen_of(u64 state) { return static_cast<u32>(state >> 32); }
inline u32 idx_of(u64 state) { return static_cast<u32>(state); }

}  // namespace

bool ThreadPool::init(u32 total_threads) {
    shutdown();
    if (total_threads == 0) total_threads = 1;
    if (total_threads > kMaxThreads) total_threads = kMaxThreads;
    n_ = total_threads;
    n_workers_ = total_threads - 1;
    // Same switch the engine's trace counters use: a trap that costs two clock
    // reads per task must not run in a benchmark that did not ask for it.
    instrument_ = std::getenv("MOKSHA_TRACE") != nullptr;
    timing_ = Timing{};
    for (auto& b : busy_) b = 0.0;
    stop_.store(false, std::memory_order_release);
    state_.store(0, std::memory_order_relaxed);
    remaining_.store(0, std::memory_order_relaxed);
    job_gen_.store(0, std::memory_order_relaxed);
    for (auto& w : wstate_) w.store(0, std::memory_order_relaxed);
    for (auto& w : widx_) w.store(0, std::memory_order_relaxed);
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
    {
        // Publish stop_ while holding the mutex the workers sleep on. A worker
        // evaluates its wait predicate under m_, so with the store inside the
        // same critical section it either sees stop_ before sleeping or is
        // already registered as a waiter when the notify fires. Storing and
        // notifying without the lock left a window where the wakeup was lost:
        // the predicate check saw stop_ == false and the notify arrived before
        // the waiter was registered, so join() below never returned.
        std::lock_guard<std::mutex> lk(m_);
        stop_.store(true, std::memory_order_release);
    }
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
        widx_[id].store(0, std::memory_order_relaxed);  // stale index otherwise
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
                if (instrument_) {
                    const auto tb = std::chrono::steady_clock::now();
                    fn(ctx, idx, id);
                    busy_[id] += std::chrono::duration<f64>(std::chrono::steady_clock::now() - tb).count();
                } else {
                    fn(ctx, idx, id);
                }
            }
            wstate_[id].store(0, std::memory_order_release);
            {
                const u32 prev = remaining_.fetch_sub(1, std::memory_order_acq_rel);
                if (prev == 0) on_underflow(id);
                if (prev == 1) {
                    std::lock_guard<std::mutex> lk(m_);
                    done_cv_.notify_all();
                }
            }
        }
    }
}

void ThreadPool::run(TaskFn fn, void* ctx, u32 count) {
    if (count == 0 || fn == nullptr) return;
    if (t_in_task || n_workers_ == 0) {
        // Re-entrant or single-threaded: execute inline, still deterministic.
        // Utilisation is 100% by construction here (one thread, no barrier), and
        // it is recorded that way so a 1-thread run cannot look like a stall.
        TaskScope scope;
        f64 busy = 0.0;
        const auto tb0 = instrument_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (u32 i = 0; i < count; ++i) {
            if (instrument_) {
                const auto tb = std::chrono::steady_clock::now();
                fn(ctx, i, 0);
                busy += std::chrono::duration<f64>(std::chrono::steady_clock::now() - tb).count();
            } else {
                fn(ctx, i, 0);
            }
        }
        if (instrument_) {
            timing_.wall_s = std::chrono::duration<f64>(std::chrono::steady_clock::now() - tb0).count();
            timing_.busy_s = busy;
            timing_.tasks = count;
            timing_.threads = 1;
        }
        return;
    }

    // Publish the job, then bump the generation (release) so workers that
    // observe it also observe fn_/ctx_/count_. job_gen_ is stored between the
    // fields and state_ so a worker can validate its snapshot against the
    // generation the fields belong to.
    const bool inst = instrument_;
    const auto wall_begin = inst ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (inst) {
        for (u32 i = 0; i <= n_workers_ && i < kMaxThreads; ++i) busy_[i] = 0.0;
    }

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
            if (inst) {
                const auto tb = std::chrono::steady_clock::now();
                fn(ctx, idx, 0);
                busy_[0] += std::chrono::duration<f64>(std::chrono::steady_clock::now() - tb).count();
            } else {
                fn(ctx, idx, 0);
            }
            {
                const u32 prev = remaining_.fetch_sub(1, std::memory_order_acq_rel);
                if (prev == 0) on_underflow(0);
                if (prev == 1) break;
            }
        }
    }

    // Wait for completion: spin briefly (workers are usually still draining),
    // then futex.
    int spins = 0;
    wstate_[0].store(2, std::memory_order_release);  // diagnostic: caller waiting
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
    wstate_[0].store(0, std::memory_order_release);

    if (inst) {
        // Every busy_ write happens before its owner's fetch_sub, so once
        // remaining_ reads zero the slots are complete.
        f64 busy = 0.0;
        for (u32 i = 0; i <= n_workers_ && i < kMaxThreads; ++i) busy += busy_[i];
        timing_.wall_s = std::chrono::duration<f64>(std::chrono::steady_clock::now() - wall_begin).count();
        timing_.busy_s = busy;
        timing_.tasks = count;
        timing_.threads = n_;
    }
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
