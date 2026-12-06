// MOKSHA — worker pool implementation (mutex + condition variable).
#include "core/threadpool.h"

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
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = false;
        gen_ = 0;
        next_ = 0;
        remaining_ = 0;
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
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
    }
    cv_.notify_all();
    for (u32 i = 0; i < n_workers_; ++i) {
        if (threads_[i].joinable()) threads_[i].join();
    }
    n_workers_ = 0;
    n_ = 1;
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = false;
    }
}

void ThreadPool::loop(u32 id) {
    u32 seen = 0;
    for (;;) {
        TaskFn fn = nullptr;
        void* ctx = nullptr;
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
            fn = fn_;
            ctx = ctx_;
        }
        // Drain the task queue: grab tasks until this generation is exhausted,
        // THEN go back to wait. (Taking one task and re-waiting left 15 workers
        // doing 1 task each while the caller starved them -> no scaling.)
        for (;;) {
            u32 i;
            {
                std::lock_guard<std::mutex> lk(m_);
                if (gen_ != seen || next_ >= count_) break;  // gen changed -> re-wait (ctx_ may be freed)
                i = next_++;
            }
            {
                TaskScope scope;
                fn(ctx, i, id);
            }
            {
                std::lock_guard<std::mutex> lk(m_);
                if (--remaining_ == 0) done_cv_.notify_all();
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

    {
        std::lock_guard<std::mutex> lk(m_);
        fn_ = fn;
        ctx_ = ctx;
        count_ = count;
        next_ = 0;
        remaining_ = count;
        ++gen_;
    }
    cv_.notify_all();

    {
        TaskScope scope;
        for (;;) {
            u32 i;
            {
                std::lock_guard<std::mutex> lk(m_);
                if (next_ >= count_) break;
                i = next_++;
            }
            std::this_thread::yield();  // let workers grab their share (no main-thread starvation)
            fn(ctx, i, 0);
            std::lock_guard<std::mutex> lk(m_);
            if (--remaining_ == 0) {
                done_cv_.notify_all();
                break;
            }
        }
    }

    std::unique_lock<std::mutex> lk(m_);
    done_cv_.wait(lk, [&] { return remaining_ == 0; });
}

}  // namespace moksha