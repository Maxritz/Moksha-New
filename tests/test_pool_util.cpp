// Gate: the pool's synchronisation trap must report what it claims.
//
// The trap decides how a throughput investigation is read: if utilisation is
// near 100% the fix is per-thread memory behaviour, if it is low the fix is
// dispatch structure. That conclusion is only as good as the instrument, so its
// arithmetic is pinned here: tasks counted, threads reported, wall >= busy/threads
// (one thread cannot do more than its share), and a single-thread pool reporting
// 100% because it has no barrier to wait at.
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "core/threadpool.h"

using moksha::f64;
using moksha::u32;

namespace {

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL %s\n", what);
    ++g_fail;
}

// Enough work that a clock read per task cannot dominate the measurement.
void busy_task(void* ctx, u32, u32) {
    const int iters = *static_cast<const int*>(ctx);
    volatile double acc = 0.0;
    for (int i = 0; i < iters; ++i) acc += static_cast<double>(i) * 0.5;
    (void)acc;
}

double util_of(const moksha::ThreadPool::Timing& t) {
    if (t.wall_s <= 0.0 || t.threads == 0) return -1.0;
    return 100.0 * t.busy_s / (t.wall_s * t.threads);
}

}  // namespace

int main() {
#if defined(_WIN32)
    _putenv_s("MOKSHA_TRACE", "1");
#else
    setenv("MOKSHA_TRACE", "1", 1);
#endif

    // Heavy enough that one thread cannot claim every task before the workers
    // wake -- otherwise this would measure the caller's own tasks only, which is
    // exactly the case that reads low and means nothing.
    int work = 2000000;

    // Multi-threaded: 8 tasks over 4 threads.
    moksha::ThreadPool pool;
    pool.init(4);
    pool.run(busy_task, &work, 8);
    const auto t4 = pool.last_timing();
    expect(t4.tasks == 8, "tasks must count every dispatched task");
    expect(t4.threads == 4, "threads must be the pool width");
    expect(t4.busy_s > 0.0 && t4.wall_s > 0.0, "busy and wall must both be measured");
    expect(t4.wall_s >= t4.busy_s / t4.threads - 1e-6,
           "wall cannot be shorter than busy/threads");
    const double u4 = util_of(t4);
    expect(u4 > 0.0 && u4 <= 100.5, "utilisation must be a percentage in (0, 100]");
    expect(u4 > 60.0,
           "with work this heavy every worker must contribute to busy, so utilisation is high");
    std::printf("pool(4): tasks=%u threads=%u util=%.1f%% busy=%.3fms wall=%.3fms\n", t4.tasks,
                t4.threads, u4, t4.busy_s * 1000.0, t4.wall_s * 1000.0);

    // Single-threaded: executed inline, one thread, no barrier, so it must read
    // as fully utilised -- otherwise a 1-thread baseline would look like a stall.
    moksha::ThreadPool one;
    one.init(1);
    one.run(busy_task, &work, 4);
    const auto t1 = one.last_timing();
    const double u1 = util_of(t1);
    expect(t1.threads == 1, "a 1-thread pool must report one thread");
    expect(t1.tasks == 4, "inline dispatch must still count its tasks");
    expect(std::fabs(u1 - 100.0) < 2.0, "a 1-thread dispatch must read as ~100% utilisation");
    std::printf("pool(1): tasks=%u threads=%u util=%.1f%%\n", t1.tasks, t1.threads, u1);

    one.shutdown();
    pool.shutdown();

    if (g_fail) {
        std::printf("test_pool_util: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_pool_util: trap arithmetic holds\n");
    return 0;
}
