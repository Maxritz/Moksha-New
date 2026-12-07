// Standalone stress for moksha::ThreadPool: hammers the dispatch/completion
// handshake that the engine uses thousands of times per token. Exists to decide
// whether a hang is a pool bug or a task that blocks inside fn().
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "core/threadpool.h"

using namespace moksha;

namespace {
ThreadPool* g_pool = nullptr;
std::atomic<u64> g_heartbeat{0};
std::atomic<u32> g_sink[64];

void work(void* ctx, u32 idx, u32 worker) {
    (void)worker;
    const int depth = *static_cast<int*>(ctx);
    g_sink[idx & 63].fetch_add(1, std::memory_order_relaxed);
    g_heartbeat.fetch_add(1, std::memory_order_relaxed);
    if (depth > 0) {
        // The engine dispatches helpers from inside tasks; those run inline.
        int inner = depth - 1;
        g_pool->run(work, &inner, 3);
    }
    if ((idx & 15) == 0) std::this_thread::yield();
}

void monitor() {
    u64 last = 0;
    int stale = 0;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        const u64 h = g_heartbeat.load(std::memory_order_relaxed);
        if (h == last) {
            if (++stale == 4) {  // 2s without a completed task
                std::fprintf(stderr, "\n[stress] STALLED - dumping pool state\n");
                g_pool->dump_stall();
                std::fflush(stderr);
                std::_Exit(3);
            }
        } else {
            stale = 0;
            last = h;
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    // Always on: under ctest a stall must dump and exit 3 rather than hang.
    std::thread(monitor).detach();

    for (u32 nt : {2u, 3u, 5u, 8u, 16u, 17u, 32u, 33u}) {
        ThreadPool pool;
        pool.init(nt);
        g_pool = &pool;
        const u32 counts[] = {1, 2, 3, 4, 7, 16, 33, 64, 129};
        for (int it = 0; it < 4000; ++it) {
            for (u32 c : counts) {
                for (auto& s : g_sink) s.store(0);
                int depth = (it % 4 == 0) ? 1 : 0;
                pool.run(work, &depth, c);
            }
            if ((it & 255) == 0) {
                std::printf(".");
                std::fflush(stdout);
            }
        }
        pool.shutdown();
        std::printf(" nt=%u ok\n", nt);
        std::fflush(stdout);
    }
    std::printf("pool stress: PASSED\n");
    return 0;
}
