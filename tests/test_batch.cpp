// Parity + speed: batched (token-tiled) Q8_0 GEMM vs per-token matvec.
//
// Parity runs at every token count 1..16 on purpose. The entry point changes
// emitter at nt = 8 (matmul_q8_0_batch_rows: tile 8 when n_tokens <= kTileT,
// tile 4 above it), so nt = 16 alone only proves the two-row 4-token form while
// the drafter's block_size = 8 drives the one-row 8-token form. A mis-guarded
// store in either form (writing a5..a7 when tn < 8, or skipping the odd tail of
// the two-row form) is invisible to a single-nt test. A sentinel row past the
// last token catches stores that run off the tile.
//
// The speed figure is measured on the drafter's own projection shape
// (2304 x 9216 Q8_0 = 21.5 MiB per matrix, four matrices per sweep so the sweep
// does not sit in L3), with the row split the engine uses, not the 512 x 512
// fixture, which is cache-resident and says nothing about the streaming case.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

#include "core/threadpool.h"
#include "kernels/kernels.h"
using namespace moksha;

struct Lcg {
    u64 s = 88172645463325252ull;
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    f32 sym(f32 sc) { f32 u = f32((next() >> 40) & 0xFFFFFFu) / 16777215.0f; return (u * 2 - 1) * sc; }
};

static void make_weights(std::vector<block_q8_0>& w, u32 rows, u32 cols, Lcg& rng) {
    const u32 nb = cols / QK;
    w.assign(static_cast<size_t>(rows) * nb, block_q8_0{});
    for (u32 r = 0; r < rows; ++r)
        for (u32 b = 0; b < nb; ++b) {
            w[r * nb + b].d = float_to_half(0.02f);
            for (u32 j = 0; j < QK; ++j) w[r * nb + b].qs[j] = i8(int(rng.next() % 255) - 127);
        }
}

// Relative-error parity against the scalar oracle, plus a sentinel row past the
// last token so a stray store from the wide emitter cannot pass unnoticed.
static bool check_nt(u32 nt, std::vector<block_q8_0>& w, u32 rows, u32 cols, Lcg& rng) {
    const f32 sentinel = 12345.0f;
    std::vector<f32> x(static_cast<size_t>(nt) * cols);
    for (auto& v : x) v = rng.sym(0.5f);
    std::vector<f32> ref(static_cast<size_t>(nt) * rows);
    for (u32 t = 0; t < nt; ++t)
        kern::matvec_scalar(TensorType::Q8_0, w.data(), x.data() + static_cast<size_t>(t) * cols,
                            ref.data() + static_cast<size_t>(t) * rows, rows, cols);
    std::vector<f32> got(static_cast<size_t>(nt + 1) * rows, sentinel);
    kern::box::matmul_q8_0_batch(w.data(), x.data(), got.data(), rows, cols, nt);

    f32 rel = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const f32 e = std::fabs(ref[i] - got[i]) / (1.0f + std::fabs(ref[i]));
        if (e > rel) rel = e;
    }
    bool guard_ok = true;
    for (size_t i = ref.size(); i < got.size(); ++i)
        if (got[i] != sentinel) { guard_ok = false; break; }
    const f32 tol = 2e-3f;
    const bool ok = rel <= tol && guard_ok;
    std::printf("  nt=%2u  max rel|diff| %.3g  (tol %.1g)  guard %s  %s\n",
                nt, double(rel), double(tol), guard_ok ? "ok" : "CLOBBERED", ok ? "ok" : "FAIL");
    return ok;
}

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const clock::time_point t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

// Engine-style row split (Engine::gemm uses chunk = ceil(rows / (pool * 4))).
struct GemmJob {
    const void* w;
    const f32* x;
    f32* y;
    u32 rows, cols, nt, chunk;
};

static void gemm_chunk(void* ctx, u32 idx, u32) {
    const GemmJob& j = *static_cast<const GemmJob*>(ctx);
    const u32 r0 = idx * j.chunk;
    if (r0 >= j.rows) return;
    const u32 rn = std::min(j.chunk, j.rows - r0);
    kern::box::matmul_q8_0_batch_rows(j.w, j.x, j.y, r0, rn, j.cols, j.nt, j.rows);
}

int main() {
    Lcg rng;
    bool ok = true;

    std::printf("batch q8_0 parity, nt = 1..16 (512 x 512 fixture)\n");
    {
        std::vector<block_q8_0> w;
        make_weights(w, 512, 512, rng);
        for (u32 nt = 1; nt <= 16; ++nt) ok = check_nt(nt, w, 512, 512, rng) && ok;
    }

    // Streaming shape: the drafter's gate/up projection (2304 x 9216 Q8_0,
    // 21.5 MiB), four matrices per sweep so the working set (86 MiB) exceeds the
    // 32 MiB L3 and the read really comes from DRAM, as it does in decode.
    const u32 rows = 2304, cols = 9216, nt = 8, nmat = 4;
    std::vector<std::vector<block_q8_0>> w(nmat);
    for (u32 m = 0; m < nmat; ++m) make_weights(w[m], rows, cols, rng);
    std::vector<f32> x(static_cast<size_t>(nt) * cols), y(static_cast<size_t>(nt) * rows);
    for (auto& v : x) v = rng.sym(0.5f);

    const double bytes = double(nmat) * double(rows) * double(cols) * 1.0625;
    const u32 nthreads = std::max<u32>(1, std::thread::hardware_concurrency());
    const u32 want = nthreads * 4;
    const u32 chunk = std::max<u32>(1, (rows + want - 1) / want);
    const u32 tasks = (rows + chunk - 1) / chunk;

    std::printf("streaming 2304 x 9216 Q8_0, nt = %u, %u matrices, %u threads, %u row tasks\n",
                nt, nmat, nthreads, tasks);

    GemmJob job{nullptr, x.data(), y.data(), rows, cols, nt, chunk};
    ThreadPool pool;
    pool.init(nthreads);

    auto bench_threaded = [&]() {
        double best = 1e9;
        for (int r = 0; r < 3; ++r) {
            const double t0 = now_ms();
            for (u32 m = 0; m < nmat; ++m) {
                job.w = w[m].data();
                pool.run(gemm_chunk, &job, tasks);
            }
            const double dt = now_ms() - t0;
            if (dt < best) best = dt;
        }
        return best;
    };
    auto bench_serial = [&](bool batch) {
        double best = 1e9;
        for (int r = 0; r < 3; ++r) {
            const double t0 = now_ms();
            for (u32 m = 0; m < nmat; ++m) {
                if (batch) {
                    kern::box::matmul_q8_0_batch(w[m].data(), x.data(), y.data(), rows, cols, nt);
                } else {
                    for (u32 t = 0; t < nt; ++t)
                        kern::matvec(TensorType::Q8_0, w[m].data(), x.data() + static_cast<size_t>(t) * cols,
                                     y.data() + static_cast<size_t>(t) * rows, rows, cols);
                }
            }
            const double dt = now_ms() - t0;
            if (dt < best) best = dt;
        }
        return best;
    };

    const double tt = bench_threaded();
    const double tb = bench_serial(true);
    const double tp = bench_serial(false);
    std::printf("  batched, %2u threads   %7.3f ms  (%.1f GB/s unique)\n", nthreads, tt, bytes / (tt * 1e6));
    std::printf("  batched, 1 thread     %7.3f ms  (%.1f GB/s unique)\n", tb, bytes / (tb * 1e6));
    std::printf("  per-token, 1 thread   %7.3f ms  (%.1f GB/s unique)  tiled/plain %.2fx\n",
                tp, bytes / (tp * 1e6), tp / tb);

    std::printf(ok ? "test_batch: PASSED\n" : "test_batch: FAILED\n");
    return ok ? 0 : 1;
}
