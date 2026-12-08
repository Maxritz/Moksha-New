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

    // Streaming shape: the drafter's 21.5 MiB Q8_0 projections, four matrices
    // per pass so the working set (86 MiB) exceeds the 32 MiB L3 and the read
    // really comes from DRAM, as it does in decode. Every case prints the cost of ONE call and the GB/s of the unique
    // weight bytes in it, so the tile question is answered per call rather than
    // through a whole-prefill total dominated by per-process page faults.
    //
    // The sweep walks the whole 5..8 range the 8-token form covers: at nt = 8
    // the tile-4 alternative needs two weight passes (4 + 4), at nt = 5 two
    // (4 + 1) for barely more work, which is exactly the trade the rule makes.
    // Building this file with op.tile forced to 4 in matmul_q8_0_batch_rows
    // gives the other side of the comparison on the same shape.
    // Both orientations of a 21.5 MiB projection are real in the drafter:
    //   ffn_down     2304 rows x 9216 cols (wide x: 295 KiB per row at nt = 8)
    //   ffn_gate/up  9216 rows x 2304 cols (narrow x: 74 KiB per row)
    // so the sweep runs over both rather than one that happens to be named after
    // the wrong tensor.
    struct Case {
        const char* name;
        u32 rows, cols;
        std::vector<std::vector<block_q8_0>> w;
        std::vector<f32> x, y;
    };
    const u32 nmat = 4, maxnt = 8;
    Case cases[2] = {{ "ffn_down     (2304x9216)", 2304, 9216, {}, {}, {} },
                     { "ffn_gate/up  (9216x2304)", 9216, 2304, {}, {}, {} }};
    for (auto& c : cases) {
        c.w.resize(nmat);
        for (u32 m = 0; m < nmat; ++m) make_weights(c.w[m], c.rows, c.cols, rng);
        c.x.resize(static_cast<size_t>(maxnt) * c.cols);
        c.y.resize(static_cast<size_t>(maxnt) * c.rows);
        for (auto& v : c.x) v = rng.sym(0.5f);
    }

    // GB/s is unique bytes per call, so a row print above the host's DRAM
    // ceiling (~40 GB/s here) means those weights were still in L3 -- a cached
    // replay, not a weight-streaming rate. Read the rows below the ceiling when
    // arguing about streamed bytes.
    const u32 hw = std::max<u32>(1, std::thread::hardware_concurrency());
    std::printf("streaming per-call bandwidth (Q8_0, 21.5 MiB per matrix, %u matrices per pass)\n", nmat);
    for (auto& c : cases) {
        const double one_call_bytes = double(c.rows) * double(c.cols) * 1.0625;
        std::printf("  %s\n", c.name);
        for (u32 threads : {hw, 16u})
            for (u32 nt = 5; nt <= 8; ++nt) {
                const u32 chunk = std::max<u32>(1, (c.rows + threads * 4 - 1) / (threads * 4));
                const u32 tasks = (c.rows + chunk - 1) / chunk;
                ThreadPool pool;
                pool.init(threads);
                GemmJob job{c.w[0].data(), c.x.data(), c.y.data(), c.rows, c.cols, nt, chunk};
                double best = 1e9;
                for (int r = 0; r < 3; ++r) {
                    const double t0 = now_ms();
                    for (u32 m = 0; m < nmat; ++m) {
                        job.w = c.w[m].data();
                        pool.run(gemm_chunk, &job, tasks);
                    }
                    const double dt = now_ms() - t0;
                    if (dt < best) best = dt;
                }
                const double per_call = best / nmat;
                std::printf("    nt=%u thr=%2u tasks=%3u | %6.3f ms/call  %5.1f GB/s\n", nt, threads, tasks,
                            per_call, one_call_bytes / (per_call * 1e6));
            }
    }

    // Single-thread reference at nt = 8: the tiled form against plain matvec,
    // on the wide-x shape.
    {
        Case& c = cases[0];
        const double one_call_bytes = double(c.rows) * double(c.cols) * 1.0625;
        auto serial = [&](bool batch) {
            double best = 1e9;
            for (int r = 0; r < 3; ++r) {
                const double t0 = now_ms();
                for (u32 m = 0; m < nmat; ++m) {
                    if (batch) {
                        kern::box::matmul_q8_0_batch(c.w[m].data(), c.x.data(), c.y.data(), c.rows, c.cols, maxnt);
                    } else {
                        for (u32 t = 0; t < maxnt; ++t)
                            kern::matvec(TensorType::Q8_0, c.w[m].data(),
                                         c.x.data() + static_cast<size_t>(t) * c.cols,
                                         c.y.data() + static_cast<size_t>(t) * c.rows, c.rows, c.cols);
                    }
                }
                const double dt = now_ms() - t0;
                if (dt < best) best = dt;
            }
            return best;
        };
        const double tb = serial(true), tp = serial(false);
        std::printf("  %s nt=8 1 thread: batched %6.2f ms/call (%.1f GB/s), per-token %.2fx slower\n", c.name,
                    tb / nmat, one_call_bytes / (tb / nmat * 1e6), tp / tb);
    }

    std::printf(ok ? "test_batch: PASSED\n" : "test_batch: FAILED\n");
    return ok ? 0 : 1;
}
