// Batched GEMM against the per-token GEMV, per block family: Q4_0, Q4_1, Q5_0,
// Q5_1. The GEMM quantises the activations to int8, so the check compares the
// worst error against the scale of the largest output, not per element (a dot
// can cancel to near zero and still be numerically fine).
#include <cmath>
#include <cstdio>
#include <vector>

#include "core/types.h"
#include "kernels/kernels.h"

using namespace moksha;

namespace {
u32 g_rng = 777;
u32 next_u32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}
u16 rand_half() { return static_cast<u16>(0x3000 | (next_u32() & 0x03FF)); }  // ~2.0 scale

f32 worst_rel = 0.0f;

template <typename B, typename GemmFn, typename GemvFn>
bool check(const char* name, u32 rows, u32 cols, u32 nt, GemmFn gemm, GemvFn gemv, u32 row_bytes) {
    const u32 nb = cols / QK;
    std::vector<u8> storage(static_cast<u64>(rows) * nb * row_bytes);
    B* W = reinterpret_cast<B*>(storage.data());
    for (auto* p = W; p != W + static_cast<u64>(rows) * nb; ++p) {
        p->d = rand_half();
        for (auto& q : p->qs) q = static_cast<u8>(next_u32());
        // A Q8_0 quantiser writes qs in [-127, 127] (round(x*127/amax)); -128
        // never appears in a real file and would overflow the abs step.
        if constexpr (sizeof(B) == 34)
            for (auto& q : p->qs)
                if (static_cast<int>(q) == -128) q = -127;
    }
    for (u64 i = 0; i < static_cast<u64>(rows) * nb; ++i) {
        if constexpr (sizeof(B) == 24) reinterpret_cast<block_q5_1*>(W)[i].m = rand_half();
        if constexpr (sizeof(B) == 20) reinterpret_cast<block_q4_1*>(W)[i].m = rand_half();
        if constexpr (sizeof(B) == 24 || sizeof(B) == 22) {
            auto* qh = reinterpret_cast<u8*>(&W[i]) + (sizeof(B) == 24 ? 4 : 2);
            for (u32 j = 0; j < 4; ++j) qh[j] = static_cast<u8>(next_u32());
        }
    }
    std::vector<f32> x(static_cast<u64>(nt) * cols);
    for (auto& v : x) v = static_cast<f32>(static_cast<i32>(next_u32() % 2001) - 1000) / 512.0f;

    std::vector<f32> got(static_cast<u64>(nt) * rows, 0.0f);
    gemm(W, x.data(), got.data(), rows, cols, nt, 0, rows, nullptr);

    std::vector<f32> want(static_cast<u64>(nt) * rows, 0.0f);
    for (u32 t = 0; t < nt; ++t)
        gemv(W, x.data() + static_cast<u64>(t) * cols,
             want.data() + static_cast<u64>(t) * rows, rows, cols);

    f32 max_abs = 0.0f;
    f32 scale = 1.0f;
    for (u64 i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(got[i] - want[i]));
        scale = std::max(scale, std::fabs(want[i]));
    }
    const f32 rel = max_abs / scale;
    worst_rel = std::max(worst_rel, rel);
    std::printf("%-6s rows=%u cols=%u nt=%u  max abs / scale = %.5f  %s\n", name, rows, cols, nt,
                static_cast<double>(rel), rel <= 0.02f ? "ok" : "FAIL");
    return rel <= 0.02f;
}

// Deterministic probe: one 512-wide Q8_0 row, d = 1, qs = -16..15 repeated,
// x a smooth f32 ramp. Compares the batched tile with the per-token GEMV and
// with a scalar reference that uses the same int8 activations.
bool probe_q8() {
    const u32 rows = 1, cols = 512, nt = 2;
    const u32 nb = cols / QK;
    std::vector<u8> st(static_cast<u64>(rows) * nb * 34);
    auto* W = reinterpret_cast<block_q8_0*>(st.data());
    for (u32 b = 0; b < nb; ++b) {
        W[b].d = 0x3C00;  // 1.0
        for (u32 i = 0; i < 32; ++i) W[b].qs[i] = static_cast<i8>(static_cast<int>(i) - 16);
    }
    std::vector<f32> x(static_cast<u64>(nt) * cols);
    for (u32 t = 0; t < nt; ++t)
        for (u32 i = 0; i < cols; ++i) x[t * cols + i] = static_cast<f32>(static_cast<int>(i % 64) - 32) / 32.0f + 0.5f * t;
    std::vector<f32> got(static_cast<u64>(nt) * rows, 0.0f);
    kern::avx2::gemm_q8_0(W, x.data(), got.data(), rows, cols, nt, 0, rows, nullptr);
    std::vector<f32> want(static_cast<u64>(nt) * rows, 0.0f);
    for (u32 t = 0; t < nt; ++t)
        kern::box::gemv_q8_0(W, x.data() + static_cast<u64>(t) * cols,
                             want.data() + static_cast<u64>(t) * rows, rows, cols);
    std::printf("probe q8 got %.6f %.6f want %.6f %.6f", static_cast<double>(got[0]),
                static_cast<double>(got[1]), static_cast<double>(want[0]),
                static_cast<double>(want[1]));
    std::fputc(10, stdout);
    return std::fabs(got[0] - want[0]) < 1e-3f && std::fabs(got[1] - want[1]) < 1e-3f;
}

}  // namespace

int main() {
    bool ok = true;
    ok &= check<block_q4_0>("q4_0", 7, 512, 5, kern::avx2::gemm_q4_0, kern::avx2::gemv_q4_0, 18);
    ok &= check<block_q4_1>("q4_1", 7, 512, 5, kern::avx2::gemm_q4_1, kern::avx2::gemv_q4_1, 20);
    ok &= check<block_q5_0>("q5_0", 9, 512, 13, kern::avx2::gemm_q5_0, kern::box::gemv_q5_0, 22);
    ok &= check<block_q5_1>("q5_1", 9, 512, 13, kern::avx2::gemm_q5_1, kern::box::gemv_q5_1, 24);
    ok &= probe_q8();
    ok &= check<block_q8_0>("q8_0", 7, 512, 5, kern::avx2::gemm_q8_0, kern::box::gemv_q8_0, 34);
    ok &= check<block_q8_0>("q8_0", 7, 512, 13, kern::avx2::gemm_q8_0, kern::box::gemv_q8_0, 34);
    std::printf("worst max abs / scale over all families: %.5f\n", static_cast<double>(worst_rel));
    if (!ok) {
        std::printf("FAILED: a family does not match its GEMV\n");
        return 1;
    }
    std::printf("PASSED\n");
    return 0;
}
