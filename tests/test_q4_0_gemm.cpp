// Q4_0 GEMM against the per-token GEMV: same arithmetic to within the int8
// activation quantisation the GEMM uses. Catches a wrong nibble order, a wrong
// token stride or a missing block-scale term before a logit run can hide it.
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
}  // namespace

int main() {
    const u32 rows = 7;    // odd, so the tail of the row loop runs
    const u32 cols = 512;  // 16 blocks of 32
    const u32 nt = 5;      // not a multiple of the token block
    const u32 nb = cols / QK;

    std::vector<block_q4_0> W(static_cast<u64>(rows) * nb);
    for (auto& b : W) {
        b.d = static_cast<u16>(0x3000 | (next_u32() & 0x03FF));  // 2.0-ish scales
        for (auto& q : b.qs) q = static_cast<u8>(next_u32());
    }
    std::vector<f32> x(static_cast<u64>(nt) * cols);
    for (auto& v : x) v = static_cast<f32>(static_cast<i32>(next_u32() % 2001) - 1000) / 512.0f;

    std::vector<f32> got(static_cast<u64>(nt) * rows, 0.0f);
    kern::avx2::gemm_q4_0(W.data(), x.data(), got.data(), rows, cols, nt, 0, rows);

    std::vector<f32> want(static_cast<u64>(nt) * rows, 0.0f);
    for (u32 t = 0; t < nt; ++t)
        kern::avx2::gemv_q4_0(W.data(), x.data() + static_cast<u64>(t) * cols,
                              want.data() + static_cast<u64>(t) * rows, rows, cols);

    f32 max_abs = 0.0f;
    f32 max_rel = 0.0f;
    f32 max_abs_want = 0.0f;
    for (u64 i = 0; i < got.size(); ++i) {
        const f32 d = std::fabs(got[i] - want[i]);
        max_abs = std::max(max_abs, d);
        max_abs_want = std::max(max_abs_want, std::fabs(want[i]));
        const f32 denom = std::max(1.0f, std::fabs(want[i]));
        max_rel = std::max(max_rel, d / denom);
    }
    std::printf("q4_0 gemm vs gemv: max abs %.6g, max rel %.6g\n",
                static_cast<double>(max_abs), static_cast<double>(max_rel));
    // Int8 activation quantisation is approximate: compare against the scale of
    // the largest output, not against each output (a dot can cancel to near 0).
    const f32 scale = std::max(1.0f, max_abs_want);
    std::printf("scale %.6g, max abs / scale %.6g", static_cast<double>(scale), static_cast<double>(max_abs / scale)); std::fputc(10, stdout);
    if (max_abs > 0.02f * scale) {
        std::printf("FAILED: the GEMM does not match the GEMV\n");
        return 1;
    }
    std::printf("PASSED\n");
    return 0;
}
