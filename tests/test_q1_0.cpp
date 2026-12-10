// Q1_0 ternary GEMV: sign convention, block stride and a double reference.
// A logit run can hide a wrong bit order for many tokens; this cannot.
#include <cmath>
#include <cstdio>
#include <vector>

#include "core/types.h"
#include "kernels/kernels.h"

using namespace moksha;

namespace {
u32 g_rng = 12345;
u32 next_u32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}
constexpr u16 kHalfOne = 0x3C00;  // 1.0 in fp16
}  // namespace

int main() {
    const u32 rows = 5;   // odd, so the four-row loop and the tail both run
    const u32 cols = 512; // four 128-weight blocks per row
    const u32 nb = cols / QK1_0;

    std::vector<block_q1_0> W(static_cast<u64>(rows) * nb);
    std::vector<f32> x(cols);
    for (u32 i = 0; i < cols; ++i) x[i] = static_cast<f32>(static_cast<i32>(next_u32() % 2001) - 1000) / 512.0f;
    for (auto& b : W) {
        b.d = kHalfOne;
        for (auto& q : b.qs) q = static_cast<u8>(next_u32());
    }

    std::vector<f32> got(rows, 0.0f);
    kern::avx2::gemv_q1_0(W.data(), x.data(), got.data(), rows, cols);

    std::vector<double> want(rows, 0.0);
    for (u32 r = 0; r < rows; ++r) {
        const block_q1_0* row = W.data() + static_cast<u64>(r) * nb;
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            for (u32 j = 0; j < QK1_0 / 8; ++j) {
                const u8 q = row[b].qs[j];
                for (u32 k = 0; k < 8; ++k) {
                    const f32 w = ((q >> k) & 1) ? -d : d;
                    want[r] += static_cast<double>(w) * x[static_cast<u64>(b) * QK1_0 + j * 8 + k];
                }
            }
        }
    }

    double scale = 0.0;
    for (u32 r = 0; r < rows; ++r) {
        const block_q1_0* row = W.data() + static_cast<u64>(r) * nb;
        for (u32 b = 0; b < nb; ++b)
            for (u32 j = 0; j < QK1_0; ++j) scale += std::fabs(static_cast<double>(x[j]));
    }
    const double tol = 1e-6 * scale / rows;

    int fails = 0;
    for (u32 r = 0; r < rows; ++r) {
        const double diff = std::fabs(static_cast<double>(got[r]) - want[r]);
        if (!(diff <= tol)) {
            std::printf("FAILED: row %u got %.9g want %.9g (|d| %.3g, tol %.3g)\n", r, got[r], want[r],
                        diff, tol);
            ++fails;
        }
    }

    // All sign bits set: every weight of the block is -d, so the dot is -sum(x).
    {
        std::vector<block_q1_0> ones(nb);
        for (auto& b : ones) {
            b.d = kHalfOne;
            for (auto& q : b.qs) q = 0xFF;
        }
        f32 y = 0.0f;
        kern::avx2::gemv_q1_0(ones.data(), x.data(), &y, 1, cols);
        double sx = 0.0;
        for (u32 i = 0; i < cols; ++i) sx += x[i];
        if (!(std::fabs(static_cast<double>(y) + sx) <= tol)) {
            std::printf("FAILED: all-negative block got %.9g want %.9g\n", y, -sx);
            ++fails;
        }
    }

    if (fails) return 1;
    std::printf("OK: Q1_0 gemv matches the double reference on %u rows x %u cols\n", rows, cols);
    return 0;
}
