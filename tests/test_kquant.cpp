// MOKSHA — K-quant multi-block AVX2-vs-scalar parity (16 super-blocks/row).
// The original Gate A used a single 256-wide block, which cannot catch
// vectorised dequant bugs that only appear when accumulating across blocks.
#include <cmath>
#include <cstdio>
#include <vector>

#include "kernels/kernels.h"

using namespace moksha;

namespace {
struct Lcg {
    u64 s = 88172645463325252ull;
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    f32 sym(f32 scale) {
        const f32 u = static_cast<f32>((next() >> 40) & 0xFFFFFFu) / 16777215.0f;
        return (u * 2.0f - 1.0f) * scale;
    }
};
int g_fails = 0;
f32 max_diff(const std::vector<f32>& a, const std::vector<f32>& b) {
    f32 m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::fabs(a[i] - b[i]) > m ? std::fabs(a[i] - b[i]) : m;
    return m;
}
f32 max_abs(const std::vector<f32>& v) {
    f32 m = 0.0f;
    for (f32 x : v) m = std::fabs(x) > m ? std::fabs(x) : m;
    return m;
}
void parity(const char* name, TensorType t, const void* w, const std::vector<f32>& x, u32 rows,
            u32 cols) {
    std::vector<f32> ref(rows), got(rows);
    kern::matvec_scalar(t, w, x.data(), ref.data(), rows, cols);
    kern::matvec(t, w, x.data(), got.data(), rows, cols);
    // Every kernel exercised here is an integer-dot (Q8_0-activation) kernel,
    // so it quantizes the activation before the dot and its error floor is that
    // quantization, bounded by 0.5 * d_x * sum|w| per row (d_x = amax(x)/127),
    // plus a small fp32 tail. Mirrors test_gateA's parity_q(): a layout bug still
    // shows ~100% error, so this catches every real defect without failing on
    // quantization noise (which the old 2e-3 relative bound did).
    f32 amax = 0.0f;
    for (f32 v : x) amax = std::fabs(v) > amax ? std::fabs(v) : amax;
    const f32 quant_step = amax / 127.0f;
    const u64 row_bytes = type_row_bytes(t, cols);
    f32 l1_worst = 0.0f;
    std::vector<f32> dq(cols);
    for (u32 r = 0; r < rows; ++r) {
        kern::dequant_row(t, static_cast<const u8*>(w) + static_cast<u64>(r) * row_bytes,
                          dq.data(), cols);
        f32 l1 = 0.0f;
        for (f32 v : dq) l1 += std::fabs(v);
        l1_worst = l1 > l1_worst ? l1 : l1_worst;
    }
    const f32 tol = 0.5f * quant_step * l1_worst + 1e-3f * (1.0f + max_abs(ref));
    const f32 d = max_diff(ref, got);
    std::printf("%-6s max|diff| %.3g tol %.3g -> %s\n", name, d, tol, d <= tol ? "ok" : "FAIL");
    if (d > tol) ++g_fails;
}
}  // namespace

int main() {
    std::printf("kernels: %s\n", kern::table().isa);
    const u32 krows = 4, knb = 16, kcols = knb * QK_K;  // 4096 cols = 16 blocks
    std::vector<f32> kx(kcols);
    Lcg rng;
    for (auto& v : kx) v = rng.sym(0.5f);

    std::vector<block_q4_K> w(krows * knb);
    for (u32 r = 0; r < krows * knb; ++r) {
        w[r].d = float_to_half(0.01f);
        w[r].dmin = float_to_half(0.005f);
        for (auto& s : w[r].scales) s = static_cast<u8>(rng.next() & 0xFF);
        for (auto& b : w[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
    }
    parity("q4_k", TensorType::Q4_K, w.data(), kx, krows, kcols);

    std::vector<block_q6_K> w6(krows * knb);
    for (u32 r = 0; r < krows * knb; ++r) {
        w6[r].d = float_to_half(0.01f);
        for (auto& b : w6[r].ql) b = static_cast<u8>(rng.next() & 0xFF);
        for (auto& b : w6[r].qh) b = static_cast<u8>(rng.next() & 0xFF);
        for (auto& s : w6[r].scales) s = static_cast<i8>(static_cast<int>(rng.next() % 41) - 20);
    }
    parity("q6_k", TensorType::Q6_K, w6.data(), kx, krows, kcols);

    std::vector<block_q5_K> w5(krows * knb);
    for (u32 r = 0; r < krows * knb; ++r) {
        w5[r].d = float_to_half(0.01f);
        w5[r].dmin = float_to_half(0.005f);
        for (auto& s : w5[r].scales) s = static_cast<u8>(rng.next() & 0xFF);
        for (auto& b : w5[r].qh) b = static_cast<u8>(rng.next() & 0xFF);
        for (auto& b : w5[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
    }
    parity("q5_k", TensorType::Q5_K, w5.data(), kx, krows, kcols);

    std::vector<block_q2_K> w2(krows * knb);
    for (u32 r = 0; r < krows * knb; ++r) {
        w2[r].d = float_to_half(0.01f);
        w2[r].dmin = float_to_half(0.005f);
        for (auto& s : w2[r].scales) s = static_cast<u8>(rng.next() & 0xFF);
        for (auto& b : w2[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
    }
    parity("q2_k", TensorType::Q2_K, w2.data(), kx, krows, kcols);

    // Remaining AVX2 types at large cols (multi-block).
    {
        const u32 nb = kcols / QK;  // 128
        std::vector<block_iq4_nl> w(krows * nb);
        for (u32 r = 0; r < krows * nb; ++r) {
            w[r].d = float_to_half(0.01f);
            for (auto& b : w[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("iq4_nl", TensorType::IQ4_NL, w.data(), kx, krows, kcols);
    }
    {
        const u32 nb = kcols / QK;
        std::vector<block_mxfp4> w(krows * nb);
        for (u32 r = 0; r < krows * nb; ++r) {
            w[r].e = static_cast<u8>(100 + (rng.next() % 40));
            for (auto& b : w[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("mxfp4", TensorType::MXFP4, w.data(), kx, krows, kcols);
    }
    {
        const u32 nb = kcols / QK;
        std::vector<block_rocmfp4> w(krows * nb);
        for (u32 r = 0; r < krows * nb; ++r) {
            for (auto& b : w[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
            w[r].e[0] = static_cast<u8>(100 + (rng.next() % 40));
            w[r].e[1] = static_cast<u8>(100 + (rng.next() % 40));
        }
        parity("rocmfp4", TensorType::ROCMFP4, w.data(), kx, krows, kcols);
    }
    {
        const u32 nb = kcols / QK;
        std::vector<block_rocmfp4_fast> w(krows * nb);
        for (u32 r = 0; r < krows * nb; ++r) {
            for (auto& b : w[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
            w[r].e = static_cast<u8>(100 + (rng.next() % 40));
        }
        parity("rocmfp4f", TensorType::ROCMFP4_FAST, w.data(), kx, krows, kcols);
    }
    {
        const u32 nb = kcols / QK;
        std::vector<block_rocmfp6> w(krows * nb);
        for (u32 r = 0; r < krows * nb; ++r) {
            for (auto& b : w[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
            w[r].e[0] = static_cast<u8>(100 + (rng.next() % 40));
            w[r].e[1] = static_cast<u8>(100 + (rng.next() % 40));
        }
        parity("rocmfp6", TensorType::ROCMFP6, w.data(), kx, krows, kcols);
    }
    {
        const u32 nb = kcols / QK;
        std::vector<block_rocmfp2> w(krows * nb);
        for (u32 r = 0; r < krows * nb; ++r) {
            for (auto& b : w[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
            w[r].e[0] = static_cast<u8>(100 + (rng.next() % 40));
            w[r].e[1] = static_cast<u8>(100 + (rng.next() % 40));
        }
        parity("rocmfp2", TensorType::ROCMFP2, w.data(), kx, krows, kcols);
    }
    {
        const u32 nb = kcols / QK1_0;  // 32
        std::vector<block_q1_0> w(krows * nb);
        for (u32 r = 0; r < krows * nb; ++r) {
            w[r].d = float_to_half(0.01f);
            for (auto& b : w[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("q1_0", TensorType::Q1_0, w.data(), kx, krows, kcols);
    }
    {
        const u32 nb = kcols / QK_K;  // 16
        std::vector<block_iq4_xs> w(krows * nb);
        for (u32 r = 0; r < krows * nb; ++r) {
            w[r].d = float_to_half(0.01f);
            w[r].scales_h = static_cast<u16>(rng.next() & 0xFFFF);
            for (auto& b : w[r].scales_l) b = static_cast<u8>(rng.next() & 0xFF);
            for (auto& b : w[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("iq4_xs", TensorType::IQ4_XS, w.data(), kx, krows, kcols);
    }
    {
        const u32 nb = kcols / QK_NVFP4;  // 64
        std::vector<block_nvfp4> w(krows * nb);
        for (u32 r = 0; r < krows * nb; ++r) {
            for (auto& b : w[r].d) b = static_cast<u8>(rng.next() & 0x7F);
            for (auto& b : w[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("nvfp4", TensorType::NVFP4, w.data(), kx, krows, kcols);
    }

    std::printf("%s\n", g_fails ? "FAILED" : "PASSED");
    return g_fails ? 1 : 0;
}