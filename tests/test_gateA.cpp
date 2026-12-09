// MOKSHA — Gate A: scalar oracle vs dispatcher parity across quant formats.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "kernels/kernels.h"

using namespace moksha;

namespace {

struct Lcg {
    u64 s = 88172645463325252ull;
    u64 next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    f32 sym(f32 scale) {
        const f32 u = static_cast<f32>((next() >> 40) & 0xFFFFFFu) / 16777215.0f;
        return (u * 2.0f - 1.0f) * scale;
    }
};

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL %s\n", what);
        ++g_fails;
    } else {
        std::printf("ok   %s\n", what);
    }
}

f32 max_abs(const std::vector<f32>& v) {
    f32 m = 0.0f;
    for (f32 x : v) m = std::fabs(x) > m ? std::fabs(x) : m;
    return m;
}

f32 max_diff(const std::vector<f32>& a, const std::vector<f32>& b) {
    f32 m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const f32 d = std::fabs(a[i] - b[i]);
        m = d > m ? d : m;
    }
    return m;
}

void parity(const char* name, TensorType t, const void* w, const std::vector<f32>& x,
            u32 rows, u32 cols) {
    std::vector<f32> ref(rows), got(rows);
    kern::matvec_scalar(t, w, x.data(), ref.data(), rows, cols);
    kern::matvec(t, w, x.data(), got.data(), rows, cols);
    bool finite = true;
    for (f32 v : ref) finite = finite && std::isfinite(v);
    const f32 tol = 2e-3f * (1.0f + max_abs(ref));
    const f32 d = max_diff(ref, got);
    char msg[128];
    std::snprintf(msg, sizeof(msg), "%s parity (max |diff| %.3g, tol %.3g)", name, d, tol);
    check(finite, (std::string(name) + " finite").c_str());
    check(d <= tol, msg);
}

// Parity for the integer-dot (Q8_0-activation) kernels: the error is the
// activation quantization itself, bounded by 0.5 * d_x * sum|w| per row
// (d_x = amax(x)/127). A layout bug gives ~100% error, so this bound still
// catches every real bug while not flagging quantization noise.
void parity_q(const char* name, TensorType t, const void* w, const std::vector<f32>& x,
              u32 rows, u32 cols) {
    std::vector<f32> ref(rows), got(rows);
    kern::matvec_scalar(t, w, x.data(), ref.data(), rows, cols);
    kern::matvec(t, w, x.data(), got.data(), rows, cols);
    bool finite = true;
    for (f32 v : ref) finite = finite && std::isfinite(v);
    f32 amax = 0.0f;
    for (f32 v : x) amax = std::fabs(v) > amax ? std::fabs(v) : amax;
    const f32 dx = amax / 127.0f;
    const u64 rb = type_row_bytes(t, cols);
    f32 worst = 0.0f;
    std::vector<f32> dq(cols);
    for (u32 r = 0; r < rows; ++r) {
        kern::dequant_row(t, static_cast<const u8*>(w) + static_cast<u64>(r) * rb, dq.data(),
                          cols);
        f32 s = 0.0f;
        for (f32 v : dq) s += std::fabs(v);
        worst = s > worst ? s : worst;
    }
    const f32 tol = 0.5f * dx * worst + 1e-3f * (1.0f + max_abs(ref));
    const f32 d = max_diff(ref, got);
    char msg[160];
    std::snprintf(msg, sizeof(msg), "%s parity (max |diff| %.3g, tol %.3g)", name, d, tol);
    check(finite, (std::string(name) + " finite").c_str());
    check(d <= tol, msg);
}

// Exact layout check: with x = e_j the GEMV must return dequant_row[j]
// bit-for-bit (one-hot quantizes exactly). Catches any nibble/bit-order bug
// regardless of the random-data tolerance above.
void layout(const char* name, TensorType t, const void* w, u32 cols) {
    std::vector<f32> dq(cols);
    kern::dequant_row(t, w, dq.data(), cols);
    int bad = 0;
    std::vector<f32> x(cols), y(1);
    for (u32 j = 0; j < cols; ++j) {
        std::fill(x.begin(), x.end(), 0.0f);
        x[j] = 1.0f;
        kern::matvec(t, w, x.data(), y.data(), 1, cols);
        if (std::fabs(y[0] - dq[j]) > 1e-3f * (1.0f + std::fabs(dq[j]))) ++bad;
    }
    char msg[128];
    std::snprintf(msg, sizeof(msg), "%s layout (one-hot bad %d/%u)", name, bad, cols);
    check(bad == 0, msg);
}

}  // namespace

int main() {
    std::printf("kernels: %s\n", kern::table().isa);
    const u32 rows = 8, cols = 64;
    std::vector<f32> x(cols);
    Lcg rng;
    for (auto& v : x) v = rng.sym(0.5f);

    {
        std::vector<f32> w(rows * cols);
        for (auto& v : w) v = rng.sym(0.1f);
        parity("f32", TensorType::F32, w.data(), x, rows, cols);
    }
    {
        std::vector<u16> w(rows * cols);
        for (auto& v : w) v = float_to_half(rng.sym(0.1f));
        parity("f16", TensorType::F16, w.data(), x, rows, cols);
    }
    {
        std::vector<u16> w(rows * cols);
        for (auto& v : w) v = float_to_bf16(rng.sym(0.1f));
        parity("bf16", TensorType::BF16, w.data(), x, rows, cols);
    }
    {
        const u32 nb = cols / QK;
        std::vector<block_q8_0> w(rows * nb);
        for (u32 r = 0; r < rows; ++r) {
            for (u32 b = 0; b < nb; ++b) {
                w[r * nb + b].d = float_to_half(0.02f);
                for (u32 j = 0; j < QK; ++j) {
                    w[r * nb + b].qs[j] = static_cast<i8>(static_cast<int>(rng.next() % 255) - 127);
                }
            }
        }
        parity("q8_0", TensorType::Q8_0, w.data(), x, rows, cols);
    }
    {
        const u32 nb = cols / QK;
        std::vector<block_q4_0> w(rows * nb);
        for (u32 r = 0; r < rows; ++r) {
            for (u32 b = 0; b < nb; ++b) {
                w[r * nb + b].d = float_to_half(0.03f);
                for (u32 j = 0; j < QK / 2; ++j) {
                    w[r * nb + b].qs[j] = static_cast<u8>(rng.next() & 0xFF);
                }
            }
        }
        parity_q("q4_0", TensorType::Q4_0, w.data(), x, rows, cols);
        layout("q4_0", TensorType::Q4_0, w.data(), cols);
    }
    {
        const u32 nb = cols / QK;
        std::vector<block_q4_1> w(rows * nb);
        for (u32 r = 0; r < rows * nb; ++r) {
            w[r].d = float_to_half(0.03f);
            w[r].m = float_to_half(0.01f);
            for (u32 j = 0; j < QK / 2; ++j) w[r].qs[j] = static_cast<u8>(rng.next() & 0xFF);
        }
        parity_q("q4_1", TensorType::Q4_1, w.data(), x, rows, cols);
        layout("q4_1", TensorType::Q4_1, w.data(), cols);
    }
    {
        const u32 nb = cols / QK;
        std::vector<block_q5_0> w(rows * nb);
        for (u32 r = 0; r < rows * nb; ++r) {
            w[r].d = float_to_half(0.03f);
            for (u32 j = 0; j < 4; ++j) w[r].qh[j] = static_cast<u8>(rng.next() & 0xFF);
            for (u32 j = 0; j < 16; ++j) w[r].qs[j] = static_cast<u8>(rng.next() & 0xFF);
        }
        parity_q("q5_0", TensorType::Q5_0, w.data(), x, rows, cols);
        layout("q5_0", TensorType::Q5_0, w.data(), cols);
    }
    {
        const u32 nb = cols / QK;
        std::vector<block_q5_1> w(rows * nb);
        for (u32 r = 0; r < rows * nb; ++r) {
            w[r].d = float_to_half(0.03f);
            w[r].m = float_to_half(0.01f);
            for (u32 j = 0; j < 4; ++j) w[r].qh[j] = static_cast<u8>(rng.next() & 0xFF);
            for (u32 j = 0; j < 16; ++j) w[r].qs[j] = static_cast<u8>(rng.next() & 0xFF);
        }
        parity_q("q5_1", TensorType::Q5_1, w.data(), x, rows, cols);
        layout("q5_1", TensorType::Q5_1, w.data(), cols);
    }
    {
        const u32 nb = cols / QK2_0;
        std::vector<block_q2_0> w(rows * nb);
        for (u32 r = 0; r < rows * nb; ++r) {
            w[r].d = float_to_half(0.03f);
            for (u32 j = 0; j < QK2_0 / 4; ++j) w[r].qs[j] = static_cast<u8>(rng.next() & 0xFF);
        }
        parity_q("q2_0", TensorType::Q2_0, w.data(), x, rows, cols);
        layout("q2_0", TensorType::Q2_0, w.data(), cols);
    }
    {
        // K-quants: one super-block per row, so cols = 256.
        const u32 krows = 4, kcols = QK_K;
        std::vector<f32> kx(kcols);
        for (auto& v : kx) v = rng.sym(0.5f);

        std::vector<block_q4_K> w(krows);
        for (u32 r = 0; r < krows; ++r) {
            w[r].d = float_to_half(0.01f);
            w[r].dmin = float_to_half(0.005f);
            for (auto& s : w[r].scales) s = static_cast<u8>(rng.next() & 0xFF);
            for (auto& b : w[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity_q("q4_k", TensorType::Q4_K, w.data(), kx, krows, kcols);

        std::vector<block_q6_K> w6(krows);
        for (u32 r = 0; r < krows; ++r) {
            w6[r].d = float_to_half(0.01f);
            for (auto& b : w6[r].ql) b = static_cast<u8>(rng.next() & 0xFF);
            for (auto& b : w6[r].qh) b = static_cast<u8>(rng.next() & 0xFF);
            for (auto& s : w6[r].scales) s = static_cast<i8>(static_cast<int>(rng.next() % 41) - 20);
        }
        parity_q("q6_k", TensorType::Q6_K, w6.data(), kx, krows, kcols);

        std::vector<block_q5_K> w5(krows);
        for (u32 r = 0; r < krows; ++r) {
            w5[r].d = float_to_half(0.01f);
            w5[r].dmin = float_to_half(0.005f);
            for (auto& s : w5[r].scales) s = static_cast<u8>(rng.next() & 0xFF);
            for (auto& b : w5[r].qh) b = static_cast<u8>(rng.next() & 0xFF);
            for (auto& b : w5[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity_q("q5_k", TensorType::Q5_K, w5.data(), kx, krows, kcols);

        std::vector<block_q2_K> w2(krows);
        for (u32 r = 0; r < krows; ++r) {
            w2[r].d = float_to_half(0.01f);
            w2[r].dmin = float_to_half(0.005f);
            for (auto& s : w2[r].scales) s = static_cast<u8>(rng.next() & 0xFF);
            for (auto& b : w2[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity_q("q2_k", TensorType::Q2_K, w2.data(), kx, krows, kcols);

        std::vector<block_q3_K> w3(krows);
        for (u32 r = 0; r < krows; ++r) {
            w3[r].d = float_to_half(0.01f);
            for (auto& b : w3[r].hmask) b = static_cast<u8>(rng.next() & 0xFF);
            for (auto& b : w3[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
            for (auto& s : w3[r].scales) s = static_cast<u8>(rng.next() & 0xFF);
        }
        parity_q("q3_k", TensorType::Q3_K, w3.data(), kx, krows, kcols);

        // Exact layout (one-hot) for every integer-dot format.
        layout("q4_k", TensorType::Q4_K, w.data(), kcols);
        layout("q5_k", TensorType::Q5_K, w5.data(), kcols);
        layout("q6_k", TensorType::Q6_K, w6.data(), kcols);
        layout("q2_k", TensorType::Q2_K, w2.data(), kcols);
        layout("q3_k", TensorType::Q3_K, w3.data(), kcols);

        // Pre-quantized path (engine decode): quantize once, GEMV in chunks.
        {
            std::vector<block_q8_0> xq(kcols / QK);
            std::vector<i32> sums(kcols / 16);
            kern::box::quantize_q8_0_sums(kx.data(), xq.data(), sums.data(), kcols);
            std::vector<f32> got(krows), ref(krows);
            kern::matvec_scalar(TensorType::Q4_K, w.data(), kx.data(), ref.data(), krows, kcols);
            bool ok = true;
            for (u32 r0 = 0; r0 < krows; r0 += 2) {
                const u32 nr = (krows - r0 < 2) ? (krows - r0) : 2;
                ok = kern::box::gemv_q(TensorType::Q4_K,
                                       reinterpret_cast<const u8*>(w.data()) +
                                           static_cast<u64>(r0) * sizeof(block_q4_K),
                                       xq.data(), sums.data(), got.data() + r0, nr, kcols) &&
                     ok;
            }
            check(ok, "gemv_q chunked handled");
            const f32 d = max_diff(ref, got);
            check(d < 0.5f * (0.5f / 127.0f) * 2000.0f + 0.05f, "gemv_q chunked parity");
            check(!kern::box::gemv_q(TensorType::F32, w.data(), xq.data(), sums.data(),
                                     got.data(), 1, kcols),
                  "gemv_q refuses F32");
        }

        const u32 iq_nb = kcols / QK;   // 256/32 = 8 blocks per row
        std::vector<block_iq4_nl> wi(krows * iq_nb);
        for (u32 r = 0; r < krows * iq_nb; ++r) {
            wi[r].d = float_to_half(0.01f);
            for (auto& b : wi[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("iq4_nl", TensorType::IQ4_NL, wi.data(), kx, krows, kcols);

        const u32 fp4_nb = kcols / QK;   // 256/32 = 8 blocks per row
        std::vector<block_mxfp4> wm(krows * fp4_nb);
        for (u32 r = 0; r < krows * fp4_nb; ++r) {
            wm[r].e = static_cast<u8>(100 + (rng.next() % 40));   // 2^(e-127) in a sane range
            for (auto& b : wm[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("mxfp4", TensorType::MXFP4, wm.data(), kx, krows, kcols);

        std::vector<block_rocmfp4> wr4(krows * fp4_nb);
        for (u32 r = 0; r < krows * fp4_nb; ++r) {
            wr4[r].e[0] = static_cast<u8>(100 + (rng.next() % 30));
            wr4[r].e[1] = static_cast<u8>(100 + (rng.next() % 30));
            for (auto& b : wr4[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("rocmfp4", TensorType::ROCMFP4, wr4.data(), kx, krows, kcols);

        std::vector<block_rocmfp4_fast> wrf(krows * fp4_nb);
        for (u32 r = 0; r < krows * fp4_nb; ++r) {
            wrf[r].e = static_cast<u8>(100 + (rng.next() % 30));
            for (auto& b : wrf[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("rocmfp4_fast", TensorType::ROCMFP4_FAST, wrf.data(), kx, krows, kcols);

        std::vector<block_rocmfp6> wr6(krows * fp4_nb);
        for (u32 r = 0; r < krows * fp4_nb; ++r) {
            wr6[r].e[0] = static_cast<u8>(100 + (rng.next() % 30));
            wr6[r].e[1] = static_cast<u8>(100 + (rng.next() % 30));
            for (auto& b : wr6[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("rocmfp6", TensorType::ROCMFP6, wr6.data(), kx, krows, kcols);

        std::vector<block_rocmfp2> wr2(krows * fp4_nb);
        for (u32 r = 0; r < krows * fp4_nb; ++r) {
            wr2[r].e[0] = static_cast<u8>(100 + (rng.next() % 30));
            wr2[r].e[1] = static_cast<u8>(100 + (rng.next() % 30));
            for (auto& b : wr2[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("rocmfp2", TensorType::ROCMFP2, wr2.data(), kx, krows, kcols);

        std::vector<block_iq4_xs> wx(krows);
        for (u32 r = 0; r < krows; ++r) {
            wx[r].d = float_to_half(0.01f);
            wx[r].scales_h = static_cast<u16>(rng.next() & 0xFFFF);
            for (auto& s : wx[r].scales_l) s = static_cast<u8>(rng.next() & 0xFF);
            for (auto& b : wx[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("iq4_xs", TensorType::IQ4_XS, wx.data(), kx, krows, kcols);

        const u32 nv_nb = kcols / QK_NVFP4;   // 256/64 = 4 blocks per row
        std::vector<block_nvfp4> wn(krows * nv_nb);
        for (u32 r = 0; r < krows * nv_nb; ++r) {
            for (auto& e : wn[r].d) e = static_cast<u8>(rng.next() & 0x7E);  // UE4M3, avoid 0x7F NaN
            for (auto& b : wn[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("nvfp4", TensorType::NVFP4, wn.data(), kx, krows, kcols);

        const u32 q1_nb = kcols / QK1_0;   // 256/128 = 2 blocks per row
        std::vector<block_q1_0> w1(krows * q1_nb);
        for (u32 r = 0; r < krows * q1_nb; ++r) {
            w1[r].d = float_to_half(0.01f);
            for (auto& b : w1[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("q1_0", TensorType::Q1_0, w1.data(), kx, krows, kcols);

        std::vector<block_tq2_0> wt2(krows);
        for (u32 r = 0; r < krows; ++r) {
            wt2[r].d = float_to_half(0.01f);
            for (auto& b : wt2[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("tq2_0", TensorType::TQ2_0, wt2.data(), kx, krows, kcols);

        std::vector<block_tq1_0> wt1(krows);
        for (u32 r = 0; r < krows; ++r) {
            wt1[r].d = float_to_half(0.01f);
            for (auto& b : wt1[r].qs) b = static_cast<u8>(rng.next() & 0xFF);
            for (auto& b : wt1[r].qh) b = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("tq1_0", TensorType::TQ1_0, wt1.data(), kx, krows, kcols);

        std::vector<block_iq2_xxs> wxx(krows);
        for (u32 r = 0; r < krows; ++r) {
            wxx[r].d = float_to_half(0.01f);
            for (auto& q : wxx[r].qs) q = static_cast<u16>(rng.next() & 0xFFFF);
        }
        parity("iq2_xxs", TensorType::IQ2_XXS, wxx.data(), kx, krows, kcols);

        std::vector<block_iq2_xs> wxs(krows);
        for (u32 r = 0; r < krows; ++r) {
            wxs[r].d = float_to_half(0.01f);
            for (auto& q : wxs[r].qs) q = static_cast<u16>(rng.next() & 0xFFFF);
            for (auto& s : wxs[r].scales) s = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("iq2_xs", TensorType::IQ2_XS, wxs.data(), kx, krows, kcols);

        std::vector<block_iq2_s> wss(krows);
        for (u32 r = 0; r < krows; ++r) {
            wss[r].d = float_to_half(0.01f);
            for (auto& q : wss[r].qs) q = static_cast<u8>(rng.next() & 0xFF);
            for (auto& q : wss[r].qh) q = static_cast<u8>(rng.next() & 0xFF);
            for (auto& s : wss[r].scales) s = static_cast<u8>(rng.next() & 0xFF);
        }
        parity_q("iq2_s", TensorType::IQ2_S, wss.data(), kx, krows, kcols);
        layout("iq2_s", TensorType::IQ2_S, wss.data(), kcols);

        // IQ1_S has an AVX2 kernel (`avx2::gemv_iq1_s`) and, until this case, no
        // parity anywhere in the tree: only the type-coverage gate named it. IQ1_M
        // is deliberately absent: the dispatcher installs no kernel for it, so
        // scalar-vs-dispatched parity would compare the oracle with itself.
        std::vector<block_iq1_s> w1s(krows);
        for (u32 r = 0; r < krows; ++r) {
            w1s[r].d = float_to_half(0.01f);
            for (auto& q : w1s[r].qs) q = static_cast<u8>(rng.next() & 0xFF);
            for (auto& q : w1s[r].qh) q = static_cast<u16>(rng.next() & 0xFFFF);
        }
        parity_q("iq1_s", TensorType::IQ1_S, w1s.data(), kx, krows, kcols);
        layout("iq1_s", TensorType::IQ1_S, w1s.data(), kcols);

        std::vector<block_iq3_xxs> w3x(krows);
        for (u32 r = 0; r < krows; ++r) {
            w3x[r].d = float_to_half(0.01f);
            for (auto& q : w3x[r].qs) q = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("iq3_xxs", TensorType::IQ3_XXS, w3x.data(), kx, krows, kcols);

        std::vector<block_iq3_s> w3s(krows);
        for (u32 r = 0; r < krows; ++r) {
            w3s[r].d = float_to_half(0.01f);
            for (auto& q : w3s[r].qs) q = static_cast<u8>(rng.next() & 0xFF);
            for (auto& q : w3s[r].qh) q = static_cast<u8>(rng.next() & 0xFF);
            for (auto& q : w3s[r].signs) q = static_cast<u8>(rng.next() & 0xFF);
            for (auto& s : w3s[r].scales) s = static_cast<u8>(rng.next() & 0xFF);
        }
        parity("iq3_s", TensorType::IQ3_S, w3s.data(), kx, krows, kcols);
    }
    {
        // Q8_0 quantize/dequantize round-trip error bound.
        std::vector<f32> src(2 * QK);
        for (auto& v : src) v = rng.sym(1.0f);
        std::vector<block_q8_0> q(2);
        kern::quantize_q8_0_row(src.data(), q.data(), static_cast<u32>(src.size()));
        std::vector<f32> back(src.size());
        kern::dequant_row(TensorType::Q8_0, q.data(), back.data(), static_cast<u32>(src.size()));
        const f32 err = max_diff(src, back);
        std::printf("     q8_0 round-trip max error %.5f\n", err);
        check(err < 0.02f, "q8_0 quantize round-trip");
    }
    {
        // Block dequant sanity: Q4_K values must be finite and non-trivial.
        block_q4_K b{};
        b.d = float_to_half(0.01f);
        b.dmin = float_to_half(0.005f);
        for (auto& s : b.scales) s = 0x21;
        for (auto& q : b.qs) q = 0x53;
        std::vector<f32> out(QK_K);
        kern::dequant_row(TensorType::Q4_K, &b, out.data(), QK_K);
        bool finite = true;
        f32 energy = 0.0f;
        for (f32 v : out) {
            finite = finite && std::isfinite(v);
            energy += v * v;
        }
        check(finite && energy > 0.0f, "q4_k block dequant");
    }

    std::printf(g_fails ? "test_gateA: FAILED (%d)\n" : "test_gateA: PASSED\n", g_fails);
    return g_fails ? 1 : 0;
}

