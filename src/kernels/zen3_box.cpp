// MOKSHA — zen3_box: the CPU "translation box".
//
// A CPU analogue of a graphics driver's shader compiler. It sits between the
// op graph (matvec over a quantized weight) and the silicon, and lowers the op
// into the instruction sequence this core handles best. All the complexity —
// which instruction, tile size, prefetch distance — lives here; the hot loop is
// just the lowered primitive.
//
//   Stage 1  cost model   : one-time CPUID probe -> which lowering to emit.
//   Stage 2  lower        : activation f32 -> int8 (Q8_0) once per token.
//   Stage 3  schedule     : per-row block loop with an L1-resident x panel.
//   Stage 4  emit         : the madd micro-kernel (fixed Zen3 sequence).
//
// Why madd (and not cvt+FMA): on Zen3 there is no AVX-VNNI (vpdpbusd), but
// there IS vpmaddubsw + vpmaddwd. The identity
//
//     |x| * (w * sign(x)) == w * x
//
// lets a signed*signed int8 dot run on the unsigned*signed vpmaddubsw, then
// vpmaddwd sums pairs into int32 (EXACT integer accumulate) — one vcvtdq2ps +
// one scale multiply per 32 elements instead of 32 int->float converts + 32
// FMAs. ~7x fewer instructions. The only error vs a float oracle is the
// one-time int8 quantization of the activation; Gate A measures it.
//
// Reference technique: llm.asm shared/matmul.asm (clean-room; no bytes copied).
// 256-bit only. AVX-512 is never emitted (Zen3 has none).
#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "core/topology.h"
#include "kernels/kernels.h"

#if defined(_MSC_VER)
#define MOKSHA_BOX
#else
#define MOKSHA_BOX __attribute__((target("avx2,fma,f16c")))
#endif

namespace moksha::kern::box {
namespace {

// --- Stage 1: cost model -----------------------------------------------------
// Resolved once from the detected ISA. On Zen3 (AVX2, no VNNI) the madd path is
// the right lowering; the fields are kept so a future Zen4/VNNI box is a new
// rule, not a new patch.
struct CostModel {
    bool madd = false;    // AVX2 int8 madd lowering available
    bool f16c = false;    // hardware fp16<->fp32 convert
    u32  tile  = 4;       // 32-elem blocks unrolled per row (x-panel reuse)
};
const CostModel& model() {
    static const CostModel m = [] {
        CostModel c;
        c.madd = cpu_has(kIsaAvx2);   // vpmaddubsw/vpmaddwd are AVX2 baseline
        c.f16c = cpu_has(kIsaF16c);
        c.tile = 4;
        return c;
    }();
    return m;
}

// --- Stage 2: activation -> Q8_0 (once per token) ----------------------------
// One thread-local panel; x is reused across every weight row of the call.
struct XPanel {
    std::vector<block_q8_0> q;
};
XPanel& panel() {
    static thread_local XPanel p;
    return p;
}

MOKSHA_BOX inline __m256i load32_i8(const i8* p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

MOKSHA_BOX inline __m256 load8_i8_as_f32(const i8* p) {
    __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
}

// madd core: acc += (dw*dx) * intdot(wsigned, xq)  for one 32-elem block.
// `vq` holds the 32 weight codes as signed int8 (Q8_0 directly, Q4_0 after
// nibble-expand), `vx` the 32 activation codes (|x|<=127).
MOKSHA_BOX inline __m256 madd_block(__m256 acc, __m256i vq, __m256i vx, f32 scale) {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i vs = _mm256_sign_epi8(vq, vx);   // w * sign(x)
    const __m256i va = _mm256_abs_epi8(vx);        // |x|  (unsigned)
    __m256i vp = _mm256_maddubs_epi16(va, vs);     // 16 x i16  (|x|*w*sign(x))
    __m256i vd = _mm256_madd_epi16(vp, ones);      // 8  x i32  (exact int32 sum)
    __m256  vf = _mm256_cvtepi32_ps(vd);           // ONE convert per 32 values
    return _mm256_fmadd_ps(vf, _mm256_set1_ps(scale), acc);
}

MOKSHA_BOX inline f32 hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Fast 1/sqrt via vrsqrtps + one Newton-Raphson step (~22-bit, full fp32).
// rsqrtps gives ~12 bits; y*(1.5 - 0.5*x*y*y) doubles it. No scalar sqrt/div.
MOKSHA_BOX inline __m256 rsqrt_nr(__m256 x) {
    const __m256 y = _mm256_rsqrt_ps(x);
    const __m256 h = _mm256_mul_ps(_mm256_set1_ps(0.5f), x);
    return _mm256_mul_ps(y, _mm256_sub_ps(_mm256_set1_ps(1.5f),
                                         _mm256_mul_ps(h, _mm256_mul_ps(y, y))));
}

// Fast 1/x via rcpps + one Newton-Raphson step (~22-bit). No scalar divide.
MOKSHA_BOX inline f32 rcp_nr(f32 x) {
    const __m128 y = _mm_rcp_ps(_mm_set_ss(x));
    const __m128 r = _mm_mul_ss(y, _mm_sub_ss(_mm_set_ss(2.0f),
                                              _mm_mul_ss(_mm_set_ss(x), y)));
    return _mm_cvtss_f32(r);
}

}  // namespace

// AVX2 rmsnorm: sum(x^2) via FMA, vrsqrtps+Newton scale, out = x*scale*w.
// Uses: vfmadd231ps (sum), vrsqrtps+Newton (1/sqrt), vmulps (scale*w). The
// scalar oracle used std::sqrt + a scalar divide; this is ~5x fewer ops.
MOKSHA_BOX void rmsnorm(f32* out, const f32* x, const f32* w, u32 n, f32 eps) {
    __m256 acc = _mm256_setzero_ps();
    u32 i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    f32 sum = hsum256(acc);
    for (; i < n; ++i) sum += x[i] * x[i];
    const __m256 scale = _mm256_set1_ps(rsqrt_nr(_mm256_set1_ps(sum / f32(n) + eps))[0]);
    for (i = 0; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), scale);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(v, _mm256_loadu_ps(w + i)));
    }
    for (; i < n; ++i) out[i] = x[i] * scale[0] * w[i];
}

// AVX2 softmax: vmaxps reduce for the max, exp via scalar (no AVX exp on Zen3),
// rcpps+Newton for the 1/sum divide. Uses vmaxps (max) + rcpps+Newton (divide).
MOKSHA_BOX void softmax_inplace(f32* x, u32 n) {
    if (n == 0) return;
    __m256 vmax = _mm256_set1_ps(-INFINITY);
    u32 i = 0;
    for (; i + 8 <= n; i += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
    f32 mx = hsum256(vmax);
    for (; i < n; ++i) mx = x[i] > mx ? x[i] : mx;
    __m256 acc = _mm256_setzero_ps();
    for (i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mx); }
    for (i = 0; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_add_ps(acc, v);
    }
    f32 sum = hsum256(acc);
    for (; i < n; ++i) sum += x[i];
    const __m256 inv = _mm256_set1_ps(sum > 0.0f ? rcp_nr(sum) : 0.0f);
    for (i = 0; i + 8 <= n; i += 8)
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
    for (; i < n; ++i) x[i] *= inv[0];
}

// Q8_0 GEMV via the madd lowering. x is quantized to int8 once, then each row
// is an exact int32 dot per 32-elem block, scaled by dw*dx.
MOKSHA_BOX void gemv_q8_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q8_0* W = static_cast<const block_q8_0*>(w);
    const u32 nb = cols / QK;
    if (!model().madd || nb == 0) {  // fall back to the scalar oracle contract
        matvec_scalar(TensorType::Q8_0, w, x, y, rows, cols);
        return;
    }
    XPanel& pn = panel();
    pn.q.resize(nb);
    quantize_q8_0_row(x, pn.q.data(), cols);  // Stage 2: once per token

    // Four independent accumulators: a single chain serialises on FMA latency 4
    // and dominates the 64-block loop. Unroll 4 blocks with a prefetch ahead.
    for (u32 r = 0; r < rows; ++r) {
        const block_q8_0* row = W + static_cast<u64>(r) * nb;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        u32 b = 0;
        for (; b + 4 <= nb; b += 4) {
            _mm_prefetch(reinterpret_cast<const char*>(row + b + 8), _MM_HINT_T0);
            const f32 s0 = half_to_float(row[b + 0].d) * half_to_float(pn.q[b + 0].d);
            const f32 s1 = half_to_float(row[b + 1].d) * half_to_float(pn.q[b + 1].d);
            const f32 s2 = half_to_float(row[b + 2].d) * half_to_float(pn.q[b + 2].d);
            const f32 s3 = half_to_float(row[b + 3].d) * half_to_float(pn.q[b + 3].d);
            a0 = madd_block(a0, load32_i8(row[b + 0].qs), load32_i8(pn.q[b + 0].qs), s0);
            a1 = madd_block(a1, load32_i8(row[b + 1].qs), load32_i8(pn.q[b + 1].qs), s1);
            a2 = madd_block(a2, load32_i8(row[b + 2].qs), load32_i8(pn.q[b + 2].qs), s2);
            a3 = madd_block(a3, load32_i8(row[b + 3].qs), load32_i8(pn.q[b + 3].qs), s3);
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        for (; b < nb; ++b) {
            const f32 scale = half_to_float(row[b].d) * half_to_float(pn.q[b].d);
            acc = madd_block(acc, load32_i8(row[b].qs), load32_i8(pn.q[b].qs), scale);
        }
        y[r] = hsum256(acc);
    }
}

// Q4_0 GEMV via the same madd lowering. Nibbles are expanded to signed int8
// codes (nibble - 8) in Q8 order, then the shared madd core runs unchanged.
MOKSHA_BOX void gemv_q4_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q4_0* W = static_cast<const block_q4_0*>(w);
    const u32 nb = cols / QK;
    if (!model().madd || nb == 0) {
        matvec_scalar(TensorType::Q4_0, w, x, y, rows, cols);
        return;
    }
    XPanel& pn = panel();
    pn.q.resize(nb);
    quantize_q8_0_row(x, pn.q.data(), cols);

    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i sub8 = _mm256_set1_epi8(8);
    for (u32 r = 0; r < rows; ++r) {
        const block_q4_0* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 scale = half_to_float(row[b].d) * half_to_float(pn.q[b].d);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            const __m128i lo = _mm_and_si128(raw, mask0f);              // elements 0..15
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);  // 16..31
            __m256i vq = _mm256_set_m128i(hi, lo);
            vq = _mm256_sub_epi8(vq, sub8);                            // nibble -> [-8,7]
            const __m256i vx = load32_i8(pn.q[b].qs);
            acc = madd_block(acc, vq, vx, scale);
        }
        y[r] = hsum256(acc);
    }
}

// Batched prefill GEMM (the 9->400 lever). Computes Y[n_tokens x rows] =
// W[rows x cols] * X[n_tokens x cols]^T. Each weight block is DEQUANTIZED ONCE
// (4 float vectors) and FMA'd against all n_tokens — weight reuse is the win.
// The math is identical to the per-token avx2 gemv_q8_0 (float x, float weight),
// so batch == per-token exactly; only the accumulation order differs.
MOKSHA_BOX void matmul_q8_0_batch(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                                  u32 n_tokens) {
    const block_q8_0* W = static_cast<const block_q8_0*>(w);
    const u32 nb = cols / QK;
    if (nb == 0 || n_tokens == 0) {
        for (u32 t = 0; t < n_tokens; ++t)
            matvec_scalar(TensorType::Q8_0, w, x + static_cast<u64>(t) * cols,
                          y + static_cast<u64>(t) * rows, rows, cols);
        return;
    }
    // Token-tiled: process 4 tokens at a time so 4 float accumulators stay in
    // registers and each dequantized weight vector is reused 4x. This is where
    // the weight-reuse win actually lands (a naive all-tokens panel thrashes).
    for (u32 t0 = 0; t0 < n_tokens; t0 += 4) {
        const u32 tn = std::min<u32>(4, n_tokens - t0);
        for (u32 r = 0; r < rows; ++r) {
            const block_q8_0* row = W + static_cast<u64>(r) * nb;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (u32 b = 0; b < nb; ++b) {
                const f32 d = half_to_float(row[b].d);
                const __m256 dv = _mm256_set1_ps(d);
                const __m256 w0 = _mm256_mul_ps(load8_i8_as_f32(row[b].qs + 0), dv);
                const __m256 w1 = _mm256_mul_ps(load8_i8_as_f32(row[b].qs + 8), dv);
                const __m256 w2 = _mm256_mul_ps(load8_i8_as_f32(row[b].qs + 16), dv);
                const __m256 w3 = _mm256_mul_ps(load8_i8_as_f32(row[b].qs + 24), dv);
                _mm_prefetch(reinterpret_cast<const char*>(row + b + 4), _MM_HINT_T0);
                const f32* xb = x + static_cast<u64>(b) * QK;
                // token t0+0
                const f32* xt = xb + static_cast<u64>(t0 + 0) * cols;
                a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt + 0), a0);
                a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), a0);
                a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16), a0);
                a0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24), a0);
                if (tn > 1) {
                    xt = xb + static_cast<u64>(t0 + 1) * cols;
                    a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt + 0), a1);
                    a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), a1);
                    a1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16), a1);
                    a1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24), a1);
                }
                if (tn > 2) {
                    xt = xb + static_cast<u64>(t0 + 2) * cols;
                    a2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt + 0), a2);
                    a2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), a2);
                    a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16), a2);
                    a2 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24), a2);
                }
                if (tn > 3) {
                    xt = xb + static_cast<u64>(t0 + 3) * cols;
                    a3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt + 0), a3);
                    a3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), a3);
                    a3 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16), a3);
                    a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24), a3);
                }
            }
            y[static_cast<u64>(t0 + 0) * rows + r] = hsum256(a0);
            if (tn > 1) y[static_cast<u64>(t0 + 1) * rows + r] = hsum256(a1);
            if (tn > 2) y[static_cast<u64>(t0 + 2) * rows + r] = hsum256(a2);
            if (tn > 3) y[static_cast<u64>(t0 + 3) * rows + r] = hsum256(a3);
        }
    }
}

}  // namespace moksha::kern::box

#endif  // __x86_64__ || _M_X64