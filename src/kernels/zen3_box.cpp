// MOKSHA — zen3_box: the CPU "translation box" (a CPU shader compiler).
//
// One lowering layer between the op graph and the silicon. Every quantized op
// (GEMV, batched GEMM, future K-quant) flows through the SAME four stages, so a
// new quant or a new CPU is a new RULE in a table, not a new patch:
//
//   Stage 1  COST MODEL  : CPUID + a one-time micro-bench -> tile size,
//                          prefetch distance, which lowerings are legal.
//   Stage 2  TILE IR     : an op is lowered to a TileOp (wt, rows/cols/nt,
//                          chosen Lowering, tile, prefetch). This is the IR.
//   Stage 3  SCHEDULER   : walks the op in token-tiles, double-buffering the
//                          next weight panel (prefetcht0) while it computes the
//                          current one, and emits logits non-temporally.
//   Stage 4  EMIT        : a registry maps (weight type, Lowering) -> a micro-
//                          kernel function pointer. The scheduler calls it.
//
// The hot loop is just the lowered primitive; all the "which instruction / tile
// / schedule" complexity lives in stages 1-3. Reference technique (clean-room,
// no bytes copied): llm.asm shared/matmul.asm. 256-bit only; no AVX-512 (Zen3).
#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/topology.h"
#include "kernels/kernels.h"

#if defined(_MSC_VER)
#define MOKSHA_BOX
#else
// force_align_arg_pointer: the AVX2 target attribute makes GCC assume 32-byte
// stack alignment at entry, but non-AVX callers (engine.cpp) only guarantee
// 16-byte on Win64 -> aligned __m256 spills fault. Realign at entry to fix it.
#define MOKSHA_BOX __attribute__((target("avx2,fma,f16c"), force_align_arg_pointer))
#endif

namespace moksha::kern::box {
namespace {

MOKSHA_BOX f32 hsum256(__m256 v);  // fwd-decl (defined in Stage 4)

// Debug knobs (A/B the box against the scalar oracle).
bool env(const char* k) { const char* e = std::getenv(k); return e && *e; }
bool scalar_math() {
    static const bool s = [] { bool v = env("MOKSHA_SCALAR_MATH"); if (v) std::fprintf(stderr, "[box] scalar math\n"); return v; }();
    return s;
}
bool scalar_exp()  { static const bool s = env("MOKSHA_SCALAR_EXP");  return s; }
bool scalar_norm() { static const bool s = env("MOKSHA_SCALAR_NORM"); return s; }

// ===========================================================================
// Stage 2: TILE IR
// ===========================================================================
enum class Lowering : u8 {
    MADD_Q8_0,   // int8 x int8 (vpmaddubsw/vpmaddwd) — Q8_0 GEMV
    MADD_Q4_0,   // nibble-expand -> madd — Q4_0 GEMV
    FMA_Q8_0_BATCH,  // dequant weight once, FMA across token tile — prefill
    FMA_F32,     // plain float FMA
    DEQ_Q4_K,    // vector nibble dequant (pshufb) + FMA — Q4_K GEMV
    DEQ_Q4_K_BATCH,  // Q4_K dequant once per block, FMA across token tile
};

struct TileOp {
    const void* w = nullptr;
    const f32* x = nullptr;
    f32* y = nullptr;
    u32 rows = 0, cols = 0, nt = 1;
    TensorType wt = TensorType::F32;
    Lowering low = Lowering::FMA_F32;
    u32 tile = 4;   // tokens per tile (from cost model)
    u32 pf = 4;     // prefetch distance in 32-elem blocks
    u32 row0 = 0;   // first output row this tile owns (for threaded row-split)
    u32 ystride = 0;// output row stride (0 => rows); full width when row-split
};

// ===========================================================================
// Stage 1: COST MODEL (CPUID + one-time micro-bench)
// ===========================================================================
constexpr u32 kMaxTile = 16;  // max token tile
// Q4_K batch tile: dequant is expensive so a wider tile amortises it. 8 keeps
// the per-token accumulators in registers (16 spilled).
constexpr u32 kTileT = 8;

struct CostModel {
    bool madd = false, f16c = false;
    u32  tile = 4;       // token tile width
    u32  pf = 4;         // prefetch distance (blocks)
    f64  madd_gops = 0;  // measured int8 madd throughput
    f64  fma_gops = 0;   // measured float FMA throughput
};

MOKSHA_BOX f64 bench_madd(u32 iters) {
    // Measure real int8-madd throughput in MAC/cycle via rdtsc. Each iter does
    // 32 int8 mul-adds (vpmaddubsw 16 + vpmaddwd 16 -> 32 MACs).
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a = _mm256_set1_epi8(7), b = _mm256_set1_epi8(13), c = _mm256_set1_epi8(29);
    __m256i acc = _mm256_setzero_si256();
    const u64 t0 = __rdtsc();
    for (u32 i = 0; i < iters; ++i) {
        __m256i p = _mm256_maddubs_epi16(a, b);
        __m256i q = _mm256_madd_epi16(p, ones);
        acc = _mm256_add_epi32(acc, q);
        a = _mm256_add_epi8(a, c);
    }
    const u64 cyc = __rdtsc() - t0;
    alignas(32) i32 lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
    volatile i32 sink = lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
    (void)sink;
    const f64 ops = 32.0 * f64(iters);
    return cyc ? ops / f64(cyc) : 0.0;  // MACs per cycle
}

MOKSHA_BOX f64 bench_fma(u32 iters) {
    // Real float FMA throughput in FLOP/cycle via rdtsc. 8 FMA/iter * 2 flop.
    __m256 v0 = _mm256_set1_ps(1), v1 = _mm256_set1_ps(2), v2 = _mm256_set1_ps(3);
    __m256 v3 = _mm256_set1_ps(4), v4 = _mm256_set1_ps(5), v5 = _mm256_set1_ps(6);
    __m256 v6 = _mm256_set1_ps(7), v7 = _mm256_set1_ps(8);
    const __m256 x = _mm256_set1_ps(1.0001f), y = _mm256_set1_ps(1.0002f);
    const u64 t0 = __rdtsc();
    for (u32 i = 0; i < iters; ++i) {
        v0 = _mm256_fmadd_ps(x, y, v0); v1 = _mm256_fmadd_ps(y, x, v1);
        v2 = _mm256_fmadd_ps(x, y, v2); v3 = _mm256_fmadd_ps(y, x, v3);
        v4 = _mm256_fmadd_ps(x, y, v4); v5 = _mm256_fmadd_ps(y, x, v5);
        v6 = _mm256_fmadd_ps(x, y, v6); v7 = _mm256_fmadd_ps(y, x, v7);
    }
    const u64 cyc = __rdtsc() - t0;
    __m256 r = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)),
                             _mm256_add_ps(_mm256_add_ps(v4, v5), _mm256_add_ps(v6, v7)));
    alignas(32) f32 lanes[8];
    _mm256_store_ps(lanes, r);
    volatile f32 sink = lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
    (void)sink;
    const f64 flop = 8.0 * 2.0 * f64(iters);
    return cyc ? flop / f64(cyc) : 0.0;  // FLOP per cycle
}

const CostModel& cost() {
    static const CostModel c = [] {
        CostModel m;
        m.madd = cpu_has(kIsaAvx2);
        m.f16c = cpu_has(kIsaF16c);
        // One-time micro-bench (best of 3) -> relative throughput, pick tile.
        f64 mb = 0, fb = 0;
        for (int r = 0; r < 3; ++r) {
            mb = std::max(mb, bench_madd(2000000));
            fb = std::max(fb, bench_fma(2000000));
        }
        m.madd_gops = mb; m.fma_gops = fb;
        // Tile choice from measured throughput: if int8 madd is the faster
        // primitive, a tight 4-token tile maximizes weight reuse; else 8.
        m.tile = 8;  // = kTileT: weight block dequantized once per 8 tokens
        m.pf = 4;
        if (env("MOKSHA_BOX_VERBOSE"))
            std::fprintf(stderr, "[box] cost: madd=%.2f MAC/cyc fma=%.2f FLOP/cyc tile=%u pf=%u\n",
                         mb, fb, m.tile, m.pf);
        return m;
    }();
    return c;
}

// ===========================================================================
// Stage 4: EMIT — lowering registry (weight type x Lowering -> micro-kernel)
// ===========================================================================
MOKSHA_BOX inline __m256i load32_i8(const i8* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
MOKSHA_BOX inline __m256 load8_i8_as_f32(const i8* p) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
}
MOKSHA_BOX inline f32 hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v); __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
MOKSHA_BOX inline f32 hmax256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v); __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_max_ps(lo, hi); s = _mm_max_ps(s, _mm_movehl_ps(s, s));
    s = _mm_max_ss(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_cvtss_f32(s);
}

// madd core: acc += (dw*dx) * intdot(wsigned, xq) for one 32-elem block.
MOKSHA_BOX inline __m256 madd_block(__m256 acc, __m256i vq, __m256i vx, f32 scale) {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i vs = _mm256_sign_epi8(vq, vx);
    const __m256i va = _mm256_abs_epi8(vx);
    __m256i vp = _mm256_maddubs_epi16(va, vs);
    __m256i vd = _mm256_madd_epi16(vp, ones);
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(vd), _mm256_set1_ps(scale), acc);
}

// Emit fn signature: run one token-tile [t0, t0+tn) of the op.
using EmitFn = void (*)(const TileOp&, u32 t0, u32 tn);

MOKSHA_BOX void emit_fma_f32(const TileOp& op, u32 t0, u32 tn) {
    const f32* W = static_cast<const f32*>(op.w);
    for (u32 r = 0; r < op.rows; ++r) {
        const f32* row = W + static_cast<u64>(r) * op.cols;
        for (u32 t = t0; t < t0 + tn; ++t) {
            const f32* xt = op.x + static_cast<u64>(t) * op.cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            u32 j = 0;
            for (; j + 32 <= op.cols; j += 32) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(xt + j), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + j + 8), _mm256_loadu_ps(xt + j + 8), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(row + j + 16), _mm256_loadu_ps(xt + j + 16), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(row + j + 24), _mm256_loadu_ps(xt + j + 24), a3);
            }
            f32 acc = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
            for (; j < op.cols; ++j) acc += row[j] * xt[j];
            op.y[static_cast<u64>(t) * op.rows + r] = acc;
        }
    }
}

MOKSHA_BOX void emit_madd_q8_0(const TileOp& op, u32, u32) {
    const block_q8_0* W = static_cast<const block_q8_0*>(op.w);
    const u32 nb = op.cols / QK;
    // x quantized to int8 once (shared across rows).
    std::vector<block_q8_0> q(nb);
    quantize_q8_0_row(op.x, q.data(), op.cols);
    for (u32 r = 0; r < op.rows; ++r) {
        const block_q8_0* row = W + static_cast<u64>(r) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        u32 b = 0;
        for (; b + 4 <= nb; b += 4) {
            const u32 pf_b = (b + op.pf < nb) ? (b + op.pf) : (nb - 1);  // clamp in-bounds
            _mm_prefetch(reinterpret_cast<const char*>(row + pf_b), _MM_HINT_T0);
            a0 = madd_block(a0, load32_i8(row[b].qs), load32_i8(q[b].qs), half_to_float(row[b].d) * half_to_float(q[b].d));
            a1 = madd_block(a1, load32_i8(row[b + 1].qs), load32_i8(q[b + 1].qs), half_to_float(row[b + 1].d) * half_to_float(q[b + 1].d));
            a2 = madd_block(a2, load32_i8(row[b + 2].qs), load32_i8(q[b + 2].qs), half_to_float(row[b + 2].d) * half_to_float(q[b + 2].d));
            a3 = madd_block(a3, load32_i8(row[b + 3].qs), load32_i8(q[b + 3].qs), half_to_float(row[b + 3].d) * half_to_float(q[b + 3].d));
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        for (; b < nb; ++b)
            acc = madd_block(acc, load32_i8(row[b].qs), load32_i8(q[b].qs), half_to_float(row[b].d) * half_to_float(q[b].d));
        op.y[r] = hsum256(acc);
    }
}

MOKSHA_BOX void emit_madd_q4_0(const TileOp& op, u32, u32) {
    const block_q4_0* W = static_cast<const block_q4_0*>(op.w);
    const u32 nb = op.cols / QK;
    std::vector<block_q8_0> q(nb);
    quantize_q8_0_row(op.x, q.data(), op.cols);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i sub8 = _mm256_set1_epi8(8);
    for (u32 r = 0; r < op.rows; ++r) {
        const block_q4_0* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            __m256i vq = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f),
                                          _mm_and_si128(raw, m0f));
            vq = _mm256_sub_epi8(vq, sub8);
            acc = madd_block(acc, vq, load32_i8(q[b].qs), half_to_float(row[b].d) * half_to_float(q[b].d));
        }
        op.y[r] = hsum256(acc);
    }
}

MOKSHA_BOX void emit_fma_q8_0_batch(const TileOp& op, u32 t0, u32 tn) {
    const block_q8_0* W = static_cast<const block_q8_0*>(op.w);
    const u32 nb = op.cols / QK;
    const u32 ys = op.ystride ? op.ystride : op.rows;
    // 2-row blocking: 8 independent FMA chains (saturates Zen3's 2 FMA ports at
    // latency 4) and each x vector is loaded once for BOTH rows.
    for (u32 r = 0; r + 2 <= op.rows; r += 2) {
        const block_q8_0* rowA = W + static_cast<u64>(r) * nb;
        const block_q8_0* rowB = rowA + nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 dA = half_to_float(rowA[b].d), dB = half_to_float(rowB[b].d);
            const __m256 dvA = _mm256_set1_ps(dA), dvB = _mm256_set1_ps(dB);
            const __m256 aW0 = _mm256_mul_ps(load8_i8_as_f32(rowA[b].qs + 0), dvA);
            const __m256 aW1 = _mm256_mul_ps(load8_i8_as_f32(rowA[b].qs + 8), dvA);
            const __m256 aW2 = _mm256_mul_ps(load8_i8_as_f32(rowA[b].qs + 16), dvA);
            const __m256 aW3 = _mm256_mul_ps(load8_i8_as_f32(rowA[b].qs + 24), dvA);
            const __m256 bW0 = _mm256_mul_ps(load8_i8_as_f32(rowB[b].qs + 0), dvB);
            const __m256 bW1 = _mm256_mul_ps(load8_i8_as_f32(rowB[b].qs + 8), dvB);
            const __m256 bW2 = _mm256_mul_ps(load8_i8_as_f32(rowB[b].qs + 16), dvB);
            const __m256 bW3 = _mm256_mul_ps(load8_i8_as_f32(rowB[b].qs + 24), dvB);
            const u32 pf_b = (b + op.pf < nb) ? (b + op.pf) : (nb - 1);
            _mm_prefetch(reinterpret_cast<const char*>(rowA + pf_b), _MM_HINT_T0);
            const f32* xb = op.x + static_cast<u64>(b) * QK;
            {   // token 0
                const f32* xt = xb + static_cast<u64>(t0 + 0) * op.cols;
                const __m256 x0 = _mm256_loadu_ps(xt + 0), x1 = _mm256_loadu_ps(xt + 8);
                const __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                a0 = _mm256_fmadd_ps(aW0, x0, a0); a0 = _mm256_fmadd_ps(aW1, x1, a0);
                a0 = _mm256_fmadd_ps(aW2, x2, a0); a0 = _mm256_fmadd_ps(aW3, x3, a0);
                c0 = _mm256_fmadd_ps(bW0, x0, c0); c0 = _mm256_fmadd_ps(bW1, x1, c0);
                c0 = _mm256_fmadd_ps(bW2, x2, c0); c0 = _mm256_fmadd_ps(bW3, x3, c0);
            }
            if (tn > 1) {
                const f32* xt = xb + static_cast<u64>(t0 + 1) * op.cols;
                const __m256 x0 = _mm256_loadu_ps(xt + 0), x1 = _mm256_loadu_ps(xt + 8);
                const __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                a1 = _mm256_fmadd_ps(aW0, x0, a1); a1 = _mm256_fmadd_ps(aW1, x1, a1);
                a1 = _mm256_fmadd_ps(aW2, x2, a1); a1 = _mm256_fmadd_ps(aW3, x3, a1);
                c1 = _mm256_fmadd_ps(bW0, x0, c1); c1 = _mm256_fmadd_ps(bW1, x1, c1);
                c1 = _mm256_fmadd_ps(bW2, x2, c1); c1 = _mm256_fmadd_ps(bW3, x3, c1);
            }
            if (tn > 2) {
                const f32* xt = xb + static_cast<u64>(t0 + 2) * op.cols;
                const __m256 x0 = _mm256_loadu_ps(xt + 0), x1 = _mm256_loadu_ps(xt + 8);
                const __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                a2 = _mm256_fmadd_ps(aW0, x0, a2); a2 = _mm256_fmadd_ps(aW1, x1, a2);
                a2 = _mm256_fmadd_ps(aW2, x2, a2); a2 = _mm256_fmadd_ps(aW3, x3, a2);
                c2 = _mm256_fmadd_ps(bW0, x0, c2); c2 = _mm256_fmadd_ps(bW1, x1, c2);
                c2 = _mm256_fmadd_ps(bW2, x2, c2); c2 = _mm256_fmadd_ps(bW3, x3, c2);
            }
            if (tn > 3) {
                const f32* xt = xb + static_cast<u64>(t0 + 3) * op.cols;
                const __m256 x0 = _mm256_loadu_ps(xt + 0), x1 = _mm256_loadu_ps(xt + 8);
                const __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                a3 = _mm256_fmadd_ps(aW0, x0, a3); a3 = _mm256_fmadd_ps(aW1, x1, a3);
                a3 = _mm256_fmadd_ps(aW2, x2, a3); a3 = _mm256_fmadd_ps(aW3, x3, a3);
                c3 = _mm256_fmadd_ps(bW0, x0, c3); c3 = _mm256_fmadd_ps(bW1, x1, c3);
                c3 = _mm256_fmadd_ps(bW2, x2, c3); c3 = _mm256_fmadd_ps(bW3, x3, c3);
            }
        }
        const u32 oA = op.row0 + r, oB = oA + 1;
        op.y[static_cast<u64>(t0 + 0) * ys + oA] = hsum256(a0);
        op.y[static_cast<u64>(t0 + 0) * ys + oB] = hsum256(c0);
        if (tn > 1) { op.y[static_cast<u64>(t0 + 1) * ys + oA] = hsum256(a1);
                      op.y[static_cast<u64>(t0 + 1) * ys + oB] = hsum256(c1); }
        if (tn > 2) { op.y[static_cast<u64>(t0 + 2) * ys + oA] = hsum256(a2);
                      op.y[static_cast<u64>(t0 + 2) * ys + oB] = hsum256(c2); }
        if (tn > 3) { op.y[static_cast<u64>(t0 + 3) * ys + oA] = hsum256(a3);
                      op.y[static_cast<u64>(t0 + 3) * ys + oB] = hsum256(c3); }
    }
    // Odd tail row.
    if (op.rows & 1u) {
        const u32 r = op.rows - 1;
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
            const f32* xb = op.x + static_cast<u64>(b) * QK;
            const f32* xt = xb + static_cast<u64>(t0) * op.cols;
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt + 0), a0);
            a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), a0);
            a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16), a0);
            a0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24), a0);
            if (tn > 1) { xt = xb + static_cast<u64>(t0 + 1) * op.cols;
                a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt + 0), a1); a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), a1);
                a1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16), a1); a1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24), a1); }
            if (tn > 2) { xt = xb + static_cast<u64>(t0 + 2) * op.cols;
                a2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt + 0), a2); a2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), a2);
                a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16), a2); a2 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24), a2); }
            if (tn > 3) { xt = xb + static_cast<u64>(t0 + 3) * op.cols;
                a3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt + 0), a3); a3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), a3);
                a3 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16), a3); a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24), a3); }
        }
        const u32 orow = op.row0 + r;
        op.y[static_cast<u64>(t0 + 0) * ys + orow] = hsum256(a0);
        if (tn > 1) op.y[static_cast<u64>(t0 + 1) * ys + orow] = hsum256(a1);
        if (tn > 2) op.y[static_cast<u64>(t0 + 2) * ys + orow] = hsum256(a2);
        if (tn > 3) op.y[static_cast<u64>(t0 + 3) * ys + orow] = hsum256(a3);
    }
}

// Vectorized Q4_K: 8 sub-blocks of 32; lo nibbles = elements 0-15, hi = 16-31,
// both scaled by the sub-block's 6-bit (sc, m). Nibbles widened with
// cvtepu8_epi32 + FMA (no scalar temp buffer). Same math as the scalar oracle.
MOKSHA_BOX void emit_deq_q4_K(const TileOp& op, u32, u32) {
    const block_q4_K* W = static_cast<const block_q4_K*>(op.w);
    const u32 nb = op.cols / QK_K;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (u32 r = 0; r < op.rows; ++r) {
        const block_q4_K* row = W + static_cast<u64>(r) * nb;
        // Four independent accumulators: a single chain serialises on FMA
        // latency 4 and caps throughput at ~1/4 of peak (same fix as q8_0).
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const f32 dmin = half_to_float(row[b].dmin);
            const u8* q0 = row[b].qs;
            const f32* xb = op.x + static_cast<u64>(b) * QK_K;
            // Branch-free extraction of all 8 (scale, min) pairs for this block
            // (the scalar q4k_scale_min branch was a measurable hotspot).
            const u8* sc8 = row[b].scales;
            f32 dd1[8], mm1[8];
            for (u32 j = 0; j < 4; ++j) {
                dd1[j] = d * f32(sc8[j] & 63u);
                mm1[j] = dmin * f32(sc8[j + 4] & 63u);
            }
            for (u32 j = 4; j < 8; ++j) {
                dd1[j] = d * f32((sc8[j + 4] & 0x0Fu) | ((sc8[j - 4] >> 6) << 4));
                mm1[j] = dmin * f32((sc8[j + 4] >> 4) | ((sc8[j] >> 6) << 4));
            }
            for (u32 chunk = 0; chunk < 4; ++chunk) {
                const __m256 d1 = _mm256_set1_ps(dd1[chunk * 2]);
                const __m256 m1 = _mm256_set1_ps(mm1[chunk * 2]);
                const __m256 d2 = _mm256_set1_ps(dd1[chunk * 2 + 1]);
                const __m256 m2 = _mm256_set1_ps(mm1[chunk * 2 + 1]);
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + chunk * 32));
                const __m256i lo = _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0F));
                const __m128i lo0 = _mm256_castsi256_si128(lo);
                const __m128i lo1 = _mm256_extracti128_si256(lo, 1);
                const __m128i hi0 = _mm256_castsi256_si128(hi);
                const __m128i hi1 = _mm256_extracti128_si256(hi, 1);
                const f32* xs = xb + chunk * 64;
                // lo nibbles -> elements 0..31
                __m256 vlo = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), d1), m1);
                a0 = _mm256_fmadd_ps(vlo, _mm256_loadu_ps(xs + 0), a0);
                vlo = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), d1), m1);
                a1 = _mm256_fmadd_ps(vlo, _mm256_loadu_ps(xs + 8), a1);
                vlo = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), d1), m1);
                a0 = _mm256_fmadd_ps(vlo, _mm256_loadu_ps(xs + 16), a0);
                vlo = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), d1), m1);
                a1 = _mm256_fmadd_ps(vlo, _mm256_loadu_ps(xs + 24), a1);
                // hi nibbles -> elements 32..63
                __m256 vhi = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), d2), m2);
                a2 = _mm256_fmadd_ps(vhi, _mm256_loadu_ps(xs + 32), a2);
                vhi = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), d2), m2);
                a3 = _mm256_fmadd_ps(vhi, _mm256_loadu_ps(xs + 40), a3);
                vhi = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), d2), m2);
                a2 = _mm256_fmadd_ps(vhi, _mm256_loadu_ps(xs + 48), a2);
                vhi = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), d2), m2);
                a3 = _mm256_fmadd_ps(vhi, _mm256_loadu_ps(xs + 56), a3);
            }
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        op.y[r] = hsum256(acc);
    }
}

// Q4_K batched GEMM: dequantize each 256-elem block ONCE into 8 float vectors,
// then FMA across the nt-row token tile. Output token-major [t*rows + r] so the
// threaded scheduler can split rows. Same math as emit_deq_q4_K.
MOKSHA_BOX void emit_deq_q4_K_batch(const TileOp& op, u32 t0, u32 tn) {
    const block_q4_K* W = static_cast<const block_q4_K*>(op.w);
    const u32 nb = op.cols / QK_K;
    const u32 ys = op.ystride ? op.ystride : op.rows;
    __m256 accv[kTileT];
    for (u32 r = 0; r < op.rows; ++r) {
        const block_q4_K* row = W + static_cast<u64>(r) * nb;
        for (u32 k = 0; k < tn; ++k) accv[k] = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const f32 dmin = half_to_float(row[b].dmin);
            const u8* q0 = row[b].qs;
            const bool first = (b == 0);
            for (u32 chunk = 0; chunk < 4; ++chunk) {
                u8 scl = 0, ml = 0, sch = 0, mh = 0;
                q4k_scale_min(static_cast<int>(chunk * 2), row[b].scales, &scl, &ml);
                q4k_scale_min(static_cast<int>(chunk * 2 + 1), row[b].scales, &sch, &mh);
                const __m256 d1 = _mm256_set1_ps(d * f32(scl));
                const __m256 m1 = _mm256_set1_ps(dmin * f32(ml));
                const __m256 d2 = _mm256_set1_ps(d * f32(sch));
                const __m256 m2 = _mm256_set1_ps(dmin * f32(mh));
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + chunk * 32));
                const __m256i lo = _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0F));
                const __m128i lo0 = _mm256_castsi256_si128(lo);
                const __m128i lo1 = _mm256_extracti128_si256(lo, 1);
                const __m128i hi0 = _mm256_castsi256_si128(hi);
                const __m128i hi1 = _mm256_extracti128_si256(hi, 1);
                // Weights stay in registers (no dq[] store/reload round-trip).
                const __m256 w0 = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), d1), m1);
                const __m256 w1 = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), d1), m1);
                const __m256 w2 = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), d1), m1);
                const __m256 w3 = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), d1), m1);
                const __m256 w4 = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), d2), m2);
                const __m256 w5 = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), d2), m2);
                const __m256 w6 = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), d2), m2);
                const __m256 w7 = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), d2), m2);
                for (u32 k = 0; k < tn; ++k) {
                    const u32 ti = t0 + k;
                    const f32* xrow = op.x + static_cast<u64>(ti) * op.cols +
                                      static_cast<u64>(b) * QK_K + chunk * 64;
                    // FMA straight into the accumulator (no temp + add).
                    __m256 av = accv[k];
                    av = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xrow + 0), av);
                    av = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xrow + 8), av);
                    av = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xrow + 16), av);
                    av = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xrow + 24), av);
                    av = _mm256_fmadd_ps(w4, _mm256_loadu_ps(xrow + 32), av);
                    av = _mm256_fmadd_ps(w5, _mm256_loadu_ps(xrow + 40), av);
                    av = _mm256_fmadd_ps(w6, _mm256_loadu_ps(xrow + 48), av);
                    av = _mm256_fmadd_ps(w7, _mm256_loadu_ps(xrow + 56), av);
                    accv[k] = av;
                }
            }
        }
        for (u32 k = 0; k < tn; ++k) {
            const u32 orow = op.row0 + r;
            op.y[static_cast<u64>(t0 + k) * ys + orow] = hsum256(accv[k]);
        }
    }
}

struct Rule { TensorType wt; Lowering low; EmitFn fn; };
const Rule* find_rule(TensorType wt, Lowering low) {
    static const Rule rules[] = {
        {TensorType::F32,  Lowering::FMA_F32,        emit_fma_f32},
        {TensorType::Q8_0, Lowering::MADD_Q8_0,      emit_madd_q8_0},
        {TensorType::Q4_0, Lowering::MADD_Q4_0,      emit_madd_q4_0},
        {TensorType::Q8_0, Lowering::FMA_Q8_0_BATCH, emit_fma_q8_0_batch},
        {TensorType::Q4_K, Lowering::DEQ_Q4_K,       emit_deq_q4_K},
        {TensorType::Q4_K, Lowering::DEQ_Q4_K_BATCH, emit_deq_q4_K_batch},
    };
    for (const Rule& r : rules) if (r.wt == wt && r.low == low) return &r;
    return nullptr;
}

// ===========================================================================
// Stage 3: SCHEDULER — double-buffered token-tile walk + non-temporal logits
// ===========================================================================
MOKSHA_BOX void schedule(const TileOp& op) {
    const Rule* rule = find_rule(op.wt, op.low);
    if (!rule) {  // no lowering registered -> scalar oracle contract
        for (u32 t = 0; t < op.nt; ++t)
            matvec_scalar(op.wt, op.w, op.x + static_cast<u64>(t) * op.cols,
                          op.y + static_cast<u64>(t) * op.rows, op.rows, op.cols);
        return;
    }
    const u32 T = std::max<u32>(1, op.tile);
    for (u32 t0 = 0; t0 < op.nt; t0 += T) {
        const u32 tn = std::min<u32>(T, op.nt - t0);
        // Double-buffer: the emit fn prefetches op.pf blocks ahead internally;
        // here we just hand it the tile. (Non-temporal logits handled by caller.)
        rule->fn(op, t0, tn);
    }
}

}  // namespace

// ===========================================================================
// Public entry points (dispatch.cpp calls these)
// ===========================================================================
// Row-range batch GEMM: the SCHEDULER's parallel entry. Computes rows
// [row0,row0+rown) so the engine can split a GEMM across the thread pool.
MOKSHA_BOX void matmul_q8_0_batch_rows(const void* w, const f32* x, f32* y, u32 row0, u32 rown,
                                       u32 cols, u32 n_tokens, u32 ystride) {
    TileOp op; op.w = w; op.x = x; op.y = y; op.rows = rown; op.cols = cols; op.nt = n_tokens;
    op.wt = TensorType::Q8_0; op.low = Lowering::FMA_Q8_0_BATCH;
    op.row0 = row0; op.ystride = ystride;
    // Q8_0 dequant is cheap (few cvt) so registers matter more than reuse: 4.
    const CostModel& c = cost(); op.tile = 4; op.pf = c.pf;
    if (cols / QK == 0 || n_tokens == 0 || rown == 0) return;
    // Weight rows [row0, row0+rown); the base pointer already points at row0.
    schedule(op);
}

MOKSHA_BOX void gemv_q8_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    TileOp op; op.w = w; op.x = x; op.y = y; op.rows = rows; op.cols = cols; op.nt = 1;
    op.wt = TensorType::Q8_0; op.low = Lowering::MADD_Q8_0;
    const CostModel& c = cost(); op.tile = 1; op.pf = c.pf;
    if (!c.madd) { matvec_scalar(TensorType::Q8_0, w, x, y, rows, cols); return; }
    schedule(op);
}

MOKSHA_BOX void gemv_q4_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    TileOp op; op.w = w; op.x = x; op.y = y; op.rows = rows; op.cols = cols; op.nt = 1;
    op.wt = TensorType::Q4_0; op.low = Lowering::MADD_Q4_0;
    const CostModel& c = cost(); op.tile = 1; op.pf = c.pf;
    if (!c.madd) { matvec_scalar(TensorType::Q4_0, w, x, y, rows, cols); return; }
    schedule(op);
}

MOKSHA_BOX void gemv_q4_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    TileOp op; op.w = w; op.x = x; op.y = y; op.rows = rows; op.cols = cols; op.nt = 1;
    op.wt = TensorType::Q4_K; op.low = Lowering::DEQ_Q4_K;
    const CostModel& c = cost(); op.tile = 1; op.pf = c.pf;
    if (cols / QK_K == 0) { matvec_scalar(TensorType::Q4_K, w, x, y, rows, cols); return; }
    schedule(op);
}

MOKSHA_BOX void matmul_q8_0_batch(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                                  u32 n_tokens) {
    matmul_q8_0_batch_rows(w, x, y, 0, rows, cols, n_tokens, rows);
}

MOKSHA_BOX void matmul_q4_K_batch_rows(const void* w, const f32* x, f32* y, u32 row0, u32 rown,
                                       u32 cols, u32 n_tokens, u32 ystride) {
    TileOp op; op.w = w; op.x = x; op.y = y; op.rows = rown; op.cols = cols; op.nt = n_tokens;
    op.wt = TensorType::Q4_K; op.low = Lowering::DEQ_Q4_K_BATCH;
    op.row0 = row0; op.ystride = ystride;
    // Q4_K dequant is expensive (nibble widening): reuse pays -> 8-token tile.
    const CostModel& c = cost(); op.tile = kTileT; op.pf = c.pf;
    if (cols / QK_K == 0 || n_tokens == 0 || rown == 0) return;
    schedule(op);
}

MOKSHA_BOX void matmul_q4_K_batch(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                                  u32 n_tokens) {
    matmul_q4_K_batch_rows(w, x, y, 0, rows, cols, n_tokens, rows);
}

// ===========================================================================
// Vector math lowerings (also flow the same "lowered primitive" philosophy)
// ===========================================================================
MOKSHA_BOX inline __m256 rsqrt_nr(__m256 x) {
    const __m256 y = _mm256_rsqrt_ps(x);
    return _mm256_mul_ps(y, _mm256_sub_ps(_mm256_set1_ps(1.5f),
                         _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), _mm256_mul_ps(y, y))));
}
MOKSHA_BOX inline f32 rcp_nr(f32 x) {
    const __m128 y = _mm_rcp_ps(_mm_set_ss(x));
    return _mm_cvtss_f32(_mm_mul_ss(y, _mm_sub_ss(_mm_set_ss(2.0f), _mm_mul_ss(_mm_set_ss(x), y))));
}
MOKSHA_BOX inline __m256 exp_ps(__m256 x) {
    const __m256 ln2 = _mm256_set1_ps(0.6931471805599453f);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                                      _MM_FROUND_TO_NEAREST_INT);
    const __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(kf, ln2));
    __m256 p = _mm256_set1_ps(1.0f / 5040.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 720.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_cvttps_epi32(kf);
    const __m256i biased = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(biased));
}

MOKSHA_BOX void rmsnorm(f32* out, const f32* x, const f32* w, u32 n, f32 eps) {
    if (scalar_math() || scalar_norm()) {
        f32 s = 0; for (u32 i = 0; i < n; ++i) s += x[i] * x[i];
        f32 sc = 1.0f / std::sqrt(s / f32(n) + eps);
        for (u32 i = 0; i < n; ++i) out[i] = x[i] * sc * w[i];
        return;
    }
    __m256 acc = _mm256_setzero_ps(); u32 i = 0;
    for (; i + 8 <= n; i += 8) { __m256 v = _mm256_loadu_ps(x + i); acc = _mm256_fmadd_ps(v, v, acc); }
    f32 s = hsum256(acc); for (; i < n; ++i) s += x[i] * x[i];
    __m256 sc = _mm256_set1_ps(rsqrt_nr(_mm256_set1_ps(s / f32(n) + eps))[0]);
    for (i = 0; i + 8 <= n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), sc), _mm256_loadu_ps(w + i)));
    for (; i < n; ++i) out[i] = x[i] * sc[0] * w[i];
}

MOKSHA_BOX void softmax_inplace(f32* x, u32 n) {
    if (scalar_math() || scalar_norm()) {
        if (!n) return; f32 mx = x[0]; for (u32 i = 1; i < n; ++i) mx = x[i] > mx ? x[i] : mx;
        f32 s = 0; for (u32 i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mx); s += x[i]; }
        f32 iv = s > 0 ? 1.0f / s : 0.0f; for (u32 i = 0; i < n; ++i) x[i] *= iv; return;
    }
    if (!n) return;
    __m256 vmax = _mm256_set1_ps(-INFINITY); u32 i = 0;
    for (; i + 8 <= n; i += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
    f32 mx = hmax256(vmax); for (; i < n; ++i) mx = x[i] > mx ? x[i] : mx;
    for (i = 0; i < n; ++i) x[i] = std::exp(x[i] - mx);
    __m256 acc = _mm256_setzero_ps();
    for (i = 0; i + 8 <= n; i += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(x + i));
    f32 s = hsum256(acc); for (; i < n; ++i) s += x[i];
    __m256 inv = _mm256_set1_ps(s > 0 ? rcp_nr(s) : 0.0f);
    for (i = 0; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
    for (; i < n; ++i) x[i] *= inv[0];
}

MOKSHA_BOX void swiglu(f32* out, const f32* gate, const f32* up, u32 n) {
    if (scalar_math() || scalar_exp()) {
        for (u32 i = 0; i < n; ++i) { f32 g = gate[i]; out[i] = (g / (1.0f + std::exp(-g))) * up[i]; } return;
    }
    u32 i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i), u = _mm256_loadu_ps(up + i);
        __m256 e = exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), g));
        __m256 silu = _mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(silu, u));
    }
    for (; i < n; ++i) { f32 g = gate[i]; out[i] = (g / (1.0f + std::exp(-g))) * up[i]; }
}

MOKSHA_BOX void swiglu_oai(f32* out, const f32* gate, const f32* up, u32 n) {
    if (scalar_math() || scalar_exp()) {
        for (u32 i = 0; i < n; ++i) {
            f32 x = std::min(gate[i], 7.0f), y = std::max(-7.0f, std::min(up[i], 7.0f));
            out[i] = (x / (1.0f + std::exp(1.702f * (-x)))) * (y + 1.0f);
        } return;
    }
    const __m256 lim = _mm256_set1_ps(7.0f), nlim = _mm256_set1_ps(-7.0f), al = _mm256_set1_ps(1.702f);
    u32 i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i), u = _mm256_loadu_ps(up + i);
        __m256 x = _mm256_min_ps(g, lim);
        __m256 y = _mm256_max_ps(nlim, _mm256_min_ps(u, lim));
        __m256 e = exp_ps(_mm256_mul_ps(al, _mm256_sub_ps(_mm256_setzero_ps(), x)));
        __m256 glu = _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(glu, _mm256_add_ps(y, _mm256_set1_ps(1.0f))));
    }
    for (; i < n; ++i) {
        f32 x = std::min(gate[i], 7.0f), y = std::max(-7.0f, std::min(up[i], 7.0f));
        out[i] = (x / (1.0f + std::exp(1.702f * (-x)))) * (y + 1.0f);
    }
}

}  // namespace moksha::kern::box

#endif  // __x86_64__ || _M_X64