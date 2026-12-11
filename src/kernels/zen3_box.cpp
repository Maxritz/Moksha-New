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
#include "kernels/iq_tables.h"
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

const CostModel& cost() {
    static const CostModel c = [] {
        CostModel m;
        m.madd = cpu_has(kIsaAvx2);
        m.f16c = cpu_has(kIsaF16c);
        // No startup micro-bench: the old 2M-iteration rdtsc loops (x3, x2
        // primitives) burned ~2ms on the first GEMV of every process and the
        // measured numbers never changed a single decision (tile/pf were
        // hardcoded anyway). Zen3 throughput is a known constant: 2x256-bit
        // FMA + 2x integer vector ports, so the integer-dot lowerings below
        // are unconditionally the right choice for quantized weights.
        m.tile = 8;  // = kTileT: weight block dequantized once per 8 tokens
        m.pf = 4;
        if (env("MOKSHA_BOX_VERBOSE"))
            std::fprintf(stderr, "[box] cost: madd=%d f16c=%d tile=%u pf=%u\n",
                         m.madd ? 1 : 0, m.f16c ? 1 : 0, m.tile, m.pf);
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

// ---------------------------------------------------------------------------
// Zen3 integer-dot lowerings (no VNNI): unsigned weights x signed Q8_0 acts.
// vpmaddubsw saturates int16, so every weight code here is capped at 63:
// |pair| <= 2*63*127 = 16002 < 32767. The zero-point bias (Q4_0 -8, Q6_K -32,
// ...) is folded into one scalar correction per sub-block via the precomputed
// activation sums, instead of a vector subtract per weight. This is the
// vpdpbusd emulation: 32 int8 MACs per madd pair, ~8 vector ops per 32
// weights vs ~20 for the old float-dequant path.
// ---------------------------------------------------------------------------
MOKSHA_BOX inline f32 hsum128(__m128 v) {
    __m128 s = _mm_hadd_ps(v, v);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
MOKSHA_BOX inline i32 hsum_epi32(__m128i v) {
    __m128i s = _mm_hadd_epi32(v, v);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// Thread-local scratch for the quantize-inside GEMV wrappers (one per
// thread, grown on demand, never reallocated per call after warm-up).
struct QScratch {
    std::vector<block_q8_0> xq;
    std::vector<i32> sums;
    std::vector<f32> dx;    // per-32-block activation scale (hoisted per call)
    std::vector<i32> sum32; // per-32-block activation sum
    std::vector<f32> ws;    // per-row combined weight scales (precomputed per row)
    std::vector<f32> ws2;   // second scale array (q4_1/q5_1 m*dx)
};
// The scratch lives in a thread_local *pointer* and is intentionally never
// freed. A thread_local object with a non-trivial destructor (six std::vectors)
// registers a TLS teardown callback, and on this toolchain that callback runs
// after the thread-local block has been released: the destructor then reads a
// stale `this` (observed: xq.size == 1894076743, every other vector 0) and
// RtlFreeHeap reports STATUS_HEAP_CORRUPTION (0xC0000374) at worker-thread exit
// -- which is what killed every multi-threaded K-quant/q4_0 run. A pointer is
// trivially destructible, so no teardown callback is registered; the per-thread
// scratch is a constant few KiB and is reused for the process lifetime.
QScratch& qscratch() {
    thread_local QScratch* s = nullptr;
    if (s == nullptr) s = new QScratch();
    return *s;
}

// Vectorized Q8_0 activation quantize with per-16 sub-block sums. n must be a
// multiple of 32. Same scale/rounding as quantize_q8_0_row (amax/127,
// round-to-nearest-even via cvtps) but ~10x faster than the scalar lrintf
// loop, and it also emits the sums the integer kernels need.
MOKSHA_BOX void quantize_q8_0_sums_impl(const f32* x, block_q8_0* out, i32* sums16, u32 n) {
    const __m128 absmask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    const u32 nb = n / QK;
    for (u32 b = 0; b < nb; ++b) {
        const f32* xb = x + static_cast<u64>(b) * QK;
        __m128 v[8];
        for (int j = 0; j < 8; ++j) v[j] = _mm_loadu_ps(xb + j * 4);
        __m128 m = _mm_max_ps(_mm_max_ps(_mm_and_ps(v[0], absmask), _mm_and_ps(v[1], absmask)),
                              _mm_max_ps(_mm_and_ps(v[2], absmask), _mm_and_ps(v[3], absmask)));
        m = _mm_max_ps(m, _mm_max_ps(_mm_and_ps(v[4], absmask), _mm_and_ps(v[5], absmask)));
        m = _mm_max_ps(m, _mm_max_ps(_mm_and_ps(v[6], absmask), _mm_and_ps(v[7], absmask)));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1, 1, 1, 1)));
        const f32 amax = _mm_cvtss_f32(m);
        if (amax == 0.0f) {
            out[b].d = 0;
            std::memset(out[b].qs, 0, QK);
            sums16[2 * b] = 0;
            sums16[2 * b + 1] = 0;
            continue;
        }
        const f32 d = amax / 127.0f;
        const __m128 inv = _mm_set1_ps(127.0f / amax);
        out[b].d = float_to_half(d);
        __m128i q[8];
        for (int j = 0; j < 8; ++j) q[j] = _mm_cvtps_epi32(_mm_mul_ps(v[j], inv));
        // 128-bit packs concatenate in order: 8x4 epi32 -> 2x16 epi8.
        __m128i p0 = _mm_packs_epi32(q[0], q[1]);  // elems 0..7
        __m128i p1 = _mm_packs_epi32(q[2], q[3]);  // elems 8..15
        __m128i p2 = _mm_packs_epi32(q[4], q[5]);  // elems 16..23
        __m128i p3 = _mm_packs_epi32(q[6], q[7]);  // elems 24..31
        __m128i h0 = _mm_packs_epi16(p0, p1);      // elems 0..15
        __m128i h1 = _mm_packs_epi16(p2, p3);      // elems 16..31
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs), h0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), h1);
        sums16[2 * b] = hsum_epi32(_mm_madd_epi16(_mm_maddubs_epi16(ones8, h0), ones16));
        sums16[2 * b + 1] = hsum_epi32(_mm_madd_epi16(_mm_maddubs_epi16(ones8, h1), ones16));
    }
}

// 32-elem integer dot: acc += scale * sum(w_u8 * xq). w_u8 in [0..63].
MOKSHA_BOX inline __m256 dot32(__m256 acc, __m256i w, __m256i xq, f32 scale) {
    __m256i p = _mm256_maddubs_epi16(w, xq);
    __m256i d = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(scale), acc);
}
// 16-elem integer dot (128-bit) for per-16-scale formats (Q6_K/Q2_K/Q3_K).
MOKSHA_BOX inline __m128 dot16(__m128 acc, __m128i w, __m128i xq, f32 scale) {
    __m128i p = _mm_maddubs_epi16(w, xq);
    __m128i d = _mm_madd_epi16(p, _mm_set1_epi16(1));
    return _mm_fmadd_ps(_mm_cvtepi32_ps(d), _mm_set1_ps(scale), acc);
}
// 32-elem integer dot with two per-16 scales: madd lanes 0..3 cover the first
// 16 elems, lanes 4..7 the second 16, so one 256-bit madd pair serves both
// scales (Q6_K/Q2_K/Q3_K without paying for two 128-bit dots per 32).
MOKSHA_BOX inline __m256 dot32_2s(__m256 acc, __m256i w, __m256i xq, f32 s0, f32 s1) {
    __m256i p = _mm256_maddubs_epi16(w, xq);
    __m256i d = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(d),
                           _mm256_set_ps(s1, s1, s1, s1, s0, s0, s0, s0), acc);
}
// Expand 16 packed bytes -> 32 unsigned nibble bytes (lo low 128, hi high 128).
MOKSHA_BOX inline __m256i nibbles32(__m128i raw) {
    __m128i lo = _mm_and_si128(raw, _mm_set1_epi8(0x0F));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0F));
    return _mm256_set_m128i(hi, lo);
}

// Pre-quantized GEMV kernels (xq/sums16 from quantize_q8_0_sums_impl).
// cols alignment is checked by the public wrappers / gemv_q dispatcher.
// All kernels hoist the per-block activation scales/sums once per call and
// use named accumulators (a0..a3, unrolled by 4): a dynamically-indexed
// accs[] array spills to the stack and halves throughput.
// Exact F16C half->float conversion for all IEEE-754 binary16 values,
// including signed zero, subnormals, infinities, and NaNs. The scalar helper
// handles subnormals with a data-dependent normalize loop; this is branch-free.
MOKSHA_BOX inline f32 half_fast(u16 h) {
    if (!cost().f16c) return half_to_float(h);
    const __m128i bits = _mm_cvtsi32_si128(static_cast<int>(h));
    return _mm_cvtss_f32(_mm_cvtph_ps(bits));
}

MOKSHA_BOX inline void hoist_dx(const block_q8_0* xq, const i32* sums16, u32 nb) {
    QScratch& s = qscratch();
    s.dx.resize(nb);
    s.sum32.resize(nb);
    for (u32 i = 0; i < nb; ++i) {
        s.dx[i] = half_to_float(xq[i].d);
        s.sum32[i] = sums16[2 * i] + sums16[2 * i + 1];
    }
}

// Precompute per-block combined scales s[b] = half_to_float(d[b]) * dx[b] for
// one weight row, using F16C: gather 8 halves, one cvtph_ps, vector multiply.
// This replaces the branchy scalar half_to_float (~15 inst/block) that used
// to sit in the dot inner loop. dstride is the byte stride between blocks.
template <typename Block>
MOKSHA_BOX inline void precompute_scales(const Block* row, const f32* dx, u32 nb, f32* s) {
    if (!cost().f16c) {
        for (u32 b = 0; b < nb; ++b) s[b] = half_to_float(row[b].d) * dx[b];
        return;
    }
    u32 b = 0;
    for (; b + 8 <= nb; b += 8) {
        __m128i h = _mm_setzero_si128();
        h = _mm_insert_epi16(h, row[b + 0].d, 0);
        h = _mm_insert_epi16(h, row[b + 1].d, 1);
        h = _mm_insert_epi16(h, row[b + 2].d, 2);
        h = _mm_insert_epi16(h, row[b + 3].d, 3);
        h = _mm_insert_epi16(h, row[b + 4].d, 4);
        h = _mm_insert_epi16(h, row[b + 5].d, 5);
        h = _mm_insert_epi16(h, row[b + 6].d, 6);
        h = _mm_insert_epi16(h, row[b + 7].d, 7);
        // _mm_cvtph_ps converts only the LOW 4 halves, so it silently left
        // s[b+4..b+7] stale while b advanced by 8: q4_0/q4_1/q5_0/q5_1 GEMV ran
        // 24-160% off the scalar oracle. Convert and store all 8 lanes.
        const __m256 f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(s + b, _mm256_mul_ps(f, _mm256_loadu_ps(dx + b)));
    }
    for (; b < nb; ++b) s[b] = half_to_float(row[b].d) * dx[b];
}

// Two-scale variant (q4_1/q5_1): sd[b] = d*dx, sm[b] = m*dx.
template <typename Block>
MOKSHA_BOX inline void precompute_scales_dm(const Block* row, const f32* dx, u32 nb, f32* sd,
                                            f32* sm) {
    if (!cost().f16c) {
        for (u32 b = 0; b < nb; ++b) {
            sd[b] = half_to_float(row[b].d) * dx[b];
            sm[b] = half_to_float(row[b].m) * dx[b];
        }
        return;
    }
    u32 b = 0;
    for (; b + 8 <= nb; b += 8) {
        __m128i hd = _mm_setzero_si128(), hm = _mm_setzero_si128();
        hd = _mm_insert_epi16(hd, row[b + 0].d, 0);
        hm = _mm_insert_epi16(hm, row[b + 0].m, 0);
        hd = _mm_insert_epi16(hd, row[b + 1].d, 1);
        hm = _mm_insert_epi16(hm, row[b + 1].m, 1);
        hd = _mm_insert_epi16(hd, row[b + 2].d, 2);
        hm = _mm_insert_epi16(hm, row[b + 2].m, 2);
        hd = _mm_insert_epi16(hd, row[b + 3].d, 3);
        hm = _mm_insert_epi16(hm, row[b + 3].m, 3);
        hd = _mm_insert_epi16(hd, row[b + 4].d, 4);
        hm = _mm_insert_epi16(hm, row[b + 4].m, 4);
        hd = _mm_insert_epi16(hd, row[b + 5].d, 5);
        hm = _mm_insert_epi16(hm, row[b + 5].m, 5);
        hd = _mm_insert_epi16(hd, row[b + 6].d, 6);
        hm = _mm_insert_epi16(hm, row[b + 6].m, 6);
        hd = _mm_insert_epi16(hd, row[b + 7].d, 7);
        hm = _mm_insert_epi16(hm, row[b + 7].m, 7);
        const __m256 dxv = _mm256_loadu_ps(dx + b);
        _mm256_storeu_ps(sd + b, _mm256_mul_ps(_mm256_cvtph_ps(hd), dxv));
        _mm256_storeu_ps(sm + b, _mm256_mul_ps(_mm256_cvtph_ps(hm), dxv));
    }
    for (; b < nb; ++b) {
        sd[b] = half_to_float(row[b].d) * dx[b];
        sm[b] = half_to_float(row[b].m) * dx[b];
    }
}

MOKSHA_BOX void gemv_q4_0_q(const void* w, const block_q8_0* xq, const i32* sums16,
                            f32* y, u32 rows, u32 cols) {
    const block_q4_0* W = static_cast<const block_q4_0*>(w);
    const u32 nb = cols / QK;
    hoist_dx(xq, sums16, nb);
    const f32* dx = qscratch().dx.data();
    const i32* sum32 = qscratch().sum32.data();
    if (qscratch().ws.size() < nb) qscratch().ws.resize(nb);
    f32* s = qscratch().ws.data();
    for (u32 r = 0; r < rows; ++r) {
        const block_q4_0* row = W + static_cast<u64>(r) * nb;
        precompute_scales(row, dx, nb, s);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        f32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        u32 b = 0;
        for (; b + 4 <= nb; b += 4) {
            const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b].qs));
            const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b + 1].qs));
            const __m256i vx2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b + 2].qs));
            const __m256i vx3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b + 3].qs));
            const f32 s0 = s[b], s1 = s[b + 1], s2 = s[b + 2], s3 = s[b + 3];
            a0 = dot32(a0, nibbles32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs))), vx0, s0);
            a1 = dot32(a1, nibbles32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 1].qs))), vx1, s1);
            a2 = dot32(a2, nibbles32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 2].qs))), vx2, s2);
            a3 = dot32(a3, nibbles32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 3].qs))), vx3, s3);
            c0 += 8.0f * s0 * f32(sum32[b]);
            c1 += 8.0f * s1 * f32(sum32[b + 1]);
            c2 += 8.0f * s2 * f32(sum32[b + 2]);
            c3 += 8.0f * s3 * f32(sum32[b + 3]);
        }
        for (; b < nb; ++b) {
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b].qs));
            const f32 s0 = s[b];
            a0 = dot32(a0, nibbles32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs))), vx, s0);
            c0 += 8.0f * s0 * f32(sum32[b]);
        }
        y[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) -
               (c0 + c1 + c2 + c3);
    }
}

MOKSHA_BOX void gemv_q4_1_q(const void* w, const block_q8_0* xq, const i32* sums16,
                            f32* y, u32 rows, u32 cols) {
    const block_q4_1* W = static_cast<const block_q4_1*>(w);
    const u32 nb = cols / QK;
    hoist_dx(xq, sums16, nb);
    const f32* dx = qscratch().dx.data();
    const i32* sum32 = qscratch().sum32.data();
    if (qscratch().ws.size() < nb) qscratch().ws.resize(nb);
    if (qscratch().ws2.size() < nb) qscratch().ws2.resize(nb);
    f32* sd = qscratch().ws.data();
    f32* sm = qscratch().ws2.data();
    for (u32 r = 0; r < rows; ++r) {
        const block_q4_1* row = W + static_cast<u64>(r) * nb;
        precompute_scales_dm(row, dx, nb, sd, sm);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        f32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        u32 b = 0;
        for (; b + 4 <= nb; b += 4) {
            const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b].qs));
            const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b + 1].qs));
            const __m256i vx2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b + 2].qs));
            const __m256i vx3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b + 3].qs));
            const f32 s0 = sd[b], s1 = sd[b + 1], s2 = sd[b + 2], s3 = sd[b + 3];
            a0 = dot32(a0, nibbles32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs))), vx0, s0);
            a1 = dot32(a1, nibbles32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 1].qs))), vx1, s1);
            a2 = dot32(a2, nibbles32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 2].qs))), vx2, s2);
            a3 = dot32(a3, nibbles32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b + 3].qs))), vx3, s3);
            c0 -= sm[b] * f32(sum32[b]);
            c1 -= sm[b + 1] * f32(sum32[b + 1]);
            c2 -= sm[b + 2] * f32(sum32[b + 2]);
            c3 -= sm[b + 3] * f32(sum32[b + 3]);
        }
        for (; b < nb; ++b) {
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b].qs));
            const f32 s0 = sd[b];
            a0 = dot32(a0, nibbles32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs))), vx, s0);
            c0 -= sm[b] * f32(sum32[b]);
        }
        y[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) -
               (c0 + c1 + c2 + c3);
    }
}

// Q5_0/Q5_1: 5-bit codes (nibble + high bit from qh). The high bits are
// expanded with a 32-iteration scalar loop (bit-transpose has no cheap AVX2
// form); the dot itself is still the vector integer path.
MOKSHA_BOX inline __m256i q5_weights(const u8* qs, const u8* qh) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    u32 qh32 = 0;
    std::memcpy(&qh32, qh, sizeof(qh32));
    alignas(32) u8 hi[32];
    for (u32 j = 0; j < 32; ++j) hi[j] = ((qh32 >> j) & 1u) ? 16u : 0u;
    return _mm256_or_si256(nibbles32(raw),
                           _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi)));
}

MOKSHA_BOX void gemv_q5_0_q(const void* w, const block_q8_0* xq, const i32* sums16,
                            f32* y, u32 rows, u32 cols) {
    const block_q5_0* W = static_cast<const block_q5_0*>(w);
    const u32 nb = cols / QK;
    hoist_dx(xq, sums16, nb);
    const f32* dx = qscratch().dx.data();
    const i32* sum32 = qscratch().sum32.data();
    if (qscratch().ws.size() < nb) qscratch().ws.resize(nb);
    f32* s = qscratch().ws.data();
    for (u32 r = 0; r < rows; ++r) {
        const block_q5_0* row = W + static_cast<u64>(r) * nb;
        precompute_scales(row, dx, nb, s);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        f32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        u32 b = 0;
        for (; b + 4 <= nb; b += 4) {
            const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b].qs));
            const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b + 1].qs));
            const __m256i vx2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b + 2].qs));
            const __m256i vx3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b + 3].qs));
            const f32 s0 = s[b], s1 = s[b + 1], s2 = s[b + 2], s3 = s[b + 3];
            a0 = dot32(a0, q5_weights(row[b].qs, row[b].qh), vx0, s0);
            a1 = dot32(a1, q5_weights(row[b + 1].qs, row[b + 1].qh), vx1, s1);
            a2 = dot32(a2, q5_weights(row[b + 2].qs, row[b + 2].qh), vx2, s2);
            a3 = dot32(a3, q5_weights(row[b + 3].qs, row[b + 3].qh), vx3, s3);
            c0 += 16.0f * s0 * f32(sum32[b]);
            c1 += 16.0f * s1 * f32(sum32[b + 1]);
            c2 += 16.0f * s2 * f32(sum32[b + 2]);
            c3 += 16.0f * s3 * f32(sum32[b + 3]);
        }
        for (; b < nb; ++b) {
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b].qs));
            const f32 s0 = s[b];
            a0 = dot32(a0, q5_weights(row[b].qs, row[b].qh), vx, s0);
            c0 += 16.0f * s0 * f32(sum32[b]);
        }
        y[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) -
               (c0 + c1 + c2 + c3);
    }
}

MOKSHA_BOX void gemv_q5_1_q(const void* w, const block_q8_0* xq, const i32* sums16,
                            f32* y, u32 rows, u32 cols) {
    const block_q5_1* W = static_cast<const block_q5_1*>(w);
    const u32 nb = cols / QK;
    hoist_dx(xq, sums16, nb);
    const f32* dx = qscratch().dx.data();
    const i32* sum32 = qscratch().sum32.data();
    if (qscratch().ws.size() < nb) qscratch().ws.resize(nb);
    if (qscratch().ws2.size() < nb) qscratch().ws2.resize(nb);
    f32* sd = qscratch().ws.data();
    f32* sm = qscratch().ws2.data();
    for (u32 r = 0; r < rows; ++r) {
        const block_q5_1* row = W + static_cast<u64>(r) * nb;
        precompute_scales_dm(row, dx, nb, sd, sm);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        f32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        u32 b = 0;
        for (; b + 4 <= nb; b += 4) {
            const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b].qs));
            const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b + 1].qs));
            const __m256i vx2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b + 2].qs));
            const __m256i vx3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b + 3].qs));
            const f32 s0 = sd[b], s1 = sd[b + 1], s2 = sd[b + 2], s3 = sd[b + 3];
            a0 = dot32(a0, q5_weights(row[b].qs, row[b].qh), vx0, s0);
            a1 = dot32(a1, q5_weights(row[b + 1].qs, row[b + 1].qh), vx1, s1);
            a2 = dot32(a2, q5_weights(row[b + 2].qs, row[b + 2].qh), vx2, s2);
            a3 = dot32(a3, q5_weights(row[b + 3].qs, row[b + 3].qh), vx3, s3);
            c0 -= sm[b] * f32(sum32[b]);
            c1 -= sm[b + 1] * f32(sum32[b + 1]);
            c2 -= sm[b + 2] * f32(sum32[b + 2]);
            c3 -= sm[b + 3] * f32(sum32[b + 3]);
        }
        for (; b < nb; ++b) {
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b].qs));
            const f32 s0 = sd[b];
            a0 = dot32(a0, q5_weights(row[b].qs, row[b].qh), vx, s0);
            c0 -= sm[b] * f32(sum32[b]);
        }
        y[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) -
               (c0 + c1 + c2 + c3);
    }
}

// Q4_K: 8 sub-blocks of 32 per super-block (lo/hi nibbles of 4 chunks).
MOKSHA_BOX inline void q4k_scales(const u8* sc8, f32 d, f32 dmin, f32 dd[8], f32 mm[8]) {
    for (u32 j = 0; j < 4; ++j) {
        dd[j] = d * f32(sc8[j] & 63u);
        mm[j] = dmin * f32(sc8[j + 4] & 63u);
    }
    for (u32 j = 4; j < 8; ++j) {
        dd[j] = d * f32((sc8[j + 4] & 0x0Fu) | ((sc8[j - 4] >> 6) << 4));
        mm[j] = dmin * f32((sc8[j + 4] >> 4) | ((sc8[j] >> 6) << 4));
    }
}

MOKSHA_BOX void gemv_q4_K_q(const void* w, const block_q8_0* xq, const i32* sums16,
                            f32* y, u32 rows, u32 cols) {
    const block_q4_K* W = static_cast<const block_q4_K*>(w);
    const u32 nb = cols / QK_K;
    hoist_dx(xq, sums16, cols / QK);
    const f32* dx = qscratch().dx.data();
    const i32* sum32 = qscratch().sum32.data();
    for (u32 r = 0; r < rows; ++r) {
        const block_q4_K* row = W + static_cast<u64>(r) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        f32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (u32 b = 0; b < nb; ++b) {
            f32 dd[8], mm[8];
            q4k_scales(row[b].scales, half_fast(row[b].d), half_fast(row[b].dmin), dd, mm);
            const u8* q0 = row[b].qs;
            const u32 xb = b * 8;
            // k=0: subs 0,1 -> a0,a1; k=1: subs 2,3 -> a2,a3; k=2: 4,5 -> a0,a1; k=3: 6,7 -> a2,a3
            {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0));
                const __m256i lo = _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0F));
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb].qs));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 1].qs));
                a0 = dot32(a0, lo, vx0, dd[0] * dx[xb]);
                a1 = dot32(a1, hi, vx1, dd[1] * dx[xb + 1]);
                c0 += mm[0] * dx[xb] * f32(sum32[xb]);
                c1 += mm[1] * dx[xb + 1] * f32(sum32[xb + 1]);
            }
            {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 32));
                const __m256i lo = _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0F));
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 2].qs));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 3].qs));
                a2 = dot32(a2, lo, vx0, dd[2] * dx[xb + 2]);
                a3 = dot32(a3, hi, vx1, dd[3] * dx[xb + 3]);
                c2 += mm[2] * dx[xb + 2] * f32(sum32[xb + 2]);
                c3 += mm[3] * dx[xb + 3] * f32(sum32[xb + 3]);
            }
            {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 64));
                const __m256i lo = _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0F));
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 4].qs));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 5].qs));
                a0 = dot32(a0, lo, vx0, dd[4] * dx[xb + 4]);
                a1 = dot32(a1, hi, vx1, dd[5] * dx[xb + 5]);
                c0 += mm[4] * dx[xb + 4] * f32(sum32[xb + 4]);
                c1 += mm[5] * dx[xb + 5] * f32(sum32[xb + 5]);
            }
            {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 96));
                const __m256i lo = _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0F));
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 6].qs));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 7].qs));
                a2 = dot32(a2, lo, vx0, dd[6] * dx[xb + 6]);
                a3 = dot32(a3, hi, vx1, dd[7] * dx[xb + 7]);
                c2 += mm[6] * dx[xb + 6] * f32(sum32[xb + 6]);
                c3 += mm[7] * dx[xb + 7] * f32(sum32[xb + 7]);
            }
        }
        y[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) -
               (c0 + c1 + c2 + c3);
    }
}

// nt tokens share one weight read: a row's blocks are decoded and loaded once,
// then dotted against each token's activation. Per token the accumulator set and
// the order of every add are exactly gemv_q4_K_q's (chunk 0/2 into a0/a1, chunk
// 1/3 into a2/a3, one c per sub-block), so each token's result is bit-identical
// and only the byte traffic changes.
template <int NT>
MOKSHA_BOX void gemv_q4_K_q_nt_t(const void* w, const block_q8_0* const* xq,
                                 const i32* const* sums16, f32* const* y, u32 rows, u32 cols) {
    const block_q4_K* W = static_cast<const block_q4_K*>(w);
    const u32 nb = cols / QK_K;
    const u32 nbx = cols / QK;
    static thread_local std::vector<f32> dxs[NT];
    static thread_local std::vector<i32> s32s[NT];
    for (int t = 0; t < NT; ++t) {
        dxs[t].resize(nbx);
        s32s[t].resize(nbx);
        for (u32 i = 0; i < nbx; ++i) {
            dxs[t][i] = half_to_float(xq[t][i].d);
            s32s[t][i] = sums16[t][2 * i] + sums16[t][2 * i + 1];
        }
    }
    for (u32 r = 0; r < rows; ++r) {
        const block_q4_K* row = W + static_cast<u64>(r) * nb;
        __m256 a0[NT], a1[NT], a2[NT], a3[NT];
        f32 c0[NT], c1[NT], c2[NT], c3[NT];
        for (int t = 0; t < NT; ++t) {
            a0[t] = a1[t] = a2[t] = a3[t] = _mm256_setzero_ps();
            c0[t] = c1[t] = c2[t] = c3[t] = 0.0f;
        }
        for (u32 b = 0; b < nb; ++b) {
            f32 dd[8], mm[8];
            q4k_scales(row[b].scales, half_fast(row[b].d), half_fast(row[b].dmin), dd, mm);
            const u8* q0 = row[b].qs;
            const u32 xb = b * 8;
            {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0));
                const __m256i lo = _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
                const __m256i hi =
                    _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0F));
                for (int t = 0; t < NT; ++t) {
                    const f32* dx = dxs[t].data();
                    const i32* s32 = s32s[t].data();
                    const __m256i vx0 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[t][xb].qs));
                    const __m256i vx1 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[t][xb + 1].qs));
                    a0[t] = dot32(a0[t], lo, vx0, dd[0] * dx[xb]);
                    a1[t] = dot32(a1[t], hi, vx1, dd[1] * dx[xb + 1]);
                    c0[t] += mm[0] * dx[xb] * f32(s32[xb]);
                    c1[t] += mm[1] * dx[xb + 1] * f32(s32[xb + 1]);
                }
            }
            {
                const __m256i raw =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 32));
                const __m256i lo = _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
                const __m256i hi =
                    _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0F));
                for (int t = 0; t < NT; ++t) {
                    const f32* dx = dxs[t].data();
                    const i32* s32 = s32s[t].data();
                    const __m256i vx0 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[t][xb + 2].qs));
                    const __m256i vx1 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[t][xb + 3].qs));
                    a2[t] = dot32(a2[t], lo, vx0, dd[2] * dx[xb + 2]);
                    a3[t] = dot32(a3[t], hi, vx1, dd[3] * dx[xb + 3]);
                    c2[t] += mm[2] * dx[xb + 2] * f32(s32[xb + 2]);
                    c3[t] += mm[3] * dx[xb + 3] * f32(s32[xb + 3]);
                }
            }
            {
                const __m256i raw =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 64));
                const __m256i lo = _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
                const __m256i hi =
                    _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0F));
                for (int t = 0; t < NT; ++t) {
                    const f32* dx = dxs[t].data();
                    const i32* s32 = s32s[t].data();
                    const __m256i vx0 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[t][xb + 4].qs));
                    const __m256i vx1 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[t][xb + 5].qs));
                    a0[t] = dot32(a0[t], lo, vx0, dd[4] * dx[xb + 4]);
                    a1[t] = dot32(a1[t], hi, vx1, dd[5] * dx[xb + 5]);
                    c0[t] += mm[4] * dx[xb + 4] * f32(s32[xb + 4]);
                    c1[t] += mm[5] * dx[xb + 5] * f32(s32[xb + 5]);
                }
            }
            {
                const __m256i raw =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 96));
                const __m256i lo = _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
                const __m256i hi =
                    _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0F));
                for (int t = 0; t < NT; ++t) {
                    const f32* dx = dxs[t].data();
                    const i32* s32 = s32s[t].data();
                    const __m256i vx0 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[t][xb + 6].qs));
                    const __m256i vx1 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[t][xb + 7].qs));
                    a2[t] = dot32(a2[t], lo, vx0, dd[6] * dx[xb + 6]);
                    a3[t] = dot32(a3[t], hi, vx1, dd[7] * dx[xb + 7]);
                    c2[t] += mm[6] * dx[xb + 6] * f32(s32[xb + 6]);
                    c3[t] += mm[7] * dx[xb + 7] * f32(s32[xb + 7]);
                }
            }
        }
        for (int t = 0; t < NT; ++t)
            y[t][r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0[t], a1[t]),
                                            _mm256_add_ps(a2[t], a3[t]))) -
                      (c0[t] + c1[t] + c2[t] + c3[t]);
    }
}

MOKSHA_BOX void gemv_q4_K_q_nt_impl(const void* w, const block_q8_0* const* xq,
                                    const i32* const* sums16, f32* const* y, u32 rows, u32 cols,
                                    u32 nt) {
    switch (nt) {
        case 1: gemv_q4_K_q(w, xq[0], sums16[0], y[0], rows, cols); break;
        case 2: gemv_q4_K_q_nt_t<2>(w, xq, sums16, y, rows, cols); break;
        case 3: gemv_q4_K_q_nt_t<3>(w, xq, sums16, y, rows, cols); break;
        default: gemv_q4_K_q_nt_t<4>(w, xq, sums16, y, rows, cols); break;
    }
}

// Q5_K: Q4_K plus the qh high bit (values 0..31). qh byte l carries the high
// bit of chunk k element l at bit 2k (lo half) / 2k+1 (hi half); the epi16
// shift+and extracts one bit per byte (valid for shifts < 8).
MOKSHA_BOX inline __m256i q5k_w(const __m256i raw, const __m256i qh32, int shift, bool hi_nib) {
    __m256i nib = hi_nib ? _mm256_and_si256(_mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0F))
                         : _mm256_and_si256(raw, _mm256_set1_epi8(0x0F));
    __m256i hb = _mm256_slli_epi16(
        _mm256_and_si256(_mm256_srli_epi16(qh32, shift), _mm256_set1_epi8(1)), 4);
    return _mm256_or_si256(nib, hb);
}

MOKSHA_BOX void gemv_q5_K_q(const void* w, const block_q8_0* xq, const i32* sums16,
                            f32* y, u32 rows, u32 cols) {
    const block_q5_K* W = static_cast<const block_q5_K*>(w);
    const u32 nb = cols / QK_K;
    hoist_dx(xq, sums16, cols / QK);
    const f32* dx = qscratch().dx.data();
    const i32* sum32 = qscratch().sum32.data();
    for (u32 r = 0; r < rows; ++r) {
        const block_q5_K* row = W + static_cast<u64>(r) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        f32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (u32 b = 0; b < nb; ++b) {
            f32 dd[8], mm[8];
            q4k_scales(row[b].scales, half_fast(row[b].d), half_fast(row[b].dmin), dd, mm);
            const u8* q0 = row[b].qs;
            const __m256i qh32 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b].qh));
            const u32 xb = b * 8;
            {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0));
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb].qs));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 1].qs));
                a0 = dot32(a0, q5k_w(raw, qh32, 0, false), vx0, dd[0] * dx[xb]);
                a1 = dot32(a1, q5k_w(raw, qh32, 1, true), vx1, dd[1] * dx[xb + 1]);
                c0 += mm[0] * dx[xb] * f32(sum32[xb]);
                c1 += mm[1] * dx[xb + 1] * f32(sum32[xb + 1]);
            }
            {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 32));
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 2].qs));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 3].qs));
                a2 = dot32(a2, q5k_w(raw, qh32, 2, false), vx0, dd[2] * dx[xb + 2]);
                a3 = dot32(a3, q5k_w(raw, qh32, 3, true), vx1, dd[3] * dx[xb + 3]);
                c2 += mm[2] * dx[xb + 2] * f32(sum32[xb + 2]);
                c3 += mm[3] * dx[xb + 3] * f32(sum32[xb + 3]);
            }
            {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 64));
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 4].qs));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 5].qs));
                a0 = dot32(a0, q5k_w(raw, qh32, 4, false), vx0, dd[4] * dx[xb + 4]);
                a1 = dot32(a1, q5k_w(raw, qh32, 5, true), vx1, dd[5] * dx[xb + 5]);
                c0 += mm[4] * dx[xb + 4] * f32(sum32[xb + 4]);
                c1 += mm[5] * dx[xb + 5] * f32(sum32[xb + 5]);
            }
            {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 96));
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 6].qs));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb + 7].qs));
                a2 = dot32(a2, q5k_w(raw, qh32, 6, false), vx0, dd[6] * dx[xb + 6]);
                a3 = dot32(a3, q5k_w(raw, qh32, 7, true), vx1, dd[7] * dx[xb + 7]);
                c2 += mm[6] * dx[xb + 6] * f32(sum32[xb + 6]);
                c3 += mm[7] * dx[xb + 7] * f32(sum32[xb + 7]);
            }
        }
        y[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) -
               (c0 + c1 + c2 + c3);
    }
}

// Q6_K: signed 6-bit codes (0..63 biased by -32), per-16 scales -> 128-bit dots.
MOKSHA_BOX inline __m128i q6k_w16(const u8* qp, const u8* hp, int shift, bool hi_nib) {
    const __m128i ql16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
    const __m128i qh16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp));
    const __m128i nib = hi_nib ? _mm_and_si128(_mm_srli_epi16(ql16, 4), _mm_set1_epi8(0x0F))
                               : _mm_and_si128(ql16, _mm_set1_epi8(0x0F));
    const __m128i hib = _mm_slli_epi16(
        _mm_and_si128(_mm_srli_epi16(qh16, shift), _mm_set1_epi8(0x03)), 4);
    return _mm_or_si128(nib, hib);  // 0..63
}

MOKSHA_BOX void gemv_q6_K_q(const void* w, const block_q8_0* xq, const i32* sums16,
                            f32* y, u32 rows, u32 cols) {
    const block_q6_K* W = static_cast<const block_q6_K*>(w);
    const u32 nb = cols / QK_K;
    hoist_dx(xq, sums16, cols / QK);
    const f32* dx = qscratch().dx.data();
    for (u32 r = 0; r < rows; ++r) {
        const block_q6_K* row = W + static_cast<u64>(r) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        f32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_fast(row[b].d);
            const u8* ql = row[b].ql;
            const u8* qh = row[b].qh;
            const i8* sc = row[b].scales;
            // 8 pairs of 16-elem groups (32 elems each), one 256-bit dot each.
            for (u32 pr = 0; pr < 8; ++pr) {
                const u32 g = pr * 2;
                const u32 half = g >> 3;
                const u32 w0 = g & 7, w1 = w0 + 1;
                const u8* qp0 = ql + half * 64 +
                                (((w0 & 2) == 0) ? (w0 & 1) * 16 : 32 + (w0 & 1) * 16);
                const u8* qp1 = ql + half * 64 +
                                (((w1 & 2) == 0) ? (w1 & 1) * 16 : 32 + (w1 & 1) * 16);
                const u8* hp0 = qh + half * 32 + (w0 & 1) * 16;
                const u8* hp1 = qh + half * 32 + (w1 & 1) * 16;
                const __m128i wv0 = q6k_w16(qp0, hp0, int((w0 >> 1) * 2), w0 >= 4);
                const __m128i wv1 = q6k_w16(qp1, hp1, int((w1 >> 1) * 2), w1 >= 4);
                const u32 xb = b * 8 + pr;
                const __m256i vx =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb].qs));
                const f32 s0 = d * f32(sc[half * 8 + w0]) * dx[xb];
                const f32 s1 = d * f32(sc[half * 8 + w1]) * dx[xb];
                const __m256i wv = _mm256_set_m128i(wv1, wv0);
                const f32 cc = 32.0f * (s0 * f32(sums16[b * 16 + g]) +
                                        s1 * f32(sums16[b * 16 + g + 1]));
                if (pr == 0) { a0 = dot32_2s(a0, wv, vx, s0, s1); c0 += cc; }
                else if (pr == 1) { a1 = dot32_2s(a1, wv, vx, s0, s1); c1 += cc; }
                else if (pr == 2) { a2 = dot32_2s(a2, wv, vx, s0, s1); c2 += cc; }
                else if (pr == 3) { a3 = dot32_2s(a3, wv, vx, s0, s1); c3 += cc; }
                else if (pr == 4) { a0 = dot32_2s(a0, wv, vx, s0, s1); c0 += cc; }
                else if (pr == 5) { a1 = dot32_2s(a1, wv, vx, s0, s1); c1 += cc; }
                else if (pr == 6) { a2 = dot32_2s(a2, wv, vx, s0, s1); c2 += cc; }
                else { a3 = dot32_2s(a3, wv, vx, s0, s1); c3 += cc; }
            }
        }
        y[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) -
               (c0 + c1 + c2 + c3);
    }
}

// nt tokens share one read of a Q6_K row. Same accumulators and same order per
// token as gemv_q6_K_q, so each token's value is unchanged; the weight decode
// (q6k_w16, the scale gather) happens once per 32 elements instead of nt times.
template <int NT>
MOKSHA_BOX void gemv_q6_K_q_nt_t(const void* w, const block_q8_0* const* xq,
                                 const i32* const* sums16, f32* const* y, u32 rows, u32 cols) {
    const block_q6_K* W = static_cast<const block_q6_K*>(w);
    const u32 nb = cols / QK_K;
    const u32 nbx = cols / QK;
    static thread_local std::vector<f32> dxs[NT];
    for (int t = 0; t < NT; ++t) {
        dxs[t].resize(nbx);
        for (u32 i = 0; i < nbx; ++i) dxs[t][i] = half_to_float(xq[t][i].d);
    }
    for (u32 r = 0; r < rows; ++r) {
        const block_q6_K* row = W + static_cast<u64>(r) * nb;
        __m256 a0[NT], a1[NT], a2[NT], a3[NT];
        f32 c0[NT], c1[NT], c2[NT], c3[NT];
        for (int t = 0; t < NT; ++t) {
            a0[t] = a1[t] = a2[t] = a3[t] = _mm256_setzero_ps();
            c0[t] = c1[t] = c2[t] = c3[t] = 0.0f;
        }
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_fast(row[b].d);
            const u8* ql = row[b].ql;
            const u8* qh = row[b].qh;
            const i8* sc = row[b].scales;
            for (u32 pr = 0; pr < 8; ++pr) {
                const u32 g = pr * 2;
                const u32 half = g >> 3;
                const u32 w0 = g & 7, w1 = w0 + 1;
                const u8* qp0 = ql + half * 64 +
                                (((w0 & 2) == 0) ? (w0 & 1) * 16 : 32 + (w0 & 1) * 16);
                const u8* qp1 = ql + half * 64 +
                                (((w1 & 2) == 0) ? (w1 & 1) * 16 : 32 + (w1 & 1) * 16);
                const u8* hp0 = qh + half * 32 + (w0 & 1) * 16;
                const u8* hp1 = qh + half * 32 + (w1 & 1) * 16;
                const __m128i wv0 = q6k_w16(qp0, hp0, int((w0 >> 1) * 2), w0 >= 4);
                const __m128i wv1 = q6k_w16(qp1, hp1, int((w1 >> 1) * 2), w1 >= 4);
                const __m256i wv = _mm256_set_m128i(wv1, wv0);
                const u32 xb = b * 8 + pr;
                const f32 sd0 = d * f32(sc[half * 8 + w0]);
                const f32 sd1 = d * f32(sc[half * 8 + w1]);
#define Q6K_ACC(I)                                                                          \
    for (int t = 0; t < NT; ++t) {                                                          \
        const f32* dx = dxs[t].data();                                                       \
        const __m256i vx =                                                                   \
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[t][xb].qs));              \
        const f32 s0 = sd0 * dx[xb];                                                         \
        const f32 s1 = sd1 * dx[xb];                                                         \
        a##I[t] = dot32_2s(a##I[t], wv, vx, s0, s1);                                         \
        c##I[t] += 32.0f * (s0 * f32(sums16[t][b * 16 + g]) + s1 * f32(sums16[t][b * 16 + g + 1])); \
    }
                switch (pr) {
                    case 0: Q6K_ACC(0); break;
                    case 1: Q6K_ACC(1); break;
                    case 2: Q6K_ACC(2); break;
                    case 3: Q6K_ACC(3); break;
                    case 4: Q6K_ACC(0); break;
                    case 5: Q6K_ACC(1); break;
                    case 6: Q6K_ACC(2); break;
                    default: Q6K_ACC(3); break;
                }
#undef Q6K_ACC
            }
        }
        for (int t = 0; t < NT; ++t)
            y[t][r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0[t], a1[t]),
                                            _mm256_add_ps(a2[t], a3[t]))) -
                      (c0[t] + c1[t] + c2[t] + c3[t]);
    }
}

MOKSHA_BOX void gemv_q6_K_q_nt_impl(const void* w, const block_q8_0* const* xq,
                                    const i32* const* sums16, f32* const* y, u32 rows, u32 cols,
                                    u32 nt) {
    switch (nt) {
        case 1: gemv_q6_K_q(w, xq[0], sums16[0], y[0], rows, cols); break;
        case 2: gemv_q6_K_q_nt_t<2>(w, xq, sums16, y, rows, cols); break;
        case 3: gemv_q6_K_q_nt_t<3>(w, xq, sums16, y, rows, cols); break;
        default: gemv_q6_K_q_nt_t<4>(w, xq, sums16, y, rows, cols); break;
    }
}

// Q2_K: 2-bit codes (0..3), per-16 scale/min. The 32 bytes of each 128-half
// are reused across 4 shifts (0,2,4,6), exactly like the scalar oracle.
MOKSHA_BOX void gemv_q2_K_q(const void* w, const block_q8_0* xq, const i32* sums16,
                            f32* y, u32 rows, u32 cols) {
    const block_q2_K* W = static_cast<const block_q2_K*>(w);
    const u32 nb = cols / QK_K;
    hoist_dx(xq, sums16, cols / QK);
    const f32* dx = qscratch().dx.data();
    const __m128i m3 = _mm_set1_epi8(0x03);
    for (u32 r = 0; r < rows; ++r) {
        const block_q2_K* row = W + static_cast<u64>(r) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        f32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_fast(row[b].d);
            const f32 dmin = half_fast(row[b].dmin);
            const u8* q = row[b].qs;
            for (u32 pr = 0; pr < 8; ++pr) {
                const u32 g = pr * 2;
                const u32 half = g >> 3, j = (g >> 1) & 3;
                const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    q + half * 32));
                const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    q + half * 32 + 16));
                const __m128i wv0 = _mm_and_si128(_mm_srli_epi16(raw0, int(2 * j)), m3);
                const __m128i wv1 = _mm_and_si128(_mm_srli_epi16(raw1, int(2 * j)), m3);
                const __m256i wv = _mm256_set_m128i(wv1, wv0);
                const u32 xb = b * 8 + pr;
                const __m256i vx =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb].qs));
                const f32 dl0 = d * f32(row[b].scales[g] & 0x0F);
                const f32 dl1 = d * f32(row[b].scales[g + 1] & 0x0F);
                const f32 ml0 = dmin * f32(row[b].scales[g] >> 4);
                const f32 ml1 = dmin * f32(row[b].scales[g + 1] >> 4);
                const f32 cc = dx[xb] * (ml0 * f32(sums16[b * 16 + g]) +
                                        ml1 * f32(sums16[b * 16 + g + 1]));
                if (pr == 0) { a0 = dot32_2s(a0, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c0 += cc; }
                else if (pr == 1) { a1 = dot32_2s(a1, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c1 += cc; }
                else if (pr == 2) { a2 = dot32_2s(a2, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c2 += cc; }
                else if (pr == 3) { a3 = dot32_2s(a3, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c3 += cc; }
                else if (pr == 4) { a0 = dot32_2s(a0, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c0 += cc; }
                else if (pr == 5) { a1 = dot32_2s(a1, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c1 += cc; }
                else if (pr == 6) { a2 = dot32_2s(a2, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c2 += cc; }
                else { a3 = dot32_2s(a3, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c3 += cc; }
            }
        }
        y[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) -
               (c0 + c1 + c2 + c3);
    }
}

// Q3_K: 2-bit code minus (hmask bit ? 0 : 4) -> biased 0..7, per-16 scales.
MOKSHA_BOX void gemv_q3_K_q(const void* w, const block_q8_0* xq, const i32* sums16,
                            f32* y, u32 rows, u32 cols) {
    const block_q3_K* W = static_cast<const block_q3_K*>(w);
    const u32 nb = cols / QK_K;
    hoist_dx(xq, sums16, cols / QK);
    const f32* dx = qscratch().dx.data();
    const __m128i m3 = _mm_set1_epi8(0x03), one = _mm_set1_epi8(1);
    for (u32 r = 0; r < rows; ++r) {
        const block_q3_K* row = W + static_cast<u64>(r) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        f32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (u32 b = 0; b < nb; ++b) {
            const f32 d_all = half_fast(row[b].d);
            // Unpack the 16 six-bit scales (same layout shuffle as the oracle).
            u32 aux[4] = {0, 0, 0, 0};
            std::memcpy(aux, row[b].scales, 12);
            const i8* sc16 = reinterpret_cast<const i8*>(aux);
            const u32 tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
            aux[0] = (aux[0] & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
            aux[1] = (aux[1] & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
            const u8* q = row[b].qs;
            const u8* hm = row[b].hmask;
            for (u32 pr = 0; pr < 8; ++pr) {
                const u32 g = pr * 2;
                const u32 half = g >> 3, j = (g >> 1) & 3;
                const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    q + half * 32));
                const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    q + half * 32 + 16));
                const __m128i hmb0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hm));
                const __m128i hmb1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hm + 16));
                const __m128i c0v = _mm_and_si128(_mm_srli_epi16(raw0, int(2 * j)), m3);
                const __m128i c1v = _mm_and_si128(_mm_srli_epi16(raw1, int(2 * j)), m3);
                const __m128i bit0 =
                    _mm_and_si128(_mm_srli_epi16(hmb0, int(half * 4 + j)), one);
                const __m128i bit1 =
                    _mm_and_si128(_mm_srli_epi16(hmb1, int(half * 4 + j)), one);
                // value = c - (bit ? 0 : 4) = (c + 4*bit) - 4.
                const __m128i wv0 = _mm_add_epi8(c0v, _mm_slli_epi16(bit0, 2));
                const __m128i wv1 = _mm_add_epi8(c1v, _mm_slli_epi16(bit1, 2));
                const __m256i wv = _mm256_set_m128i(wv1, wv0);
                const u32 xb = b * 8 + pr;
                const __m256i vx =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[xb].qs));
                const f32 dl0 = d_all * f32(i32(sc16[g]) - 32);
                const f32 dl1 = d_all * f32(i32(sc16[g + 1]) - 32);
                const f32 cc = 4.0f * dx[xb] *
                               (dl0 * f32(sums16[b * 16 + g]) +
                                dl1 * f32(sums16[b * 16 + g + 1]));
                if (pr == 0) { a0 = dot32_2s(a0, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c0 += cc; }
                else if (pr == 1) { a1 = dot32_2s(a1, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c1 += cc; }
                else if (pr == 2) { a2 = dot32_2s(a2, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c2 += cc; }
                else if (pr == 3) { a3 = dot32_2s(a3, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c3 += cc; }
                else if (pr == 4) { a0 = dot32_2s(a0, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c0 += cc; }
                else if (pr == 5) { a1 = dot32_2s(a1, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c1 += cc; }
                else if (pr == 6) { a2 = dot32_2s(a2, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c2 += cc; }
                else { a3 = dot32_2s(a3, wv, vx, dl0 * dx[xb], dl1 * dx[xb]); c3 += cc; }
            }
        }
        y[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) -
               (c0 + c1 + c2 + c3);
    }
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
            a0 = madd_block(a0, load32_i8(row[b].qs), load32_i8(q[b].qs), half_fast(row[b].d) * half_fast(q[b].d));
            a1 = madd_block(a1, load32_i8(row[b + 1].qs), load32_i8(q[b + 1].qs), half_fast(row[b + 1].d) * half_fast(q[b + 1].d));
            a2 = madd_block(a2, load32_i8(row[b + 2].qs), load32_i8(q[b + 2].qs), half_fast(row[b + 2].d) * half_fast(q[b + 2].d));
            a3 = madd_block(a3, load32_i8(row[b + 3].qs), load32_i8(q[b + 3].qs), half_fast(row[b + 3].d) * half_fast(q[b + 3].d));
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        for (; b < nb; ++b)
            acc = madd_block(acc, load32_i8(row[b].qs), load32_i8(q[b].qs), half_fast(row[b].d) * half_fast(q[b].d));
        op.y[r] = hsum256(acc);
    }
}

MOKSHA_BOX void emit_fma_q8_0_batch(const TileOp& op, u32 t0, u32 tn) {
    const block_q8_0* W = static_cast<const block_q8_0*>(op.w);
    const u32 nb = op.cols / QK;
    const u32 ys = op.ystride ? op.ystride : op.rows;
    // Wide tile (5..8 tokens): one weight row per pass. Eight accumulators plus
    // four weight and four x vectors fill the 16 ymm registers; the two-row form
    // below would need sixteen accumulators, which is why the tile used to stop
    // at four and the scheduler walked every weight row again for the next four
    // tokens. That replay doubled the weight stream (issued 2x unique, sitting on
    // the 40 GB/s DRAM ceiling) for a measured 21 GB/s of useful read; this form
    // reads each row once.
    if (tn > 4) {
        for (u32 r = 0; r < op.rows; ++r) {
            const block_q8_0* row = W + static_cast<u64>(r) * nb;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
            __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            for (u32 b = 0; b < nb; ++b) {
                const f32 d = half_fast(row[b].d);
                const __m256 dv = _mm256_set1_ps(d);
                const __m256 w0 = _mm256_mul_ps(load8_i8_as_f32(row[b].qs + 0), dv);
                const __m256 w1 = _mm256_mul_ps(load8_i8_as_f32(row[b].qs + 8), dv);
                const __m256 w2 = _mm256_mul_ps(load8_i8_as_f32(row[b].qs + 16), dv);
                const __m256 w3 = _mm256_mul_ps(load8_i8_as_f32(row[b].qs + 24), dv);
                const u32 pf_b = (b + op.pf < nb) ? (b + op.pf) : (nb - 1);
                _mm_prefetch(reinterpret_cast<const char*>(row + pf_b), _MM_HINT_T0);
                const f32* xb = op.x + static_cast<u64>(b) * QK;
                const f32* xt = xb + static_cast<u64>(t0) * op.cols;
                {
                    const __m256 x0 = _mm256_loadu_ps(xt + 0), x1 = _mm256_loadu_ps(xt + 8);
                    const __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                    a0 = _mm256_fmadd_ps(w0, x0, a0);
                    a0 = _mm256_fmadd_ps(w1, x1, a0);
                    a0 = _mm256_fmadd_ps(w2, x2, a0);
                    a0 = _mm256_fmadd_ps(w3, x3, a0);
                }
                if (tn > 1) {
                    xt = xb + static_cast<u64>(t0 + 1) * op.cols;
                    const __m256 x0 = _mm256_loadu_ps(xt + 0), x1 = _mm256_loadu_ps(xt + 8);
                    const __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                    a1 = _mm256_fmadd_ps(w0, x0, a1);
                    a1 = _mm256_fmadd_ps(w1, x1, a1);
                    a1 = _mm256_fmadd_ps(w2, x2, a1);
                    a1 = _mm256_fmadd_ps(w3, x3, a1);
                }
                if (tn > 2) {
                    xt = xb + static_cast<u64>(t0 + 2) * op.cols;
                    const __m256 x0 = _mm256_loadu_ps(xt + 0), x1 = _mm256_loadu_ps(xt + 8);
                    const __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                    a2 = _mm256_fmadd_ps(w0, x0, a2);
                    a2 = _mm256_fmadd_ps(w1, x1, a2);
                    a2 = _mm256_fmadd_ps(w2, x2, a2);
                    a2 = _mm256_fmadd_ps(w3, x3, a2);
                }
                if (tn > 3) {
                    xt = xb + static_cast<u64>(t0 + 3) * op.cols;
                    const __m256 x0 = _mm256_loadu_ps(xt + 0), x1 = _mm256_loadu_ps(xt + 8);
                    const __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                    a3 = _mm256_fmadd_ps(w0, x0, a3);
                    a3 = _mm256_fmadd_ps(w1, x1, a3);
                    a3 = _mm256_fmadd_ps(w2, x2, a3);
                    a3 = _mm256_fmadd_ps(w3, x3, a3);
                }
                if (tn > 4) {
                    xt = xb + static_cast<u64>(t0 + 4) * op.cols;
                    const __m256 x0 = _mm256_loadu_ps(xt + 0), x1 = _mm256_loadu_ps(xt + 8);
                    const __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                    a4 = _mm256_fmadd_ps(w0, x0, a4);
                    a4 = _mm256_fmadd_ps(w1, x1, a4);
                    a4 = _mm256_fmadd_ps(w2, x2, a4);
                    a4 = _mm256_fmadd_ps(w3, x3, a4);
                }
                if (tn > 5) {
                    xt = xb + static_cast<u64>(t0 + 5) * op.cols;
                    const __m256 x0 = _mm256_loadu_ps(xt + 0), x1 = _mm256_loadu_ps(xt + 8);
                    const __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                    a5 = _mm256_fmadd_ps(w0, x0, a5);
                    a5 = _mm256_fmadd_ps(w1, x1, a5);
                    a5 = _mm256_fmadd_ps(w2, x2, a5);
                    a5 = _mm256_fmadd_ps(w3, x3, a5);
                }
                if (tn > 6) {
                    xt = xb + static_cast<u64>(t0 + 6) * op.cols;
                    const __m256 x0 = _mm256_loadu_ps(xt + 0), x1 = _mm256_loadu_ps(xt + 8);
                    const __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                    a6 = _mm256_fmadd_ps(w0, x0, a6);
                    a6 = _mm256_fmadd_ps(w1, x1, a6);
                    a6 = _mm256_fmadd_ps(w2, x2, a6);
                    a6 = _mm256_fmadd_ps(w3, x3, a6);
                }
                if (tn > 7) {
                    xt = xb + static_cast<u64>(t0 + 7) * op.cols;
                    const __m256 x0 = _mm256_loadu_ps(xt + 0), x1 = _mm256_loadu_ps(xt + 8);
                    const __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                    a7 = _mm256_fmadd_ps(w0, x0, a7);
                    a7 = _mm256_fmadd_ps(w1, x1, a7);
                    a7 = _mm256_fmadd_ps(w2, x2, a7);
                    a7 = _mm256_fmadd_ps(w3, x3, a7);
                }
            }
            const u32 orow = op.row0 + r;
            op.y[static_cast<u64>(t0 + 0) * ys + orow] = hsum256(a0);
            if (tn > 1) op.y[static_cast<u64>(t0 + 1) * ys + orow] = hsum256(a1);
            if (tn > 2) op.y[static_cast<u64>(t0 + 2) * ys + orow] = hsum256(a2);
            if (tn > 3) op.y[static_cast<u64>(t0 + 3) * ys + orow] = hsum256(a3);
            if (tn > 4) op.y[static_cast<u64>(t0 + 4) * ys + orow] = hsum256(a4);
            if (tn > 5) op.y[static_cast<u64>(t0 + 5) * ys + orow] = hsum256(a5);
            if (tn > 6) op.y[static_cast<u64>(t0 + 6) * ys + orow] = hsum256(a6);
            if (tn > 7) op.y[static_cast<u64>(t0 + 7) * ys + orow] = hsum256(a7);
        }
        return;
    }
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
            const f32 dA = half_fast(rowA[b].d), dB = half_fast(rowB[b].d);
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
            const f32 d = half_fast(row[b].d);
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

// Q4_K batched GEMM: dequantize each 256-elem block ONCE into 8 float vectors,
// then FMA across the nt-row token tile. Output token-major [t*rows + r] so the
// threaded scheduler can split rows. Float dequant (prefill batch;
// decode GEMV uses the integer-dot gemv_q4_K_q instead).
MOKSHA_BOX void emit_deq_q4_K_batch(const TileOp& op, u32 t0, u32 tn) {
    const block_q4_K* W = static_cast<const block_q4_K*>(op.w);
    const u32 nb = op.cols / QK_K;
    const u32 ys = op.ystride ? op.ystride : op.rows;
    __m256 accv[kTileT];
    for (u32 r = 0; r < op.rows; ++r) {
        const block_q4_K* row = W + static_cast<u64>(r) * nb;
        for (u32 k = 0; k < tn; ++k) accv[k] = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_fast(row[b].d);
            const f32 dmin = half_fast(row[b].dmin);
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
        {TensorType::Q8_0, Lowering::FMA_Q8_0_BATCH, emit_fma_q8_0_batch},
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
    // The emitter has an 8-token form (one weight row per pass) and a 4-token
    // form (two rows, with x reused across them). A 4-token tile re-walks every
    // weight row once per tile, which is why an nt=8 block used to issue twice
    // the bytes it read; the 8-token form instead re-loads x per row, which
    // costs more once the token block outgrows L1 (wide prefill). So: 8 tokens
    // for a single block width (the drafter's nt = block_size), 4 for batches
    // wider than that.
    const CostModel& c = cost(); op.tile = (n_tokens <= kTileT) ? kTileT : 4; op.pf = c.pf;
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
    if (cols % QK != 0) { matvec_scalar(TensorType::Q4_0, w, x, y, rows, cols); return; }
    QScratch& s = qscratch();
    s.xq.resize(cols / QK);
    s.sums.resize(cols / 16);
    quantize_q8_0_sums_impl(x, s.xq.data(), s.sums.data(), cols);
    gemv_q4_0_q(w, s.xq.data(), s.sums.data(), y, rows, cols);
}

// Pre-quantized kernels live with the other Lowering::MADD_Q8_0 emitters.
void gemv_iq2_s_q(const void* w, const block_q8_0* xq, const i32* sums16, f32* y,
                  u32 rows, u32 cols);
void gemv_q2_0_q(const void* w, const block_q8_0* xq, const i32* sums16, f32* y,
                 u32 rows, u32 cols);

MOKSHA_BOX void gemv_iq2_s(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK_K != 0) { matvec_scalar(TensorType::IQ2_S, w, x, y, rows, cols); return; }
    QScratch& s = qscratch();
    s.xq.resize(cols / QK);
    s.sums.resize(cols / 16);
    quantize_q8_0_sums_impl(x, s.xq.data(), s.sums.data(), cols);
    gemv_iq2_s_q(w, s.xq.data(), s.sums.data(), y, rows, cols);
}

MOKSHA_BOX void gemv_q2_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK2_0 != 0) { matvec_scalar(TensorType::Q2_0, w, x, y, rows, cols); return; }
    QScratch& s = qscratch();
    s.xq.resize(cols / QK);
    s.sums.resize(cols / 16);
    quantize_q8_0_sums_impl(x, s.xq.data(), s.sums.data(), cols);
    gemv_q2_0_q(w, s.xq.data(), s.sums.data(), y, rows, cols);
}

MOKSHA_BOX void gemv_q4_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK_K != 0) { matvec_scalar(TensorType::Q4_K, w, x, y, rows, cols); return; }
    QScratch& s = qscratch();
    s.xq.resize(cols / QK);
    s.sums.resize(cols / 16);
    quantize_q8_0_sums_impl(x, s.xq.data(), s.sums.data(), cols);
    gemv_q4_K_q(w, s.xq.data(), s.sums.data(), y, rows, cols);
}

MOKSHA_BOX void gemv_q4_1(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK != 0) { matvec_scalar(TensorType::Q4_1, w, x, y, rows, cols); return; }
    QScratch& s = qscratch();
    s.xq.resize(cols / QK);
    s.sums.resize(cols / 16);
    quantize_q8_0_sums_impl(x, s.xq.data(), s.sums.data(), cols);
    gemv_q4_1_q(w, s.xq.data(), s.sums.data(), y, rows, cols);
}

MOKSHA_BOX void gemv_q5_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK != 0) { matvec_scalar(TensorType::Q5_0, w, x, y, rows, cols); return; }
    QScratch& s = qscratch();
    s.xq.resize(cols / QK);
    s.sums.resize(cols / 16);
    quantize_q8_0_sums_impl(x, s.xq.data(), s.sums.data(), cols);
    gemv_q5_0_q(w, s.xq.data(), s.sums.data(), y, rows, cols);
}

MOKSHA_BOX void gemv_q5_1(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK != 0) { matvec_scalar(TensorType::Q5_1, w, x, y, rows, cols); return; }
    QScratch& s = qscratch();
    s.xq.resize(cols / QK);
    s.sums.resize(cols / 16);
    quantize_q8_0_sums_impl(x, s.xq.data(), s.sums.data(), cols);
    gemv_q5_1_q(w, s.xq.data(), s.sums.data(), y, rows, cols);
}

MOKSHA_BOX void gemv_q5_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK_K != 0) { matvec_scalar(TensorType::Q5_K, w, x, y, rows, cols); return; }
    QScratch& s = qscratch();
    s.xq.resize(cols / QK);
    s.sums.resize(cols / 16);
    quantize_q8_0_sums_impl(x, s.xq.data(), s.sums.data(), cols);
    gemv_q5_K_q(w, s.xq.data(), s.sums.data(), y, rows, cols);
}

MOKSHA_BOX void gemv_q6_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK_K != 0) { matvec_scalar(TensorType::Q6_K, w, x, y, rows, cols); return; }
    QScratch& s = qscratch();
    s.xq.resize(cols / QK);
    s.sums.resize(cols / 16);
    quantize_q8_0_sums_impl(x, s.xq.data(), s.sums.data(), cols);
    gemv_q6_K_q(w, s.xq.data(), s.sums.data(), y, rows, cols);
}

MOKSHA_BOX void gemv_q2_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK_K != 0) { matvec_scalar(TensorType::Q2_K, w, x, y, rows, cols); return; }
    QScratch& s = qscratch();
    s.xq.resize(cols / QK);
    s.sums.resize(cols / 16);
    quantize_q8_0_sums_impl(x, s.xq.data(), s.sums.data(), cols);
    gemv_q2_K_q(w, s.xq.data(), s.sums.data(), y, rows, cols);
}

MOKSHA_BOX void gemv_q3_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK_K != 0) { matvec_scalar(TensorType::Q3_K, w, x, y, rows, cols); return; }
    QScratch& s = qscratch();
    s.xq.resize(cols / QK);
    s.sums.resize(cols / 16);
    quantize_q8_0_sums_impl(x, s.xq.data(), s.sums.data(), cols);
    gemv_q3_K_q(w, s.xq.data(), s.sums.data(), y, rows, cols);
}

MOKSHA_BOX void quantize_q8_0_sums(const f32* x, block_q8_0* out, i32* sums16, u32 n) {
    quantize_q8_0_sums_impl(x, out, sums16, n);
}

// IQ2_S / Q2_0 integer GEMV. Both were scalar until this lowering; in
// inkling2_loop they are the bulk of the routed-expert bytes (IQ2_S gate/up and
// Q2_0 down), and they measure 0.098 / 0.48 GB/s through the reference path
// against 2.2 / 2.7 through the f32 vector kernel. Same shape as q4_0/q2_K:
// the activation is quantized once per GEMV, the codes stay unsigned and feed
// vpmaddubsw, and the scale lands on one FMA per 16 elements.
MOKSHA_BOX inline __m128i sign_ctrl(u8 signs, __m128i masks) {
    const __m128i bits = _mm_and_si128(_mm_set1_epi8(static_cast<char>(signs)), masks);
    const __m128i clear = _mm_cmpeq_epi8(bits, _mm_setzero_si128());
    return _mm_or_si128(_mm_and_si128(clear, _mm_set1_epi8(1)),
                        _mm_andnot_si128(clear, _mm_set1_epi8(-1)));
}

MOKSHA_BOX void gemv_iq2_s_q(const void* w, const block_q8_0* xq, const i32* sums16,
                             f32* y, u32 rows, u32 cols) {
    const block_iq2_s* W = static_cast<const block_iq2_s*>(w);
    const u32 nb = cols / QK_K;
    hoist_dx(xq, sums16, cols / QK);
    const f32* dx = qscratch().dx.data();
    const __m128i masks = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iqt::kmask_iq2xs));
    for (u32 r = 0; r < rows; ++r) {
        const block_iq2_s* row = W + static_cast<u64>(r) * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_fast(row[b].d);
            const u8* qs = row[b].qs;
            const u8* signs = qs + QK_K / 8;
            const u32 qb = b * (QK_K / QK);
            for (u32 ib = 0; ib < QK_K / 32; ++ib) {
                const f32 s_ab = dx[qb + ib];
                // 16-element weight scales: two nibbles, applied as the FMA
                // scale vector so the inner loop never touches a scalar again.
                const __m256 sv = _mm256_set_m128(
                    _mm_set1_ps(d * (0.5f + f32(row[b].scales[ib] >> 4)) * 0.25f * s_ab),
                    _mm_set1_ps(d * (0.5f + f32(row[b].scales[ib] & 0x0F)) * 0.25f * s_ab));
                const u8* aq = reinterpret_cast<const u8*>(xq[qb + ib].qs);
                const u32 ghi = u32(row[b].qh[ib]) << 8;
                // One 256-bit madd per 32 elements: two grid lookups per 16-lane
                // half, signs on the activation so the grids stay unsigned, and
                // the two 16-element weight scales as the FMA scale vector.
                const __m128i g0 =
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iqt::iq2s_grid + (u32(qs[0]) | (ghi & 0x300))));
                const __m128i g1 =
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iqt::iq2s_grid + (u32(qs[1]) | ((ghi >> 2) & 0x300))));
                const __m128i g2 =
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iqt::iq2s_grid + (u32(qs[2]) | ((ghi >> 4) & 0x300))));
                const __m128i g3 =
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iqt::iq2s_grid + (u32(qs[3]) | ((ghi >> 6) & 0x300))));
                const __m256i w32 = _mm256_set_m128i(_mm_unpacklo_epi64(g2, g3),
                                                     _mm_unpacklo_epi64(g0, g1));
                const __m256i ctrl = _mm256_set_m128i(
                    _mm_unpacklo_epi64(sign_ctrl(signs[2], masks), sign_ctrl(signs[3], masks)),
                    _mm_unpacklo_epi64(sign_ctrl(signs[0], masks), sign_ctrl(signs[1], masks)));
                const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq));
                const __m256i p = _mm256_maddubs_epi16(w32, _mm256_sign_epi8(q32, ctrl));
                const __m256i di = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
                // Two accumulators: the FMA chain alone is 4 cycles per 32
                // elements, which a single accumulator cannot hide.
                if (ib & 1)
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(di), sv, acc1);
                else
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(di), sv, acc0);
                qs += 4;
                signs += 4;
            }
        }
        y[r] = hsum256(_mm256_add_ps(acc0, acc1));
    }
}

MOKSHA_BOX void gemv_q2_0_q(const void* w, const block_q8_0* xq, const i32* sums16,
                            f32* y, u32 rows, u32 cols) {
    const block_q2_0* W = static_cast<const block_q2_0*>(w);
    const u32 nb = cols / QK2_0;
    hoist_dx(xq, sums16, cols / QK);
    const f32* dx = qscratch().dx.data();
    const __m128i two = _mm_set1_epi8(3);
    for (u32 r = 0; r < rows; ++r) {
        const block_q2_0* row = W + static_cast<u64>(r) * nb;
        __m128 acc = _mm_setzero_ps();
        f32 corr = 0.0f;
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_fast(row[b].d);
            // (code - 1) * d: the codes stay unsigned for maddubs and the -1 is
            // taken out of the sum via the activation's own block sum.
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            const __m128i t0 = _mm_and_si128(q, two);
            const __m128i t1 = _mm_and_si128(_mm_srli_epi16(q, 2), two);
            const __m128i t2 = _mm_and_si128(_mm_srli_epi16(q, 4), two);
            const __m128i t3 = _mm_and_si128(_mm_srli_epi16(q, 6), two);
            const __m128i lo01 = _mm_unpacklo_epi8(t0, t1), hi01 = _mm_unpackhi_epi8(t0, t1);
            const __m128i lo23 = _mm_unpacklo_epi8(t2, t3), hi23 = _mm_unpackhi_epi8(t2, t3);
            const __m128i parts[4] = {_mm_unpacklo_epi16(lo01, lo23),
                                      _mm_unpackhi_epi16(lo01, lo23),
                                      _mm_unpacklo_epi16(hi01, hi23),
                                      _mm_unpackhi_epi16(hi01, hi23)};
            const u32 qb = b * 2;  // 64 weight elems = two 32-elem activation blocks
            const f32 s0 = d * dx[qb], s1 = d * dx[qb + 1];
            for (u32 k = 0; k < 4; ++k) {
                const u32 ab = qb + (k >> 1);
                const f32 s = (k < 2) ? s0 : s1;
                const __m128i aq = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    reinterpret_cast<const u8*>(xq[ab].qs) + (k & 1) * 16));
                acc = dot16(acc, parts[k], aq, s);
                corr += s * f32(sums16[2 * ab + (k & 1)]);
            }
        }
        const __m128 s = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
        y[r] = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1))) - corr;
    }
}

MOKSHA_BOX void gemv_q4_K_q_nt(const void* w, const block_q8_0* const* xq, const i32* const* sums16,
                               f32* const* y, u32 rows, u32 cols, u32 nt) {
    gemv_q4_K_q_nt_impl(w, xq, sums16, y, rows, cols, nt);
}

MOKSHA_BOX void gemv_q6_K_q_nt(const void* w, const block_q8_0* const* xq, const i32* const* sums16,
                               f32* const* y, u32 rows, u32 cols, u32 nt) {
    gemv_q6_K_q_nt_impl(w, xq, sums16, y, rows, cols, nt);
}

MOKSHA_BOX bool supports_q(TensorType t) {
    switch (t) {
        case TensorType::IQ2_S:
        case TensorType::Q2_0:
        case TensorType::Q4_0:
        case TensorType::Q4_1:
        case TensorType::Q5_0:
        case TensorType::Q5_1:
        case TensorType::Q4_K:
        case TensorType::Q5_K:
        case TensorType::Q6_K:
        case TensorType::Q2_K:
        case TensorType::Q3_K:
            return true;
        default:
            return false;
    }
}

MOKSHA_BOX bool gemv_q(TensorType t, const void* w, const block_q8_0* xq,
                       const i32* sums16, f32* y, u32 rows, u32 cols) {
    switch (t) {
        case TensorType::IQ2_S:
            if (cols % QK_K != 0) return false;
            gemv_iq2_s_q(w, xq, sums16, y, rows, cols);
            return true;
        case TensorType::Q2_0:
            if (cols % QK2_0 != 0) return false;
            gemv_q2_0_q(w, xq, sums16, y, rows, cols);
            return true;
        case TensorType::Q4_0:
            if (cols % QK != 0) return false;
            gemv_q4_0_q(w, xq, sums16, y, rows, cols);
            return true;
        case TensorType::Q4_1:
            if (cols % QK != 0) return false;
            gemv_q4_1_q(w, xq, sums16, y, rows, cols);
            return true;
        case TensorType::Q5_0:
            if (cols % QK != 0) return false;
            gemv_q5_0_q(w, xq, sums16, y, rows, cols);
            return true;
        case TensorType::Q5_1:
            if (cols % QK != 0) return false;
            gemv_q5_1_q(w, xq, sums16, y, rows, cols);
            return true;
        case TensorType::Q4_K:
            if (cols % QK_K != 0) return false;
            gemv_q4_K_q(w, xq, sums16, y, rows, cols);
            return true;
        case TensorType::Q5_K:
            if (cols % QK_K != 0) return false;
            gemv_q5_K_q(w, xq, sums16, y, rows, cols);
            return true;
        case TensorType::Q6_K:
            if (cols % QK_K != 0) return false;
            gemv_q6_K_q(w, xq, sums16, y, rows, cols);
            return true;
        case TensorType::Q2_K:
            if (cols % QK_K != 0) return false;
            gemv_q2_K_q(w, xq, sums16, y, rows, cols);
            return true;
        case TensorType::Q3_K:
            if (cols % QK_K != 0) return false;
            gemv_q3_K_q(w, xq, sums16, y, rows, cols);
            return true;
        default:
            return false;
    }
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

MOKSHA_BOX inline __m256 exp_neg8(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.33654f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.6931471805599453f), x);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtps_epi32(n), 23),
                                       _mm256_set1_epi32(127 << 23));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

MOKSHA_BOX void exp_neg_inplace(f32* x, u32 n) {
    if (scalar_math()) {
        for (u32 i = 0; i < n; ++i) x[i] = std::exp(x[i]);
        return;
    }
    u32 i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, exp_neg8(_mm256_loadu_ps(x + i)));
    for (; i < n; ++i) x[i] = std::exp(x[i]);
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
    const __m256 vmx = _mm256_set1_ps(mx);
    for (i = 0; i + 8 <= n; i += 8)
        _mm256_storeu_ps(x + i, exp_neg8(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmx)));
    for (; i < n; ++i) x[i] = std::exp(x[i] - mx);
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

// SITU: (gate_beta*tanh(g/gate_beta) * sigmoid(g)) * (up_beta*tanh(u/up_beta)).
// Deliberately exact and deliberately not vectorised: an AVX2 exp lowering here
// (the swiglu style above) shifted logits enough to flip greedy tokens on 1 of 3
// prose prompts, which --spec's identity guarantee cannot absorb. The win comes
// from the caller splitting the loop across the pool instead, which is
// bit-identical because every element is computed by the same scalar formula.
MOKSHA_BOX void situ(f32* out, const f32* gate, const f32* up, u32 n, f32 scale, f32 gate_beta,
                     f32 up_beta) {
    for (u32 i = 0; i < n; ++i) {
        const f32 g = gate[i] * scale, u = up[i] * scale;
        out[i] = (gate_beta * std::tanh(g / gate_beta) / (1.0f + std::exp(-g))) *
                 (up_beta * std::tanh(u / up_beta));
    }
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