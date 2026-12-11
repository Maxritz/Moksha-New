// MOKSHA — x86-64 AVX2/FMA kernels.
//
// AVX2/FMA is the portable baseline. A separately target-attributed AVX-512F
// PTQ1_0 specialization is selected only when CPUID and OS ZMM-state checks pass;
// it uses no AVX-VNNI. Other formats remain on AVX2/Zen3 or scalar kernels.
// K-quant GEMV stays on the scalar oracle for now.
// MSVC defines _M_X64 and never __x86_64__, but these kernels must exist on
// that target too: dispatch.cpp calls them unconditionally from the library.
#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <array>
#include <cmath>
#include <vector>
#include <cstring>

#include "kernels/kernels.h"
#include "kernels/iq1s_grid.h"
#include "kernels/iq_tables.h"

// GCC/Clang get a per-function ISA attribute; cl.exe has no equivalent, so the
// build enables /arch:AVX2 for this translation unit instead (CMakeLists.txt).
#if defined(_MSC_VER)
#define MOKSHA_AVX2
#else
#define MOKSHA_AVX2 __attribute__((target("avx2,fma,f16c")))
#endif

namespace moksha::kern::avx2 {
namespace {

MOKSHA_AVX2 inline f32 hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

MOKSHA_AVX2 inline __m256 load8_i8_as_f32(const i8* p) {
    __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
}

// Dequantize 8 Q2_K 2-bit values from 8 packed bytes at bit `shift`: f = v*dl - ml.
MOKSHA_AVX2 inline __m256 q2_8(const u8* q, int shift, __m256 dl, __m256 ml) {
    __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q));
    __m128i v = _mm_and_si128(_mm_srli_epi16(raw, shift), _mm_set1_epi8(0x03));
    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
    return _mm256_sub_ps(_mm256_mul_ps(vf, dl), ml);
}

}  // namespace

MOKSHA_AVX2 void gemv_f32(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const f32* W = static_cast<const f32*>(w);
    for (u32 r = 0; r < rows; ++r) {
        const f32* row = W + static_cast<u64>(r) * cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        u32 j = 0;
        for (; j + 32 <= cols; j += 32) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(x + j), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + j + 8), _mm256_loadu_ps(x + j + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(row + j + 16), _mm256_loadu_ps(x + j + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(row + j + 24), _mm256_loadu_ps(x + j + 24), a3);
        }
        for (; j + 8 <= cols; j += 8) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(x + j), a0);
        }
        f32 acc = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        for (; j < cols; ++j) acc += row[j] * x[j];
        y[r] = acc;
    }
}

MOKSHA_AVX2 void gemv_f16(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const u16* W = static_cast<const u16*>(w);
    for (u32 r = 0; r < rows; ++r) {
        const u16* row = W + static_cast<u64>(r) * cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        u32 j = 0;
        for (; j + 16 <= cols; j += 16) {
            const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j));
            const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j + 8));
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(h0), _mm256_loadu_ps(x + j), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(h1), _mm256_loadu_ps(x + j + 8), a1);
        }
        f32 acc = hsum256(_mm256_add_ps(a0, a1));
        for (; j < cols; ++j) acc += half_to_float(row[j]) * x[j];
        y[r] = acc;
    }
}

MOKSHA_AVX2 void gemv_bf16(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const u16* W = static_cast<const u16*>(w);
    for (u32 r = 0; r < rows; ++r) {
        const u16* row = W + static_cast<u64>(r) * cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        u32 j = 0;
        for (; j + 16 <= cols; j += 16) {
            // bf16 -> f32 is exact: widen to 32 bits and shift into the exponent.
            const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j));
            const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j + 8));
            const __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16));
            const __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h1), 16));
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + j), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + j + 8), a1);
        }
        f32 acc = hsum256(_mm256_add_ps(a0, a1));
        for (; j < cols; ++j) acc += bf16_to_float(row[j]) * x[j];
        y[r] = acc;
    }
}

MOKSHA_AVX2 void gemv_q8_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q8_0* W = static_cast<const block_q8_0*>(w);
    const u32 nb = cols / QK;
    for (u32 r = 0; r < rows; ++r) {
        const block_q8_0* row = W + static_cast<u64>(r) * nb;
        // Four independent accumulators (one per 8-lane group): a single chain
        // serialises on FMA latency 4 and caps throughput at ~1/4 of peak.
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const __m256 dv = _mm256_set1_ps(d);
            const f32* xb = x + static_cast<u64>(b) * QK;
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(load8_i8_as_f32(row[b].qs + 0), dv),
                                 _mm256_loadu_ps(xb + 0), a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(load8_i8_as_f32(row[b].qs + 8), dv),
                                 _mm256_loadu_ps(xb + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_mul_ps(load8_i8_as_f32(row[b].qs + 16), dv),
                                 _mm256_loadu_ps(xb + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_mul_ps(load8_i8_as_f32(row[b].qs + 24), dv),
                                 _mm256_loadu_ps(xb + 24), a3);
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        y[r] = hsum256(acc);
    }
}

MOKSHA_AVX2 void gemv_q4_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q4_0* W = static_cast<const block_q4_0*>(w);
    const u32 nb = cols / QK;
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (u32 r = 0; r < rows; ++r) {
        const block_q4_0* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const __m256 dv = _mm256_set1_ps(d);
            const __m256 offset = _mm256_set1_ps(8.0f * d);
            const f32* xb = x + static_cast<u64>(b) * QK;
            for (u32 g = 0; g < 2; ++g) {
                const __m128i raw =
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row[b].qs + g * 8));
                const __m128i lo = _mm_and_si128(raw, mask);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
                const __m256 lof = _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), dv), offset);
                const __m256 hif = _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), dv), offset);
                acc = _mm256_fmadd_ps(lof, _mm256_loadu_ps(xb + g * 8), acc);
                acc = _mm256_fmadd_ps(hif, _mm256_loadu_ps(xb + 16 + g * 8), acc);
            }
        }
        y[r] = hsum256(acc);
    }
}

// Q4_K GEMV. Matches ref_scalar's dequant exactly: 4 chunks of 64 elements;
// per chunk two 32-wide sub-blocks (lo nibbles scaled by d1-dmin*m1, hi nibbles
// by d2-dmin*m2), scales from the packed 6-bit q4k_scale_min layout.
MOKSHA_AVX2 void gemv_q4_1(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q4_1* W = static_cast<const block_q4_1*>(w);
    const u32 nb = cols / QK;
    for (u32 r = 0; r < rows; ++r) {
        const block_q4_1* row = W + static_cast<u64>(r) * nb;
        f32 acc = 0.0f;
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const f32 m = half_to_float(row[b].m);
            const f32* xb = x + static_cast<u64>(b) * QK;
            for (u32 j = 0; j < QK / 2; ++j) {
                const u8 q = row[b].qs[j];
                acc += (f32(q & 0x0F) * d + m) * xb[j];
                acc += (f32(q >> 4) * d + m) * xb[j + QK / 2];
            }
        }
        y[r] = acc;
    }
}

MOKSHA_AVX2 void gemv_q4_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q4_K* W = static_cast<const block_q4_K*>(w);
    const u32 nb = cols / QK_K;
    f32 tmp[QK_K];
    for (u32 r = 0; r < rows; ++r) {
        const block_q4_K* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const f32 dmin = half_to_float(row[b].dmin);
            const u8* q0 = row[b].qs;
            u32 is = 0;
            for (u32 blk = 0; blk < QK_K; blk += 64) {
                u8 sc = 0, m = 0;
                q4k_scale_min(static_cast<int>(is), row[b].scales, &sc, &m);
                const f32 d1 = d * f32(sc), m1 = dmin * f32(m);
                q4k_scale_min(static_cast<int>(is + 1), row[b].scales, &sc, &m);
                const f32 d2 = d * f32(sc), m2 = dmin * f32(m);
                const u8* q = q0 + blk / 2;
                for (u32 l = 0; l < 32; ++l) tmp[blk + l] = d1 * f32(q[l] & 0x0F) - m1;
                for (u32 l = 0; l < 32; ++l) tmp[blk + 32 + l] = d2 * f32(q[l] >> 4) - m2;
                is += 2;
            }
            const f32* xb = x + static_cast<u64>(b) * QK_K;
            for (u32 i = 0; i < QK_K; i += 8)
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(tmp + i), _mm256_loadu_ps(xb + i), acc);
        }
        y[r] = hsum256(acc);
    }
}

// Q6_K GEMV. Dequant one 256-value block to a temp buffer (matching ref_scalar
// exactly) then accumulate an AVX2 dot product. The inner dequant is vectorised
// 8 values at a time (was a scalar 32-iteration loop); tmp[] is bit-identical
// to the scalar reference, so parity holds by construction.
MOKSHA_AVX2 void gemv_q6_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q6_K* W = static_cast<const block_q6_K*>(w);
    const u32 nb = cols / QK_K;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i m3 = _mm_set1_epi8(0x03);
    const __m256i sub32 = _mm256_set1_epi32(32);
    // Fused dequant+FMA: 4 accumulators, no tmp[] store/reload round-trip.
    for (u32 r = 0; r < rows; ++r) {
        const block_q6_K* row = W + static_cast<u64>(r) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const u8* ql0 = row[b].ql;
            const u8* qh0 = row[b].qh;
            const i8* sc0 = row[b].scales;
            const f32* xb = x + static_cast<u64>(b) * QK_K;
            for (u32 half = 0; half < 2; ++half) {
                const u8* ql = ql0 + half * 64;
                const u8* qh = qh0 + half * 32;
                const i8* sc = sc0 + half * 8;
                const f32* xh = xb + half * 128;
                for (u32 l = 0; l < 32; l += 8) {
                    const u32 is = l / 16;
                    const __m128i qlA = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + l));
                    const __m128i qlB = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + l + 32));
                    const __m128i qh8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh + l));
                    const __m128i loA = _mm_and_si128(qlA, m0f);
                    const __m128i loB = _mm_and_si128(qlB, m0f);
                    const __m128i hiA = _mm_and_si128(_mm_srli_epi16(qlA, 4), m0f);
                    const __m128i hiB = _mm_and_si128(_mm_srli_epi16(qlB, 4), m0f);
                    const __m128i q1 = _mm_or_si128(loA, _mm_slli_epi16(_mm_and_si128(qh8, m3), 4));
                    const __m128i q2 = _mm_or_si128(loB, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh8, 2), m3), 4));
                    const __m128i q3 = _mm_or_si128(hiA, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh8, 4), m3), 4));
                    const __m128i q4 = _mm_or_si128(hiB, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh8, 6), m3), 4));
                    const __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q1), sub32)), _mm256_set1_ps(d * f32(sc[is + 0])));
                    const __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q2), sub32)), _mm256_set1_ps(d * f32(sc[is + 2])));
                    const __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q3), sub32)), _mm256_set1_ps(d * f32(sc[is + 4])));
                    const __m256 f4 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q4), sub32)), _mm256_set1_ps(d * f32(sc[is + 6])));
                    a0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xh + l), a0);
                    a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xh + l + 32), a1);
                    a2 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xh + l + 64), a2);
                    a3 = _mm256_fmadd_ps(f4, _mm256_loadu_ps(xh + l + 96), a3);
                }
            }
        }
        y[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    }
}

// Q5_K GEMV. Like Q4_K but each 4-bit nibble gains a high bit from qh (bit 2*blk
// for the lo half, 2*blk+1 for the hi half); qh is reused across all 4 blocks.
MOKSHA_AVX2 void gemv_q5_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q5_K* W = static_cast<const block_q5_K*>(w);
    const u32 nb = cols / QK_K;
    f32 tmp[QK_K];
    for (u32 r = 0; r < rows; ++r) {
        const block_q5_K* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const f32 dmin = half_to_float(row[b].dmin);
            const u8* ql0 = row[b].qs;
            const u8* qh = row[b].qh;
            u32 is = 0;
            u8 u1 = 1, u2 = 2;
            for (u32 blk = 0; blk < QK_K; blk += 64) {
                u8 sc = 0, m = 0;
                q4k_scale_min(static_cast<int>(is), row[b].scales, &sc, &m);
                const f32 d1 = d * f32(sc), m1 = dmin * f32(m);
                q4k_scale_min(static_cast<int>(is + 1), row[b].scales, &sc, &m);
                const f32 d2 = d * f32(sc), m2 = dmin * f32(m);
                const u8* ql = ql0 + blk / 2;
                for (u32 l = 0; l < 32; ++l) {
                    const u32 hi = (qh[l] & u1) ? 16u : 0u;
                    tmp[blk + l] = d1 * f32(u32(ql[l] & 0x0F) + hi) - m1;
                }
                for (u32 l = 0; l < 32; ++l) {
                    const u32 hi = (qh[l] & u2) ? 16u : 0u;
                    tmp[blk + 32 + l] = d2 * f32(u32(ql[l] >> 4) + hi) - m2;
                }
                is += 2;
                u1 = static_cast<u8>(u1 << 2);
                u2 = static_cast<u8>(u2 << 2);
            }
            const f32* xb = x + static_cast<u64>(b) * QK_K;
            for (u32 i = 0; i < QK_K; i += 8)
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(tmp + i), _mm256_loadu_ps(xb + i), acc);
        }
        y[r] = hsum256(acc);
    }
}

// IQ4_NL GEMV: 16 nibbles -> non-linear 16-entry codebook via vpshufb, * d.
// IQ4_NL-style 16-nibble LUT decode of 16 packed bytes * scale -> two __m256 (lo/hi halves).
// (shared by iq4_nl / iq4_xs / mxfp4 inner loops)

MOKSHA_AVX2 void gemv_iq4_nl(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_iq4_nl* W = static_cast<const block_iq4_nl*>(w);
    const u32 nb = cols / QK;
    const __m128i lut = _mm_setr_epi8(
        kIq4NlValues[0], kIq4NlValues[1], kIq4NlValues[2], kIq4NlValues[3],
        kIq4NlValues[4], kIq4NlValues[5], kIq4NlValues[6], kIq4NlValues[7],
        kIq4NlValues[8], kIq4NlValues[9], kIq4NlValues[10], kIq4NlValues[11],
        kIq4NlValues[12], kIq4NlValues[13], kIq4NlValues[14], kIq4NlValues[15]);
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (u32 r = 0; r < rows; ++r) {
        const block_iq4_nl* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const __m256 dv = _mm256_set1_ps(half_to_float(row[b].d));
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            __m128i lo = _mm_and_si128(raw, mask);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
            __m128i lv = _mm_shuffle_epi8(lut, lo);   // 16 codebook values, elems 0..15
            __m128i hv = _mm_shuffle_epi8(lut, hi);   // elems 16..31
            const f32* xb = x + static_cast<u64>(b) * QK;
            __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lv)), dv);
            __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lv, 8))), dv);
            acc = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xb + 0), acc);
            acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), acc);
            __m256 g0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hv)), dv);
            __m256 g1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hv, 8))), dv);
            acc = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xb + 16), acc);
            acc = _mm256_fmadd_ps(g1, _mm256_loadu_ps(xb + 24), acc);
        }
        y[r] = hsum256(acc);
    }
}

// Q2_K GEMV. 2 x 128-blocks; per block 4 j-groups of 32 (two 16-wide halves),
// each with a packed 4-bit scale/min byte and a 2-bit shift (0,2,4,6).
MOKSHA_AVX2 void gemv_q2_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q2_K* W = static_cast<const block_q2_K*>(w);
    const u32 nb = cols / QK_K;
    f32 tmp[QK_K];
    for (u32 r = 0; r < rows; ++r) {
        const block_q2_K* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const f32 mn = half_to_float(row[b].dmin);
            const u8* q0 = row[b].qs;
            u32 is = 0;
            for (u32 blk = 0; blk < QK_K; blk += 128) {
                u32 shift = 0;
                const u8* q = q0 + blk / 4;
                for (u32 j = 0; j < 4; ++j) {
                    u8 sc = row[b].scales[is++];
                    const f32 dl = d * f32(sc & 0x0F), ml = mn * f32(sc >> 4);
                    for (u32 l = 0; l < 16; ++l)
                        tmp[blk + j * 32 + l] = dl * f32((q[l] >> shift) & 3) - ml;
                    sc = row[b].scales[is++];
                    const f32 dl2 = d * f32(sc & 0x0F), ml2 = mn * f32(sc >> 4);
                    for (u32 l = 0; l < 16; ++l)
                        tmp[blk + j * 32 + 16 + l] = dl2 * f32((q[l + 16] >> shift) & 3) - ml2;
                    shift += 2;
                }
            }
            const f32* xb = x + static_cast<u64>(b) * QK_K;
            for (u32 i = 0; i < QK_K; i += 8)
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(tmp + i), _mm256_loadu_ps(xb + i), acc);
        }
        y[r] = hsum256(acc);
    }
}

// MXFP4 GEMV: E8M0 scale (2^(e-127)) + E2M1 LUT.
// Four independent accumulators break the FMA dependency chain (latency 4);
// a single accumulator caps throughput at ~1 FMA / 4 cycles.
MOKSHA_AVX2 void gemv_mxfp4(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    static f32 scale_lut[256];
    static const bool lut_init = [] {
        // kFp4Values is the E2M1 table scaled 2x, so the E8M0 scale is halved.
        for (int e = 0; e < 256; ++e) scale_lut[e] = std::ldexp(1.0f, e - 128);
        return true;
    }();
    (void)lut_init;
    const block_mxfp4* W = static_cast<const block_mxfp4*>(w);
    const u32 nb = cols / QK;
    const __m128i lut = _mm_setr_epi8(
        kFp4Values[0], kFp4Values[1], kFp4Values[2], kFp4Values[3],
        kFp4Values[4], kFp4Values[5], kFp4Values[6], kFp4Values[7],
        kFp4Values[8], kFp4Values[9], kFp4Values[10], kFp4Values[11],
        kFp4Values[12], kFp4Values[13], kFp4Values[14], kFp4Values[15]);
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (u32 r = 0; r < rows; ++r) {
        const block_mxfp4* row = W + static_cast<u64>(r) * nb;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
#define MXF4_ONE(B, ACC)                                                       \
    do {                                                                       \
        const __m256 dv = _mm256_set1_ps(scale_lut[row[B].e]);                 \
        const __m128i raw =                                                    \
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[B].qs));      \
        const __m128i lo = _mm_and_si128(raw, mask);                           \
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);        \
        const __m128i lv = _mm_shuffle_epi8(lut, lo);                          \
        const __m128i hv = _mm_shuffle_epi8(lut, hi);                          \
        const f32* xb = x + static_cast<u64>(B) * QK;                          \
        const __m256 f0 =                                                      \
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lv)), dv);  \
        const __m256 f1 =                                                      \
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(              \
                                      _mm_srli_si128(lv, 8))),                 \
                          dv);                                                 \
        (ACC) = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xb + 0), (ACC));          \
        (ACC) = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), (ACC));          \
        const __m256 g0 =                                                      \
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hv)), dv);   \
        const __m256 g1 =                                                      \
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(              \
                                      _mm_srli_si128(hv, 8))),                 \
                          dv);                                                 \
        (ACC) = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xb + 16), (ACC));         \
        (ACC) = _mm256_fmadd_ps(g1, _mm256_loadu_ps(xb + 24), (ACC));         \
    } while (0)
        u32 b = 0;
        for (; b + 3 < nb; b += 4) {
            MXF4_ONE(b + 0, a0);
            MXF4_ONE(b + 1, a1);
            MXF4_ONE(b + 2, a2);
            MXF4_ONE(b + 3, a3);
        }
        for (; b < nb; ++b) MXF4_ONE(b, a0);
#undef MXF4_ONE
        __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        y[r] = hsum256(acc);
    }
}

// IQ4_XS GEMV: 8 sub-blocks of 32; 6-bit per-sub-block scale + iq4_nl LUT.
MOKSHA_AVX2 void gemv_iq4_xs(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_iq4_xs* W = static_cast<const block_iq4_xs*>(w);
    const u32 nb = cols / QK_K;
    const __m128i lut = _mm_setr_epi8(
        kIq4NlValues[0], kIq4NlValues[1], kIq4NlValues[2], kIq4NlValues[3],
        kIq4NlValues[4], kIq4NlValues[5], kIq4NlValues[6], kIq4NlValues[7],
        kIq4NlValues[8], kIq4NlValues[9], kIq4NlValues[10], kIq4NlValues[11],
        kIq4NlValues[12], kIq4NlValues[13], kIq4NlValues[14], kIq4NlValues[15]);
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (u32 r = 0; r < rows; ++r) {
        const block_iq4_xs* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const u8* q = row[b].qs;
            const f32* xb = x + static_cast<u64>(b) * QK_K;
            for (u32 ib = 0; ib < QK_K / 32; ++ib) {
                const u32 ls = ((row[b].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                               (((row[b].scales_h >> (2 * ib)) & 3) << 4);
                const __m256 dv = _mm256_set1_ps(d * f32(i32(ls) - 32));
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16 * ib));
                __m128i lo = _mm_and_si128(raw, mask);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
                __m128i lv = _mm_shuffle_epi8(lut, lo);
                __m128i hv = _mm_shuffle_epi8(lut, hi);
                const f32* xj = xb + ib * 32;
                __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lv)), dv);
                __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lv, 8))), dv);
                acc = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xj + 0), acc);
                acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xj + 8), acc);
                __m256 g0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hv)), dv);
                __m256 g1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hv, 8))), dv);
                acc = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xj + 16), acc);
                acc = _mm256_fmadd_ps(g1, _mm256_loadu_ps(xj + 24), acc);
            }
        }
        y[r] = hsum256(acc);
    }
}

// NVFP4 GEMV: 4 sub-blocks of 16; UE4M3 sub-scale + E2M1 LUT.
MOKSHA_AVX2 void gemv_nvfp4(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_nvfp4* W = static_cast<const block_nvfp4*>(w);
    const u32 nb = cols / QK_NVFP4;
    const __m128i lut = _mm_setr_epi8(
        kFp4Values[0], kFp4Values[1], kFp4Values[2], kFp4Values[3],
        kFp4Values[4], kFp4Values[5], kFp4Values[6], kFp4Values[7],
        kFp4Values[8], kFp4Values[9], kFp4Values[10], kFp4Values[11],
        kFp4Values[12], kFp4Values[13], kFp4Values[14], kFp4Values[15]);
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (u32 r = 0; r < rows; ++r) {
        const block_nvfp4* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32* xb = x + static_cast<u64>(b) * QK_NVFP4;
            for (u32 s = 0; s < 4; ++s) {
                const __m256 dv = _mm256_set1_ps(ue4m3_to_fp32(row[b].d[s]));
                __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row[b].qs + s * 8));
                __m128i lo = _mm_and_si128(raw, mask);          // elements s*16 + 0..7
                __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);  // elements s*16 + 8..15
                __m128i lv = _mm_shuffle_epi8(lut, lo);
                __m128i hv = _mm_shuffle_epi8(lut, hi);
                __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lv)), dv);
                __m256 g0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hv)), dv);
                acc = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xb + s * 16 + 0), acc);
                acc = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xb + s * 16 + 8), acc);
            }
        }
        y[r] = hsum256(acc);
    }
}

// ARD Track A: sparse NVFP4 GEMV. For each weight row, only the listed nonzero
// down-input entries contribute. With ~89% exact zeros (ReLU² FFN) this skips
// ~89% of the weight-block loads and FMAs. Scalar over the nonzero list (the
// list is small) — the win is fewer bytes, not SIMD width.
MOKSHA_AVX2 void gemv_nvfp4_sparse(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                                   const u32* nz_idx, const f32* nz_val, u32 nnz) {
    (void)x;
    const block_nvfp4* W = static_cast<const block_nvfp4*>(w);
    const u32 nb = cols / QK_NVFP4;
    for (u32 r = 0; r < rows; ++r) {
        const block_nvfp4* row = W + static_cast<u64>(r) * nb;
        // Four partial sums: a single scalar chain serialises on add latency.
        f32 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        u32 k = 0;
        for (; k + 4 <= nnz; k += 4) {
            const u32 i0 = nz_idx[k], i1 = nz_idx[k + 1], i2 = nz_idx[k + 2], i3 = nz_idx[k + 3];
            const u32 b0 = i0 >> 6, b1 = i1 >> 6, b2 = i2 >> 6, b3 = i3 >> 6;
            const u32 l0 = i0 & 63, l1 = i1 & 63, l2 = i2 & 63, l3 = i3 & 63;
            const u32 p0 = l0 & 15, p1 = l1 & 15, p2 = l2 & 15, p3 = l3 & 15;
            const u32 y0 = (l0 >> 4) * 8 + (p0 & 7), y1 = (l1 >> 4) * 8 + (p1 & 7);
            const u32 y2 = (l2 >> 4) * 8 + (p2 & 7), y3 = (l3 >> 4) * 8 + (p3 & 7);
            const u32 n0 = (p0 & 8) ? (row[b0].qs[y0] >> 4) : (row[b0].qs[y0] & 15);
            const u32 n1 = (p1 & 8) ? (row[b1].qs[y1] >> 4) : (row[b1].qs[y1] & 15);
            const u32 n2 = (p2 & 8) ? (row[b2].qs[y2] >> 4) : (row[b2].qs[y2] & 15);
            const u32 n3 = (p3 & 8) ? (row[b3].qs[y3] >> 4) : (row[b3].qs[y3] & 15);
            a0 += kFp4Values[n0] * ue4m3_to_fp32(row[b0].d[l0 >> 4]) * nz_val[k];
            a1 += kFp4Values[n1] * ue4m3_to_fp32(row[b1].d[l1 >> 4]) * nz_val[k + 1];
            a2 += kFp4Values[n2] * ue4m3_to_fp32(row[b2].d[l2 >> 4]) * nz_val[k + 2];
            a3 += kFp4Values[n3] * ue4m3_to_fp32(row[b3].d[l3 >> 4]) * nz_val[k + 3];
        }
        for (; k < nnz; ++k) {
            const u32 i = nz_idx[k];
            const u32 b = i >> 6, lane = i & 63, pos = lane & 15;
            const u32 byte = (lane >> 4) * 8 + (pos & 7);
            const u32 nib = (pos & 8) ? (row[b].qs[byte] >> 4) : (row[b].qs[byte] & 15);
            a0 += kFp4Values[nib] * ue4m3_to_fp32(row[b].d[lane >> 4]) * nz_val[k];
        }
        y[r] = (a0 + a1) + (a2 + a3);
    }
}

// Q1_0 GEMV: 128 sign bits -> ±d.
//
// Every weight of a block is the block scale with its sign flipped, so the
// eight weights of one sign byte are one XOR against a byte-indexed mask
// vector. The older loop rebuilt that vector from eight scalar bits per byte
// (eight shifts, eight stores, an i8 load, two converts and a multiply), which
// cost about six times the FMA it fed. Same values, same order, so the result
// is bit-identical; only the unpack is gone.
namespace {
struct Q1SignMasks {
    u32 v[256][8];
    Q1SignMasks() {
        for (u32 q = 0; q < 256; ++q)
            for (u32 k = 0; k < 8; ++k) v[q][k] = ((q >> k) & 1) ? 0x80000000u : 0u;
    }
};
const Q1SignMasks& q1_sign_masks() {
    static const Q1SignMasks m;
    return m;
}
MOKSHA_AVX2 inline __m256 q1_eight(const __m256 dv, const u8 q, const u32 (*mask)[8]) {
    return _mm256_xor_ps(
        dv, _mm256_castsi256_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mask[q]))));
}
}  // namespace

// Four rows per pass. One row is a chain of dependent FMAs (8 weights every
// four cycles), so a row at a time leaves the FMA ports idle and loads x once
// per row. Four rows share each x load and keep four chains in flight. Rows are
// independent, and each row still accumulates in block-then-byte order, so
// every output is bit-identical to the row-at-a-time version.
MOKSHA_AVX2 void gemv_q1_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q1_0* W = static_cast<const block_q1_0*>(w);
    const u32 nb = cols / QK1_0;
    const u32 (*mask)[8] = q1_sign_masks().v;
    u32 r = 0;
    for (; r + 4 <= rows; r += 4) {
        const block_q1_0* p0 = W + static_cast<u64>(r) * nb;
        const block_q1_0* p1 = p0 + nb;
        const block_q1_0* p2 = p1 + nb;
        const block_q1_0* p3 = p2 + nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const __m256 d0 = _mm256_set1_ps(half_to_float(p0[b].d));
            const __m256 d1 = _mm256_set1_ps(half_to_float(p1[b].d));
            const __m256 d2 = _mm256_set1_ps(half_to_float(p2[b].d));
            const __m256 d3 = _mm256_set1_ps(half_to_float(p3[b].d));
            const f32* xb = x + static_cast<u64>(b) * QK1_0;
            for (u32 j = 0; j < QK1_0 / 8; ++j) {
                const __m256 xv = _mm256_loadu_ps(xb + j * 8);
                a0 = _mm256_fmadd_ps(q1_eight(d0, p0[b].qs[j], mask), xv, a0);
                a1 = _mm256_fmadd_ps(q1_eight(d1, p1[b].qs[j], mask), xv, a1);
                a2 = _mm256_fmadd_ps(q1_eight(d2, p2[b].qs[j], mask), xv, a2);
                a3 = _mm256_fmadd_ps(q1_eight(d3, p3[b].qs[j], mask), xv, a3);
            }
        }
        y[r + 0] = hsum256(a0);
        y[r + 1] = hsum256(a1);
        y[r + 2] = hsum256(a2);
        y[r + 3] = hsum256(a3);
    }
    for (; r < rows; ++r) {
        const block_q1_0* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const __m256 dv = _mm256_set1_ps(half_to_float(row[b].d));
            const f32* xb = x + static_cast<u64>(b) * QK1_0;
            for (u32 j = 0; j < QK1_0 / 8; ++j) {
                const __m256 v = q1_eight(dv, row[b].qs[j], mask);
                acc = _mm256_fmadd_ps(v, _mm256_loadu_ps(xb + j * 8), acc);
            }
        }
        y[r] = hsum256(acc);
    }
}

// Q1_0 GEMM for prefill: four tokens per pass over a weight row. The row is
// 18 bytes per 128 columns, so it stays in L1; the pass then costs one mask
// load and four FMAs instead of four separate loads of the same bytes. Each
// token keeps its own accumulator and the same accumulation order as the GEMV,
// so every row it writes is bit-identical to that GEMV.
MOKSHA_AVX2 void gemm_q1_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                          u32 n_tokens, u32 row0, u32 y_rows) {
    const block_q1_0* W = static_cast<const block_q1_0*>(w);
    const u32 nb = cols / QK1_0;
    const u32 (*mask)[8] = q1_sign_masks().v;
    for (u32 r = 0; r < rows; ++r) {
        const block_q1_0* row = W + static_cast<u64>(r) * nb;
        for (u32 t0 = 0; t0 < n_tokens; t0 += 4) {
            const u32 tn = std::min<u32>(4, n_tokens - t0);
            __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                             _mm256_setzero_ps()};
            for (u32 b = 0; b < nb; ++b) {
                const __m256 dv = _mm256_set1_ps(half_to_float(row[b].d));
                const f32* xb = x + static_cast<u64>(t0) * cols + static_cast<u64>(b) * QK1_0;
                for (u32 j = 0; j < QK1_0 / 8; ++j) {
                    const __m256 v = q1_eight(dv, row[b].qs[j], mask);
                    const f32* xj = xb + j * 8;
                    for (u32 q = 0; q < tn; ++q)
                        acc[q] = _mm256_fmadd_ps(v, _mm256_loadu_ps(xj + static_cast<u64>(q) * cols),
                                                 acc[q]);
                }
            }
            for (u32 q = 0; q < tn; ++q)
                y[static_cast<u64>(t0 + q) * y_rows + row0 + r] = hsum256(acc[q]);
        }
    }
}

// Q4_0 GEMM: four tokens share one dequantised weight block, so the nibble
// unpack, the int-to-float convert and the block scale multiply are done once
// per four tokens instead of once per token. Same arithmetic as gemv_q4_0,
// same order of accumulation per token.
MOKSHA_AVX2 static inline i32 hsum256_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

namespace {
struct Q8Side {
    std::vector<i8> q;
    std::vector<f32> d;
    std::vector<i32> sx;
    std::vector<f32> prod;
};
thread_local Q8Side g_q8;
// Block-major side: d and sx are laid out [block][token], so the tile of token
// scales and sums loads as one run per weight block instead of one stride-nb
// hop per token. The stride form cost an L1 miss per token per block, which is
// what made the first int8 GEMM slower than the GEMV it replaced.
MOKSHA_AVX2 inline void quantize_side(const f32* x, i8* q, f32* d, i32* sx, u32 cols, u32 n_tokens) {
    const u32 nb = cols / QK;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i lo_i = _mm256_set1_epi32(-127);
    const __m256i hi_i = _mm256_set1_epi32(127);
    const __m256 vi127 = _mm256_set1_ps(127.0f);
    // One pass, vectorised: the scalar form (std::lround per value) cost about
    // 60 cycles a value and made the quantise bigger than the dot it feeds.
    for (u32 t = 0; t < n_tokens; ++t) {
        const f32* xt = x + static_cast<u64>(t) * cols;
        for (u32 b = 0; b < nb; ++b) {
            const f32* xb = xt + static_cast<u64>(b) * QK;
            __m256 v0 = _mm256_loadu_ps(xb);
            __m256 v1 = _mm256_loadu_ps(xb + 8);
            __m256 v2 = _mm256_loadu_ps(xb + 16);
            __m256 v3 = _mm256_loadu_ps(xb + 24);
            const __m256 a0 = _mm256_and_ps(v0, absmask);
            const __m256 a1 = _mm256_and_ps(v1, absmask);
            const __m256 a2 = _mm256_and_ps(v2, absmask);
            const __m256 a3 = _mm256_and_ps(v3, absmask);
            __m256 am = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
            __m128 m = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
            m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
            const f32 amax = _mm_cvtss_f32(m);
            // Same arithmetic as quantize_q8_0_sums_impl: 127/amax for the
            // multiply and an fp16-rounded block scale. The per-token GEMV reads
            // its scale back from an fp16 field, so the batched side must round
            // the same way or the two paths cannot agree bit for bit.
            const f32 sc = half_to_float(float_to_half(amax / 127.0f));
            const f32 inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            const __m256 vi = _mm256_set1_ps(inv);
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vi));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vi));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vi));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vi));
            i0 = _mm256_min_epi32(_mm256_max_epi32(i0, lo_i), hi_i);
            i1 = _mm256_min_epi32(_mm256_max_epi32(i1, lo_i), hi_i);
            i2 = _mm256_min_epi32(_mm256_max_epi32(i2, lo_i), hi_i);
            i3 = _mm256_min_epi32(_mm256_max_epi32(i3, lo_i), hi_i);
            const __m256i s01 = _mm256_add_epi32(i0, i1);
            const __m256i s23 = _mm256_add_epi32(i2, i3);
            const i32 sum = hsum256_i32(_mm256_add_epi32(s01, s23));
            // 128-bit packs keep the element order; the 256-bit form would
            // interleave the two halves.
            const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0),
                                               _mm256_extracti128_si256(i0, 1));
            const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1),
                                               _mm256_extracti128_si256(i1, 1));
            const __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2),
                                               _mm256_extracti128_si256(i2, 1));
            const __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3),
                                               _mm256_extracti128_si256(i3, 1));
            // Block-major: the 32 bytes of every token for one block sit together,
            // so a tile reads 8 x 32 B as one 256-byte run instead of 8 rows
            // 2560 bytes apart. Same values, same accumulation order.
            i8* out = q + static_cast<u64>(t) * cols + static_cast<u64>(b) * QK;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm_packs_epi16(p0, p1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 16), _mm_packs_epi16(p2, p3));
            d[static_cast<u64>(b) * n_tokens + t] = sc;
            sx[static_cast<u64>(b) * n_tokens + t] = sum;
        }
    }
}
}  // namespace

MOKSHA_AVX2 void quantize_int8_side(const f32* x, i8* q, f32* d, i32* sx, u32 cols,
                                    u32 n_tokens) {
    quantize_side(x, q, d, sx, cols, n_tokens);
}

// The four legacy 4/5-bit blocks differ only in the value they carry:
//   Q4_0: nib*d - 8d        Q4_1: nib*d + m
//   Q5_0: q5*d - 16d        Q5_1: q5*d + m
// so one templated tile serves all of them on the same int8 dot.
enum class WKind { Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 };

constexpr u32 kind_row_bytes(WKind k) {
    return k == WKind::Q4_0 ? 18u : k == WKind::Q4_1 ? 20u : k == WKind::Q5_0 ? 22u
         : k == WKind::Q5_1 ? 24u : 34u;
}

// q5 high bits: one 64-bit word holds 0x01 in each byte whose bit is set, so a
// 32-bit qh becomes a 32-byte mask in four table loads instead of 32 shifts.
struct Q5BitTable {
    u64 v[256];
    constexpr Q5BitTable() : v() {
        for (u32 i = 0; i < 256; ++i) {
            u64 x = 0;
            for (u32 b = 0; b < 8; ++b)
                if ((i >> b) & 1u) x |= static_cast<u64>(1) << (8u * b);
            v[i] = x;
        }
    }
};
constexpr Q5BitTable kQ5Bits{};

MOKSHA_AVX2 static inline __m256i q5_high_mask(const u8* qh) {
    return _mm256_set_epi64x(static_cast<long long>(kQ5Bits.v[qh[3]]),
                             static_cast<long long>(kQ5Bits.v[qh[2]]),
                             static_cast<long long>(kQ5Bits.v[qh[1]]),
                             static_cast<long long>(kQ5Bits.v[qh[0]]));
}

template <u32 TN, WKind K>
MOKSHA_AVX2 static inline void w_row_tile(const u8* rowp, u32 nb, const i8* xq, const f32* xd,
                                          const i32* xs, const f32* prod, u32 cols, u32 nt,
                                          u32 t0, u32 r, f32* y, u32 row0, u32 y_rows) {
    constexpr u32 RB = kind_row_bytes(K);
    constexpr bool has_min = (K == WKind::Q4_1) || (K == WKind::Q5_1);
    constexpr bool is5 = (K == WKind::Q5_0) || (K == WKind::Q5_1);
    // Q8_0 has no offset term: the dot takes the |w| x sign-adjusted form, so
    // both factors stay inside i8 and no i16 pair can saturate.
    constexpr bool is8 = (K == WKind::Q8_0);
    constexpr f32 kOff = (K == WKind::Q4_0) ? 8.0f : 16.0f;
    constexpr u32 qh_off = (K == WKind::Q5_0) ? 2u : 4u;
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[TN];
    f32 corr[TN];
#pragma GCC unroll 16
    for (u32 q = 0; q < TN; ++q) {
        acc[q] = _mm256_setzero_ps();
        corr[q] = 0.0f;
    }
    // Block correction for the whole tile in one pass: one 8-lane product per
    // block instead of one scalar correction per token per block. The weight
    // row is already in L1 from the main loop, so the second read is cheap.
    if constexpr (TN == 8 && !is8) {
        __m256 cv = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const u8* bp = rowp + static_cast<u64>(b) * RB;
            u16 dh = 0;
            std::memcpy(&dh, bp, 2);
            f32 k = -kOff * half_to_float(dh);
            if constexpr (has_min) {
                u16 mh = 0;
                std::memcpy(&mh, bp + 2, 2);
                k = half_to_float(mh);
            }
            cv = _mm256_fmadd_ps(_mm256_set1_ps(k),
                                 _mm256_loadu_ps(prod + static_cast<u64>(b) * nt + t0), cv);
        }
        _mm256_storeu_ps(corr, cv);
    }
    for (u32 b = 0; b < nb; ++b) {
        const u8* bp = rowp + static_cast<u64>(b) * RB;
        __m256i w32;
        __m256i wabs;
        if constexpr (is8) {
            w32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2));
            wabs = _mm256_sign_epi8(w32, w32);
        } else {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + RB - 16));
            const __m128i lo = _mm_and_si128(raw, mask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
            w32 = _mm256_set_m128i(hi, lo);
            if constexpr (is5)
                w32 = _mm256_or_si256(w32, _mm256_slli_epi16(q5_high_mask(bp + qh_off), 4));
        }
        u16 dh = 0;
        std::memcpy(&dh, bp, 2);
        const f32 dw = half_to_float(dh);
        f32 mw = 0.0f;
        if constexpr (has_min) {
            u16 mh = 0;
            std::memcpy(&mh, bp + 2, 2);
            mw = half_to_float(mh);
        }
        const f32* db = xd + static_cast<u64>(b) * nt + t0;
        const f32* pb = prod + static_cast<u64>(b) * nt + t0;
        const f32 kOffdw = kOff * dw;
#pragma GCC unroll 16
        for (u32 q = 0; q < TN; ++q) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                xq + static_cast<u64>(t0 + q) * cols + static_cast<u64>(b) * QK));
            __m256i xd_s = xv;
            if constexpr (is8) xd_s = _mm256_sign_epi8(xv, w32);
            const __m256i s32 =
                _mm256_madd_epi16(_mm256_maddubs_epi16(is8 ? wabs : w32, xd_s), ones);
            const f32 sc = dw * db[q];
            acc[q] = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(s32), acc[q]);
            if constexpr (TN != 8 && !is8) {
                if constexpr (has_min)
                    corr[q] += mw * pb[q];
                else
                    corr[q] -= kOffdw * pb[q];
            }
        }
    }
#pragma GCC unroll 16
    for (u32 q = 0; q < TN; ++q)
        y[static_cast<u64>(t0 + q) * y_rows + row0 + r] = hsum256(acc[q]) + corr[q];
}

// Two weight rows per pass over the same activation block: the token vector is
// loaded once and feeds both rows, so the activation traffic inside the K loop
// halves. Each row keeps its own accumulators and its own correction chain, in
// the same block order as w_row_tile, so every output value is unchanged.
template <u32 TN, WKind K>
MOKSHA_AVX2 static inline void w_row_pair(const u8* r0p, const u8* r1p, u32 nb, const i8* xq,
                                          const f32* xd, const i32* xs, const f32* prod, u32 cols,
                                          u32 nt, u32 t0, u32 r, f32* y, u32 row0, u32 y_rows) {
    constexpr u32 RB = kind_row_bytes(K);
    constexpr bool has_min = (K == WKind::Q4_1) || (K == WKind::Q5_1);
    constexpr bool is5 = (K == WKind::Q5_0) || (K == WKind::Q5_1);
    constexpr bool is8 = (K == WKind::Q8_0);
    constexpr f32 kOff = (K == WKind::Q4_0) ? 8.0f : 16.0f;
    constexpr u32 qh_off = (K == WKind::Q5_0) ? 2u : 4u;
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 a0[TN], a1[TN];
    f32 c0[TN], c1[TN];
#pragma GCC unroll 16
    for (u32 q = 0; q < TN; ++q) {
        a0[q] = _mm256_setzero_ps();
        a1[q] = _mm256_setzero_ps();
        c0[q] = 0.0f;
        c1[q] = 0.0f;
    }
    if constexpr (TN == 8 && !is8) {
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const u8* p0 = r0p + static_cast<u64>(b) * RB;
            const u8* p1 = r1p + static_cast<u64>(b) * RB;
            u16 d0h = 0, d1h = 0, m0h = 0, m1h = 0;
            std::memcpy(&d0h, p0, 2);
            std::memcpy(&d1h, p1, 2);
            f32 k0 = -kOff * half_to_float(d0h);
            f32 k1 = -kOff * half_to_float(d1h);
            if constexpr (has_min) {
                std::memcpy(&m0h, p0 + 2, 2);
                std::memcpy(&m1h, p1 + 2, 2);
                k0 = half_to_float(m0h);
                k1 = half_to_float(m1h);
            }
            const __m256 pv = _mm256_loadu_ps(prod + static_cast<u64>(b) * nt + t0);
            v0 = _mm256_fmadd_ps(_mm256_set1_ps(k0), pv, v0);
            v1 = _mm256_fmadd_ps(_mm256_set1_ps(k1), pv, v1);
        }
        _mm256_storeu_ps(c0, v0);
        _mm256_storeu_ps(c1, v1);
    }
    for (u32 b = 0; b < nb; ++b) {
        const u8* p0 = r0p + static_cast<u64>(b) * RB;
        const u8* p1 = r1p + static_cast<u64>(b) * RB;
        __m256i w0, w1;
        if constexpr (is8) {
            w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 2));
            w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 2));
        } else {
            const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + RB - 16));
            const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + RB - 16));
            w0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask),
                                  _mm_and_si128(raw0, mask));
            w1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask),
                                  _mm_and_si128(raw1, mask));
            if constexpr (is5) {
                w0 = _mm256_or_si256(w0, _mm256_slli_epi16(q5_high_mask(p0 + qh_off), 4));
                w1 = _mm256_or_si256(w1, _mm256_slli_epi16(q5_high_mask(p1 + qh_off), 4));
            }
        }
        u16 dh0 = 0, dh1 = 0;
        std::memcpy(&dh0, p0, 2);
        std::memcpy(&dh1, p1, 2);
        const f32 dw0 = half_to_float(dh0), dw1 = half_to_float(dh1);
        f32 mw0 = 0.0f, mw1 = 0.0f;
        if constexpr (has_min) {
            u16 mh0 = 0, mh1 = 0;
            std::memcpy(&mh0, p0 + 2, 2);
            std::memcpy(&mh1, p1 + 2, 2);
            mw0 = half_to_float(mh0);
            mw1 = half_to_float(mh1);
        }
        const f32* db = xd + static_cast<u64>(b) * nt + t0;
        const f32* pb = prod + static_cast<u64>(b) * nt + t0;
        const f32 kOffdw0 = kOff * dw0, kOffdw1 = kOff * dw1;
        __m256i w0u = w0, w1u = w1;
        if constexpr (is8) {
            w0u = _mm256_sign_epi8(w0, w0);
            w1u = _mm256_sign_epi8(w1, w1);
        }
#pragma GCC unroll 16
        for (u32 q = 0; q < TN; ++q) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                xq + static_cast<u64>(t0 + q) * cols + static_cast<u64>(b) * QK));
            const __m256i x0 = is8 ? _mm256_sign_epi8(xv, w0) : xv;
            const __m256i x1 = is8 ? _mm256_sign_epi8(xv, w1) : xv;
            const __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0u, x0), ones);
            const __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1u, x1), ones);
            a0[q] = _mm256_fmadd_ps(_mm256_set1_ps(dw0 * db[q]), _mm256_cvtepi32_ps(s0), a0[q]);
            a1[q] = _mm256_fmadd_ps(_mm256_set1_ps(dw1 * db[q]), _mm256_cvtepi32_ps(s1), a1[q]);
            if constexpr (TN != 8 && !is8) {
                if constexpr (has_min) {
                    c0[q] += mw0 * pb[q];
                    c1[q] += mw1 * pb[q];
                } else {
                    c0[q] -= kOffdw0 * pb[q];
                    c1[q] -= kOffdw1 * pb[q];
                }
            }
        }
    }
#pragma GCC unroll 16
    for (u32 q = 0; q < TN; ++q) {
        y[static_cast<u64>(t0 + q) * y_rows + row0 + r] = hsum256(a0[q]) + c0[q];
        y[static_cast<u64>(t0 + q) * y_rows + row0 + r + 1] = hsum256(a1[q]) + c1[q];
    }
}

template <WKind K>
MOKSHA_AVX2 static void gemm_kind(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                                  u32 n_tokens, u32 row0, u32 y_rows, const Int8Side* side) {
    constexpr u32 RB = kind_row_bytes(K);
    const u32 nb = cols / QK;
    const i8* xq = nullptr;
    const f32* xd = nullptr;
    const i32* xs = nullptr;
    const f32* prod = nullptr;
    if (side) {
        xq = side->q;
        xd = side->d;
        xs = side->sx;
        prod = side->prod;
    } else {
        g_q8.q.resize(static_cast<u64>(n_tokens) * cols);
        g_q8.d.resize(static_cast<u64>(n_tokens) * nb);
        g_q8.sx.resize(static_cast<u64>(n_tokens) * nb);
        g_q8.prod.resize(static_cast<u64>(n_tokens) * nb);
        quantize_side(x, g_q8.q.data(), g_q8.d.data(), g_q8.sx.data(), cols, n_tokens);
        for (u64 i = 0; i < static_cast<u64>(n_tokens) * nb; ++i)
            g_q8.prod[i] = g_q8.d[i] * static_cast<f32>(g_q8.sx[i]);
        xq = g_q8.q.data();
        xd = g_q8.d.data();
        xs = g_q8.sx.data();
        prod = g_q8.prod.data();
    }
    constexpr u32 TB = 8;

    u32 r = 0;
    // Pairs first: one activation load feeds two weight rows.
    for (; r + 1 < rows; r += 2) {
        const u8* r0p = static_cast<const u8*>(w) + static_cast<u64>(r) * nb * RB;
        const u8* r1p = r0p + static_cast<u64>(nb) * RB;
        u32 t0 = 0;
        for (; t0 + TB <= n_tokens; t0 += TB)
            w_row_pair<TB, K>(r0p, r1p, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0,
                              y_rows);
        switch (n_tokens - t0) {
            case 7: w_row_pair<7, K>(r0p, r1p, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 6: w_row_pair<6, K>(r0p, r1p, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 5: w_row_pair<5, K>(r0p, r1p, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 4: w_row_pair<4, K>(r0p, r1p, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 3: w_row_pair<3, K>(r0p, r1p, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 2: w_row_pair<2, K>(r0p, r1p, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 1: w_row_pair<1, K>(r0p, r1p, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            default: break;
        }
    }
    for (; r < rows; ++r) {
        const u8* rowp = static_cast<const u8*>(w) + static_cast<u64>(r) * nb * RB;
        u32 t0 = 0;
        for (; t0 + TB <= n_tokens; t0 += TB)
            w_row_tile<TB, K>(rowp, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows);
        switch (n_tokens - t0) {
            case 7: w_row_tile<7, K>(rowp, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 6: w_row_tile<6, K>(rowp, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 5: w_row_tile<5, K>(rowp, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 4: w_row_tile<4, K>(rowp, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 3: w_row_tile<3, K>(rowp, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 2: w_row_tile<2, K>(rowp, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 1: w_row_tile<1, K>(rowp, nb, xq, xd, xs, prod, cols, n_tokens, t0, r, y, row0, y_rows); break;
            default: break;
        }
    }
}

MOKSHA_AVX2 void gemm_q4_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                           u32 n_tokens, u32 row0, u32 y_rows, const Int8Side* side) {
    gemm_kind<WKind::Q4_0>(w, x, y, rows, cols, n_tokens, row0, y_rows, side);
}

MOKSHA_AVX2 void gemm_q4_1(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                           u32 n_tokens, u32 row0, u32 y_rows, const Int8Side* side) {
    gemm_kind<WKind::Q4_1>(w, x, y, rows, cols, n_tokens, row0, y_rows, side);
}

MOKSHA_AVX2 void gemm_q5_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                           u32 n_tokens, u32 row0, u32 y_rows, const Int8Side* side) {
    gemm_kind<WKind::Q5_0>(w, x, y, rows, cols, n_tokens, row0, y_rows, side);
}

// Attention AV accumulate, bit-identical to `a[i] += p[k] * v[k][i]` in key
// order. One row keeps its 8-float blocks in ymm accumulators across the whole
// key range, and the pair form loads each V block once for two query rows.
MOKSHA_AVX2 void attn_av_row(const f32* p, const f32* vb, u64 vs, f32* a, u32 hd, u32 nk) {
    u32 i = 0;
    for (; i + 8 <= hd; i += 8) {
        __m256 x = _mm256_loadu_ps(a + i);
        const f32* row = vb + i;
        for (u32 k = 0; k < nk; ++k, row += vs)
            x = _mm256_fmadd_ps(_mm256_broadcast_ss(p + k), _mm256_loadu_ps(row), x);
        _mm256_storeu_ps(a + i, x);
    }
    for (; i < hd; ++i) {
        f32 v = a[i];
        for (u32 k = 0; k < nk; ++k) v += p[k] * vb[static_cast<u64>(k) * vs + i];
        a[i] = v;
    }
}

// Four query rows of one token share each V block load. Every row still adds
// p[k] * v[k] in key order per element, so no value changes.
MOKSHA_AVX2 void attn_av_quad(const f32* p0, const f32* p1, const f32* p2, const f32* p3,
                              const f32* vb, u64 vs, f32* a0, f32* a1, f32* a2, f32* a3,
                              u32 hd, u32 nk) {
    u32 i = 0;
    for (; i + 32 <= hd; i += 32) {
        __m256 x0 = _mm256_loadu_ps(a0 + i), x1 = _mm256_loadu_ps(a0 + i + 8);
        __m256 y0 = _mm256_loadu_ps(a1 + i), y1 = _mm256_loadu_ps(a1 + i + 8);
        __m256 z0 = _mm256_loadu_ps(a2 + i), z1 = _mm256_loadu_ps(a2 + i + 8);
        __m256 w0 = _mm256_loadu_ps(a3 + i), w1 = _mm256_loadu_ps(a3 + i + 8);
        const f32* row = vb + i;
        for (u32 k = 0; k < nk; ++k, row += vs) {
            const __m256 v0 = _mm256_loadu_ps(row), v1 = _mm256_loadu_ps(row + 8);
            const __m256 q0 = _mm256_broadcast_ss(p0 + k);
            const __m256 q1 = _mm256_broadcast_ss(p1 + k);
            const __m256 q2 = _mm256_broadcast_ss(p2 + k);
            const __m256 q3 = _mm256_broadcast_ss(p3 + k);
            x0 = _mm256_fmadd_ps(q0, v0, x0);
            x1 = _mm256_fmadd_ps(q0, v1, x1);
            y0 = _mm256_fmadd_ps(q1, v0, y0);
            y1 = _mm256_fmadd_ps(q1, v1, y1);
            z0 = _mm256_fmadd_ps(q2, v0, z0);
            z1 = _mm256_fmadd_ps(q2, v1, z1);
            w0 = _mm256_fmadd_ps(q3, v0, w0);
            w1 = _mm256_fmadd_ps(q3, v1, w1);
        }
        _mm256_storeu_ps(a0 + i, x0);
        _mm256_storeu_ps(a0 + i + 8, x1);
        _mm256_storeu_ps(a1 + i, y0);
        _mm256_storeu_ps(a1 + i + 8, y1);
        _mm256_storeu_ps(a2 + i, z0);
        _mm256_storeu_ps(a2 + i + 8, z1);
        _mm256_storeu_ps(a3 + i, w0);
        _mm256_storeu_ps(a3 + i + 8, w1);
    }
    for (; i + 8 <= hd; i += 8) {
        __m256 x = _mm256_loadu_ps(a0 + i), y = _mm256_loadu_ps(a1 + i);
        __m256 z = _mm256_loadu_ps(a2 + i), w = _mm256_loadu_ps(a3 + i);
        const f32* row = vb + i;
        for (u32 k = 0; k < nk; ++k, row += vs) {
            const __m256 v = _mm256_loadu_ps(row);
            x = _mm256_fmadd_ps(_mm256_broadcast_ss(p0 + k), v, x);
            y = _mm256_fmadd_ps(_mm256_broadcast_ss(p1 + k), v, y);
            z = _mm256_fmadd_ps(_mm256_broadcast_ss(p2 + k), v, z);
            w = _mm256_fmadd_ps(_mm256_broadcast_ss(p3 + k), v, w);
        }
        _mm256_storeu_ps(a0 + i, x);
        _mm256_storeu_ps(a1 + i, y);
        _mm256_storeu_ps(a2 + i, z);
        _mm256_storeu_ps(a3 + i, w);
    }
    for (; i < hd; ++i) {
        f32 x = a0[i], y = a1[i], z = a2[i], w = a3[i];
        for (u32 k = 0; k < nk; ++k) {
            const f32 v = vb[static_cast<u64>(k) * vs + i];
            x += p0[k] * v;
            y += p1[k] * v;
            z += p2[k] * v;
            w += p3[k] * v;
        }
        a0[i] = x;
        a1[i] = y;
        a2[i] = z;
        a3[i] = w;
    }
}

MOKSHA_AVX2 void attn_av_pair(const f32* p0, const f32* p1, const f32* vb, u64 vs, f32* a0,
                             f32* a1, u32 hd, u32 nk) {
    u32 i = 0;
    for (; i + 32 <= hd; i += 32) {
        __m256 x0 = _mm256_loadu_ps(a0 + i), x1 = _mm256_loadu_ps(a0 + i + 8);
        __m256 x2 = _mm256_loadu_ps(a0 + i + 16), x3 = _mm256_loadu_ps(a0 + i + 24);
        __m256 y0 = _mm256_loadu_ps(a1 + i), y1 = _mm256_loadu_ps(a1 + i + 8);
        __m256 y2 = _mm256_loadu_ps(a1 + i + 16), y3 = _mm256_loadu_ps(a1 + i + 24);
        const f32* row = vb + i;
        for (u32 k = 0; k < nk; ++k, row += vs) {
            const __m256 v0 = _mm256_loadu_ps(row), v1 = _mm256_loadu_ps(row + 8);
            const __m256 v2 = _mm256_loadu_ps(row + 16), v3 = _mm256_loadu_ps(row + 24);
            const __m256 q0 = _mm256_broadcast_ss(p0 + k);
            const __m256 q1 = _mm256_broadcast_ss(p1 + k);
            x0 = _mm256_fmadd_ps(q0, v0, x0);
            x1 = _mm256_fmadd_ps(q0, v1, x1);
            x2 = _mm256_fmadd_ps(q0, v2, x2);
            x3 = _mm256_fmadd_ps(q0, v3, x3);
            y0 = _mm256_fmadd_ps(q1, v0, y0);
            y1 = _mm256_fmadd_ps(q1, v1, y1);
            y2 = _mm256_fmadd_ps(q1, v2, y2);
            y3 = _mm256_fmadd_ps(q1, v3, y3);
        }
        _mm256_storeu_ps(a0 + i, x0);
        _mm256_storeu_ps(a0 + i + 8, x1);
        _mm256_storeu_ps(a0 + i + 16, x2);
        _mm256_storeu_ps(a0 + i + 24, x3);
        _mm256_storeu_ps(a1 + i, y0);
        _mm256_storeu_ps(a1 + i + 8, y1);
        _mm256_storeu_ps(a1 + i + 16, y2);
        _mm256_storeu_ps(a1 + i + 24, y3);
    }
    for (; i < hd; ++i) {
        f32 u = a0[i], w = a1[i];
        for (u32 k = 0; k < nk; ++k) {
            const f32 v = vb[static_cast<u64>(k) * vs + i];
            u += p0[k] * v;
            w += p1[k] * v;
        }
        a0[i] = u;
        a1[i] = w;
    }
}

MOKSHA_AVX2 void gemm_q8_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                           u32 n_tokens, u32 row0, u32 y_rows, const Int8Side* side) {
    gemm_kind<WKind::Q8_0>(w, x, y, rows, cols, n_tokens, row0, y_rows, side);
}

MOKSHA_AVX2 void gemm_q5_1(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                           u32 n_tokens, u32 row0, u32 y_rows, const Int8Side* side) {
    gemm_kind<WKind::Q5_1>(w, x, y, rows, cols, n_tokens, row0, y_rows, side);
}

// PQ2_0: the Q2_0 codec at group 128. One byte holds four 2-bit codes; a
// 256-entry table turns a byte into its four (code - 1) values, so the weight
// vector is a table load, a convert and one multiply by the block scale.
namespace {
struct Pq2Codes {
    i32 v[256][4];
    Pq2Codes() {
        for (u32 q = 0; q < 256; ++q) {
            v[q][0] = static_cast<i32>(q & 3) - 1;
            v[q][1] = static_cast<i32>((q >> 2) & 3) - 1;
            v[q][2] = static_cast<i32>((q >> 4) & 3) - 1;
            v[q][3] = static_cast<i32>((q >> 6) & 3) - 1;
        }
    }
};
const Pq2Codes& pq2_codes() {
    static const Pq2Codes c;
    return c;
}
MOKSHA_AVX2 inline __m256 pq2_eight(const __m256 dv, const u8 q0, const u8 q1,
                                    const i32 (*t)[4]) {
    const __m128 c0 = _mm_cvtepi32_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(t[q0])));
    const __m128 c1 = _mm_cvtepi32_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(t[q1])));
    return _mm256_mul_ps(_mm256_set_m128(c1, c0), dv);
}
}  // namespace

MOKSHA_AVX2 void gemv_pq2_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_pq2_0* W = static_cast<const block_pq2_0*>(w);
    const u32 nb = cols / 128;
    const i32 (*t)[4] = pq2_codes().v;
    for (u32 r = 0; r < rows; ++r) {
        const block_pq2_0* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const __m256 dv = _mm256_set1_ps(half_to_float(row[b].d));
            const f32* xb = x + static_cast<u64>(b) * 128;
            for (u32 j = 0; j < 16; ++j) {
                const __m256 v = pq2_eight(dv, row[b].qs[2 * j], row[b].qs[2 * j + 1], t);
                acc = _mm256_fmadd_ps(v, _mm256_loadu_ps(xb + j * 8), acc);
            }
        }
        y[r] = hsum256(acc);
    }
}

// PTQ1_0 (Bonsai/Prism) stores five ternary digits per byte. Pack the
// decoded trits into a tiny dword LUT and use AVX2 gathers to unpack eight
// source bytes at once. Direct vector FMA avoids scalar dequantization and the
// 128-float temporary used by the generic reference. No AVX-VNNI instructions.
MOKSHA_AVX2 void gemv_ptq1_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    static const auto packed_trits = [] {
        std::array<i32, 256> lut{};
        constexpr u32 pow3[5] = {1, 3, 9, 27, 81};
        for (u32 byte = 0; byte < 256; ++byte) {
            for (u32 t = 0; t < 5; ++t) {
                const u8 digit = static_cast<u8>((static_cast<u8>(byte * pow3[t]) * 3) >> 8);
                lut[byte] |= static_cast<i32>(digit) << (2 * t);
            }
        }
        return lut;
    }();
    const block_ptq1_0* W = static_cast<const block_ptq1_0*>(w);
    const u32 nb = cols / 128;
    const __m256i mask3 = _mm256_set1_epi32(3);
    const __m256i one = _mm256_set1_epi32(1);
    for (u32 r = 0; r < rows; ++r) {
        const block_ptq1_0* row = W + static_cast<u64>(r) * nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        f32 tail = 0.0f;
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const __m256 dv = _mm256_set1_ps(d);
            const f32* xb = x + static_cast<u64>(b) * 128;
            // qs[0..15]: two eight-byte gathers, each yielding five contiguous
            // eight-weight vectors at x offsets 16*t + {0,8}.
            for (u32 half = 0; half < 2; ++half) {
                const __m128i raw = _mm_loadl_epi64(
                    reinterpret_cast<const __m128i*>(row[b].qs + half * 8));
                const __m256i indices = _mm256_cvtepu8_epi32(raw);
                const __m256i codes = _mm256_i32gather_epi32(packed_trits.data(), indices, 4);
                for (u32 t = 0; t < 5; ++t) {
                    const __m256i q = _mm256_sub_epi32(
                        _mm256_and_si256(_mm256_srli_epi32(codes, 2 * t), mask3), one);
                    const __m256 wt = _mm256_mul_ps(_mm256_cvtepi32_ps(q), dv);
                    __m256* acc = (t & 3u) == 0 ? &a0 : (t & 3u) == 1 ? &a1 :
                                  (t & 3u) == 2 ? &a2 : &a3;
                    *acc = _mm256_fmadd_ps(wt, _mm256_loadu_ps(xb + 16 * t + 8 * half), *acc);
                }
            }
            // qs[16..23]: five eight-weight vectors at x offsets 80 + 8*t.
            const __m128i raw = _mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(row[b].qs + 16));
            const __m256i indices = _mm256_cvtepu8_epi32(raw);
            const __m256i codes = _mm256_i32gather_epi32(packed_trits.data(), indices, 4);
            for (u32 t = 0; t < 5; ++t) {
                const __m256i q = _mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srli_epi32(codes, 2 * t), mask3), one);
                const __m256 wt = _mm256_mul_ps(_mm256_cvtepi32_ps(q), dv);
                __m256* acc = (t & 3u) == 0 ? &a0 : (t & 3u) == 1 ? &a1 :
                              (t & 3u) == 2 ? &a2 : &a3;
                *acc = _mm256_fmadd_ps(wt, _mm256_loadu_ps(xb + 80 + 8 * t), *acc);
            }
            // qh[0..1] encode the final eight values in pairs.
            for (u32 h = 0; h < 2; ++h) {
                const i32 packed = packed_trits[row[b].qh[h]];
                for (u32 t = 0; t < 4; ++t) {
                    const f32 q = static_cast<f32>(((packed >> (2 * t)) & 3) - 1);
                    tail += (q * d) * xb[120 + h + 2 * t];
                }
            }
        }
        y[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) + tail;
    }
}



#if !defined(_MSC_VER)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"  // GCC AVX-512 intrinsic passthrough false positive
#endif
// Optional AVX-512F/FMA widening for PTQ1_0. This uses only AVX-512F gathers,
// shifts, conversions, and FMA; no AVX-VNNI instruction is emitted. Keep the
// AVX2 implementation as the portable fallback because many target CPUs do not
// expose AVX-512 and some server SKUs downclock under wide vectors.
__attribute__((target("avx512f,avx2,fma")))
void gemv_ptq1_0_avx512(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    static const auto packed_trits = [] {
        std::array<i32, 256> lut{};
        constexpr u32 pow3[5] = {1, 3, 9, 27, 81};
        for (u32 byte = 0; byte < 256; ++byte)
            for (u32 t = 0; t < 5; ++t) {
                const u8 digit = static_cast<u8>((static_cast<u8>(byte * pow3[t]) * 3) >> 8);
                lut[byte] |= static_cast<i32>(digit) << (2 * t);
            }
        return lut;
    }();
    const block_ptq1_0* W = static_cast<const block_ptq1_0*>(w);
    const u32 nb = cols / 128;
    const __m512i mask3_512 = _mm512_set1_epi32(3);
    const __m512i one_512 = _mm512_set1_epi32(1);
    const __m256i mask3_256 = _mm256_set1_epi32(3);
    const __m256i one_256 = _mm256_set1_epi32(1);
    for (u32 r = 0; r < rows; ++r) {
        const block_ptq1_0* row = W + static_cast<u64>(r) * nb;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        f32 tail = 0.0f;
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const __m512 dv512 = _mm512_set1_ps(d);
            const __m256 dv256 = _mm256_set1_ps(d);
            const f32* xb = x + static_cast<u64>(b) * 128;
            // qs[0..15] map to one 16-value activation span for each trit digit.
            const __m128i raw16 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(row[b].qs));
            const __m512i idx16 = _mm512_cvtepu8_epi32(raw16);
            const __m512i codes16 = _mm512_i32gather_epi32(idx16, packed_trits.data(), 4);
            for (u32 t = 0; t < 5; ++t) {
                const __m512i q = _mm512_sub_epi32(
                    _mm512_and_si512(_mm512_srli_epi32(codes16, 2 * t), mask3_512), one_512);
                const __m512 wt = _mm512_mul_ps(_mm512_cvtepi32_ps(q), dv512);
                __m512* acc = (t & 3u) == 0 ? &a0 : (t & 3u) == 1 ? &a1 :
                              (t & 3u) == 2 ? &a2 : &a3;
                *acc = _mm512_fmadd_ps(wt, _mm512_loadu_ps(xb + 16 * t), *acc);
            }
            // qs[16..23] encode the final 40 values, handled in AVX2-width groups.
            const __m128i raw8 = _mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(row[b].qs + 16));
            const __m256i idx8 = _mm256_cvtepu8_epi32(raw8);
            const __m256i codes8 = _mm256_i32gather_epi32(packed_trits.data(), idx8, 4);
            for (u32 t = 0; t < 5; ++t) {
                const __m256i q = _mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srli_epi32(codes8, 2 * t), mask3_256), one_256);
                const __m256 wt = _mm256_mul_ps(_mm256_cvtepi32_ps(q), dv256);
                __m256* acc = (t & 3u) == 0 ? &b0 : (t & 3u) == 1 ? &b1 :
                              (t & 3u) == 2 ? &b2 : &b3;
                *acc = _mm256_fmadd_ps(wt, _mm256_loadu_ps(xb + 80 + 8 * t), *acc);
            }
            for (u32 h = 0; h < 2; ++h) {
                const i32 packed = packed_trits[row[b].qh[h]];
                for (u32 t = 0; t < 4; ++t) {
                    const f32 q = static_cast<f32>(((packed >> (2 * t)) & 3) - 1);
                    tail += (q * d) * xb[120 + h + 2 * t];
                }
            }
        }
        const __m512 sum512 = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
        const __m256 sum256 = _mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3));
        y[r] = _mm512_reduce_add_ps(sum512) + hsum256(sum256) + tail;
    }
}


// Two-output-row GEMV variant. Interleaves independent rows so packed-weight
// gathers and FMA chains can overlap instead of waiting through one row at a
// time. This is still exact PTQ1 arithmetic and uses no VNNI.
__attribute__((target("avx512f,avx2,fma")))
void gemv_ptq1_0_avx512_r2(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    static const auto packed_trits = [] {
        std::array<i32, 256> lut{};
        constexpr u32 pow3[5] = {1, 3, 9, 27, 81};
        for (u32 byte = 0; byte < 256; ++byte)
            for (u32 t = 0; t < 5; ++t) {
                const u8 digit = static_cast<u8>((static_cast<u8>(byte * pow3[t]) * 3) >> 8);
                lut[byte] |= static_cast<i32>(digit) << (2 * t);
            }
        return lut;
    }();
    const block_ptq1_0* W = static_cast<const block_ptq1_0*>(w);
    const u32 nb = cols / 128;
    const __m512i mask3_512 = _mm512_set1_epi32(3), one_512 = _mm512_set1_epi32(1);
    const __m256i mask3_256 = _mm256_set1_epi32(3), one_256 = _mm256_set1_epi32(1);
    u32 r = 0;
    for (; r + 1 < rows; r += 2) {
        const block_ptq1_0* row0 = W + static_cast<u64>(r) * nb;
        const block_ptq1_0* row1 = row0 + nb;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
        __m512 b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
        __m256 d2 = _mm256_setzero_ps(), d3 = _mm256_setzero_ps();
        f32 tail0 = 0.0f, tail1 = 0.0f;
        for (u32 block = 0; block < nb; ++block) {
            const f32 scale0 = half_to_float(row0[block].d);
            const f32 scale1 = half_to_float(row1[block].d);
            const __m512 dv0 = _mm512_set1_ps(scale0), dv1 = _mm512_set1_ps(scale1);
            const __m256 sv0 = _mm256_set1_ps(scale0), sv1 = _mm256_set1_ps(scale1);
            const f32* xb = x + static_cast<u64>(block) * 128;
            const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row0[block].qs));
            const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row1[block].qs));
            const __m512i codes0 = _mm512_i32gather_epi32(
                _mm512_cvtepu8_epi32(raw0), packed_trits.data(), 4);
            const __m512i codes1 = _mm512_i32gather_epi32(
                _mm512_cvtepu8_epi32(raw1), packed_trits.data(), 4);
            for (u32 t = 0; t < 5; ++t) {
                const __m512i q0 = _mm512_sub_epi32(
                    _mm512_and_si512(_mm512_srli_epi32(codes0, 2 * t), mask3_512), one_512);
                const __m512i q1 = _mm512_sub_epi32(
                    _mm512_and_si512(_mm512_srli_epi32(codes1, 2 * t), mask3_512), one_512);
                const __m512 w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(q0), dv0);
                const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(q1), dv1);
                const __m512 xv = _mm512_loadu_ps(xb + 16 * t);
                __m512* aa = (t & 3u) == 0 ? &a0 : (t & 3u) == 1 ? &a1 :
                             (t & 3u) == 2 ? &a2 : &a3;
                __m512* bb = (t & 3u) == 0 ? &b0 : (t & 3u) == 1 ? &b1 :
                             (t & 3u) == 2 ? &b2 : &b3;
                *aa = _mm512_fmadd_ps(w0, xv, *aa);
                *bb = _mm512_fmadd_ps(w1, xv, *bb);
            }
            const __m128i raw8_0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row0[block].qs + 16));
            const __m128i raw8_1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row1[block].qs + 16));
            const __m256i codes8_0 = _mm256_i32gather_epi32(
                packed_trits.data(), _mm256_cvtepu8_epi32(raw8_0), 4);
            const __m256i codes8_1 = _mm256_i32gather_epi32(
                packed_trits.data(), _mm256_cvtepu8_epi32(raw8_1), 4);
            for (u32 t = 0; t < 5; ++t) {
                const __m256i q0 = _mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srli_epi32(codes8_0, 2 * t), mask3_256), one_256);
                const __m256i q1 = _mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srli_epi32(codes8_1, 2 * t), mask3_256), one_256);
                const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(q0), sv0);
                const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(q1), sv1);
                const __m256 xv = _mm256_loadu_ps(xb + 80 + 8 * t);
                __m256* cc = (t & 3u) == 0 ? &c0 : (t & 3u) == 1 ? &c1 :
                             (t & 3u) == 2 ? &c2 : &c3;
                __m256* dd = (t & 3u) == 0 ? &d0 : (t & 3u) == 1 ? &d1 :
                             (t & 3u) == 2 ? &d2 : &d3;
                *cc = _mm256_fmadd_ps(w0, xv, *cc);
                *dd = _mm256_fmadd_ps(w1, xv, *dd);
            }
            for (u32 h = 0; h < 2; ++h) {
                const i32 p0 = packed_trits[row0[block].qh[h]];
                const i32 p1 = packed_trits[row1[block].qh[h]];
                for (u32 t = 0; t < 4; ++t) {
                    const f32 q0 = static_cast<f32>(((p0 >> (2 * t)) & 3) - 1) * scale0;
                    const f32 q1 = static_cast<f32>(((p1 >> (2 * t)) & 3) - 1) * scale1;
                    const u32 xi = 120 + h + 2 * t;
                    tail0 += q0 * xb[xi];
                    tail1 += q1 * xb[xi];
                }
            }
        }
        const __m512 sum0 = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
        const __m512 sum1 = _mm512_add_ps(_mm512_add_ps(b0, b1), _mm512_add_ps(b2, b3));
        const __m256 tailv0 = _mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3));
        const __m256 tailv1 = _mm256_add_ps(_mm256_add_ps(d0, d1), _mm256_add_ps(d2, d3));
        y[r] = _mm512_reduce_add_ps(sum0) + hsum256(tailv0) + tail0;
        y[r + 1] = _mm512_reduce_add_ps(sum1) + hsum256(tailv1) + tail1;
    }
    if (r < rows)
        gemv_ptq1_0_avx512(static_cast<const u8*>(w) + static_cast<u64>(r) * nb * sizeof(block_ptq1_0),
                           x, y + r, 1, cols);
}

// Two-token AVX-512F PTQ1 tile. The 16-byte packed trit stream becomes five
// 16-lane vectors, reused for both activations; the final 40 weights retain an
// AVX2 tail. This reduces decode/instruction overhead for long prefill batches.
__attribute__((target("avx512f,avx2,fma")))
void gemm_ptq1_0_avx512(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                        u32 n_tokens, u32 row0, u32 ystride) {
    static const auto packed_trits = [] {
        std::array<i32, 256> lut{};
        constexpr u32 pow3[5] = {1, 3, 9, 27, 81};
        for (u32 byte = 0; byte < 256; ++byte)
            for (u32 t = 0; t < 5; ++t) {
                const u8 digit = static_cast<u8>((static_cast<u8>(byte * pow3[t]) * 3) >> 8);
                lut[byte] |= static_cast<i32>(digit) << (2 * t);
            }
        return lut;
    }();
    const block_ptq1_0* W = static_cast<const block_ptq1_0*>(w);
    const u32 nb = cols / 128;
    const __m512i mask3_512 = _mm512_set1_epi32(3);
    const __m512i one_512 = _mm512_set1_epi32(1);
    const __m256i mask3_256 = _mm256_set1_epi32(3);
    const __m256i one_256 = _mm256_set1_epi32(1);
    for (u32 r = 0; r < rows; ++r) {
        const block_ptq1_0* row = W + static_cast<u64>(r) * nb;
        for (u32 t0 = 0; t0 < n_tokens; t0 += 2) {
            const bool has_t1 = t0 + 1 < n_tokens;
            const f32* x0 = x + static_cast<u64>(t0) * cols;
            const f32* x1 = has_t1 ? x0 + cols : nullptr;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
            __m512 b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
            __m256 d2 = _mm256_setzero_ps(), d3 = _mm256_setzero_ps();
            f32 tail0 = 0.0f, tail1 = 0.0f;
            for (u32 block = 0; block < nb; ++block) {
                const f32 scale = half_to_float(row[block].d);
                const __m512 scale512 = _mm512_set1_ps(scale);
                const __m256 scale256 = _mm256_set1_ps(scale);
                const f32* xb0 = x0 + static_cast<u64>(block) * 128;
                const f32* xb1 = has_t1 ? x1 + static_cast<u64>(block) * 128 : nullptr;
                const __m128i raw16 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(row[block].qs));
                const __m512i idx16 = _mm512_cvtepu8_epi32(raw16);
                const __m512i codes16 = _mm512_i32gather_epi32(idx16, packed_trits.data(), 4);
                for (u32 t = 0; t < 5; ++t) {
                    const __m512i q = _mm512_sub_epi32(
                        _mm512_and_si512(_mm512_srli_epi32(codes16, 2 * t), mask3_512), one_512);
                    const __m512 wt = _mm512_mul_ps(_mm512_cvtepi32_ps(q), scale512);
                    __m512* aa = (t & 3u) == 0 ? &a0 : (t & 3u) == 1 ? &a1 :
                                 (t & 3u) == 2 ? &a2 : &a3;
                    *aa = _mm512_fmadd_ps(wt, _mm512_loadu_ps(xb0 + 16 * t), *aa);
                    if (has_t1) {
                        __m512* bb = (t & 3u) == 0 ? &b0 : (t & 3u) == 1 ? &b1 :
                                     (t & 3u) == 2 ? &b2 : &b3;
                        *bb = _mm512_fmadd_ps(wt, _mm512_loadu_ps(xb1 + 16 * t), *bb);
                    }
                }
                const __m128i raw8 = _mm_loadl_epi64(
                    reinterpret_cast<const __m128i*>(row[block].qs + 16));
                const __m256i idx8 = _mm256_cvtepu8_epi32(raw8);
                const __m256i codes8 = _mm256_i32gather_epi32(packed_trits.data(), idx8, 4);
                for (u32 t = 0; t < 5; ++t) {
                    const __m256i q = _mm256_sub_epi32(
                        _mm256_and_si256(_mm256_srli_epi32(codes8, 2 * t), mask3_256), one_256);
                    const __m256 wt = _mm256_mul_ps(_mm256_cvtepi32_ps(q), scale256);
                    __m256* cc = (t & 3u) == 0 ? &c0 : (t & 3u) == 1 ? &c1 :
                                 (t & 3u) == 2 ? &c2 : &c3;
                    *cc = _mm256_fmadd_ps(wt, _mm256_loadu_ps(xb0 + 80 + 8 * t), *cc);
                    if (has_t1) {
                        __m256* dd = (t & 3u) == 0 ? &d0 : (t & 3u) == 1 ? &d1 :
                                     (t & 3u) == 2 ? &d2 : &d3;
                        *dd = _mm256_fmadd_ps(wt, _mm256_loadu_ps(xb1 + 80 + 8 * t), *dd);
                    }
                }
                for (u32 h = 0; h < 2; ++h) {
                    const i32 packed = packed_trits[row[block].qh[h]];
                    for (u32 t = 0; t < 4; ++t) {
                        const f32 qscale = static_cast<f32>(((packed >> (2 * t)) & 3) - 1) * scale;
                        tail0 += qscale * xb0[120 + h + 2 * t];
                        if (has_t1) tail1 += qscale * xb1[120 + h + 2 * t];
                    }
                }
            }
            const __m512 sum0_512 = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            const __m256 sum0_256 = _mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3));
            y[static_cast<u64>(t0) * ystride + row0 + r] =
                _mm512_reduce_add_ps(sum0_512) + hsum256(sum0_256) + tail0;
            if (has_t1) {
                const __m512 sum1_512 = _mm512_add_ps(_mm512_add_ps(b0, b1), _mm512_add_ps(b2, b3));
                const __m256 sum1_256 = _mm256_add_ps(_mm256_add_ps(d0, d1), _mm256_add_ps(d2, d3));
                y[static_cast<u64>(t0 + 1) * ystride + row0 + r] =
                    _mm512_reduce_add_ps(sum1_512) + hsum256(sum1_256) + tail1;
            }
        }
    }
}

// Four-token tile variant for benchmarking/dispatch. Four independent FMA
// chains hide the AVX-512 latency while each decoded ternary vector is reused
// across four prompt activations. The two-token kernel above remains available
// as a fallback on workloads/CPUs where a wider tile is not favorable.
__attribute__((target("avx512f,avx2,fma")))
void gemm_ptq1_0_avx512_t4(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                           u32 n_tokens, u32 row0, u32 ystride) {
    static const auto packed_trits = [] {
        std::array<i32, 256> lut{};
        constexpr u32 pow3[5] = {1, 3, 9, 27, 81};
        for (u32 byte = 0; byte < 256; ++byte)
            for (u32 t = 0; t < 5; ++t) {
                const u8 digit = static_cast<u8>((static_cast<u8>(byte * pow3[t]) * 3) >> 8);
                lut[byte] |= static_cast<i32>(digit) << (2 * t);
            }
        return lut;
    }();
    const block_ptq1_0* W = static_cast<const block_ptq1_0*>(w);
    const u32 nb = cols / 128;
    const __m512i mask3_512 = _mm512_set1_epi32(3);
    const __m512i one_512 = _mm512_set1_epi32(1);
    const __m256i mask3_256 = _mm256_set1_epi32(3);
    const __m256i one_256 = _mm256_set1_epi32(1);
#define MOKSHA_T4_MAIN(T, OFF) do { \
    m0 = _mm512_fmadd_ps(wt512, _mm512_loadu_ps(xb0 + (OFF)), m0); \
    if (active > 1) m1 = _mm512_fmadd_ps(wt512, _mm512_loadu_ps(xb1 + (OFF)), m1); \
    if (active > 2) m2 = _mm512_fmadd_ps(wt512, _mm512_loadu_ps(xb2 + (OFF)), m2); \
    if (active > 3) m3 = _mm512_fmadd_ps(wt512, _mm512_loadu_ps(xb3 + (OFF)), m3); \
} while (0)
#define MOKSHA_T4_TAIL(T, OFF) do { \
    t0 = _mm256_fmadd_ps(wt256, _mm256_loadu_ps(xb0 + (OFF)), t0); \
    if (active > 1) t1 = _mm256_fmadd_ps(wt256, _mm256_loadu_ps(xb1 + (OFF)), t1); \
    if (active > 2) t2 = _mm256_fmadd_ps(wt256, _mm256_loadu_ps(xb2 + (OFF)), t2); \
    if (active > 3) t3 = _mm256_fmadd_ps(wt256, _mm256_loadu_ps(xb3 + (OFF)), t3); \
} while (0)
    for (u32 r = 0; r < rows; ++r) {
        const block_ptq1_0* row = W + static_cast<u64>(r) * nb;
        for (u32 tbase = 0; tbase < n_tokens; tbase += 4) {
            const u32 active = std::min<u32>(4, n_tokens - tbase);
            const f32* x0 = x + static_cast<u64>(tbase) * cols;
            const f32* x1 = active > 1 ? x0 + cols : nullptr;
            const f32* x2 = active > 2 ? x0 + 2u * cols : nullptr;
            const f32* x3 = active > 3 ? x0 + 3u * cols : nullptr;
            __m512 m0 = _mm512_setzero_ps(), m1 = _mm512_setzero_ps();
            __m512 m2 = _mm512_setzero_ps(), m3 = _mm512_setzero_ps();
            __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps();
            __m256 t2 = _mm256_setzero_ps(), t3 = _mm256_setzero_ps();
            f32 tail0 = 0.0f, tail1 = 0.0f, tail2 = 0.0f, tail3 = 0.0f;
            for (u32 block = 0; block < nb; ++block) {
                const f32 scale = half_to_float(row[block].d);
                const __m512 scale512 = _mm512_set1_ps(scale);
                const __m256 scale256 = _mm256_set1_ps(scale);
                const f32* xb0 = x0 + static_cast<u64>(block) * 128;
                const f32* xb1 = active > 1 ? x1 + static_cast<u64>(block) * 128 : nullptr;
                const f32* xb2 = active > 2 ? x2 + static_cast<u64>(block) * 128 : nullptr;
                const f32* xb3 = active > 3 ? x3 + static_cast<u64>(block) * 128 : nullptr;
                const __m128i raw16 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(row[block].qs));
                const __m512i idx16 = _mm512_cvtepu8_epi32(raw16);
                const __m512i codes16 = _mm512_i32gather_epi32(idx16, packed_trits.data(), 4);
                for (u32 t = 0; t < 5; ++t) {
                    const __m512i q = _mm512_sub_epi32(
                        _mm512_and_si512(_mm512_srli_epi32(codes16, 2 * t), mask3_512), one_512);
                    const __m512 wt512 = _mm512_mul_ps(_mm512_cvtepi32_ps(q), scale512);
                    MOKSHA_T4_MAIN(t, 16 * t);
                }
                const __m128i raw8 = _mm_loadl_epi64(
                    reinterpret_cast<const __m128i*>(row[block].qs + 16));
                const __m256i idx8 = _mm256_cvtepu8_epi32(raw8);
                const __m256i codes8 = _mm256_i32gather_epi32(packed_trits.data(), idx8, 4);
                for (u32 t = 0; t < 5; ++t) {
                    const __m256i q = _mm256_sub_epi32(
                        _mm256_and_si256(_mm256_srli_epi32(codes8, 2 * t), mask3_256), one_256);
                    const __m256 wt256 = _mm256_mul_ps(_mm256_cvtepi32_ps(q), scale256);
                    MOKSHA_T4_TAIL(t, 80 + 8 * t);
                }
                for (u32 h = 0; h < 2; ++h) {
                    const i32 packed = packed_trits[row[block].qh[h]];
                    for (u32 t = 0; t < 4; ++t) {
                        const f32 qs = static_cast<f32>(((packed >> (2 * t)) & 3) - 1) * scale;
                        const u32 xi = 120 + h + 2 * t;
                        tail0 += qs * xb0[xi];
                        if (active > 1) tail1 += qs * xb1[xi];
                        if (active > 2) tail2 += qs * xb2[xi];
                        if (active > 3) tail3 += qs * xb3[xi];
                    }
                }
            }
            y[static_cast<u64>(tbase) * ystride + row0 + r] =
                _mm512_reduce_add_ps(m0) + hsum256(t0) + tail0;
            if (active > 1) y[static_cast<u64>(tbase + 1) * ystride + row0 + r] =
                _mm512_reduce_add_ps(m1) + hsum256(t1) + tail1;
            if (active > 2) y[static_cast<u64>(tbase + 2) * ystride + row0 + r] =
                _mm512_reduce_add_ps(m2) + hsum256(t2) + tail2;
            if (active > 3) y[static_cast<u64>(tbase + 3) * ystride + row0 + r] =
                _mm512_reduce_add_ps(m3) + hsum256(t3) + tail3;
        }
    }
#undef MOKSHA_T4_MAIN
#undef MOKSHA_T4_TAIL
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#else
void gemv_ptq1_0_avx512(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    gemv_ptq1_0(w, x, y, rows, cols);
}
void gemv_ptq1_0_avx512_r2(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    gemv_ptq1_0(w, x, y, rows, cols);
}
void gemm_ptq1_0_avx512(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                        u32 n_tokens, u32 row0, u32 ystride) {
    gemm_ptq1_0(w, x, y, rows, cols, n_tokens, row0, ystride);
}
void gemm_ptq1_0_avx512_t4(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                           u32 n_tokens, u32 row0, u32 ystride) {
    gemm_ptq1_0(w, x, y, rows, cols, n_tokens, row0, ystride);
}
#endif

// Two-token-tiled PTQ1_0 GEMM for prefill. Decode each ternary weight vector
// once, then apply it to both token activations before moving on. The packed
// weights use the same AVX2 gather/FMA path as GEMV; AVX-VNNI is not used.
MOKSHA_AVX2 void gemm_ptq1_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                             u32 n_tokens, u32 row0, u32 ystride) {
    static const auto packed_trits = [] {
        std::array<i32, 256> lut{};
        constexpr u32 pow3[5] = {1, 3, 9, 27, 81};
        for (u32 byte = 0; byte < 256; ++byte) {
            for (u32 t = 0; t < 5; ++t) {
                const u8 digit = static_cast<u8>((static_cast<u8>(byte * pow3[t]) * 3) >> 8);
                lut[byte] |= static_cast<i32>(digit) << (2 * t);
            }
        }
        return lut;
    }();
    const block_ptq1_0* W = static_cast<const block_ptq1_0*>(w);
    const u32 nb = cols / 128;
    const __m256i mask3 = _mm256_set1_epi32(3);
    const __m256i one = _mm256_set1_epi32(1);
    for (u32 r = 0; r < rows; ++r) {
        const block_ptq1_0* row = W + static_cast<u64>(r) * nb;
        for (u32 t0 = 0; t0 < n_tokens; t0 += 2) {
            const bool has_t1 = t0 + 1 < n_tokens;
            const f32* x0 = x + static_cast<u64>(t0) * cols;
            const f32* x1 = has_t1 ? x0 + cols : nullptr;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
            __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
            f32 tail0 = 0.0f, tail1 = 0.0f;
            for (u32 b = 0; b < nb; ++b) {
                const f32 d = half_to_float(row[b].d);
                const __m256 dv = _mm256_set1_ps(d);
                const f32* xb0 = x0 + static_cast<u64>(b) * 128;
                const f32* xb1 = has_t1 ? x1 + static_cast<u64>(b) * 128 : nullptr;
                for (u32 half = 0; half < 2; ++half) {
                    const __m128i raw = _mm_loadl_epi64(
                        reinterpret_cast<const __m128i*>(row[b].qs + half * 8));
                    const __m256i indices = _mm256_cvtepu8_epi32(raw);
                    const __m256i codes = _mm256_i32gather_epi32(packed_trits.data(), indices, 4);
                    for (u32 t = 0; t < 5; ++t) {
                        const __m256i q = _mm256_sub_epi32(
                            _mm256_and_si256(_mm256_srli_epi32(codes, 2 * t), mask3), one);
                        const __m256 wt = _mm256_mul_ps(_mm256_cvtepi32_ps(q), dv);
                        __m256* aa = (t & 3u) == 0 ? &a0 : (t & 3u) == 1 ? &a1 :
                                     (t & 3u) == 2 ? &a2 : &a3;
                        *aa = _mm256_fmadd_ps(wt, _mm256_loadu_ps(xb0 + 16 * t + 8 * half), *aa);
                        if (has_t1) {
                            __m256* bb = (t & 3u) == 0 ? &b0 : (t & 3u) == 1 ? &b1 :
                                         (t & 3u) == 2 ? &b2 : &b3;
                            *bb = _mm256_fmadd_ps(wt, _mm256_loadu_ps(xb1 + 16 * t + 8 * half), *bb);
                        }
                    }
                }
                const __m128i raw = _mm_loadl_epi64(
                    reinterpret_cast<const __m128i*>(row[b].qs + 16));
                const __m256i indices = _mm256_cvtepu8_epi32(raw);
                const __m256i codes = _mm256_i32gather_epi32(packed_trits.data(), indices, 4);
                for (u32 t = 0; t < 5; ++t) {
                    const __m256i q = _mm256_sub_epi32(
                        _mm256_and_si256(_mm256_srli_epi32(codes, 2 * t), mask3), one);
                    const __m256 wt = _mm256_mul_ps(_mm256_cvtepi32_ps(q), dv);
                    __m256* aa = (t & 3u) == 0 ? &a0 : (t & 3u) == 1 ? &a1 :
                                 (t & 3u) == 2 ? &a2 : &a3;
                    *aa = _mm256_fmadd_ps(wt, _mm256_loadu_ps(xb0 + 80 + 8 * t), *aa);
                    if (has_t1) {
                        __m256* bb = (t & 3u) == 0 ? &b0 : (t & 3u) == 1 ? &b1 :
                                     (t & 3u) == 2 ? &b2 : &b3;
                        *bb = _mm256_fmadd_ps(wt, _mm256_loadu_ps(xb1 + 80 + 8 * t), *bb);
                    }
                }
                for (u32 h = 0; h < 2; ++h) {
                    const i32 p = packed_trits[row[b].qh[h]];
                    for (u32 t = 0; t < 4; ++t) {
                        const f32 q = static_cast<f32>(((p >> (2 * t)) & 3) - 1) * d;
                        tail0 += q * xb0[120 + h + 2 * t];
                        if (has_t1) tail1 += q * xb1[120 + h + 2 * t];
                    }
                }
            }
            y[static_cast<u64>(t0) * ystride + row0 + r] =
                hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) + tail0;
            if (has_t1)
                y[static_cast<u64>(t0 + 1) * ystride + row0 + r] =
                    hsum256(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3))) + tail1;
        }
    }
}

// ROCmFP4 GEMV (dual UE4M3 half-scales) and ROCmFP4_FAST (single scale).
MOKSHA_AVX2 void gemv_rocmfp4(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_rocmfp4* W = static_cast<const block_rocmfp4*>(w);
    const u32 nb = cols / QK;
    const __m128i lut = _mm_setr_epi8(
        kRocmFp4Values[0], kRocmFp4Values[1], kRocmFp4Values[2], kRocmFp4Values[3],
        kRocmFp4Values[4], kRocmFp4Values[5], kRocmFp4Values[6], kRocmFp4Values[7],
        kRocmFp4Values[8], kRocmFp4Values[9], kRocmFp4Values[10], kRocmFp4Values[11],
        kRocmFp4Values[12], kRocmFp4Values[13], kRocmFp4Values[14], kRocmFp4Values[15]);
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (u32 r = 0; r < rows; ++r) {
        const block_rocmfp4* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            __m128i lo = _mm_and_si128(raw, mask);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
            __m128i lv = _mm_shuffle_epi8(lut, lo);
            __m128i hv = _mm_shuffle_epi8(lut, hi);
            const f32* xb = x + static_cast<u64>(b) * QK;
            __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lv)), _mm256_set1_ps(ue4m3_to_fp32(row[b].e[0])));
            __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lv, 8))), _mm256_set1_ps(ue4m3_to_fp32(row[b].e[0])));
            acc = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xb + 0), acc);
            acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), acc);
            __m256 g0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hv)), _mm256_set1_ps(ue4m3_to_fp32(row[b].e[1])));
            __m256 g1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hv, 8))), _mm256_set1_ps(ue4m3_to_fp32(row[b].e[1])));
            acc = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xb + 16), acc);
            acc = _mm256_fmadd_ps(g1, _mm256_loadu_ps(xb + 24), acc);
        }
        y[r] = hsum256(acc);
    }
}

MOKSHA_AVX2 void gemv_rocmfp4_fast(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_rocmfp4_fast* W = static_cast<const block_rocmfp4_fast*>(w);
    const u32 nb = cols / QK;
    const __m128i lut = _mm_setr_epi8(
        kRocmFp4Values[0], kRocmFp4Values[1], kRocmFp4Values[2], kRocmFp4Values[3],
        kRocmFp4Values[4], kRocmFp4Values[5], kRocmFp4Values[6], kRocmFp4Values[7],
        kRocmFp4Values[8], kRocmFp4Values[9], kRocmFp4Values[10], kRocmFp4Values[11],
        kRocmFp4Values[12], kRocmFp4Values[13], kRocmFp4Values[14], kRocmFp4Values[15]);
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (u32 r = 0; r < rows; ++r) {
        const block_rocmfp4_fast* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            __m128i lo = _mm_and_si128(raw, mask);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
            __m128i lv = _mm_shuffle_epi8(lut, lo);
            __m128i hv = _mm_shuffle_epi8(lut, hi);
            const f32* xb = x + static_cast<u64>(b) * QK;
            __m256 dv = _mm256_set1_ps(ue4m3_to_fp32(row[b].e));
            __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lv)), dv);
            __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lv, 8))), dv);
            acc = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xb + 0), acc);
            acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), acc);
            __m256 g0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hv)), dv);
            __m256 g1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hv, 8))), dv);
            acc = _mm256_fmadd_ps(g0, _mm256_loadu_ps(xb + 16), acc);
            acc = _mm256_fmadd_ps(g1, _mm256_loadu_ps(xb + 24), acc);
        }
        y[r] = hsum256(acc);
    }
}

// ---------------------------------------------------------------------------
// IQ2_S / IQ2_XS / IQ2_XXS / IQ1_S / Q2_0. None of these had a vector kernel:
// every GEMV fell through to matvec_scalar, which dequantized a 256-element
// block into f32 one element at a time. In inkling2_loop that is the whole
// routed-expert path, 663 MiB of the 2670 MiB a token streams, and ~90% of its
// time. The grid index is still one table lookup per 8 weights (that is the
// format); the sign flip, the widening and the multiply-accumulate are vector.
namespace {

MOKSHA_AVX2 inline __m256 iq_dot8(__m256 acc, const u8* grid, u8 signs, f32 dl, const f32* xb) {
    const __m128i g = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(grid));
    const __m128i masks = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iqt::kmask_iq2xs));
    const __m128i bits = _mm_and_si128(_mm_set1_epi8(static_cast<char>(signs)), masks);
    const __m128i zero = _mm_setzero_si128();
    // pSignb control: 0x01 keeps a lane, 0xFF negates it.
    const __m128i clear = _mm_cmpeq_epi8(bits, zero);
    const __m128i ctrl = _mm_or_si128(_mm_and_si128(clear, _mm_set1_epi8(1)),
                                      _mm_andnot_si128(clear, _mm_set1_epi8(-1)));
    const __m256 fv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_sign_epi8(g, ctrl)));
    return _mm256_fmadd_ps(_mm256_mul_ps(fv, _mm256_set1_ps(dl)), _mm256_loadu_ps(xb), acc);
}

}  // namespace

MOKSHA_AVX2 void gemv_iq2_s(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK_K != 0) {
        matvec_scalar(TensorType::IQ2_S, w, x, y, rows, cols);
        return;
    }
    const block_iq2_s* W = static_cast<const block_iq2_s*>(w);
    const u32 nb = cols / QK_K;
    for (u32 r = 0; r < rows; ++r) {
        const block_iq2_s* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const u8* qs = row[b].qs;
            const u8* signs = qs + QK_K / 8;
            const f32* xb = x + static_cast<u64>(b) * QK_K;
            for (u32 ib = 0; ib < QK_K / 32; ++ib) {
                const f32 db0 = d * (0.5f + f32(row[b].scales[ib] & 0x0F)) * 0.25f;
                const f32 db1 = d * (0.5f + f32(row[b].scales[ib] >> 4)) * 0.25f;
                for (u32 l = 0; l < 4; ++l) {
                    const u32 gi = u32(qs[l]) | ((u32(row[b].qh[ib]) << (8 - 2 * l)) & 0x300);
                    acc = iq_dot8(acc, reinterpret_cast<const u8*>(iqt::iq2s_grid + gi), signs[l],
                                  l < 2 ? db0 : db1, xb + ib * 32 + l * 8);
                }
                qs += 4;
                signs += 4;
            }
        }
        y[r] = hsum256(acc);
    }
}

MOKSHA_AVX2 void gemv_iq2_xs(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK_K != 0) {
        matvec_scalar(TensorType::IQ2_XS, w, x, y, rows, cols);
        return;
    }
    const block_iq2_xs* W = static_cast<const block_iq2_xs*>(w);
    const u32 nb = cols / QK_K;
    for (u32 r = 0; r < rows; ++r) {
        const block_iq2_xs* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const f32* xb = x + static_cast<u64>(b) * QK_K;
            for (u32 ib = 0; ib < QK_K / 32; ++ib) {
                const f32 db0 = d * (0.5f + f32(row[b].scales[ib] & 0x0F)) * 0.25f;
                const f32 db1 = d * (0.5f + f32(row[b].scales[ib] >> 4)) * 0.25f;
                for (u32 l = 0; l < 4; ++l) {
                    const u16 q = row[b].qs[4 * ib + l];
                    acc = iq_dot8(acc, reinterpret_cast<const u8*>(iqt::iq2xs_grid + (q & 511)),
                                  iqt::ksigns_iq2xs[q >> 9], l < 2 ? db0 : db1,
                                  xb + ib * 32 + l * 8);
                }
            }
        }
        y[r] = hsum256(acc);
    }
}

MOKSHA_AVX2 void gemv_iq2_xxs(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK_K != 0) {
        matvec_scalar(TensorType::IQ2_XXS, w, x, y, rows, cols);
        return;
    }
    const block_iq2_xxs* W = static_cast<const block_iq2_xxs*>(w);
    const u32 nb = cols / QK_K;
    for (u32 r = 0; r < rows; ++r) {
        const block_iq2_xxs* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const f32* xb = x + static_cast<u64>(b) * QK_K;
            for (u32 ib = 0; ib < QK_K / 32; ++ib) {
                u32 aux32[2];
                std::memcpy(aux32, row[b].qs + 4 * ib, 2 * sizeof(u32));
                const u8* aux8 = reinterpret_cast<const u8*>(aux32);
                const f32 db = d * (0.5f + f32(aux32[1] >> 28)) * 0.25f;
                for (u32 l = 0; l < 4; ++l) {
                    acc = iq_dot8(acc, reinterpret_cast<const u8*>(iqt::iq2xxs_grid + aux8[l]),
                                  iqt::ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127], db,
                                  xb + ib * 32 + l * 8);
                }
            }
        }
        y[r] = hsum256(acc);
    }
}

MOKSHA_AVX2 void gemv_iq1_s(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK_K != 0) {
        matvec_scalar(TensorType::IQ1_S, w, x, y, rows, cols);
        return;
    }
    const block_iq1_s* W = static_cast<const block_iq1_s*>(w);
    const u8* grid_base = reinterpret_cast<const u8*>(kIq1sGrid);
    const u32 nb = cols / QK_K;
    for (u32 r = 0; r < rows; ++r) {
        const block_iq1_s* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const u8* qs = row[b].qs;
            const f32* xb = x + static_cast<u64>(b) * QK_K;
            for (u32 ib = 0; ib < QK_K / 32; ++ib) {
                const u16 qh = row[b].qh[ib];
                const f32 dl = d * (2.0f * f32((qh >> 12) & 7) + 1.0f);
                const __m256 delta = _mm256_set1_ps((qh & 0x8000) ? -0.125f : 0.125f);
                const __m256 dv = _mm256_set1_ps(dl);
                for (u32 l = 0; l < 4; ++l) {
                    const u32 gi = (u32(qs[l]) | ((u32(qh >> (3 * l)) & 7) << 8)) * 8u;
                    const __m128i g = _mm_loadl_epi64(
                        reinterpret_cast<const __m128i*>(grid_base + gi));
                    const __m256 fv = _mm256_add_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(g)), delta);
                    acc = _mm256_fmadd_ps(_mm256_mul_ps(fv, dv),
                                          _mm256_loadu_ps(xb + ib * 32 + l * 8), acc);
                }
                qs += 4;
            }
        }
        y[r] = hsum256(acc);
    }
}

// Q2_0: 64 elements per 18-byte block, four 2-bit codes per byte, value
// (code - 1) * d. The codes are unpacked to element order with three rounds of
// interleave, then 64 int8 -> f32 in eight vector lanes.
MOKSHA_AVX2 void gemv_q2_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (cols % QK2_0 != 0) {
        matvec_scalar(TensorType::Q2_0, w, x, y, rows, cols);
        return;
    }
    const block_q2_0* W = static_cast<const block_q2_0*>(w);
    const u32 nb = cols / QK2_0;
    const __m128i two = _mm_set1_epi8(3);
    const __m128i one = _mm_set1_epi8(1);
    for (u32 r = 0; r < rows; ++r) {
        const block_q2_0* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            const __m128i t0 = _mm_and_si128(q, two);
            const __m128i t1 = _mm_and_si128(_mm_srli_epi16(q, 2), two);
            const __m128i t2 = _mm_and_si128(_mm_srli_epi16(q, 4), two);
            const __m128i t3 = _mm_and_si128(_mm_srli_epi16(q, 6), two);
            const __m128i lo01 = _mm_unpacklo_epi8(t0, t1), hi01 = _mm_unpackhi_epi8(t0, t1);
            const __m128i lo23 = _mm_unpacklo_epi8(t2, t3), hi23 = _mm_unpackhi_epi8(t2, t3);
            const __m128i parts[4] = {_mm_unpacklo_epi16(lo01, lo23), _mm_unpackhi_epi16(lo01, lo23),
                                      _mm_unpacklo_epi16(hi01, hi23), _mm_unpackhi_epi16(hi01, hi23)};
            const __m256 dv = _mm256_set1_ps(half_to_float(row[b].d));
            const f32* xb = x + static_cast<u64>(b) * QK2_0;
            for (u32 k = 0; k < 4; ++k) {
                const __m128i v = _mm_sub_epi8(parts[k], one);
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
                acc = _mm256_fmadd_ps(_mm256_mul_ps(f0, dv), _mm256_loadu_ps(xb + k * 16), acc);
                const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
                acc = _mm256_fmadd_ps(_mm256_mul_ps(f1, dv),
                                      _mm256_loadu_ps(xb + k * 16 + 8), acc);
            }
        }
        y[r] = hsum256(acc);
    }
}

}  // namespace moksha::kern::avx2

#endif  // __x86_64__ || _M_X64
