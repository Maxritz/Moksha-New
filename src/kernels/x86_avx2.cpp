// MOKSHA — x86-64 AVX2/FMA kernels.
//
// 256-bit only. AVX-512 is detected but never emitted: the target envelope
// (Meteor/Arrow Lake 135H/235U) has no AVX-512 and downclocks on server parts.
// K-quant GEMV stays on the scalar oracle for now; f32/f16/bf16/Q8_0/Q4_0 use
// these routines.
// MSVC defines _M_X64 and never __x86_64__, but these kernels must exist on
// that target too: dispatch.cpp calls them unconditionally from the library.
#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <cmath>

#include "kernels/kernels.h"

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

// Dequantize 8 Q4_K nibbles (lo or hi) from 8 packed bytes into f32 = d*nib - m.
// `hi` selects the high nibble. `d`/`m` are the per-sub-block scale/min terms.
MOKSHA_AVX2 inline __m256 q4k_nib8(const u8* q, __m128i mask, bool hi, __m256 d, __m256 m) {
    __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q));
    __m128i nib = hi ? _mm_and_si128(_mm_srli_epi16(raw, 4), mask) : _mm_and_si128(raw, mask);
    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(nib));
    return _mm256_sub_ps(_mm256_mul_ps(vf, d), m);
}

// Dequantize 8 Q6_K 6-bit values (per-byte ql_shift/qh_shift) into f32 = (v-32)*scale.
// 16-bit right shifts are safe here because the per-byte masks (0x0f / 0x03) drop
// any bits that cross a byte boundary from the neighbouring lane.
MOKSHA_AVX2 inline __m256 q6_8(const u8* ql, const u8* qh, int ql_shift, int qh_shift,
                               __m256 scale) {
    __m128i a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql));
    __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh));
    __m128i lo = _mm_and_si128(_mm_srli_epi16(a, ql_shift), _mm_set1_epi8(0x0F));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(b, qh_shift), _mm_set1_epi8(0x03));
    hi = _mm_slli_epi16(hi, 4);
    __m128i v = _mm_or_si128(lo, hi);
    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
    vf = _mm256_sub_ps(vf, _mm256_set1_ps(32.0f));
    return _mm256_mul_ps(vf, scale);
}

// Dequantize 8 Q5_K values: 4-bit nibble (lo or hi) + 16 if qh bit `sk` is set,
// then f = v*d - m. `sk` is the per-block high-bit position (2*blk lo, 2*blk+1 hi).
MOKSHA_AVX2 inline __m256 q5_8(const u8* ql, const u8* qh, int sk, bool hi, __m256 d, __m256 m) {
    __m128i a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql));
    __m128i nib = hi ? _mm_and_si128(_mm_srli_epi16(a, 4), _mm_set1_epi8(0x0F))
                     : _mm_and_si128(a, _mm_set1_epi8(0x0F));
    __m128i bh = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh));
    __m128i bits = _mm_and_si128(_mm_srli_epi16(bh, sk), _mm_set1_epi8(0x01));
    bits = _mm_slli_epi16(bits, 4);
    __m128i v = _mm_or_si128(nib, bits);
    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
    return _mm256_sub_ps(_mm256_mul_ps(vf, d), m);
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
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const __m256 dv = _mm256_set1_ps(d);
            const f32* xb = x + static_cast<u64>(b) * QK;
            for (u32 g = 0; g < 4; ++g) {
                const __m256 qf = _mm256_mul_ps(load8_i8_as_f32(row[b].qs + g * 8), dv);
                acc = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xb + g * 8), acc);
            }
        }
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
    const __m128i mask = _mm_set1_epi8(0x0F);
    for (u32 r = 0; r < rows; ++r) {
        const block_q4_K* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const f32 dmin = half_to_float(row[b].dmin);
            const u8* q = row[b].qs;
            u32 is = 0;
            for (u32 blk = 0; blk < QK_K; blk += 64) {
                u8 sc = 0, m = 0;
                q4k_scale_min(static_cast<int>(is), row[b].scales, &sc, &m);
                const __m256 d1 = _mm256_set1_ps(d * f32(sc));
                const __m256 m1 = _mm256_set1_ps(dmin * f32(m));
                q4k_scale_min(static_cast<int>(is + 1), row[b].scales, &sc, &m);
                const __m256 d2 = _mm256_set1_ps(d * f32(sc));
                const __m256 m2 = _mm256_set1_ps(dmin * f32(m));
                const f32* xb = x + blk;
                // lo nibbles -> elements [blk, blk+32)
                acc = _mm256_fmadd_ps(q4k_nib8(q + 0, mask, false, d1, m1), _mm256_loadu_ps(xb + 0), acc);
                acc = _mm256_fmadd_ps(q4k_nib8(q + 8, mask, false, d1, m1), _mm256_loadu_ps(xb + 8), acc);
                acc = _mm256_fmadd_ps(q4k_nib8(q + 16, mask, false, d1, m1), _mm256_loadu_ps(xb + 16), acc);
                acc = _mm256_fmadd_ps(q4k_nib8(q + 24, mask, false, d1, m1), _mm256_loadu_ps(xb + 24), acc);
                // hi nibbles -> elements [blk+32, blk+64)
                acc = _mm256_fmadd_ps(q4k_nib8(q + 0, mask, true, d2, m2), _mm256_loadu_ps(xb + 32), acc);
                acc = _mm256_fmadd_ps(q4k_nib8(q + 8, mask, true, d2, m2), _mm256_loadu_ps(xb + 40), acc);
                acc = _mm256_fmadd_ps(q4k_nib8(q + 16, mask, true, d2, m2), _mm256_loadu_ps(xb + 48), acc);
                acc = _mm256_fmadd_ps(q4k_nib8(q + 24, mask, true, d2, m2), _mm256_loadu_ps(xb + 56), acc);
                q += 32;
                is += 2;
            }
        }
        y[r] = hsum256(acc);
    }
}

// Q6_K GEMV. Matches ref_scalar: 2 halves of 128; per half, 2 is-groups of 16;
// 4 output groups (q1..q4) each 16 wide with scales sc[is+{0,2,4,6}].
MOKSHA_AVX2 void gemv_q6_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q6_K* W = static_cast<const block_q6_K*>(w);
    const u32 nb = cols / QK_K;
    for (u32 r = 0; r < rows; ++r) {
        const block_q6_K* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const u8* ql = row[b].ql;
            const u8* qh = row[b].qh;
            const i8* sc = row[b].scales;
            const f32* xb = x + static_cast<u64>(b) * QK_K;
            for (u32 half = 0; half < 2; ++half) {
                const u8* qlh = ql + half * 64;
                const u8* qhh = qh + half * 32;
                const i8* sch = sc + half * 8;
                const f32* xh = xb + half * 128;
                for (u32 is = 0; is < 2; ++is) {
                    const u32 l0 = is * 16;
                    {   // q1 -> y[l]
                        const __m256 s = _mm256_set1_ps(d * f32(sch[is + 0]));
                        acc = _mm256_fmadd_ps(q6_8(qlh + l0, qhh + l0, 0, 0, s), _mm256_loadu_ps(xh + l0), acc);
                        acc = _mm256_fmadd_ps(q6_8(qlh + l0 + 8, qhh + l0 + 8, 0, 0, s), _mm256_loadu_ps(xh + l0 + 8), acc);
                    }
                    {   // q2 -> y[l+32]
                        const __m256 s = _mm256_set1_ps(d * f32(sch[is + 2]));
                        acc = _mm256_fmadd_ps(q6_8(qlh + l0 + 32, qhh + l0, 0, 2, s), _mm256_loadu_ps(xh + 32 + l0), acc);
                        acc = _mm256_fmadd_ps(q6_8(qlh + l0 + 40, qhh + l0 + 8, 0, 2, s), _mm256_loadu_ps(xh + 32 + l0 + 8), acc);
                    }
                    {   // q3 -> y[l+64]
                        const __m256 s = _mm256_set1_ps(d * f32(sch[is + 4]));
                        acc = _mm256_fmadd_ps(q6_8(qlh + l0, qhh + l0, 4, 4, s), _mm256_loadu_ps(xh + 64 + l0), acc);
                        acc = _mm256_fmadd_ps(q6_8(qlh + l0 + 8, qhh + l0 + 8, 4, 4, s), _mm256_loadu_ps(xh + 64 + l0 + 8), acc);
                    }
                    {   // q4 -> y[l+96]
                        const __m256 s = _mm256_set1_ps(d * f32(sch[is + 6]));
                        acc = _mm256_fmadd_ps(q6_8(qlh + l0 + 32, qhh + l0, 4, 6, s), _mm256_loadu_ps(xh + 96 + l0), acc);
                        acc = _mm256_fmadd_ps(q6_8(qlh + l0 + 40, qhh + l0 + 8, 4, 6, s), _mm256_loadu_ps(xh + 96 + l0 + 8), acc);
                    }
                }
            }
        }
        y[r] = hsum256(acc);
    }
}

// Q5_K GEMV. Like Q4_K but each 4-bit nibble gains a high bit from qh (bit 2*blk
// for the lo half, 2*blk+1 for the hi half); qh is reused across all 4 blocks.
MOKSHA_AVX2 void gemv_q5_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q5_K* W = static_cast<const block_q5_K*>(w);
    const u32 nb = cols / QK_K;
    for (u32 r = 0; r < rows; ++r) {
        const block_q5_K* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const f32 dmin = half_to_float(row[b].dmin);
            const u8* ql = row[b].qs;
            const u8* qh = row[b].qh;
            u32 is = 0;
            for (u32 blk = 0; blk < QK_K; blk += 64) {
                u8 sc = 0, m = 0;
                q4k_scale_min(static_cast<int>(is), row[b].scales, &sc, &m);
                const __m256 d1 = _mm256_set1_ps(d * f32(sc));
                const __m256 m1 = _mm256_set1_ps(dmin * f32(m));
                q4k_scale_min(static_cast<int>(is + 1), row[b].scales, &sc, &m);
                const __m256 d2 = _mm256_set1_ps(d * f32(sc));
                const __m256 m2 = _mm256_set1_ps(dmin * f32(m));
                const u32 bb = blk / 64;
                const int sk_lo = static_cast<int>(2 * bb);
                const int sk_hi = static_cast<int>(2 * bb + 1);
                const f32* xb = x + blk;
                acc = _mm256_fmadd_ps(q5_8(ql + 0, qh + 0, sk_lo, false, d1, m1), _mm256_loadu_ps(xb + 0), acc);
                acc = _mm256_fmadd_ps(q5_8(ql + 8, qh + 8, sk_lo, false, d1, m1), _mm256_loadu_ps(xb + 8), acc);
                acc = _mm256_fmadd_ps(q5_8(ql + 16, qh + 16, sk_lo, false, d1, m1), _mm256_loadu_ps(xb + 16), acc);
                acc = _mm256_fmadd_ps(q5_8(ql + 24, qh + 24, sk_lo, false, d1, m1), _mm256_loadu_ps(xb + 24), acc);
                acc = _mm256_fmadd_ps(q5_8(ql + 0, qh + 0, sk_hi, true, d2, m2), _mm256_loadu_ps(xb + 32), acc);
                acc = _mm256_fmadd_ps(q5_8(ql + 8, qh + 8, sk_hi, true, d2, m2), _mm256_loadu_ps(xb + 40), acc);
                acc = _mm256_fmadd_ps(q5_8(ql + 16, qh + 16, sk_hi, true, d2, m2), _mm256_loadu_ps(xb + 48), acc);
                acc = _mm256_fmadd_ps(q5_8(ql + 24, qh + 24, sk_hi, true, d2, m2), _mm256_loadu_ps(xb + 56), acc);
                ql += 32;
                is += 2;
            }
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
    for (u32 r = 0; r < rows; ++r) {
        const block_q2_K* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const f32 d = half_to_float(row[b].d);
            const f32 mn = half_to_float(row[b].dmin);
            const u8* q = row[b].qs;
            u32 is = 0;
            for (u32 blk = 0; blk < QK_K; blk += 128) {
                int shift = 0;
                for (u32 j = 0; j < 4; ++j) {
                    u8 sc = row[b].scales[is++];
                    const __m256 dl = _mm256_set1_ps(d * f32(sc & 0x0F));
                    const __m256 ml = _mm256_set1_ps(mn * f32(sc >> 4));
                    const f32* xb = x + blk + j * 32;
                    acc = _mm256_fmadd_ps(q2_8(q + 0, shift, dl, ml), _mm256_loadu_ps(xb + 0), acc);
                    acc = _mm256_fmadd_ps(q2_8(q + 8, shift, dl, ml), _mm256_loadu_ps(xb + 8), acc);
                    sc = row[b].scales[is++];
                    const __m256 dl2 = _mm256_set1_ps(d * f32(sc & 0x0F));
                    const __m256 ml2 = _mm256_set1_ps(mn * f32(sc >> 4));
                    acc = _mm256_fmadd_ps(q2_8(q + 16, shift, dl2, ml2), _mm256_loadu_ps(xb + 16), acc);
                    acc = _mm256_fmadd_ps(q2_8(q + 24, shift, dl2, ml2), _mm256_loadu_ps(xb + 24), acc);
                    shift += 2;
                }
                q += 32;
            }
        }
        y[r] = hsum256(acc);
    }
}

// MXFP4 GEMV: E8M0 scale (2^(e-127)) + E2M1 LUT.
MOKSHA_AVX2 void gemv_mxfp4(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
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
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const __m256 dv = _mm256_set1_ps(std::ldexp(1.0f, i32(row[b].e) - 127));
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            __m128i lo = _mm_and_si128(raw, mask);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
            __m128i lv = _mm_shuffle_epi8(lut, lo);
            __m128i hv = _mm_shuffle_epi8(lut, hi);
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

// Q1_0 GEMV: 128 sign bits -> ±d.
MOKSHA_AVX2 void gemv_q1_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const block_q1_0* W = static_cast<const block_q1_0*>(w);
    const u32 nb = cols / QK1_0;
    for (u32 r = 0; r < rows; ++r) {
        const block_q1_0* row = W + static_cast<u64>(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (u32 b = 0; b < nb; ++b) {
            const __m256 dv = _mm256_set1_ps(half_to_float(row[b].d));
            const f32* xb = x + static_cast<u64>(b) * QK1_0;
            for (u32 j = 0; j < QK1_0 / 8; ++j) {
                const u8 q = row[b].qs[j];
                i8 sgn8[8];
                for (u32 k = 0; k < 8; ++k) sgn8[k] = ((q >> k) & 1) ? -1 : 1;
                __m128i sv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sgn8));
                __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sv)), dv);
                acc = _mm256_fmadd_ps(v, _mm256_loadu_ps(xb + j * 8), acc);
            }
        }
        y[r] = hsum256(acc);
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

}  // namespace moksha::kern::avx2

#endif  // __x86_64__ || _M_X64
