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

}  // namespace moksha::kern::avx2

#endif  // __x86_64__ || _M_X64
