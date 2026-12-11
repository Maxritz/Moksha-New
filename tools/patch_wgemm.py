"""Rewrite the Q4_0-only batched GEMM into a templated 4/5-bit family worker.

Run from the project root. It replaces the block from the tile comment to the
PQ2_0 section in src/kernels/x86_avx2.cpp.
"""
import io

P = 'src/kernels/x86_avx2.cpp'

NEW = r'''// The four legacy 4/5-bit blocks differ only in the value they carry:
//   Q4_0: nib*d - 8d        Q4_1: nib*d + m
//   Q5_0: q5*d - 16d        Q5_1: q5*d + m
// so one templated tile serves all of them on the same int8 dot.
enum class WKind { Q4_0, Q4_1, Q5_0, Q5_1 };

constexpr u32 kind_row_bytes(WKind k) {
    return k == WKind::Q4_0 ? 18u : k == WKind::Q4_1 ? 20u : k == WKind::Q5_0 ? 22u : 24u;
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
                                          const i32* xs, u32 cols, u32 nt, u32 t0, u32 r,
                                          f32* y, u32 row0, u32 y_rows) {
    constexpr u32 RB = kind_row_bytes(K);
    constexpr bool has_min = (K == WKind::Q4_1) || (K == WKind::Q5_1);
    constexpr bool is5 = (K == WKind::Q5_0) || (K == WKind::Q5_1);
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
    for (u32 b = 0; b < nb; ++b) {
        const u8* bp = rowp + static_cast<u64>(b) * RB;
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + RB - 16));
        const __m128i lo = _mm_and_si128(raw, mask);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
        __m256i w32 = _mm256_set_m128i(hi, lo);
        if constexpr (is5)
            w32 = _mm256_or_si256(w32, _mm256_slli_epi16(q5_high_mask(bp + qh_off), 4));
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
        const i32* sb = xs + static_cast<u64>(b) * nt + t0;
#pragma GCC unroll 16
        for (u32 q = 0; q < TN; ++q) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                xq + static_cast<u64>(t0 + q) * cols + static_cast<u64>(b) * QK));
            const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w32, xv), ones);
            const f32 sc = dw * db[q];
            acc[q] = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(s32), acc[q]);
            if constexpr (has_min)
                corr[q] += mw * db[q] * static_cast<f32>(sb[q]);
            else
                corr[q] -= kOff * sc * static_cast<f32>(sb[q]);
        }
    }
#pragma GCC unroll 16
    for (u32 q = 0; q < TN; ++q)
        y[static_cast<u64>(t0 + q) * y_rows + row0 + r] = hsum256(acc[q]) + corr[q];
}

template <WKind K>
MOKSHA_AVX2 static void gemm_kind(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                                  u32 n_tokens, u32 row0, u32 y_rows, const Int8Side* side) {
    constexpr u32 RB = kind_row_bytes(K);
    const u32 nb = cols / QK;
    const i8* xq = nullptr;
    const f32* xd = nullptr;
    const i32* xs = nullptr;
    if (side) {
        xq = side->q;
        xd = side->d;
        xs = side->sx;
    } else {
        g_q8.q.resize(static_cast<u64>(n_tokens) * cols);
        g_q8.d.resize(static_cast<u64>(n_tokens) * nb);
        g_q8.sx.resize(static_cast<u64>(n_tokens) * nb);
        quantize_side(x, g_q8.q.data(), g_q8.d.data(), g_q8.sx.data(), cols, n_tokens);
        xq = g_q8.q.data();
        xd = g_q8.d.data();
        xs = g_q8.sx.data();
    }
    constexpr u32 TB = 8;
    for (u32 r = 0; r < rows; ++r) {
        const u8* rowp = static_cast<const u8*>(w) + static_cast<u64>(r) * nb * RB;
        u32 t0 = 0;
        for (; t0 + TB <= n_tokens; t0 += TB)
            w_row_tile<TB, K>(rowp, nb, xq, xd, xs, cols, n_tokens, t0, r, y, row0, y_rows);
        switch (n_tokens - t0) {
            case 7: w_row_tile<7, K>(rowp, nb, xq, xd, xs, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 6: w_row_tile<6, K>(rowp, nb, xq, xd, xs, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 5: w_row_tile<5, K>(rowp, nb, xq, xd, xs, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 4: w_row_tile<4, K>(rowp, nb, xq, xd, xs, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 3: w_row_tile<3, K>(rowp, nb, xq, xd, xs, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 2: w_row_tile<2, K>(rowp, nb, xq, xd, xs, cols, n_tokens, t0, r, y, row0, y_rows); break;
            case 1: w_row_tile<1, K>(rowp, nb, xq, xd, xs, cols, n_tokens, t0, r, y, row0, y_rows); break;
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

MOKSHA_AVX2 void gemm_q5_1(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                           u32 n_tokens, u32 row0, u32 y_rows, const Int8Side* side) {
    gemm_kind<WKind::Q5_1>(w, x, y, rows, cols, n_tokens, row0, y_rows, side);
}

'''


def main() -> None:
    with io.open(P, encoding='utf-8', newline='') as f:
        s = f.read()
    a = s.index('// One tile of tokens against one weight row')
    b = s.index('// PQ2_0: the Q2_0 codec at group 128.')
    s = s[:a] + NEW + s[b:]
    s = s.replace('void quantize_q4_0_side(', 'void quantize_int8_side(')
    with io.open(P, 'w', encoding='utf-8', newline='') as f:
        f.write(s)
    print('kernel rewritten; q5_0 refs:', s.count('gemm_q5_0'))


main()
