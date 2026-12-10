// MOKSHA — grouped-token K-quant GEMV parity.
//
// gemv_q4_K_q_nt / gemv_q6_K_q_nt serve 2..4 tokens from one read of a weight
// matrix (the grouped prefill expert step). Each token's row must be
// BIT-IDENTICAL to that token's single-token result: nt == 1 forwards to
// gemv_q4_K_q / gemv_q6_K_q, so calling the same entry point with nt == 1 and
// one token is the single-token kernel. The comparison is on raw f32 bits, not
// a tolerance: a reordered add or a wrong scale shows up as a mismatch, and the
// grouped path is then covered by something other than the end-to-end
// fingerprints.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "kernels/kernels.h"

using namespace moksha;

namespace {
struct Lcg {
    u64 s = 0x2545F4914F6CDD1Dull;
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    f32 sym(f32 scale) {
        const f32 u = static_cast<f32>((next() >> 40) & 0xFFFFFFu) / 16777215.0f;
        return (u * 2.0f - 1.0f) * scale;
    }
};

int g_fails = 0;

using NtFn = void (*)(const void* w, const block_q8_0* const* xq, const i32* const* sums16,
                      f32* const* y, u32 rows, u32 cols, u32 nt);

// One call of the entry point: `nt` tokens starting at `t0`, `rows` weight rows
// starting at `row0`. Returns y[token][row].
std::vector<std::vector<f32>> run(NtFn fn, const void* w, u32 row_bytes, u32 row0, u32 rows,
                                  u32 cols, const std::vector<block_q8_0>& xq,
                                  const std::vector<i32>& sums, u32 nt, u32 t0) {
    const u64 nbq = cols / QK;  // Q8_0 activation blocks per token
    std::vector<const block_q8_0*> pxq(nt);
    std::vector<const i32*> psum(nt);
    std::vector<std::vector<f32>> y(nt, std::vector<f32>(rows));
    std::vector<f32*> py(nt);
    for (u32 t = 0; t < nt; ++t) {
        pxq[t] = xq.data() + (t0 + t) * nbq;
        psum[t] = sums.data() + (t0 + t) * 2 * nbq;
        py[t] = y[t].data();
    }
    const u8* base = static_cast<const u8*>(w) + static_cast<u64>(row0) * row_bytes;
    fn(base, pxq.data(), psum.data(), py.data(), rows, cols, nt);
    return y;
}

void check(const char* tag, NtFn fn, const void* w, u32 row_bytes, u32 row0, u32 rows, u32 cols,
           const std::vector<block_q8_0>& xq, const std::vector<i32>& sums, u32 nt) {
    const auto got = run(fn, w, row_bytes, row0, rows, cols, xq, sums, nt, 0);
    bool ok = true;
    u32 bad_t = 0, bad_r = 0;
    f32 bad_ref = 0.0f, bad_got = 0.0f;
    for (u32 t = 0; t < nt && ok; ++t) {
        const auto ref = run(fn, w, row_bytes, row0, rows, cols, xq, sums, 1, t)[0];
        for (u32 r = 0; r < rows; ++r) {
            if (std::memcmp(&ref[r], &got[t][r], sizeof(f32)) != 0) {
                ok = false;
                bad_t = t;
                bad_r = r;
                bad_ref = ref[r];
                bad_got = got[t][r];
                break;
            }
        }
    }
    std::printf("%-5s nt=%u row0=%u rows=%u -> ", tag, nt, row0, rows);
    if (ok) {
        std::printf("bits equal\n");
    } else {
        std::printf("MISMATCH token %u row %u: single %.9g grouped %.9g\n", bad_t, bad_r, bad_ref,
                    bad_got);
        ++g_fails;
    }
}
}  // namespace

int main() {
    std::printf("kernels: %s\n", kern::table().isa);
    const u32 cols = 16 * QK_K;  // 4096: multi-super-block rows
    const u32 rows = 5;
    const u32 ntokens = 4;
    const u64 nbq = cols / QK;
    Lcg rng;

    // Four independent activations, one per token, each quantized with the same
    // Q8_0 helper the engine uses. Different scales per token, so a kernel that
    // reuses token 0's activation scale cannot pass.
    std::vector<f32> x(static_cast<u64>(ntokens) * cols);
    std::vector<block_q8_0> xq(ntokens * nbq);
    std::vector<i32> sums(ntokens * 2 * nbq);
    for (u32 t = 0; t < ntokens; ++t) {
        const f32 scale = 0.1f * static_cast<f32>(t + 1);
        f32* xt = x.data() + static_cast<u64>(t) * cols;
        for (u32 i = 0; i < cols; ++i) xt[i] = rng.sym(scale);
        kern::box::quantize_q8_0_sums(xt, xq.data() + t * nbq, sums.data() + t * 2 * nbq, cols);
    }

    // Q4_K: random nibbles and random 6-bit scales, as in test_kquant.
    const u32 nb_k = cols / QK_K;
    std::vector<block_q4_K> w4(rows * nb_k);
    for (auto& b : w4) {
        b.d = float_to_half(0.01f);
        b.dmin = float_to_half(0.005f);
        for (auto& s : b.scales) s = static_cast<u8>(rng.next() & 0xFF);
        for (auto& v : b.qs) v = static_cast<u8>(rng.next() & 0xFF);
    }
    check("q4_k", kern::box::gemv_q4_K_q_nt, w4.data(), sizeof(block_q4_K) * nb_k, 0, rows, cols,
          xq, sums, 2);
    check("q4_k", kern::box::gemv_q4_K_q_nt, w4.data(), sizeof(block_q4_K) * nb_k, 0, rows, cols,
          xq, sums, 3);
    check("q4_k", kern::box::gemv_q4_K_q_nt, w4.data(), sizeof(block_q4_K) * nb_k, 0, rows, cols,
          xq, sums, 4);
    // The engine hands the kernel a row-offset pointer and a shorter row range.
    check("q4_k", kern::box::gemv_q4_K_q_nt, w4.data(), sizeof(block_q4_K) * nb_k, 1, 3, cols, xq,
          sums, 3);

    // Q6_K: the routed down projection of a Q4_K_M file.
    std::vector<block_q6_K> w6(rows * nb_k);
    for (auto& b : w6) {
        b.d = float_to_half(0.01f);
        for (auto& v : b.ql) v = static_cast<u8>(rng.next() & 0xFF);
        for (auto& v : b.qh) v = static_cast<u8>(rng.next() & 0xFF);
        for (auto& s : b.scales) s = static_cast<i8>(static_cast<int>(rng.next() % 41) - 20);
    }
    check("q6_k", kern::box::gemv_q6_K_q_nt, w6.data(), sizeof(block_q6_K) * nb_k, 0, rows, cols,
          xq, sums, 2);
    check("q6_k", kern::box::gemv_q6_K_q_nt, w6.data(), sizeof(block_q6_K) * nb_k, 0, rows, cols,
          xq, sums, 3);
    check("q6_k", kern::box::gemv_q6_K_q_nt, w6.data(), sizeof(block_q6_K) * nb_k, 0, rows, cols,
          xq, sums, 4);
    check("q6_k", kern::box::gemv_q6_K_q_nt, w6.data(), sizeof(block_q6_K) * nb_k, 1, 3, cols, xq,
          sums, 3);

    std::printf("%s\n", g_fails ? "FAILED" : "PASSED");
    return g_fails ? 1 : 0;
}
