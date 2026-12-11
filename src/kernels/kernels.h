// MOKSHA — quantized GEMV kernel dispatch table + shared math primitives.
#ifndef MOKSHA_KERNELS_KERNELS_H
#define MOKSHA_KERNELS_KERNELS_H

#include "core/types.h"

namespace moksha::kern {

// y[rows] = W[rows x cols] * x[cols]. W is in the given GGML quant format and
// rows are contiguous (row r starts at w + r * row_bytes(cols)).
using GemvFn = void (*)(const void* w, const f32* x, f32* y, u32 rows, u32 cols);

struct KernelTable {
    GemvFn gemv[256] = {nullptr};  // indexed by GGML TensorType id (includes PTQ1_0 = 143)
    const char* isa = "scalar";
    bool avx2 = false;
    bool avx_vnni = false;
    bool ptq1_avx512 = false;
    bool ptq1_gemv_rows2 = false;
    bool ptq1_gemm_tile4 = false;
};

const KernelTable& table();

bool has_gemv(TensorType t);
void matvec(TensorType t, const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void matvec_scalar(TensorType t, const void* w, const f32* x, f32* y, u32 rows, u32 cols);
// Scalar reference entry point for one type (used by the dispatch table + Gate A).
GemvFn scalar_gemv(TensorType t);

// Convert one row of `n` elements from `t` to f32 (n block aligned).
void dequant_row(TensorType t, const void* src, f32* dst, u32 n);

// AVX2 kernels (runtime dispatched; no AVX-512 anywhere).
namespace avx2 {
void gemv_f32(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_f16(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_bf16(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q8_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q4_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q4_1(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q4_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q6_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q5_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_iq4_nl(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q2_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_mxfp4(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_rocmfp4(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_rocmfp4_fast(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_iq4_xs(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_iq2_s(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_iq2_xs(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_iq2_xxs(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_iq1_s(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q2_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_nvfp4(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
// ARD Track A: sparse NVFP4 GEMV. Only the `nnz` listed (index,value) pairs of
// the down-input are touched, so ~89% of the weight bytes / FMAs are skipped
// (ReLU² FFNs are ~89% exact-zero). x is unused except for API symmetry.
void gemv_nvfp4_sparse(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                       const u32* nz_idx, const f32* nz_val, u32 nnz);
void gemv_q1_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_pq2_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemm_q1_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols, u32 n_tokens,
                  u32 row0, u32 y_rows);
// The 4-bit and 5-bit block types descend to an int8 dot, so the activation
// side is quantised once per gemm() call and shared by every worker. Layout is
// block-major: d and sx are [block][token], one run per weight block.
struct Int8Side {
    const i8* q = nullptr;
    const f32* d = nullptr;
    const i32* sx = nullptr;
    // d[b][t] * sx[b][t], precomputed once per gemm call. The block correction
    // term (q4_0: -8*d*dx*sum, q4_1: +m*dx*sum) then costs one multiply and one
    // add per token per block instead of five scalar operations.
    const f32* prod = nullptr;
};
void quantize_int8_side(const f32* x, i8* q, f32* d, i32* sx, u32 cols, u32 n_tokens);
void gemm_q4_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols, u32 n_tokens,
               u32 row0, u32 y_rows, const Int8Side* side = nullptr);
void gemm_q4_1(const void* w, const f32* x, f32* y, u32 rows, u32 cols, u32 n_tokens,
               u32 row0, u32 y_rows, const Int8Side* side = nullptr);
void gemm_q5_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols, u32 n_tokens,
               u32 row0, u32 y_rows, const Int8Side* side = nullptr);
void attn_av_row(const f32* p, const f32* vb, u64 vs, f32* a, u32 hd, u32 nk);
void attn_av_quad(const f32* p0, const f32* p1, const f32* p2, const f32* p3, const f32* vb,
                  u64 vs, f32* a0, f32* a1, f32* a2, f32* a3, u32 hd, u32 nk);
void attn_av_pair(const f32* p0, const f32* p1, const f32* vb, u64 vs, f32* a0, f32* a1,
                  u32 hd, u32 nk);
void gemm_q8_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols, u32 n_tokens,
               u32 row0, u32 y_rows, const Int8Side* side = nullptr);
void gemm_q5_1(const void* w, const f32* x, f32* y, u32 rows, u32 cols, u32 n_tokens,
               u32 row0, u32 y_rows, const Int8Side* side = nullptr);
void gemv_ptq1_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_ptq1_0_avx512(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_ptq1_0_avx512_r2(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemm_ptq1_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols, u32 n_tokens,
                 u32 row0, u32 ystride);
void gemm_ptq1_0_avx512(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                        u32 n_tokens, u32 row0, u32 ystride);
void gemm_ptq1_0_avx512_t4(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                           u32 n_tokens, u32 row0, u32 ystride);
}  // namespace avx2

// zen3_box — the CPU "translation box": AVX2 integer-dot (vpmaddubsw /
// vpmaddwd) lowerings for every K-quant + legacy Q4_1/Q5_0/Q5_1. Zen3 has no
// AVX-VNNI (vpdpbusd), so the int8 dot is emulated with the AVX2 madd pair:
// weights stay unsigned (nibbles / biased codes, max 63) so the pairwise sums
// can never saturate int16, activations are quantized once to Q8_0, and the
// zero-point correction is a single scalar FMA per sub-block. Same signature
// as the avx2 kernels; dispatch prefers these where they exist.
namespace box {
void gemv_q8_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q4_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q4_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
// nt tokens (nt <= 4) share one read of a Q4_K matrix; each token's result is
// bit-identical to gemv_q4_K_q for that token. xq/sums come from
// quantize_q8_0_sums, one set per token.
void gemv_q4_K_q_nt(const void* w, const block_q8_0* const* xq, const i32* const* sums16,
                    f32* const* y, u32 rows, u32 cols, u32 nt);
// The same for Q6_K (the routed down projection on a Q4_K_M file).
void gemv_q6_K_q_nt(const void* w, const block_q8_0* const* xq, const i32* const* sums16,
                    f32* const* y, u32 rows, u32 cols, u32 nt);
void gemv_q4_1(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q5_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q5_1(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q5_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q6_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q2_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q3_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_iq2_s(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q2_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);

// Pre-quantized integer GEMV: the caller quantizes the activation ONCE with
// quantize_q8_0_sums() and every row-chunk (thread task) reuses it. This is
// the decode path: without it each thread task re-quantizes the same vector
// (64 tasks x 16us of scalar lrintf per GEMV on a 16-core Zen3).
// xq holds cols/32 Q8_0 blocks, sums16 holds cols/16 int32 sub-block sums.
// Returns false when the type has no integer lowering or cols is misaligned
// (caller must fall back to matvec / scalar).
bool supports_q(TensorType t);
void quantize_q8_0_sums(const f32* x, block_q8_0* out, i32* sums16, u32 n);
bool gemv_q(TensorType t, const void* w, const block_q8_0* xq, const i32* sums16,
            f32* y, u32 rows, u32 cols);
void matmul_q4_K_batch(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                       u32 n_tokens);
void matmul_q4_K_batch_rows(const void* w, const f32* x, f32* y, u32 row0, u32 rown,
                            u32 cols, u32 n_tokens, u32 ystride);
// Batched prefill: Y[n_tokens x rows] = W[rows x cols] * X[n_tokens x cols]^T.
void matmul_q8_0_batch(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                       u32 n_tokens);
// Row-range batch GEMM (threaded entry): computes rows [row0,row0+rown) of a
// [ystride x n_tokens] token-major output. Weight base points at row0.
void matmul_q8_0_batch_rows(const void* w, const f32* x, f32* y, u32 row0, u32 rown,
                            u32 cols, u32 n_tokens, u32 ystride);
// Vectorized math (vrsqrtps/rcpps+Newton, vmaxps). kern::rmsnorm /
// kern::softmax_inplace forward here when AVX2 is present.
void rmsnorm(f32* out, const f32* x, const f32* w, u32 n, f32 eps);
void softmax_inplace(f32* x, u32 n);
void exp_neg_inplace(f32* x, u32 n);
void swiglu(f32* out, const f32* gate, const f32* up, u32 n);
void swiglu_oai(f32* out, const f32* gate, const f32* up, u32 n);
// SITU (Inkling's expert activation): (gb*tanh(g/gb) * sigmoid(g)) * (ub*tanh(u/ub)),
// with g = gate*scale and u = up*scale. Two tanh and one exp per element, which is
// why it is a kernel and not an inline loop.
void situ(f32* out, const f32* gate, const f32* up, u32 n, f32 scale, f32 gate_beta, f32 up_beta);
}  // namespace box

// Shared math -----------------------------------------------------------------
f32 dot_f32(const f32* a, const f32* b, u32 n);
void rmsnorm(f32* out, const f32* x, const f32* w, u32 n, f32 eps);
void softmax_inplace(f32* x, u32 n);
void exp_neg_inplace(f32* x, u32 n);
void swiglu(f32* out, const f32* gate, const f32* up, u32 n);
void swiglu_oai(f32* out, const f32* gate, const f32* up, u32 n);
void situ(f32* out, const f32* gate, const f32* up, u32 n, f32 scale, f32 gate_beta, f32 up_beta);
// `adjacent` picks ggml's ROPE_TYPE_NORM pairing (pairs of consecutive head
// values, the llama family) over the NEOX half-split pairing (i, i + head_dim/2).
// See ModelConfig::rope_norm: the architecture decides, not the kernel.
void rope_inplace(f32* q, f32* k, u32 n_head, u32 n_head_kv, u32 head_dim, u32 pos,
                  f32 theta, bool adjacent = false);
void rope_inplace_yarn(f32* q, f32* k, u32 n_head, u32 n_head_kv, u32 head_dim, u32 pos,
                       f32 theta, f32 freq_scale, f32 corr0, f32 corr1, f32 ext_factor,
                       f32 mscale);
void vec_add(f32* dst, const f32* src, u32 n);
void vec_scale(f32* dst, f32 s, u32 n);
void vec_copy(f32* dst, const f32* src, u32 n);
void quantize_q8_0_row(const f32* x, block_q8_0* out, u32 n);
void quantize_q4_0_row(const f32* x, block_q4_0* out, u32 nblocks);

}  // namespace moksha::kern

#endif  // MOKSHA_KERNELS_KERNELS_H
