// MOKSHA — quantized GEMV kernel dispatch table + shared math primitives.
#ifndef MOKSHA_KERNELS_KERNELS_H
#define MOKSHA_KERNELS_KERNELS_H

#include "core/types.h"

namespace moksha::kern {

// y[rows] = W[rows x cols] * x[cols]. W is in the given GGML quant format and
// rows are contiguous (row r starts at w + r * row_bytes(cols)).
using GemvFn = void (*)(const void* w, const f32* x, f32* y, u32 rows, u32 cols);

struct KernelTable {
    GemvFn gemv[128] = {nullptr};  // indexed by TensorType id (max id 108)
    const char* isa = "scalar";
    bool avx2 = false;
    bool avx_vnni = false;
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
void gemv_nvfp4(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
// ARD Track A: sparse NVFP4 GEMV. Only the `nnz` listed (index,value) pairs of
// the down-input are touched, so ~89% of the weight bytes / FMAs are skipped
// (ReLU² FFNs are ~89% exact-zero). x is unused except for API symmetry.
void gemv_nvfp4_sparse(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                       const u32* nz_idx, const f32* nz_val, u32 nnz);
void gemv_q1_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
}  // namespace avx2

// zen3_box — the CPU "translation box": madd lowering for Q8_0/Q4_0 on AVX2
// (no VNNI). Same signature as the avx2 kernels; dispatch prefers these.
namespace box {
void gemv_q8_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q4_0(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
void gemv_q4_K(const void* w, const f32* x, f32* y, u32 rows, u32 cols);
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
void swiglu(f32* out, const f32* gate, const f32* up, u32 n);
void swiglu_oai(f32* out, const f32* gate, const f32* up, u32 n);
}  // namespace box

// Shared math -----------------------------------------------------------------
f32 dot_f32(const f32* a, const f32* b, u32 n);
void rmsnorm(f32* out, const f32* x, const f32* w, u32 n, f32 eps);
void softmax_inplace(f32* x, u32 n);
void swiglu(f32* out, const f32* gate, const f32* up, u32 n);
void swiglu_oai(f32* out, const f32* gate, const f32* up, u32 n);
void rope_inplace(f32* q, f32* k, u32 n_head, u32 n_head_kv, u32 head_dim, u32 pos,
                  f32 theta);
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
