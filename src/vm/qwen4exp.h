// MOKSHA — qwen4exp (HF model_type qwen4_exp / P-EAGLE-style "Qwen4") primitives.
//
// qwen4exp keeps `hc` parallel residual streams [n_embd, hc] instead of one
// stream plus layer norms. Every sublayer is preceded by a hyper-connection
// mixer and followed by a scatter back into the streams:
//
//   hc_mix:     grouped RMSNorm per stream -> low-rank down (silu) -> up ->
//               sigmoid gate per stream -> mean over streams  = the sublayer input
//               plus `hc` scatter weights from the same down matrix's inject rows
//   hc_combine: stream[s] += sublayer_out * 2*sigmoid(inject[s])
//
// Provenance: the formulas and tensor split are taken from the GGUF-side
// description of the arch (llama.cpp src/models/qwen4exp.cpp, build_hc_mix /
// build_hc_combine, and the merged HC_ATTN_DOWN_INJECT tensor layout). The
// implementation here is written against that description, not copied from it.
//
// Weight layout convention: every matrix is row-major [rows][cols] f32 with the
// column index contiguous, matching the engine's Mat::cols/rows order (a GGUF
// tensor of ne = {cols, rows}). The converter folds each zero-centred gamma to
// (1 + w), so callers pass the stored vector unchanged.
#ifndef MOKSHA_VM_QWEN4EXP_H
#define MOKSHA_VM_QWEN4EXP_H

#include "core/types.h"

namespace moksha {
namespace qwen4 {

// x            [hc][n_embd]      residual streams, stream-major
// gamma        [hc][n_embd]      hc_*_norm, already folded to (1 + w)
// w_down_inject[low_rank + hc][hc*n_embd]  merged down | inject rows
// w_up         [hc*n_embd][low_rank]
// mixed        [n_embd]          what the sublayer (attention or MoE) reads
// inject       [hc]              scatter weights for hc_combine
void hc_mix(const f32* x, u32 hc, u32 n_embd, const f32* gamma, const f32* w_down_inject,
            u32 low_rank, const f32* w_up, f32 rms_eps, f32* mixed, f32* inject);

// residual[s] += block_out * 2*sigmoid(inject[s]) for every stream.
void hc_combine(f32* residual, const f32* block_out, const f32* inject, u32 hc, u32 n_embd);

// The initial residual: hc identical copies of the token embedding.
void hc_init(const f32* embd, u32 hc, u32 n_embd, f32* residual);

// Mean over the streams, i.e. what the logits head is fed after the last layer.
void hc_stream_mean(const f32* residual, u32 hc, u32 n_embd, f32* out);

}  // namespace qwen4
}  // namespace moksha

#endif  // MOKSHA_VM_QWEN4EXP_H
