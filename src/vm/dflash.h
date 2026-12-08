// MOKSHA — DSpark / DFlash block drafter (GGUF architecture `dflash`).
//
// The draft is a 3-layer block decoder that reuses its target's token embedding
// and LM head. One pass fills a block of `block_size` slots
// ([anchor, mask x (block_size-1)]) at consecutive positions and proposes one
// token per slot, so a single cheap forward can supply several candidates for
// the target to verify.
//
// Layout of the Inkling-2-Mini DSpark checkpoint (the variant implemented here):
//   * context: per layer, ctx_mix (softmaxed weights over the target taps) mixes
//     the target residuals, ctx_norm normalises it, and attn_k_ctx/attn_v_ctx
//     produce that layer's context K/V for every committed token. Context K is
//     per-head RMS-normed and rope-rotated at the token's own position; V is
//     not. markov_ctx_mix/markov_ctx_norm produce the same mix for the Markov
//     head.
//   * block: row 0 is the anchor token's embedding, rows 1..7 are mask_embd.
//     Each layer is rmsnorm -> q/k/v (per-head q/k norm, rotate-half rope at
//     the block position) -> non-causal attention over context+block (sliding
//     layers keep |q - k| < n_swa) -> o_proj -> residual -> rmsnorm -> SwiGLU ->
//     residual. Then output_norm, then the target's LM head.
//   * Markov head (semi-autoregressive, rank R = 256): with state s0 = 0 and
//     prev = anchor, for every slot i >= 1:
//       y   = joint_proj [s_{i-1}, markov_w1[prev], h_i, f_rnn] + b
//       g   = sigmoid(y[0:R]);  c = tanh(y[R:2R]);  s_i = g*s_{i-1} + (1-g)*c
//       m   = tanh(y[2R:3R])
//       logits_i = base_i + markov_w2 m + markov_w2.b + softcap
//       prev = argmax(logits_i)
//     so each proposal conditions on the previous one and the chain is greedy.
//
// Context rows are the committed tokens *before* the anchor, and slot i
// predicts the token at position (anchor position + i). Nothing here is
// approximate: the draft runs in f32 over the checkpoint's own quantized
// weights, and a proposal is only ever a candidate the target verifies.
#ifndef MOKSHA_VM_DFLASH_H
#define MOKSHA_VM_DFLASH_H

#include <vector>

#include "core/arena.h"
#include "core/types.h"
#include "gguf/gguf_reader.h"

namespace moksha {

class Dflash {
  public:
    Dflash() = default;
    Dflash(const Dflash&) = delete;
    Dflash& operator=(const Dflash&) = delete;

    static constexpr u32 kMaxTaps = 8;

    struct Params {
        u32 n_embd = 0, n_layer = 0, n_ff = 0;
        u32 n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
        u32 n_swa = 0;          // sliding window (0 = none)
        u32 block_size = 0;     // slots per block, anchor included
        u32 mask_token = 0;     // token id whose embedding is unused (mask rows are learned)
        u32 n_vocab = 0;
        u32 n_taps = 0;
        u32 tap[kMaxTaps] = {};      // 1-based target application index
        bool tap_final[kMaxTaps] = {};  // tap is the target's final normed row
        bool sliding[kMaxTaps] = {};    // per drafter layer
        bool from_anchor = false;       // slot 0 also proposes (sample_from_anchor)
        f32 rope_base = 10000.0f;
        f32 eps = 1e-6f;
        f32 softcap = 0.0f;
    };

    // Tensors the draft borrows from its target (no vocabulary of its own).
    struct Source {
        const void* embd = nullptr;
        TensorType embd_type = TensorType::Unknown;
        u32 embd_cols = 0;
        const void* head = nullptr;
        TensorType head_type = TensorType::Unknown;
        u32 head_rows = 0, head_cols = 0;
        // Optional batched GEMM owned by the target engine: one pass over the
        // head weights for all block slots instead of one pass per slot.
        void (*gemm)(void* ctx, TensorType t, const void* w, const f32* x, f32* y, u32 rows,
                     u32 cols, u32 nt) = nullptr;
        void* gemm_ctx = nullptr;
    };

    bool load(const char* path, char* err, u64 err_len);
    void reset();
    bool loaded() const { return ready_; }
    const Params& params() const { return p_; }
    // Accumulated propose() time by phase, for "where did the block go".
    struct Prof {
        f64 block_s = 0, head_s = 0, markov_s = 0, total_s = 0;
    };
    const Prof& prof() const { return prof_; }
    void clear_prof() { prof_ = Prof{}; }
    // Total applications the target runs; a tap equal to this is the final row.
    void shape_taps(u32 total_apps);
    void share(const Source& s) { src_ = s; }
    bool shared() const { return src_.embd && src_.head; }

    // Context storage for max_ctx committed tokens (context K/V per layer).
    bool reserve(u32 max_ctx, char* err, u64 err_len);
    void clear_context() { n_ctx_rows_ = 0; }
    u32 context_rows() const { return n_ctx_rows_; }
    // Feeds one committed token's tap features (n_taps * n_embd floats).
    void push(const f32* taps);

    // Proposes the tokens after `anchor`; returns how many were written.
    // The anchor is the last committed token, so the i-th proposal is the token
    // at position (anchor position + 1 + i).
    u32 propose(u32 anchor, u32* out);

    // Diagnostics from the last propose(): seconds spent and head-GEMV count.
    f64 last_seconds() const { return last_s_; }

  private:
    struct W {
        const void* p = nullptr;
        TensorType t = TensorType::Unknown;
        u32 rows = 0, cols = 0;
        bool ok() const { return p != nullptr; }
    };
    struct LayerW {
        W wq, wk, wv, wo, gate, up, down;
        W wk_ctx, wv_ctx, ctx_mix;
        W attn_norm, ffn_norm, q_norm, k_norm, k_ctx_norm, ctx_norm;
    };

    bool bind(W& w, const char* name, u32 cols, u32 rows, char* err, u64 err_len);
    bool bind_vec(W& w, const char* name, u32 n, char* err, u64 err_len);
    void mv(const W& w, const f32* x, f32* y) const;
    // nt activation rows through one weight pass (batched when the target
    // engine lends its GEMM).
    void mm(const W& w, const f32* x, f32* y, u32 nt) const;
    void rope(f32* v, u32 heads, u32 pos) const;
    void head_norm(f32* v, u32 heads, const f32* w) const;

    Arena meta_;
    GgufFile file_;
    Params p_;
    Source src_;
    LayerW l_[16];
    W mask_embd_, out_norm_, tok_norm_, ctx_mix_all_, ctx_norm_all_;
    W joint_proj_, joint_bias_, markov_w1_, markov_w2_, markov_w2_bias_;

    // Context K/V: per layer, max_ctx rows of n_head_kv * head_dim.
    std::vector<f32> ctx_k_[16], ctx_v_[16];
    std::vector<f32> f_ctx_;  // [n_embd] markov context row of the last context token
    u32 cap_ctx_ = 0;
    u32 n_ctx_rows_ = 0;  // all pushed rows
    bool ready_ = false;
    f64 last_s_ = 0.0;
    Prof prof_;

    // Block scratch, sized in reserve().
    std::vector<f32> x_, h_, hn_, hb_, q_, k_, v_, att_, o_, gate_, up_, base_;
    std::vector<f32> markov_state_, markov_prev_, joint_in_, joint_out_, bias_v_;
};

}  // namespace moksha

#endif  // MOKSHA_VM_DFLASH_H
