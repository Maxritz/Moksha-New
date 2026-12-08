// MOKSHA — DSpark / DFlash block drafter (GGUF architecture `dflash`).
//
// The draft is a 3-layer block decoder that reuses its target's token embedding
// and LM head. One pass fills a block of `block_size` slots
// ([anchor, mask x (block_size-1)]) at consecutive positions and proposes one
// token per slot, so a single cheap forward can supply several candidates for
// the target to verify.
//
// Layout of the Inkling-2-Mini DSpark checkpoint (the variant implemented here;
// graph checked against llama.cpp `src/models/dflash.cpp` + `dspark.cpp`):
//   * context: per layer, ctx_mix mixes the target taps, ctx_norm normalises it,
//     and attn_k_ctx/attn_v_ctx produce that layer's context K/V for every
//     committed token. Context K is per-head RMS-normed and rotate-half
//     rope-rotated at the token's own position; V is not.
//     markov_ctx_mix/markov_ctx_norm produce the same mix for the Markov head.
//   * block: row 0 is the anchor token's embedding (rms-normed with the
//     target's embedding norm), rows 1.. are mask_embd. Positions are
//     `n_ctx_rows_ .. n_ctx_rows_ + block_size - 1`, i.e. the block starts one
//     past the last committed token, whose own context row stays in the cache.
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
// Nothing here is approximate: the draft runs in f32 over the checkpoint's own
// quantized weights, and a proposal is only ever a candidate the target
// verifies.
#ifndef MOKSHA_VM_DFLASH_H
#define MOKSHA_VM_DFLASH_H

#include <vector>

#include "core/arena.h"
#include "core/threadpool.h"
#include "core/types.h"
#include "gguf/gguf_reader.h"

namespace moksha {

class Dflash {
  public:
    Dflash() = default;
    Dflash(const Dflash&) = delete;
    Dflash& operator=(const Dflash&) = delete;

    static constexpr u32 kMaxTaps = 8;
    static constexpr u32 kMaxLayers = 16;

    struct Params {
        u32 n_embd = 0, n_layer = 0, n_ff = 0;
        u32 n_head = 0, n_head_kv = 0, head_dim = 0;
        u32 n_swa = 0;       // sliding window (0 = none)
        u32 block_size = 0;  // slots per block, anchor included
        u32 n_vocab = 0;
        u32 n_taps = 0;
        u32 tap[kMaxTaps] = {};         // 1-based target application index
        bool tap_final[kMaxTaps] = {};  // tap is the target's final normed row
        bool sliding[kMaxLayers] = {};  // per drafter layer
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
        // Batched GEMM owned by the target engine: one pass over a weight matrix
        // for all block rows instead of one pass per row.
        void (*gemm)(void* ctx, TensorType t, const void* w, const f32* x, f32* y, u32 rows,
                     u32 cols, u32 nt) = nullptr;
        void* gemm_ctx = nullptr;
        // The target's worker pool. A block is 8 rows x 24 heads of attention
        // over the whole window plus one 200058-row GEMV per slot, all of which
        // split by row/head without any reduction, so the pool can take them.
        ThreadPool* pool = nullptr;
    };

    // Accumulated propose() time by phase, for "where did the block go".
    struct Prof {
        f64 block_s = 0, head_s = 0, markov_s = 0;
        // Block-phase split: the weight-pass half (every mm() call) against the
        // attention half, in seconds and weight bytes, so the projection
        // bandwidth is a measurement rather than an inference.
        f64 proj_s = 0, attn_s = 0;
        u64 proj_bytes = 0;
    };

    bool load(const char* path, char* err, u64 err_len);
    void reset();
    bool loaded() const { return ready_; }
    const Params& params() const { return p_; }
    const Prof& prof() const { return prof_; }
    // Total applications the target runs; a tap equal to this is the final row.
    void shape_taps(u32 total_apps);
    void share(const Source& s) { src_ = s; }
    bool shared() const { return src_.embd && src_.head; }

    // Context storage for max_ctx committed tokens (context K/V per layer).
    bool reserve(u32 max_ctx, char* err, u64 err_len);
    u32 context_rows() const { return n_ctx_rows_; }
    // Drops the drafted context (on a target KV reset); the next push starts a
    // fresh sequence at position 0.
    void clear_context() { n_ctx_rows_ = 0; }
    // Feeds one committed token's tap features (n_taps * n_embd floats).
    void push(const f32* taps);

    // Proposes the tokens after `anchor`; returns how many were written.
    // The anchor is the last committed token, so the i-th proposal is the token
    // at position (anchor position + 1 + i).
    u32 propose(u32 anchor, u32* out);

    f64 last_seconds() const { return last_s_; }
    // RAM re-pack of markov_w2 (0 when it stayed in its source format).
    u64 packed_bytes() const { return mw2_q8_ready_ ? mw2_q8_.size() : 0; }
    f64 pack_seconds() const { return pack_s_; }

  private:
    struct W {
        const void* p = nullptr;
        TensorType t = TensorType::Unknown;
        u32 rows = 0, cols = 0;
    };
    struct LayerW {
        W wq, wk, wv, wo, gate, up, down;
        W wk_ctx, wv_ctx, ctx_mix;
        W attn_norm, ffn_norm, q_norm, k_norm, k_ctx_norm, ctx_norm;
    };

    bool bind(W& w, const char* name, u32 cols, u32 rows, char* err, u64 err_len);
    bool bind_vec(W& w, const char* name, u32 n, char* err, u64 err_len);
    void mv(const W& w, const f32* x, f32* y) const;
    // nt activation rows through one weight pass (batched via the target engine).
    void mm(const W& w, const f32* x, f32* y, u32 nt) const;
    void rope(f32* v, u32 heads, u32 pos) const;
    void head_norm(f32* v, u32 heads, const f32* w) const;
    // Both split by output row(s), so every element is still produced by exactly
    // one task in the same order as the serial path: bit-identical, no reduction.
    void mv_rows(const W& w, const f32* x, f32* y) const;
    void attn_head(u32 l, u32 r, u32 h, u32 pos0, u32 total, f32* scores);
    static void attn_task(void* raw, u32 idx, u32 worker);
    void run_tasks(void (*fn)(void*, u32, u32), void* arg, u32 count) const {
        if (src_.pool && src_.pool->size() > 1 && count > 1) {
            src_.pool->run(fn, arg, count);
            return;
        }
        for (u32 i = 0; i < count; ++i) fn(arg, i, 0);
    }

    // propose() phases.
    void pack_markov_w2();          // Q8_0 re-pack of the 256 x n_vocab bias
    void build_block(u32 anchor);   // x_: anchor embedding row + mask rows
    void run_layer(u32 l, u32 pos0);
    void head_logits();             // hn_ = normed block rows, base_ = logits
    u32 markov(u32 anchor, u32* out);

    Arena meta_;
    GgufFile file_;
    Params p_;
    Source src_;
    LayerW l_[kMaxLayers];
    W mask_embd_, out_norm_, tok_norm_, ctx_mix_all_, ctx_norm_all_;
    W joint_proj_, joint_bias_, markov_w1_, markov_w2_, markov_w2_bias_;

    // Context K/V: per layer, max_ctx rows of n_head_kv * head_dim.
    std::vector<f32> ctx_k_[kMaxLayers], ctx_v_[kMaxLayers];
    std::vector<f32> f_ctx_;  // [n_embd] markov context row of the last context token
    u32 cap_ctx_ = 0;
    u32 n_ctx_rows_ = 0;  // all pushed rows
    bool ready_ = false;
    f64 last_s_ = 0.0;
    mutable Prof prof_;  // mm() is const but records the projection split

    // Block scratch, sized in reserve().
    std::vector<f32> x_, mix_, hn_, hb_, q_, k_, v_, att_, o_, gate_, up_, base_;
    std::vector<f32> markov_state_, markov_prev_, joint_in_, joint_out_, bias_v_;
    // markov_w2 re-packed to Q8_0 at load (see pack_markov_w2).
    std::vector<u8> mw2_q8_;
    bool mw2_q8_ready_ = false;
    f64 pack_s_ = 0.0;

    // Rope frequencies and the per-position cos/sin table they feed.
    std::vector<f32> inv_freq_;
    mutable std::vector<f32> rope_c_, rope_s_;
    // One score buffer per attention task (block row x head), each as long as a
    // full window, so no task shares a cache line with another.
    std::vector<f32> attn_scores_;
    u32 attn_stride_ = 0;
};

}  // namespace moksha

#endif  // MOKSHA_VM_DFLASH_H
