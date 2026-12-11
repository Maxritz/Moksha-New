// MOKSHA — top-level MoE decoder engine.
#ifndef MOKSHA_VM_ENGINE_H
#define MOKSHA_VM_ENGINE_H

#include <cstdio>
#include <vector>

#include "core/arena.h"
#include "core/threadpool.h"
#include "gguf/arch_registry.h"
#include "gguf/gguf_reader.h"
#include "kernels/kernels.h"
#include "kv/kv_cache.h"
#include "moe/expert_bake.h"
#include "moe/expert_index.h"
#include "moe/logical_cache.h"
#include "moe/physical_store.h"
#include "tokenizer/tokenizer.h"
#include "vm/dflash.h"

namespace moksha {

// Block states one Inkling-2 application can stack; arch_resolve refuses a file
// whose loop/block count would exceed it (the forward indexes a fixed array).
inline constexpr u32 kMaxInkStates = 32;

// Hard ceiling on weight-tied loop passes. Every extra pass costs KV storage
// for the whole looped span, so a corrupt option cannot exhaust the arena.
inline constexpr u32 kMaxLoops = 64;

struct EngineOpts {
    u32 n_threads = 1;
    bool paged = false;       // stream experts through the Physical Store
    bool zero_copy = true;    // Regime A: execute over the mapping
    // Read expert bytes with the page cache bypassed, so a paged run measures the
    // device. A measurement switch: cache-only, it cannot change a result. Needs
    // paged + copy mode; ignored otherwise.
    bool direct_io = false;
    u32 slots = 0;            // 0 = derive from free RAM
    EvictPolicy evict = EvictPolicy::Lfu;  // victim rule when slots are full
    u32 n_ctx = 0;            // 0 = fit the training context to the RAM budget
    // Total RAM budget the load is fitted to, in GiB (0 = this machine's free
    // memory). Dense weights are subtracted first, then the KV ring and the
    // expert ring share what is left; a model whose experts do not fit is
    // streamed through a bounded ring instead of being mapped and thrashed.
    u32 ram_gb = 0;
    const char* telemetry = nullptr;
    // Weight-tied looping: layers [loop_begin, loop_end) are executed `loops`
    // times over the same weights. loops = 1 is the plain decoder and stays
    // bit-identical to it. Only models trained with looping benefit; the
    // runtime cannot infer a loop count from the tensor shapes.
    u32 loops = 1;
    u32 loop_begin = 0;       // first layer of the looped span
    u32 loop_end = 0;         // 0 = n_layer (loop the full decoder)
    // Compressed (Q4_0) KV ring: 7.1x smaller than FP32, dequantized on read.
    // Deterministic, so paged == resident still holds bit-for-bit.
    bool kv_compressed = false;
    // Speculative expert reads ahead of the layer that needs them: the Fate
    // prediction made at the end of layer L (and the Kraken sidecar's popularity
    // list) is read at the start of layer L+1 through the store's prefetch, so
    // the bytes are in the ring before the routing that needs them. false = only
    // on-demand reads, which is what this switch exists to measure against.
    // Cache-only either way: residency never reaches routing or reduction order,
    // so both settings give bit-identical logits.
    bool prefetch = true;
    // Post-prefill expert warm-up: after the prompt is read, settle the experts
    // it actually used into the slot ring once (may take seconds). Decode then
    // runs on the resident hot set; only the cold tail touches disk. Cache-only:
    // it changes which slots are populated, never what a forward pass computes.
    bool warm = false;
    // Opt-in Gate-0 dense FFN probe. Writes per-layer down-projection activation
    // sparsity, Q4_K panel coverage and masked-output error to CSV. Empty = off.
    const char* dense_probe_path = nullptr;
    u32 dense_probe_every = 1;  // sample every N token positions
    // Ceiling (GiB) for the warm ring. Stingy: the ring is sized to the predicted
    // hot set (sidecar popularity), capped by this. 0 = no cap beyond free RAM.
    u32 warm_gb = 12;
    // Load-time expert bake: 0 = stream the checkpoint's own formats, 4 = re-pack
    // every routed expert slab into Q4_0 in RAM, 8 = into Q8_0. The bake replaces
    // the expert payload at every use, so it forces resident mode (no slots) and
    // costs one conversion pass at load. See moe/expert_bake.h.
    u32 bake_bits = 0;
};

struct EngineStats {
    u64 tokens = 0;
    u64 expert_loads = 0;
    u64 expert_bytes = 0;
    u64 arena_bytes = 0;
    u64 bake_bytes = 0;   // resident re-quantized expert payload (0 = no bake)
    f64 bake_s = 0;       // conversion pass at load
    u64 kv_bytes = 0;
    u64 slot_bytes = 0;
    u32 slots = 0;
    // The RAM policy the load was fitted to: total budget, the dense (non-expert)
    // bytes that had to stay mapped, and what the store reports as resident.
    u64 budget_bytes = 0;
    u64 dense_bytes = 0;
    f64 load_s = 0;
    f64 prefill_s = 0;
    f64 decode_s = 0;
    // Diagnostics for the next-use eviction hint, not required for correctness.
    // A slot holds one (layer, expert), so only a *later token* can reuse it at
    // the same layer: reuse_* is the cross-token rate an eviction rule can
    // exploit, while lookahead_* is the cross-layer Fate prediction the hint
    // actually consumes. Measured per routed expert against the stored route of
    // the same layer from the previous pass.
    u64 reuse_hits = 0;
    u64 reuse_slots = 0;
    u64 lookahead_hits = 0;
    u64 lookahead_slots = 0;
};

class Engine {
  public:
    Engine() = default;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    ~Engine() { dump_expert_counts(); unload(); }

    bool load(const char* path, const EngineOpts& opts, char* err, u64 err_len);
    void unload();

    // Feeds prompt tokens; the last call leaves its logits in logits().
    bool prefill(const u32* ids, u32 n, char* err, u64 err_len);
    bool eval(u32 token, u32 pos);

    const f32* logits() const { return logits_; }
    u32 vocab() const { return cfg_.n_vocab; }
    u32 n_ctx() const { return n_ctx_; }
    u32 loops() const { return loops_; }
    u32 loop_begin() const { return loop_begin_; }
    u32 loop_end() const { return loop_end_; }
    u32 kv_slots() const { return kv_slots_; }
    bool want_logits() const { return want_logits_; }
    u32 decode_expert_count() const { return dec_count_; }
    f64 warm_seconds() const { return warm_s_; }
    u32 position() const { return pos_; }
    void reset();

    // CLI form of the two expert-residence diagnostics. Call them before load().
    // A value set here wins over the environment, and the environment still
    // works when nothing is set here, so existing scripts do not change.
    //   count path: "layer expert selections" lines, one per (layer, expert)
    //   pin spec:   <path>[:<N>], N = experts to keep per layer (default 8)
    void set_expert_count_path(const char* path) { expert_count_path_ = path ? path : ""; }
    void set_expert_pin(const char* spec) { expert_pin_spec_ = spec ? spec : ""; }
    // Diagnostic form of MOKSHA_PREFILL_EXPERT_GROUP (1..64). A value set here wins
    // over the environment. It changes how many times one expert's weights are
    // read, never the arithmetic, so the logits must stay bit-identical. Above 4
    // the group runs as 4-token tiles of the grouped kernels while the expert
    // stays pinned, so the device read rate falls to one per group.
    void set_prefill_expert_group(u32 g) {
        if (g >= 1 && g <= 64) expert_group_ = g;
    }
    // Router gating override (1 softmax, 2 sigmoid, 3 raw-logit top-k softmax,
    // 4 sqrt-softplus). Test hook: the loader only reads expert_gating_func for
    // the archs that use it, and the decline-rule test needs gating 3 on a
    // qwen35moe model.
    void set_expert_gating(u32 g) {
        if (g >= 1 && g <= 4) cfg_.expert_gating = g;
    }
    // How many prefill chunks moe_batch() served (0 = every token took the
    // per-token loop). The grouped-path test asserts on this, so a decline cannot
    // pass an equality check by comparing the fallback against itself.
    u64 moe_batch_runs() const { return bx_runs_; }
    // How many prefills the layer-major path ran (0 = every prefill took the
    // chunked or per-token path). The layered-equality test asserts on this, so a
    // model that declines the path cannot pass by comparing the fallback with
    // itself.
    u64 layered_prefills() const { return lay_runs_; }
    // Test hook: run one routed layer's expert step both ways over the same real
    // activations (bxb_ from the attention path) and compare the rows bit for bit.
    bool self_check_moe_layer_major(const u32* ids, u32 n, char* err, u64 err_len);

    const ModelConfig& config() const { return cfg_; }
    const Tokenizer& tokenizer() const { return tok_; }
    const GgufFile& file() const { return gguf_; }
    const kern::KernelTable& kernel_table() const { return kern::table(); }
    const ExpertIndex& experts() const { return experts_; }
    const ExpertBake& bake() const { return bake_; }
    // Optional DSpark block drafter (GGUF arch `dflash`). It borrows this
    // model's embedding and LM head, and consumes the residuals of its tap
    // applications, so it can only be attached to a loaded, running engine.
    bool attach_drafter(const char* path, char* err, u64 err_len);
    const Dflash& drafter() const { return drafter_; }
    // The drafter's LM head runs through the engine's batched GEMM so its block
    // slots cost one pass over the head, not one pass per slot.
    void gemm_for_drafter(TensorType t, const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                          u32 nt) {
        gemm(t, w, x, y, rows, cols, nt);
    }
    // Proposes tokens after `anchor` (the last committed token). 0 = no draft.
    u32 draft_propose(u32 anchor, u32* out);
    const PhysicalStore& store() const { return store_; }
    const LogicalCache& logical() const { return logical_; }
    const EngineStats& stats() const { return stats_; }
    u32 last_routes(u32 layer, const u32** routes) const;
    u32 n_route(u32 layer) const;
    bool ready() const { return ready_; }

  private:
    struct Mat {
        const void* p = nullptr;
        TensorType t = TensorType::Unknown;
        u32 rows = 0;
        u32 cols = 0;
        bool ok() const { return p != nullptr; }
        u64 row_bytes() const { return type_row_bytes(t, cols); }
    };
    struct Layer {
        f32* attn_norm = nullptr;
        f32* ffn_norm = nullptr;
        f32* attn_sub_norm = nullptr;  // bitnet: RMSNorm on the attention output
        f32* ffn_sub_norm = nullptr;   // bitnet: RMSNorm on the SwiGLU output
        f32* q_norm = nullptr;
        f32* k_norm = nullptr;
        Mat wq, wk, wv, wo, gate_inp;
        Mat wkv_a, wkv_b;          // MLA compressed-KV projections
        f32* kv_a_norm = nullptr;  // MLA kv_lora RMSNorm
        // qwen35 Gated DeltaNet (linear attention) tensors.
        Mat wqkv, wqkv_gate;       // fused qkv + z-gate input projections
        Mat ssm_conv1d, ssm_alpha, ssm_beta, ssm_out;
        Mat ssm_in;                // nemotron_h Mamba2 input projection
        f32* ssm_d = nullptr;      // nemotron_h D (skip) term [n_head]
        f32* ssm_conv1d_b = nullptr;  // nemotron_h conv1d bias [conv_dim]
        f32* ssm_dt = nullptr;     // [dt_rank]
        f32* ssm_a = nullptr;      // [dt_rank] (negative A)
        f32* ssm_norm = nullptr;   // [head_v]
        f32* bq = nullptr;
        f32* bk = nullptr;
        f32* bv = nullptr;
        f32* bo = nullptr;               // attn_output bias (gpt-oss)
        f32* gate_inp_bias = nullptr;   // router bias (gpt-oss)
        // Per-expert FFN biases (gpt-oss): [ff, n_expert] for gate/up, [n_embd, n_expert] for down.
        Mat gate_exps_bias, up_exps_bias, down_exps_bias;
        Mat shexp_gate, shexp_up, shexp_down, shexp_router;
        bool has_shexp = false;
        f32* attn_sinks = nullptr;   // per-head sink logits (gpt-oss), n_head
        // Dense (single-expert) FFN used by llama/mistral-style decoders.
        Mat ffn_gate, ffn_up, ffn_down;
        bool has_dense_ffn = false;
        // qwen4exp: fused GDN qkv+z, fused beta/alpha, hyper-connections, QSA indexer.
        Mat wqkv_gate_fused, ssm_beta_alpha;
        Mat hc_attn_up, hc_attn_down_inject, hc_ffn_up, hc_ffn_down_inject;
        f32* hc_attn_norm = nullptr;
        f32* hc_ffn_norm = nullptr;
        Mat indexer_q, indexer_k;
        f32* indexer_q_norm = nullptr;
        f32* indexer_k_norm = nullptr;
        // gemma4: post-attention/FFN norms, per-layer PLE, layer output scale.
        f32* attn_post_norm = nullptr;
        f32* ffn_post_norm = nullptr;
        Mat g_inp_gate, g_proj;
        f32* g_post_norm = nullptr;
        f32 out_scale = 1.0f;
        // gemma4 MoE layer.
        const GgufTensor* gate_up_exps = nullptr;  // fused [n_embd, 2*ff, n_expert]
        const GgufTensor* down_exps = nullptr;     // [ff, n_embd, n_expert]
        f32* down_exps_scale = nullptr;            // per-expert [n_expert]
        f32* gate_inp_scale = nullptr;             // router input scale [n_embd]
        f32* ffn_pre_norm_2 = nullptr;
        f32* ffn_post_norm_1 = nullptr;
        f32* ffn_post_norm_2 = nullptr;
        // inkling2_loop: block mixes, relative-bias attention, short
        // convolutions, and the loop's message gates.
        Mat attn_res_query;   // [n_embd, 1] or [n_embd, 3] (one query per input)
        Mat ffn_res_query;    // [n_embd, 1]
        Mat loop_msg_query;   // [n_embd, 4]: q, k, v, ffn messages
        Mat loop_ctrl_down[4], loop_ctrl_forget[4], loop_ctrl_gain[4];
        f32* attn_q_inp_norm = nullptr;  // full layers: one norm per input
        f32* attn_k_inp_norm = nullptr;
        f32* attn_v_inp_norm = nullptr;
        Mat attn_q_clip;   // [head_dim, n_head] per-head/channel q scale
        Mat attn_rel;      // [n_embd, n_head * relative_length]
        Mat attn_rel_clip; // [relative_length, n_head]
        f32* attn_rel_bias = nullptr;  // [relative_extent, relative_length]
        Mat attn_sink_proj;            // [n_embd, n_head]
        Mat attn_gate;                 // [n_embd, n_head * head_dim]
        const GgufTensor* attn_k_conv = nullptr;  // [taps, kv_dim]
        const GgufTensor* attn_v_conv = nullptr;
        Mat attn_k_conv_proj;  // full layers: [n_embd, n_head_kv * taps]
        Mat attn_v_conv_proj;
        const GgufTensor* attn_post_conv = nullptr;  // [taps, n_embd]
        const GgufTensor* ffn_post_conv = nullptr;
        f32* exp_probs_b = nullptr;    // [n_expert] routing bias
        f32* gate_up_scale = nullptr;  // per-expert [n_expert]
        f32* down_scale = nullptr;
    };

    bool resolve_tensors(char* err, u64 err_len);
    bool resolve_gemma4_tensors(char* err, u64 err_len);
    bool resolve_inkling_tensors(char* err, u64 err_len);
    bool forward(u32 token, u32 pos);
    // Batched prefill for the standard dense decoder (llama/mistral). Returns
    // false if the arch has no batch path (caller falls back to per-token).
    bool forward_batch(const u32* ids, u32 nt, u32 pos0);
    void residual_add(f32* branch, u32 n);
    void residual_add_to(f32* dst, const f32* branch, u32 n);
    void gdn_group_permute(f32* x, u32 n);
    void logit_scale_apply();
    void embed_row(u32 token, f32* dst);
    // Layer-major prefill (default; MOKSHA_PREFILL_LAYER=0 disables): the layer loop outside, the
    // chunk loop inside, so one layer's whole prompt runs before the next layer
    // starts. The routed step goes through moe_layer_major() per chunk; the
    // residual rows for the whole prompt are staged, so the expert pass reads
    // each layer's inputs once per chunk instead of per token.
    bool prefill_layered_eligible(u32 n, const char** why) const;
    bool prefill_layered(const u32* ids, u32 n, char* err, u64 err_len);
    std::vector<f32> lay_rows_;  // [n * n_embd] whole-prompt residual rows
    std::vector<f32> lay_in_;    // [n * n_embd] that layer's ffn inputs, staged per chunk
    u64 lay_runs_ = 0;           // prefills prefill_layered() completed
    bool forward_qwen35_batch(const u32* ids, u32 nt, u32 pos0);
    bool forward_gemma4(u32 token, u32 pos);
    bool gemma4_moe(u32 layer, const f32* attn_out, f32* out);
    bool forward_inkling(u32 token, u32 pos);
    // One application of layer l, at loop pass position app, over x_.
    bool inkling_apply(u32 l, u32 app, u32 pos, const f32* messages);
    void inkling_attention(u32 app, u32 pos, u32 window, const f32* q, const f32* rel,
                           const f32* sinks, f32* ctx);
    void inkling_moe(u32 l, const f32* x, f32* out);
    // softmax over [stack..., current] of queries . norm(state) / sqrt(n).
    void inkling_mix(const f32* const* states, u32 ns, const f32* current, const Mat& query, u32 nq,
                     f32* out);
    void inkling_conv(u32 app, u32 which, const f32* x, u32 channels, const GgufTensor* taps,
                      const f32* dynamic, u32 groups, f32* out);
    void inkling_message_gate(const f32* x, const f32* message, const Mat& down, const Mat& forget,
                              const Mat& gain, f32* out);
    bool forward_mla(u32 token, u32 pos);
    void mla_attention(u32 kv_slot, u32 pos, const Layer& L);
    bool forward_qwen35(u32 token, u32 pos);
    void qwen35_full_attn(u32 l, u32 kv_slot, u32 pos);
    void qwen35_linear(u32 l);
    void qwen35_linear_post(u32 l);
    bool forward_nemotron_h(u32 token, u32 pos);
    void mamba2_layer(u32 l);
    bool forward_qwen4exp(u32 token, u32 pos);
    // Settle the experts the prompt used into the slot ring (post-prefill).
    void warm_experts();
    // Expert-residence diagnostics (env-gated, cache-only): MOKSHA_EXPERT_COUNT=<path>
    // writes the per-(layer,expert) selection counts, MOKSHA_EXPERT_PIN=<path>:<N>
    // pins the N most-selected experts of every layer so the ring never evicts them.
    // Residency never reaches routing or reduction order, so logits cannot change.
    std::vector<u32> expert_hits_;  // n_layer * n_expert
    std::string expert_count_path_;  // --expert-count; empty = MOKSHA_EXPERT_COUNT
    std::string expert_pin_spec_;    // --expert-pin; empty = MOKSHA_EXPERT_PIN
    void apply_expert_pins();
    void dump_expert_counts() const;
    void fwht_transform(f32* x, u32 n);  // prism.hadamard activation rotation for input width n
    void fwht_inverse(f32* x, u32 n);    // inverse (FWHT then signs)
    u32 hadamard_sign_offset(u32 width) const;
    void gemv(TensorType t, const void* w, const f32* x, f32* y, u32 rows, u32 cols);
    // Prefetch the first cache line of every weight tensor in layer l (dense
    // next-layer streaming: touch layer l+1's pages while computing layer l).
    void prefetch_layer(u32 l);
    // Batched GEMM: Y[nt x rows] = W[rows x cols] * X[nt x cols]^T. Uses the
    // token-tiled box kernel for Q8_0; falls back to per-token gemv otherwise.
    // `exact` asks for one gemv per token instead of the batch kernels: those are
    // not bit-identical to gemv on every type and shape (Q4_K at 2560 columns
    // differs), and the layered prefill's gate is identical logits.
    void gemm(TensorType t, const void* w, const f32* x, f32* y, u32 rows, u32 cols, u32 nt,
              bool exact = false);
    // Fused multi-expert GEMV: k experts share the input (gate_up) or have their
    // own (down). One parallel job over all experts, expert-interleaved tasks.
    void gemv_gate_up(TensorType tg, TensorType tu, const u8* const* wg, const u8* const* wu,
                      const f32* x, f32* const* gu, f32* const* uu, u32 k, u32 rows, u32 cols);
    // One expert's gate/up pair, read once for up to `nt` tokens of a prefill
    // chunk. Each token's result is bit-identical to gemv_gate_up on its own.
    void gemv_gate_up_nt(TensorType tg, TensorType tu, const u8* wg, const u8* wu,
                         const f32* const* xs, f32* const* gu, f32* const* uu, u32 rows,
                         u32 cols, u32 nt);
    // The same for the down projection: one read of an expert's down weights for
    // up to `nt` tokens, each token with its own activation vector.
    void gemv_down_nt(TensorType td, const u8* wd, const f32* const* xs, f32* const* ys,
                      u32 rows, u32 cols, u32 nt);
    void gemv_down(TensorType td, const u8* const* wd, const f32* const* x, f32* const* y, u32 k,
                   u32 rows, u32 cols);
    void attention(u32 kv_slot, u32 pos, const f32* sinks);
    void attention_batch(u32 kv_slot, u32 pos0, u32 nt, const f32* sinks);
    bool forward_batch_dense_ffn(const Layer& L, u32 layer, u32 nt, u32 pos0, f32* rows,
                                 bool exact = false);
    // One layer of a batched chunk over `nt` rows starting at `rows` (the chunk's
    // residual stream). Splitting it out is what lets a caller run every chunk of a
    // layer before moving to the next layer.
    // `ffn_out` is where this chunk's ffn_norm rows go (null = bxb_, one chunk of
    // scratch). The layered prefill passes a whole-prompt base and an offset, so
    // every chunk of a layer stages its expert inputs before the one expert pass.
    bool run_layer_chunk(u32 l, u32 kv_slot, f32* rows, u32 nt, u32 pos0, bool exact = false,
                         f32* ffn_out = nullptr);
    void probe_dense_down(u32 layer, u32 position, TensorType type, const void* weights,
                          const f32* input, const f32* dense_output, u32 rows, u32 cols);
    void attention_gemma4(u32 kv_slot, u32 pos, u32 hd, u32 nkv, u32 swa);
    void rope_gemma4(f32* v, u32 n_head, u32 hd, u32 pos, u32 l);
    bool moe(u32 layer, const f32* x);
    // Prefill-only: run one layer's routed experts over the whole chunk with the
    // expert loop outside the token loop, so each expert's gate/up weights are
    // read once per group of `expert_group_` tokens instead of once per token.
    // Routing, accumulation order and the per-token arithmetic are moe()'s, so
    // the result is bit-identical; only the weight traffic changes.
    bool moe_batch(u32 layer, u32 nt);
    // One layer's expert step over n prompt tokens: route them all first, then
    // read each expert once for the tokens that picked it. Reads the ffn inputs
    // from bxb_ rows and adds the result to `out` rows (x_ when null), like
    // moe_batch(). Declines anything it cannot reproduce exactly, so the caller
    // can fall back.
    bool moe_layer_major(u32 layer, u32 n, const char** why = nullptr, f32* out = nullptr,
                         const f32* in = nullptr);
    // Scratch for moe_layer_major(). Separate from moe_batch()'s, which is sized
    // to its token group.
    std::vector<u32> lm_sel_, lm_tok_, lm_start_;
    std::vector<f32> lm_w_, lm_contrib_, lm_gu_, lm_uu_, lm_act_, lm_down_;
    // Prefill expert grouping. Before a chunk's per-token expert step, route the
    // chunk and load every expert it selects once, pinning each for the length of
    // the layer, so the token step hits resident slots instead of reading the
    // same expert once per token. Residency only: the arithmetic of moe() is not
    // touched, so the logits cannot move. MOKSHA_PREFILL_GROUP=0 disables it.
    void stage_chunk_experts(u32 layer, const f32* xb, u32 nt);
    void release_chunk_experts(u32 layer);
    void vector_from_tensor(const GgufTensor* t, f32*& dst, u32 expect);

    GgufFile gguf_;
    Arena meta_arena_;
    Arena arena_;
    Tokenizer tok_;
    ExpertIndex experts_;
    ExpertBake bake_;
    Dflash drafter_;
    std::vector<f32> tapv_;  // one row per drafter tap of the token in flight
    // qwen4exp n-gram PLE / output hyper-connection (global tensors).
    Mat ple_per_layer_embd, ple_conv1d, ple_key, ple_value, ple_query;
    f32* ple_norm_conv = nullptr;
    f32* ple_norm_key = nullptr;
    f32* ple_norm_query = nullptr;
    Mat output_hc_up, output_hc_down;
    f32* output_hc_norm = nullptr;
    // gemma4 global tensors + scratch.
    Mat g_ple_tok_embd_, g_ple_model_proj_;
    f32* g_rope_freqs_ = nullptr;
    f32* g_ple_proj_norm_ = nullptr;
    f32* g_ple_ = nullptr;       // [n_embd_per_layer * n_layer]
    f32* g_ple_tok_ = nullptr;   // [n_embd_per_layer * n_layer]
    f32* g_ple_proj_ = nullptr;  // [n_embd_per_layer * n_layer]
    f32* g_pe_in_ = nullptr;     // [n_embd]
    // inkling2_loop scratch: the block-state stack (restored to its prelude
    // length every pass), the previous pass's bank, message gates and the
    // per-application short-convolution histories.
    Mat ink_tok_norm_;
    Mat ink_out_res_query_;
    f32* ink_stack_ = nullptr;  // [ink_states * n_embd]
    f32* ink_bank_ = nullptr;   // [ink_states * n_embd] previous pass's states
    f32* ink_hold_ = nullptr;   // [n_embd] prelude hidden
    f32* ink_pre_ = nullptr;    // [ink_states * n_embd] prelude stack
    f32* ink_msgs_ = nullptr;   // [4 * n_embd]
    f32* ink_in_ = nullptr;     // [3 * n_embd] q/k/v inputs
    f32* ink_mix_ = nullptr;    // [3 * n_embd] block-mix output
    f32* ink_rel_ = nullptr;    // [n_head * ink_rel_len]
    f32* ink_rel_bias_ = nullptr;  // this layer's [ink_rel_extent * ink_rel_len]
    f32* ink_sink_ = nullptr;   // [n_head]
    f32* ink_ctx_ = nullptr;    // [n_head * head_dim]
    f32* ink_gate_ = nullptr;   // [n_head * head_dim]
    f32* ink_tmp_ = nullptr;    // [2 * n_embd] message-gate scratch
    f32* ink_scores_ = nullptr; // [n_head * n_ctx]
    f32* ink_kbuf_ = nullptr;   // [n_head * head_dim] per-head K dequant scratch
    f32* ink_vbuf_ = nullptr;   // [n_head * head_dim] per-head V dequant scratch
    f32* ink_prev_ = nullptr;   // [n_embd] previous pass's output row
    f32* ink_guc_ = nullptr;    // [ink_gate_rank] message-gate hidden row
    u32 ink_stack_n_ = 0;       // block states on the stack right now
    f32* ink_hist_ = nullptr;   // [n_apps * 4 * (taps-1) * n_embd]
    // Bytes behind ink_hist_, kept so reset() can zero the short-conv history
    // without repeating the geometry (same reason as conv_state_bytes_).
    u64 ink_hist_bytes_ = 0;
    f32* g_qkv_ = nullptr;       // [max(q_dim + 2*kv_dim)] fused qkv scratch
    f32* g_tmp_ = nullptr;       // [n_embd] gemma4 router scratch
    u32* sidecar_hot_ = nullptr; // [n_layer * sidecar_n_] hot expert ids
    u32 sidecar_n_ = 0;
    bool want_logits_ = true;    // false while prefilling non-final tokens
    // moe_batch scratch. Sel/w are [nt][k]; contrib is the per-token routed sum
    // (its own buffer, so each token's adds happen in moe()'s order); act/gu/uu
    // hold one group of `expert_group_` tokens.
    u32 expert_group_ = 4;      // tokens per expert weight read (1 = off, max 64)
    u64 bx_runs_ = 0;           // prefill chunks moe_batch() served
    std::vector<u32> bxsel_, bxord_, bxcnt_;
    std::vector<f32> bxw_, bxcontrib_, bxact_, bxgu_, bxuu_, bxdown_;
    std::vector<block_q8_0> bxq_;
    std::vector<i32> bxsums_;
    // Post-prefill warm-up: experts the prompt selected, per layer. warm_map_ is
    // a [n_layer * n_expert] bitmap marked during prefill; warm_experts() settles
    // them into the ring once. The router is coherent across tokens, so decode
    // reuses this set and only the cold tail reaches disk.
    u8* warm_map_ = nullptr;
    u32 warm_count_ = 0;
    bool prefilling_ = false;
    // Expert staging for one layer of a prefill chunk (see stage_chunk_experts).
    static constexpr u32 kStageMax = 512;
    bool group_prefill_ = true;
    u8* stage_seen_ = nullptr;   // [n_expert] union bitmap for this chunk
    u32* stage_list_ = nullptr;  // [kStageMax] experts staged for this layer
    u32 stage_n_ = 0;
    f64 warm_s_ = 0;
    // Decode-phase distinct-expert census (diagnostic): proves whether the router
    // is coherent across generated tokens (small set) or drifts (large set).
    u8* dec_map_ = nullptr;
    u32 dec_count_ = 0;
    bool decoding_ = false;
    FILE* dense_probe_fp_ = nullptr;
    u32 n_rot_swa_ = 0;
    f32 rope_theta_swa_ = 0.0f;
    LogicalCache logical_;
    PhysicalStore store_;
    KvCache kv_;
    ThreadPool pool_;
    ModelConfig cfg_{};
    EngineOpts opts_{};
    EngineStats stats_{};
    Layer* layers_ = nullptr;

    Mat tok_embd_;
    Mat out_w_;
    f32* out_norm_ = nullptr;
    f32* x_ = nullptr;
    f32* xb_ = nullptr;
    f32* q_ = nullptr;
    f32* k_ = nullptr;
    f32* v_ = nullptr;
    f32* attn_ = nullptr;
    f32* gu_ = nullptr;
    f32* uu_ = nullptr;
    f32* act_ = nullptr;
    f32* down_ = nullptr;
    // Pre-quantized activation scratch for the integer-dot GEMV path: the
    // activation is quantized ONCE per GEMV and every thread task reuses it
    // (quantizing per task would repeat the same 16us scalar pass 64x).
    // Block-major int8 side for the Q4_0 batched GEMM: d and sx are [block][token].
    std::vector<i8> xq4_;
    std::vector<f32> xd4_;
    std::vector<i32> xs4_;
    std::vector<f32> xp4_;  // d[b][t] * sx[b][t] for the block correction term
    std::vector<block_q8_0> xq_;
    std::vector<i32> xsums_;
    // Per-expert quantized inputs for the fused down-projection (each expert
    // has its own activation): expert e lives at offset e * (cols/32).
    std::vector<block_q8_0> xq2_;
    std::vector<i32> xsums2_;
    // Fused-expert GEMV buffers (per-expert slices): all k routed experts run as
    // one parallel job so their page faults / cache misses overlap.
    f32* gu2_ = nullptr;    // [kMaxRoute * n_max_ff_]
    f32* uu2_ = nullptr;    // [kMaxRoute * n_max_ff_]
    f32* act2_ = nullptr;   // [kMaxRoute * n_max_ff_]
    f32* down2_ = nullptr;  // [kMaxRoute * n_embd]
    f32* moe_out_ = nullptr;
    f32* proj_ = nullptr;
    // Batched-prefill panels [prefill_batch_max * dim]; used only by
    // forward_batch() (dense standard decoders). NULL for archs without a batch path.
    f32* bx_ = nullptr;      // [nt * n_embd] token embeddings
    f32* bxb_ = nullptr;     // [nt * n_embd] normed
    f32* bq_ = nullptr;      // [nt * q_dim]
    f32* bk_ = nullptr;      // [nt * kv_dim]
    f32* bv_ = nullptr;      // [nt * kv_dim]
    f32* battn_ = nullptr;   // [nt * q_dim]
    f32* bproj_ = nullptr;   // [nt * n_embd]
    f32* bgu_ = nullptr;     // [nt * n_max_ff]
    f32* buu_ = nullptr;     // [nt * n_max_ff]
    f32* bact_ = nullptr;    // [nt * n_max_ff]
    f32* bdown_ = nullptr;   // [nt * n_embd]
    // Prompt tokens per forward pass. 256 is the width the panels below are
    // reserved at, and the widest chunk measured to help: a wider chunk makes
    // each expert load serve more tokens of a layer, which is what the expert
    // step waits on when the ring is small (README, the prefill chunk table).
    u32 prefill_batch_max_ = 256;

    // Layer-dump probe (diagnostic only): MOKSHA_LAYER_DUMP=<path> appends one
    // line per node -- pos, layer, node name, element count, mean, std, min, max
    // -- so a layer can be diffed against llama.cpp's llama-eval-callback on the
    // same prompt. MOKSHA_LAYER_DUMP_POS limits positions (default 1) and
    // MOKSHA_LAYER_DUMP_N limits layers (default 2). Off unless set; it only
    // reads activations, so it cannot change a result.
    void dump_node(u32 pos, u32 layer, const char* node, const f32* v, u32 n) const;
    std::string dump_path_;
    u32 dump_pos_ = 0;
    u32 dump_layers_ = 0;
    f32* router_ = nullptr;
    f32* kbuf_ = nullptr;   // per-worker attention K dequant scratch
    f32* vbuf_ = nullptr;   // per-worker attention V dequant scratch
    u8* used_ = nullptr;
    f32* logits_ = nullptr;
    f32* scores_ = nullptr;
    f32* bscores_ = nullptr;  // batch attention: per-worker * rep * (n_ctx+1)
    u32* pred_ = nullptr;
    u32 pred_n_ = 0;
    // ARD Track A sparse down-input: nonzero indices/values of act_ (ReLU² FFN).
    u32* nz_idx_ = nullptr;  // [n_max_ff]
    f32* nz_val_ = nullptr;  // [n_max_ff]
    u32 ** route_lists_ = nullptr;
    u32* route_counts_ = nullptr;
    f32* mla_cache_ = nullptr;   // [n_layer * n_ctx * (kv_lora + n_rot)] compressed KV
    f32* mla_qabs_ = nullptr;    // [n_head * kv_lora] absorbed q scratch
    f32* mla_acc_ = nullptr;     // [n_head * kv_lora] weighted kv_cmpr accumulator
    f32* mla_kvc_ = nullptr;     // [kv_lora + n_rot] kv_cmpr_pe scratch
    f32* mla_scores_ = nullptr;  // [n_workers * n_ctx] MLA scores
    f32* mla_wb_ = nullptr;      // [max(nope,head_v) * kv_lora] Wkv_b dequant scratch
    // qwen35 Gated DeltaNet scratch + recurrent state.
    f32* qg_full_ = nullptr;     // [2 * n_head * head_dim] full-attn Q+gate
    f32* ssm_qkv_ = nullptr;     // [conv_dim] fused qkv_mixed
    f32* ssm_z_ = nullptr;       // [value_dim] z gate
    f32* ssm_beta_ = nullptr;    // [num_v]
    f32* ssm_alpha_ = nullptr;   // [num_v]
    f32* ssm_g_ = nullptr;       // [num_v] log-decay
    f32* ssm_q_ = nullptr;       // [key_dim]
    f32* ssm_k_ = nullptr;       // [key_dim]
    f32* ssm_v_ = nullptr;       // [value_dim]
    f32* ssm_o_ = nullptr;       // [value_dim]
    f32* gdn_perm_ = nullptr;    // [value_dim] scratch for gdn_v_grouped
    f32* conv_state_ = nullptr;  // [n_layer * (d_conv-1) * conv_dim]
    f32* ssm_state_ = nullptr;   // [n_layer * num_v * head_v * head_v]
    // Bytes behind the recurrent state, kept so reset() can zero it without
    // repeating the geometry.
    u64 conv_state_bytes_ = 0;
    u64 ssm_state_bytes_ = 0;
    // nemotron_h Mamba2 scratch + state.
    f32* nm_zxBCdt_ = nullptr;   // [d_in_proj = 2*d_inner + 2*n_group*d_state + n_head]
    f32* nm_conv_ = nullptr;     // [conv_dim]
    f32* nm_y_ = nullptr;        // [d_inner]
    f32* nm_state_ = nullptr;    // [n_layer * n_head * d_state * head_v]
    f32* nm_conv_state_ = nullptr;  // [n_layer * (d_conv-1) * conv_dim]
    u64 nm_state_bytes_ = 0;
    u64 nm_conv_state_bytes_ = 0;
    // prism.hadamard (Bonsai): folded weights need a blockwise FWHT on activations.
    bool has_hadamard_ = false;
    u32 hadamard_block_ = 512;
    f32* hadamard_signs_ = nullptr;  // flat ±1 array, one block per sign_widths entry
    u32 hadamard_sign_widths_[8] = {};
    u32 hadamard_sign_offsets_[8] = {};
    u32 hadamard_n_sign_widths_ = 0;
    u32 q_dim_ = 0;
    u32 kv_dim_ = 0;
    u32 n_ctx_ = 0;
    u32 loops_ = 1;
    u32 loop_begin_ = 0;
    u32 loop_end_ = 0;
    u32 kv_slots_ = 0;
    u32 pos_ = 0;
    // Routing diagnostic (MOKSHA_ROUTE_LOG): which (position, application) the
    // expert selection being computed belongs to.
    u32 moe_pos_ = 0;
    u32 moe_app_ = 0;
    u32 n_max_ff_ = 0;
    bool ready_ = false;
    bool out_tied_ = false;
};

}  // namespace moksha

#endif  // MOKSHA_VM_ENGINE_H
