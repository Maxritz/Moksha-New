// MOKSHA — model architecture mapper (Qwen2/3-MoE, Mixtral, OLMoE, DeepSeek, Mellum).
#ifndef MOKSHA_GGUF_ARCH_REGISTRY_H
#define MOKSHA_GGUF_ARCH_REGISTRY_H

#include "core/types.h"
#include "gguf/gguf_reader.h"

namespace moksha {

// Hard ceiling on simultaneously routed experts: the forward pass keeps the
// selection ids and weights in fixed-size stack arrays. Files asking for more
// are refused at load instead of being silently clamped.
inline constexpr u32 kMaxRoute = 16;

struct ModelConfig {
    char arch[32] = {0};
    u32 n_layer = 0;
    u32 n_embd = 0;
    u32 n_head = 0;
    u32 n_head_kv = 0;
    u32 n_head_dim = 0;
    u32 n_ff = 0;
    u32 n_expert = 0;
    u32 n_expert_used = 0;
    u32 n_expert_shared = 0;
    u32 n_ctx_train = 0;
    u32 n_vocab = 0;
    f32 rope_theta = 10000.0f;
    f32 rms_eps = 1e-5f;
    // llama.cpp reads `<arch>.expert_weights_norm` with a false default and only
    // Qwen3-MoE style files set it; defaulting to true rescaled the routing of
    // every file that omits the key (both Qwen2.5-MoE and Tiny-Moe do).
    bool norm_topk_prob = false;
    bool experts_packed = true;
    bool has_output_weight = true;
    bool has_attention_bias = false;
    u32 n_swa = 0;            // sliding-window size (0 = full attention)
    bool has_attn_sinks = false;  // per-head attention sink logits (gpt-oss)
    // MLA (deepseek2/4): low-rank compressed KV.
    u32 kv_lora = 0;          // kv_lora_rank
    u32 head_k = 0;           // n_embd_head_k (nope + rope)
    u32 head_v = 0;           // n_embd_head_v
    u32 n_rot = 0;            // rope dims within head_k
    // YaRN RoPE scaling (deepseek2). factor 0 = disabled.
    f32 rope_yarn_factor = 0.0f;
    f32 rope_yarn_log_mul = 0.0f;   // raw rope.scaling.yarn_log_multiplier
    f32 mla_kq_scale = 0.0f;        // precomputed mscale^2 / sqrt(head_k); 0 = use 1/sqrt(head_k)
    f32 rope_yarn_freq_scale = 0.0f;  // 1/sqrt(factor)
    f32 rope_yarn_corr0 = 0.0f;       // YaRN ramp start (correction dim)
    f32 rope_yarn_corr1 = 0.0f;       // YaRN ramp end (correction dim)
    f32 rope_attn_mscale = 1.0f;      // YaRN cos/sin magnitude (gpt-oss: 1+0.1*ln(factor))
    f32 rope_yarn_ext_factor = 1.0f;  // YaRN extrapolation mix (default 1)
    // RoPE pairing, from llama.cpp's per-arch table: true = rotate pairs of
    // consecutive head values (LLAMA_ROPE_TYPE_NORM), false = NEOX half-split
    // pairs (i, i + head_dim/2). The GGUF's q/k rows are permuted for the NORM
    // archs at conversion, so the pairing must match the architecture.
    bool rope_norm = false;
    u32 leading_dense = 0;    // first N layers are dense FFN (not MoE)
    bool is_mla = false;
    // MoE router gating, matching llama.cpp's llama_expert_gating_func_type:
    // 1 = softmax over all experts, 2 = sigmoid per expert, 3 = raw logits
    // (softmax over the selected top-k only), 4 = sqrt(softplus(logits)).
    u32 expert_gating = 1;
    // Applied to the top-k routing weights after the optional normalisation
    // (llama.cpp's expert_weights_scale; 1 = no scaling).
    f32 expert_weights_scale = 1.0f;
    // qwen35 Gated DeltaNet (linear attention) hybrid.
    bool is_qwen35 = false;
    bool is_nemotron_h = false;  // Mamba2 (SSM) + attention + FFN hybrid
    bool is_qwen4exp = false;    // GDN + QSA + Gated Residual + n-gram PLE
    u32 hc_count = 0;            // hyper-connection branches
    u32 hc_low_rank = 0;
    u32 indexer_n_head = 0;
    u32 indexer_head_size = 0;
    u32 indexer_top_k = 0;
    u32 ple_ngram_size = 0;
    u32 ple_heads_per_ngram = 0;
    u32 ple_conv_kernel = 0;
    u32 ple_embd_per_layer = 0;
    u32 ple_layer = 0;
    bool has_ple = false;
    u32 full_attn_interval = 4;  // every Nth layer is full attention
    u32 ssm_d_conv = 4;
    u32 ssm_d_state = 128;
    u32 ssm_dt_rank = 32;
    u32 ssm_n_group = 16;
    u32 ssm_d_inner = 4096;
    // gemma4: per-layer attention geometry. Sliding-window layers use a smaller
    // head_dim than full-attention layers, and the last `shared_kv_layers` layers
    // reuse an earlier layer's KV instead of writing their own.
    static constexpr u32 kMaxLayers = 512;
    u32 layer_n_head_kv[kMaxLayers] = {};
    u32 layer_head_dim[kMaxLayers] = {};
    u32 layer_kv_source[kMaxLayers] = {};  // layer whose KV this layer reads
    u8 layer_has_kv[kMaxLayers] = {};      // 1 = writes its own KV
    u8 layer_is_swa[kMaxLayers] = {};      // 1 = sliding-window attention
    bool is_gemma4 = false;
    // granite: four scalars the graph applies outside the weights.
    bool is_granite = false;
    // prism.hadamard.gdn_v_grouped: the ssm_out input is stored in tiled
    // value-head order and must be permuted to grouped order before the fold.
    bool gdn_v_grouped = false;
    f32 granite_attn_scale = 0.0f;  // 0 = 1/sqrt(head_dim)
    f32 granite_embed_scale = 1.0f;
    f32 granite_residual_scale = 1.0f;
    f32 granite_logit_scale = 1.0f;
    u32 n_embd_per_layer = 0;   // per-layer embedding width (PLE)
    u32 n_layer_kv_from_start = 0;
    u32 n_head_dim_swa = 0;     // sliding-window head dim
    u32 n_rot_swa = 0;          // sliding-window rope dims
    f32 rope_theta_swa = 0.0f;  // sliding-window rope base
    f32 final_logit_softcapping = 0.0f;
    // inkling2_loop (Inkling-2-Mini): a block-mix residual stack, weight-tied
    // loop passes that restart from the prelude and take messages from the
    // previous pass, and attention with a relative bias instead of RoPE.
    bool is_inkling = false;
    u32 n_vocab_real = 0;      // vocab_size_unpadded: the rows the head scores
    u32 ink_block = 0;         // attn_res.block_size
    u32 ink_loop_start = 0;    // loop.start
    u32 ink_loop_end = 0;      // loop.end
    u32 ink_passes = 1;        // loop.count
    u32 ink_gate_rank = 0;     // loop.gate_rank (message gate width)
    u32 ink_rel_len = 0;       // attention.relative_length
    u32 ink_rel_extent = 0;    // attention.relative_extent (bias table rows)
    u32 ink_conv_taps = 0;     // shortconv.l_cache
    u32 ink_states = 0;        // block states one token can stack
    f32 ink_qk_clip = 0.0f;
    f32 ink_rel_clip = 0.0f;
    u32 ink_log_floor = 0;     // attention.log_scale_floor
    f32 ink_log_alpha = 0.0f;
    f32 ink_route_scale = 1.0f;
    f32 ink_gate_beta = 4.0f;
    f32 ink_up_beta = 25.0f;
    u8 layer_sliding[kMaxLayers] = {};  // 1 = sliding-window application
};

bool arch_supported(const char* arch);
// If the architecture is a known family that this build cannot execute, returns
// the missing subsystem description; nullptr when executable or unknown.
const char* arch_requirement(const char* arch);

// RoPE pairing this architecture's files need, from llama.cpp's per-arch table
// (src/llama-model.cpp, llm_arch_rope_type). true = rotate pairs of consecutive
// head values (2i, 2i+1), the llama family, whose converter permutes the q/k
// rows; false = NEOX half-split pairs (i, i + head_dim/2), the Qwen, Gemma and
// Phi families. Unknown archs get false (half-split), the same default the
// loader applies to anything it does not recognise. tests/test_arch_registry.cpp
// pins one answer per supported arch, so a new arch cannot inherit a pairing by
// accident.
bool arch_rope_norm(const char* arch);

// Read-only views of the two tables. Both are matched by exact strcmp, so a
// spelling that differs from what files actually carry silently does nothing:
// that is how qwen4exp once reached a forward pass with no block layout behind
// it. tests/test_arch_registry.cpp uses these to keep the tables disjoint.
u32 arch_supported_count();
const char* arch_supported_at(u32 i);
u32 arch_required_count();
const char* arch_required_at(u32 i);

bool arch_resolve(const GgufFile& g, ModelConfig* cfg, char* err, u64 err_len);

}  // namespace moksha

#endif  // MOKSHA_GGUF_ARCH_REGISTRY_H
