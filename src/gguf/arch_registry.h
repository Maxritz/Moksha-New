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
    u32 leading_dense = 0;    // first N layers are dense FFN (not MoE)
    bool is_mla = false;
    bool router_sigmoid = false;  // DeepSeek-V2/V3 sigmoid gating (not softmax)
    // qwen35 Gated DeltaNet (linear attention) hybrid.
    bool is_qwen35 = false;
    bool is_nemotron_h = false;  // Mamba2 (SSM) + attention + FFN hybrid
    u32 full_attn_interval = 4;  // every Nth layer is full attention
    u32 ssm_d_conv = 4;
    u32 ssm_d_state = 128;
    u32 ssm_dt_rank = 32;
    u32 ssm_n_group = 16;
    u32 ssm_d_inner = 4096;
};

bool arch_supported(const char* arch);
// If the architecture is a known family that this build cannot execute, returns
// the missing subsystem description; nullptr when executable or unknown.
const char* arch_requirement(const char* arch);
bool arch_resolve(const GgufFile& g, ModelConfig* cfg, char* err, u64 err_len);

}  // namespace moksha

#endif  // MOKSHA_GGUF_ARCH_REGISTRY_H
