// MOKSHA — model architecture resolution from GGUF metadata.
#include "gguf/arch_registry.h"

#include <cstdio>
#include <cstring>

namespace moksha {
namespace {

// Executable: llama-style decoder blocks with either a dense SwiGLU FFN
// (llama/mistral/qwen) or a packed routed-expert FFN plus optional shared expert
// (qwen2moe/qwen3moe/mixtral/olmoe). Anything with a different block layout is
// listed below and rejected with its missing subsystem named.
const char* kSupported[] = {"llama", "mistral",  "qwen2",    "qwen3",   "qwen2moe",
                           "qwen3moe", "mixtral", "olmoe", "gpt-oss", "deepseek2"};

struct ArchRequirement {
    const char* arch;
    const char* needs;
};

// Recognised families whose blocks this build cannot execute yet. Naming them
// explicitly turns a confusing tensor-shape failure into an actionable error.
const ArchRequirement kNeeds[] = {
    {"qwen3next", "Gated DeltaNet + gated full-attention hybrid layers"},
    // Qwen3.5 writes the key as `qwen35` (this is what the Bonsai 2 GGUFs use);
    // the underscore spelling is kept for conversions that emit it.
    {"qwen35", "Gated DeltaNet + gated full-attention hybrid layers (Bonsai 2 / Qwen3.5)"},
    {"qwen3_5", "Gated DeltaNet + gated full-attention hybrid layers"},
    {"qwen4_exp", "Gated DeltaNet + Qwen Sparse Attention + gated residual + n-gram embedding"},
    {"deepseek4", "the DeepSeek V4 sparse-attention block layout"},
    {"mellum", "the Mellum block layout (no verified GGUF mapping yet)"},
    {"flintmoe", "the Flint MoE block layout (no verified GGUF mapping yet)"},
};

// Reads `<arch>.<suffix>` as u32, tolerating per-layer arrays (max element).
bool arch_u32(const GgufFile& g, const char* arch, const char* suffix, u32* out) {
    char key[160];
    std::snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    const GgufKv* e = g.kv(key);
    if (!e) return false;
    if (e->value.type == GGUF_ARRAY) {
        const u32 t = e->value.arr_type;
        u64 maxv = 0;
        if (!e->value.arr_count || !e->value.arr_data) return false;
        for (u64 i = 0; i < e->value.arr_count; ++i) {
            u64 v = 0;
            switch (t) {
                case GGUF_UINT32: v = static_cast<const u32*>(e->value.arr_data)[i]; break;
                case GGUF_UINT64: v = static_cast<const u64*>(e->value.arr_data)[i]; break;
                case GGUF_INT32: v = static_cast<u64>(static_cast<const i32*>(e->value.arr_data)[i]); break;
                case GGUF_INT64: v = static_cast<u64>(static_cast<const i64*>(e->value.arr_data)[i]); break;
                default: return false;
            }
            if (v > maxv) maxv = v;
        }
        *out = static_cast<u32>(maxv);
        return true;
    }
    u64 v = 0;
    if (!g.get_u64(key, &v)) return false;
    *out = static_cast<u32>(v);
    return true;
}

bool arch_f32(const GgufFile& g, const char* arch, const char* suffix, f32* out) {
    char key[160];
    std::snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    return g.get_f32(key, out);
}

}  // namespace

bool arch_supported(const char* arch) {
    for (const char* a : kSupported) {
        if (std::strcmp(a, arch) == 0) return true;
    }
    return false;
}

const char* arch_requirement(const char* arch) {
    for (const ArchRequirement& r : kNeeds) {
        if (std::strcmp(r.arch, arch) == 0) return r.needs;
    }
    return nullptr;
}

bool arch_resolve(const GgufFile& g, ModelConfig* cfg, char* err, u64 err_len) {
    if (err && err_len) err[0] = 0;
    auto fail = [&](const char* msg, const char* detail) {
        if (err && err_len) {
            std::snprintf(err, err_len, "arch: %s%s%s", msg, detail ? " " : "",
                          detail ? detail : "");
        }
        return false;
    };

    GgufString arch{};
    if (!g.get_str("general.architecture", &arch)) return fail("missing architecture", nullptr);
    std::snprintf(cfg->arch, sizeof(cfg->arch), "%.*s", static_cast<int>(arch.len), arch.data);
    if (const char* needs = arch_requirement(cfg->arch)) {
        if (err && err_len) {
            std::snprintf(err, err_len,
                          "arch: '%s' needs %s — not implemented in this build "
                          "(llama-style MoE decoders only)",
                          cfg->arch, needs);
        }
        return false;
    }
    if (!arch_supported(cfg->arch)) {
        // Unknown archs still work when they follow llama-style tensor naming.
        std::fprintf(stderr, "moksha: warning: unlisted architecture '%s'\n", cfg->arch);
    }

    const char* a = cfg->arch;
    if (!arch_u32(g, a, "block_count", &cfg->n_layer)) return fail("missing block_count", nullptr);
    if (!arch_u32(g, a, "embedding_length", &cfg->n_embd)) return fail("missing embedding_length", nullptr);
    if (!arch_u32(g, a, "attention.head_count", &cfg->n_head)) return fail("missing head_count", nullptr);
    if (!arch_u32(g, a, "attention.head_count_kv", &cfg->n_head_kv)) cfg->n_head_kv = cfg->n_head;
    if (!arch_u32(g, a, "feed_forward_length", &cfg->n_ff)) return fail("missing feed_forward_length", nullptr);
    if (!arch_u32(g, a, "expert_count", &cfg->n_expert)) cfg->n_expert = 0;
    if (!arch_u32(g, a, "expert_used_count", &cfg->n_expert_used)) cfg->n_expert_used = cfg->n_expert ? 1 : 0;
    if (!arch_u32(g, a, "expert_shared_count", &cfg->n_expert_shared)) cfg->n_expert_shared = 0;
    if (!arch_u32(g, a, "context_length", &cfg->n_ctx_train)) cfg->n_ctx_train = 4096;
    arch_f32(g, a, "rope.freq_base", &cfg->rope_theta);
    arch_f32(g, a, "attention.layer_norm_rms_epsilon", &cfg->rms_eps);
    if (cfg->rms_eps <= 0) cfg->rms_eps = 1e-5f;

    bool norm_topk = false;
    char key[160];
    std::snprintf(key, sizeof(key), "%s.expert_weights_norm", a);
    if (g.get_bool(key, &norm_topk)) cfg->norm_topk_prob = norm_topk;
    // llama.cpp's Qwen2-MoE graph passes norm_w = false whatever the metadata
    // says; forcing it here keeps the two engines on the same arithmetic.
    if (std::strcmp(a, "qwen2moe") == 0) cfg->norm_topk_prob = false;

    const GgufString* tokens = nullptr;
    u64 n_tokens = 0;
    if (g.token_array(&tokens, &n_tokens)) cfg->n_vocab = static_cast<u32>(n_tokens);
    if (cfg->n_vocab == 0) {
        if (!arch_u32(g, a, "vocab_size", &cfg->n_vocab)) return fail("missing vocab size", nullptr);
    }

    if (cfg->n_head == 0 || cfg->n_embd % cfg->n_head != 0) {
        return fail("embedding_length not divisible by head_count", nullptr);
    }
    cfg->n_head_dim = cfg->n_embd / cfg->n_head;
    // Prefer the actual attn_q width (gpt-oss head_dim is independent of n_embd/n_head).
    if (const GgufTensor* q = g.tensor("blk.0.attn_q.weight")) {
        if (q->n_dims >= 2 && cfg->n_head && q->ne[1] % cfg->n_head == 0)
            cfg->n_head_dim = static_cast<u32>(q->ne[1] / cfg->n_head);
    }
    if (cfg->n_head_kv == 0) cfg->n_head_kv = cfg->n_head;
    if (cfg->n_head_kv > cfg->n_head) return fail("head_count_kv > head_count", nullptr);
    if (cfg->n_ff == 0) return fail("feed_forward_length is zero", nullptr);
    // Mixed conversions sometimes declare the expert FFN only through the 3D
    // tensor shape; infer the count there instead of refusing a loadable model.
    if (cfg->n_expert == 0) {
        const GgufTensor* ex = g.tensor("blk.0.ffn_gate_exps.weight");
        if (ex && ex->n_dims == 3 && ex->ne[2] > 0 && ex->ne[2] <= 4096) {
            cfg->n_expert = static_cast<u32>(ex->ne[2]);
            std::fprintf(stderr,
                         "moksha: note: %s.expert_count missing; inferred %u experts from "
                         "blk.0.ffn_gate_exps.weight\n",
                         cfg->arch, cfg->n_expert);
        }
    }
    if (cfg->n_expert_used == 0 && cfg->n_expert) cfg->n_expert_used = 1;
    if (cfg->n_expert_used > cfg->n_expert) cfg->n_expert_used = cfg->n_expert;
    if (cfg->n_expert_used > kMaxRoute) {
        if (err && err_len) {
            std::snprintf(err, err_len,
                          "arch: expert_used_count %u exceeds the supported maximum of %u",
                          cfg->n_expert_used, kMaxRoute);
        }
        return false;
    }

    // Packed (3D) expert tensors are the gguf-py default; split 2D layouts exist
    // for older Mixtral conversions.
    cfg->experts_packed = g.tensor("blk.0.ffn_gate_exps.weight") != nullptr;
    cfg->has_output_weight = g.tensor("output.weight") != nullptr;
    cfg->has_attention_bias = g.tensor("blk.0.attn_q.bias") != nullptr;
    // gpt-oss: per-head attention sinks + sliding-window attention.
    cfg->has_attn_sinks = g.tensor("blk.0.attn_sinks.weight") != nullptr;
    arch_u32(g, a, "attention.sliding_window", &cfg->n_swa);
    // deepseek2 MLA: low-rank compressed KV.
    if (std::strcmp(a, "deepseek2") == 0) {
        cfg->is_mla = true;
        arch_u32(g, a, "attention.kv_lora_rank", &cfg->kv_lora);
        arch_u32(g, a, "attention.key_length", &cfg->head_k);
        arch_u32(g, a, "attention.value_length", &cfg->head_v);
        arch_u32(g, a, "rope.dimension_count", &cfg->n_rot);
        arch_u32(g, a, "leading_dense_block_count", &cfg->leading_dense);
    }
    return true;
}

}  // namespace moksha
