#include <cstdlib>
// MOKSHA — model architecture resolution from GGUF metadata.
#include "gguf/arch_registry.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cmath>

namespace moksha {
namespace {

// Executable: llama-style decoder blocks with either a dense SwiGLU FFN
// (llama/mistral/qwen) or a packed routed-expert FFN plus optional shared expert
// (qwen2moe/qwen3moe/mixtral/olmoe). Anything with a different block layout is
// listed below and rejected with its missing subsystem named.
// This list means "has a forward pass in this build", not "is a known family".
// Anything named here is dispatched instead of refused, so a family whose block
// layout is still unimplemented must NOT appear (qwen4exp was listed here while
// forward_qwen4exp was a stub, which is how it reached a null weight pointer
// instead of the clean refusal below). tests/test_arch_registry.cpp keeps the
// two tables disjoint.
const char* kSupported[] = {"llama", "mistral",  "mistral3", "qwen2",   "qwen3",   "qwen2moe",
                           "qwen3moe", "mixtral", "olmoe", "gpt-oss", "deepseek2", "qwen35",
                           "qwen35moe", "nemotron_h", "bitnet", "gemma4", "gptoss_moe",
                           "inkling2_loop"};

struct ArchRequirement {
    const char* arch;
    const char* needs;
};

// Recognised families whose blocks this build cannot execute yet. Naming them
// explicitly turns a confusing tensor-shape failure into an actionable error.
const ArchRequirement kNeeds[] = {
    {"granite", "the Granite 4.1 dense block at the file's own scales: llama.cpp b13146 answers ' Paris' from this file while this engine answers a code fence, and moving any of the four scales or the rope pairing off the file value makes the output unusable, so the divergence sits inside the block (attention output to residual add), not in the scalars"},
    {"qwen3next", "Gated DeltaNet + gated full-attention hybrid layers"},
    // Both spellings occur: qwen4exp is what the released files carry, the
    // underscore form appears in some conversions.
    {"qwen4exp", "Gated DeltaNet + Qwen Sparse Attention + gated residual + n-gram embedding"},
    {"qwen4_exp", "Gated DeltaNet + Qwen Sparse Attention + gated residual + n-gram embedding"},
    {"deepseek4", "the DeepSeek V4 sparse-attention block layout"},
    {"deepseek4-dspark", "the DeepSeek V4 sparse-attention block layout"},
    {"nemotron_h_moe", "the Nemotron-H MoE block layout (gate-less routed experts)"},
    {"gemma4-assistant", "the Gemma 4 assistant block layout"},
    {"gemma3", "the Gemma 3 block layout"},
    {"phi3", "the Phi-3 block layout (needs the qwen4 pre-tokenizer with ignore_merges)"},
    {"starcoder2", "the StarCoder2 block layout"},
    {"laguna", "the Laguna block layout"},
    {"spark2_5", "the Spark 2.5 block layout"},
    {"dflash", "the DFlash block layout"},
    {"dflash-draft", "the DFlash draft-head layout"},
    {"qwen35-dflash-draft", "the Qwen3.5 DFlash draft-head layout"},
    {"dspark", "the DSpark block layout"},
    {"modern-bert", "the ModernBERT encoder layout"},
    {"k2-horizon", "the K2-Horizon block layout"},
    {"lfm2moe", "the LFM2 MoE block layout"},
    {"llada-moe", "the LLaDA MoE diffusion layout"},
    {"muse-glimmer", "the Muse-Glimmer block layout"},
    {"limite", "the Limite block layout"},
    {"qwen3vl", "the Qwen3-VL vision-language layout"},
    {"deepseek_moe", "the DeepSeek MoE block layout"},
    {"glm4_moe", "the GLM-4 MoE block layout"},
    {"flint", "the Flint MoE block layout"},
    {"mellum", "the Mellum block layout (no verified GGUF mapping yet)"},
    {"flintmoe", "the Flint MoE block layout (no verified GGUF mapping yet)"},
    {"clip", "the CLIP vision tower (mmproj, not a text decoder)"},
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

bool arch_rope_norm(const char* arch) {
    // Copied from llama.cpp's llm_arch_rope_type: NORM (consecutive pairs) for
    // the llama family, NEOX (half-split) for everything else this build runs.
    // The pairing has to follow the architecture because the converter permutes
    // the q/k rows for the NORM archs: half-split on a permuted file rotates the
    // wrong pairs (Llama-3.2-1B read 6.58 nats wrong, 0.09 after the fix), while
    // consecutive pairs on an unpermuted one does the same to Qwen3.
    static const char* kNorm[] = {"llama", "mistral", "mixtral", "mistral3", "deepseek2", "granite"};
    for (const char* n : kNorm) {
        if (std::strcmp(arch, n) == 0) return true;
    }
    return false;
}

const char* arch_requirement(const char* arch) {
    for (const ArchRequirement& r : kNeeds) {
        if (std::strcmp(r.arch, arch) == 0) return r.needs;
    }
    return nullptr;
}

u32 arch_supported_count() { return static_cast<u32>(sizeof(kSupported) / sizeof(kSupported[0])); }

const char* arch_supported_at(u32 i) { return i < arch_supported_count() ? kSupported[i] : nullptr; }

u32 arch_required_count() { return static_cast<u32>(sizeof(kNeeds) / sizeof(kNeeds[0])); }

const char* arch_required_at(u32 i) { return i < arch_required_count() ? kNeeds[i].arch : nullptr; }

bool arch_resolve(const GgufFile& g, ModelConfig* cfg, char* err, u64 err_len) {
    if (err && err_len) err[0] = 0;
    auto fail = [&](const char* msg, const char* detail) {
        if (err && err_len) {
            std::snprintf(err, err_len, "arch '%s': %s%s%s", cfg->arch, msg, detail ? " " : "",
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
        // An unknown family may follow llama-style tensor names, but the binding
        // below then guesses at tensors it has never seen and the model runs with
        // the wrong graph. Refuse unless the caller asks for the guess.
        if (!std::getenv("MOKSHA_ALLOW_UNLISTED_ARCH")) {
            if (err && err_len) {
                std::snprintf(err, err_len,
                              "arch: '%s' is not in this build's family list; set "
                              "MOKSHA_ALLOW_UNLISTED_ARCH=1 to bind it with llama-style "
                              "tensor names anyway",
                              cfg->arch);
            }
            return false;
        }
        std::fprintf(stderr, "moksha: warning: unlisted architecture '%s' (allowed by env)\n",
                     cfg->arch);
    }

    const char* a = cfg->arch;
    if (!arch_u32(g, a, "block_count", &cfg->n_layer)) return fail("missing block_count", nullptr);
    // MTP/NextN draft blocks are stored after the main decoder (e.g. Qwen3.5
    // ships blk.32 as a full-attention MTP head). Exclude trailing nextn blocks
    // so the recurrent/full-attention pattern matches the executed layers.
    if (std::strcmp(a, "qwen4exp") == 0) {
        // block_count includes the MTP head; drop nextn_predict_layers of them.
        u32 n_nextn = 0;
        if (arch_u32(g, a, "nextn_predict_layers", &n_nextn) && cfg->n_layer > n_nextn)
            cfg->n_layer -= n_nextn;
    } else {
        bool nextn_seen = false;
        while (cfg->n_layer > 0) {
            char nm[64];
            std::snprintf(nm, sizeof(nm), "blk.%u.nextn.eh_proj.weight", cfg->n_layer - 1);
            if (!g.tensor(nm)) break;
            if (!nextn_seen) {
                // The file carries a multi-token-prediction draft head. Nothing in
                // this build drafts, so say so once instead of ignoring it silently.
                std::fprintf(stderr,
                             "moksha: MTP draft head present (%s); it is not read, decode runs "
                             "without drafting\n",
                             nm);
                nextn_seen = true;
            }
            --cfg->n_layer;
        }
    }
    if (!arch_u32(g, a, "embedding_length", &cfg->n_embd)) return fail("missing embedding_length", nullptr);
    if (!arch_u32(g, a, "attention.head_count", &cfg->n_head)) return fail("missing head_count", nullptr);
    if (!arch_u32(g, a, "attention.head_count_kv", &cfg->n_head_kv)) cfg->n_head_kv = cfg->n_head;
    if (!arch_u32(g, a, "feed_forward_length", &cfg->n_ff)) {
        // qwen35moe names the routed width expert_feed_forward_length.
        if (!arch_u32(g, a, "expert_feed_forward_length", &cfg->n_ff))
            return fail("missing feed_forward_length", nullptr);
    }
    if (!arch_u32(g, a, "expert_count", &cfg->n_expert)) cfg->n_expert = 0;
    if (!arch_u32(g, a, "expert_used_count", &cfg->n_expert_used)) cfg->n_expert_used = cfg->n_expert ? 1 : 0;
    if (!arch_u32(g, a, "expert_shared_count", &cfg->n_expert_shared)) cfg->n_expert_shared = 0;
    if (!arch_u32(g, a, "context_length", &cfg->n_ctx_train)) cfg->n_ctx_train = 4096;
    arch_f32(g, a, "rope.freq_base", &cfg->rope_theta);
    arch_f32(g, a, "attention.layer_norm_rms_epsilon", &cfg->rms_eps);
    if (cfg->rms_eps <= 0) cfg->rms_eps = 1e-5f;

    // RoPE pairing per architecture; see arch_rope_norm.
    cfg->rope_norm = arch_rope_norm(a);

    // granite applies four scales outside the weights: the embedding is
    // multiplied by 12, every residual branch by 0.22, the attention logits
    // by 1/64 (instead of 1/sqrt(head_dim)) and the output logits by 10.
    // Without them the file loads and answers with garbage.
    if (std::strcmp(a, "granite") == 0) {
        cfg->is_granite = true;
        if (!arch_f32(g, a, "attention.scale", &cfg->granite_attn_scale))
            cfg->granite_attn_scale = 0.0f;
        if (!arch_f32(g, a, "embedding_scale", &cfg->granite_embed_scale))
            cfg->granite_embed_scale = 1.0f;
        if (!arch_f32(g, a, "residual_scale", &cfg->granite_residual_scale))
            cfg->granite_residual_scale = 1.0f;
        if (!arch_f32(g, a, "logit_scale", &cfg->granite_logit_scale))
            cfg->granite_logit_scale = 1.0f;
        std::fprintf(stderr,
                     "moksha: granite scales: attention %.6g, embedding %.4g, residual %.4g, "
                     "logits %.4g\n",
                     static_cast<double>(cfg->granite_attn_scale),
                     static_cast<double>(cfg->granite_embed_scale),
                     static_cast<double>(cfg->granite_residual_scale),
                     static_cast<double>(cfg->granite_logit_scale));
    }

    bool norm_topk = false;
    char key[160];
    std::snprintf(key, sizeof(key), "%s.expert_weights_norm", a);
    if (g.get_bool(key, &norm_topk)) cfg->norm_topk_prob = norm_topk;
    // llama.cpp's Qwen2-MoE graph passes norm_w = false whatever the metadata
    // says; forcing it here keeps the two engines on the same arithmetic.
    if (std::strcmp(a, "qwen2moe") == 0) cfg->norm_topk_prob = false;
    // qwen35moe is the mirror case: its graph passes norm_w = true hard-coded
    // (build_moe_ffn(..., LLM_FFN_SILU, true, ...)), and the converters do not
    // write qwen35moe.expert_weights_norm at all, so trusting the metadata left
    // the top-8 weights unnormalised -- a factor of 0.247 on every routed
    // expert, which the layer probe found by comparing layer 0 with
    // llama-eval-callback.
    if (std::strcmp(a, "qwen35moe") == 0) cfg->norm_topk_prob = true;

    const GgufString* tokens = nullptr;
    u64 n_tokens = 0;
    if (g.token_array(&tokens, &n_tokens)) cfg->n_vocab = static_cast<u32>(n_tokens);
    if (cfg->n_vocab == 0) {
        if (!arch_u32(g, a, "vocab_size", &cfg->n_vocab)) {
            // Fall back to the embedding/output row count (some conversions omit
            // both the token array and vocab_size, e.g. gptoss_moe superexperts).
            const GgufTensor* te = g.tensor("token_embd.weight");
            const GgufTensor* ow = g.tensor("output.weight");
            if (te && te->n_dims >= 2) cfg->n_vocab = static_cast<u32>(te->ne[1]);
            else if (ow && ow->n_dims >= 2) cfg->n_vocab = static_cast<u32>(ow->ne[1]);
            else return fail("missing vocab size", nullptr);
        }
    }

    // gemma4: per-layer head dims (SWA vs full), KV sharing, per-layer PLE.
    if (std::strcmp(a, "gemma4") == 0) {
        cfg->is_gemma4 = true;
        arch_u32(g, a, "attention.key_length", &cfg->n_head_dim);
        arch_u32(g, a, "attention.key_length_swa", &cfg->n_head_dim_swa);
        arch_u32(g, a, "rope.dimension_count", &cfg->n_rot);
        arch_u32(g, a, "rope.dimension_count_swa", &cfg->n_rot_swa);
        arch_f32(g, a, "rope.freq_base_swa", &cfg->rope_theta_swa);
        arch_f32(g, a, "final_logit_softcapping", &cfg->final_logit_softcapping);
        arch_u32(g, a, "embedding_length_per_layer_input", &cfg->n_embd_per_layer);
        u32 shared = 0;
        arch_u32(g, a, "attention.shared_kv_layers", &shared);
        cfg->n_layer_kv_from_start = cfg->n_layer > shared ? cfg->n_layer - shared : 0;
        if (cfg->n_head_dim_swa == 0) cfg->n_head_dim_swa = cfg->n_head_dim;
        if (cfg->n_rot == 0) cfg->n_rot = cfg->n_head_dim;
        if (cfg->n_rot_swa == 0) cfg->n_rot_swa = cfg->n_head_dim_swa;
        if (cfg->rope_theta_swa <= 0.0f) cfg->rope_theta_swa = cfg->rope_theta;
        char key[160];
        std::snprintf(key, sizeof(key), "%s.attention.sliding_window_pattern", a);
        const GgufKv* pat = g.kv(key);
        if (pat && pat->value.type == GGUF_ARRAY && pat->value.arr_type == GGUF_BOOL &&
            pat->value.arr_count >= cfg->n_layer) {
            const u8* p = static_cast<const u8*>(pat->value.arr_data);
            for (u32 l = 0; l < cfg->n_layer; ++l) cfg->layer_is_swa[l] = p[l] ? 1 : 0;
        }
        // Per-layer KV head count (some full-attention layers use a single head).
        std::snprintf(key, sizeof(key), "%s.attention.head_count_kv", a);
        const GgufKv* hkv = g.kv(key);
        if (hkv && hkv->value.type == GGUF_ARRAY && hkv->value.arr_count >= cfg->n_layer) {
            const u32 t = hkv->value.arr_type;
            for (u32 l = 0; l < cfg->n_layer; ++l) {
                u64 v = cfg->n_head_kv;
                switch (t) {
                    case GGUF_UINT32: v = static_cast<const u32*>(hkv->value.arr_data)[l]; break;
                    case GGUF_UINT64: v = static_cast<const u64*>(hkv->value.arr_data)[l]; break;
                    case GGUF_INT32:
                        v = static_cast<u64>(static_cast<const i32*>(hkv->value.arr_data)[l]);
                        break;
                    default: break;
                }
                cfg->layer_n_head_kv[l] = static_cast<u32>(v);
            }
        }
        for (u32 l = 0; l < cfg->n_layer; ++l) {
            const u32 swa = cfg->layer_is_swa[l];
            const bool has_kv = l < cfg->n_layer_kv_from_start;
            cfg->layer_has_kv[l] = has_kv ? 1 : 0;
            const u32 src = has_kv ? l
                : (cfg->n_layer_kv_from_start > (swa ? 2u : 1u)
                       ? cfg->n_layer_kv_from_start - (swa ? 2u : 1u)
                       : 0);
            cfg->layer_kv_source[l] = src;
            cfg->layer_head_dim[l] = swa ? cfg->n_head_dim_swa : cfg->n_head_dim;
            if (!cfg->layer_n_head_kv[l]) cfg->layer_n_head_kv[l] = cfg->n_head_kv;
            cfg->n_head_kv = std::max(cfg->n_head_kv, cfg->layer_n_head_kv[l]);
        }
        // Scratch/binding use the maximum geometry.
        cfg->n_head_dim = std::max(cfg->n_head_dim, cfg->n_head_dim_swa);
        return true;
    }

    // inkling2_loop (Inkling-2-Mini). No RoPE: a relative bias table carries
    // position. The middle layers run `loop.count` times under one set of
    // weights, and a block-mix stack replaces the plain residual stream, so the
    // generic llama-style binding below would read tensors this layout lacks.
    if (std::strcmp(a, "inkling2_loop") == 0) {
        cfg->is_inkling = true;
        arch_u32(g, a, "vocab_size_unpadded", &cfg->n_vocab_real);
        arch_u32(g, a, "attn_res.block_size", &cfg->ink_block);
        arch_u32(g, a, "loop.start", &cfg->ink_loop_start);
        arch_u32(g, a, "loop.end", &cfg->ink_loop_end);
        arch_u32(g, a, "loop.count", &cfg->ink_passes);
        arch_u32(g, a, "loop.gate_rank", &cfg->ink_gate_rank);
        arch_u32(g, a, "attention.relative_length", &cfg->ink_rel_len);
        arch_u32(g, a, "attention.relative_extent", &cfg->ink_rel_extent);
        arch_u32(g, a, "shortconv.l_cache", &cfg->ink_conv_taps);
        // The generic path reads this after the family blocks; this one returns
        // before it, so the sliding window is read here.
        arch_u32(g, a, "attention.sliding_window", &cfg->n_swa);
        arch_u32(g, a, "attention.log_scale_floor", &cfg->ink_log_floor);
        arch_f32(g, a, "attention.qk_clip", &cfg->ink_qk_clip);
        arch_f32(g, a, "attention.relative_clip", &cfg->ink_rel_clip);
        arch_f32(g, a, "attention.log_scale_alpha", &cfg->ink_log_alpha);
        arch_f32(g, a, "expert_weights_scale", &cfg->ink_route_scale);
        arch_f32(g, a, "activation.situ_beta", &cfg->ink_gate_beta);
        arch_f32(g, a, "activation.situ_linear_beta", &cfg->ink_up_beta);
        if (arch_f32(g, a, "final_logit_softcapping", &cfg->final_logit_softcapping) &&
            cfg->final_logit_softcapping <= 0.0f)
            cfg->final_logit_softcapping = 0.0f;
        // The token table and the head are padded past the real vocabulary, and
        // the token list carries only the real rows: size the head from the
        // tensor so the padded rows are addressable, and score only the real
        // ones (n_vocab_real) in the forward.
        if (const GgufTensor* ow = g.tensor("output.weight")) {
            if (ow->n_dims >= 2 && ow->ne[1] > cfg->n_vocab) cfg->n_vocab = static_cast<u32>(ow->ne[1]);
        }
        if (!cfg->n_vocab_real) cfg->n_vocab_real = cfg->n_vocab;
        if (cfg->n_vocab_real > cfg->n_vocab) cfg->n_vocab_real = cfg->n_vocab;
        if (cfg->ink_rel_extent == 0) cfg->ink_rel_extent = cfg->ink_rel_len;
        if (cfg->ink_route_scale <= 0.0f) cfg->ink_route_scale = 1.0f;
        if (cfg->ink_gate_beta <= 0.0f) cfg->ink_gate_beta = 4.0f;
        if (cfg->ink_up_beta <= 0.0f) cfg->ink_up_beta = 25.0f;
        if (cfg->ink_block == 0 || cfg->ink_passes < 1 || cfg->ink_rel_len == 0 ||
            cfg->ink_conv_taps < 1 || !cfg->n_swa || cfg->ink_gate_rank == 0)
            return fail("missing loop/relative-bias/short-convolution geometry", nullptr);
        if (cfg->ink_loop_start == 0 || cfg->ink_loop_start >= cfg->ink_loop_end ||
            cfg->ink_loop_end > cfg->n_layer)
            return fail("loop span is empty or outside the decoder", nullptr);
        if (cfg->ink_loop_start % cfg->ink_block || cfg->ink_loop_end % cfg->ink_block)
            return fail("the loop does not span whole blocks", nullptr);
        if (cfg->ink_rel_extent < cfg->ink_rel_len)
            return fail("relative bias table is narrower than a row", nullptr);
        // One head dimension, no RoPE, one head count: the forward implements
        // exactly this, so refuse any other geometry instead of guessing.
        if (cfg->n_head == 0) return fail("missing head_count", nullptr);
        if (const GgufTensor* q = g.tensor("blk.0.attn_q.weight")) {
            if (q->n_dims >= 2 && q->ne[1] % cfg->n_head == 0)
                cfg->n_head_dim = static_cast<u32>(q->ne[1] / cfg->n_head);
        }
        if (cfg->n_head_dim == 0) cfg->n_head_dim = cfg->n_embd / cfg->n_head;
        if (cfg->n_head_kv == 0) cfg->n_head_kv = cfg->n_head;
        if (cfg->n_head_kv > cfg->n_head || cfg->n_head % cfg->n_head_kv != 0)
            return fail("head_count_kv does not divide head_count", nullptr);
        if (cfg->n_ff == 0 || cfg->n_expert == 0) return fail("missing expert geometry", nullptr);
        if (cfg->n_expert_used == 0) cfg->n_expert_used = 1;
        if (cfg->n_expert_used > cfg->n_expert) cfg->n_expert_used = cfg->n_expert;
        if (cfg->n_expert_used > kMaxRoute) return fail("expert_used_count exceeds the maximum", nullptr);
        cfg->experts_packed = true;  // fused ffn_gate_up_exps + ffn_down_exps
        cfg->has_output_weight = g.tensor("output.weight") != nullptr;
        char key[160];
        std::snprintf(key, sizeof(key), "%s.attention.sliding_window_pattern", a);
        const GgufKv* pat = g.kv(key);
        if (!pat || pat->value.type != GGUF_ARRAY || pat->value.arr_count < cfg->n_layer)
            return fail("sliding_window_pattern does not name every layer", nullptr);
        const u8* p = static_cast<const u8*>(pat->value.arr_data);
        for (u32 l = 0; l < cfg->n_layer; ++l) cfg->layer_sliding[l] = p[l] ? 1 : 0;
        // Block states a single token can stack: every push, counted across all
        // passes so the worst case fits (the forward restores the prelude's
        // stack each pass, so this is an over-estimate by construction).
        u32 states = 0;
        for (u32 l = 0; l < cfg->n_layer; ++l) {
            if (l % cfg->ink_block) continue;
            states += (l >= cfg->ink_loop_start && l < cfg->ink_loop_end) ? cfg->ink_passes : 1;
        }
        if (states > 32) return fail("block stack deeper than the forward supports", nullptr);
        cfg->ink_states = states ? states : 1;
        return true;
    }

    // qwen35/gpt-oss have an attention head_dim independent of n_embd/n_head, so
    // skip the divisibility check and derive head_dim from the tensors instead.
    const bool indep_head = std::strcmp(a, "qwen35") == 0 || std::strcmp(a, "qwen3_5") == 0 ||
                            std::strcmp(a, "qwen35moe") == 0 || std::strcmp(a, "mistral3") == 0 ||
                            std::strcmp(a, "qwen4exp") == 0 ||
                            std::strcmp(a, "gpt-oss") == 0 || std::strcmp(a, "gptoss_moe") == 0 ||
                            std::strcmp(a, "nemotron_h") == 0;
    if (cfg->n_head == 0 || (!indep_head && cfg->n_embd % cfg->n_head != 0)) {
        return fail("embedding_length not divisible by head_count", nullptr);
    }
    cfg->n_head_dim = indep_head ? 0 : cfg->n_embd / cfg->n_head;
    // Prefer the actual attn_q width (gpt-oss head_dim is independent of n_embd/n_head).
    if (const GgufTensor* q = g.tensor("blk.0.attn_q.weight")) {
        if (q->n_dims >= 2 && cfg->n_head && q->ne[1] % cfg->n_head == 0)
            cfg->n_head_dim = static_cast<u32>(q->ne[1] / cfg->n_head);
    }
    // nemotron_h: blk.0 is recurrent; scan for the first attention block's attn_q.
    if (cfg->n_head_dim == 0 && std::strcmp(a, "nemotron_h") == 0) {
        for (u32 l = 0; l < cfg->n_layer && cfg->n_head_dim == 0; ++l) {
            char nm[64];
            std::snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", l);
            if (const GgufTensor* q = g.tensor(nm)) {
                if (q->n_dims >= 2 && cfg->n_head && q->ne[1] % cfg->n_head == 0)
                    cfg->n_head_dim = static_cast<u32>(q->ne[1] / cfg->n_head);
            }
        }
    }
    // qwen35: blk.0 is recurrent; take head_dim from the first full-attention block.
    if (cfg->n_head_dim == 0) {
        for (u32 l = 0; l < cfg->n_layer; ++l) {
            char nm[64];
            std::snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", l);
            if (const GgufTensor* qn = g.tensor(nm)) {
                if (qn->n_dims >= 1) cfg->n_head_dim = static_cast<u32>(qn->ne[0]);
                break;
            }
        }
    }
    if (cfg->n_head_dim == 0) cfg->n_head_dim = cfg->n_embd / cfg->n_head;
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
    // gpt-oss routes with SOFTMAX_WEIGHT (top-k by raw logit, then softmax over the k);
    // the GGUF omits expert_gating_func, so set it explicitly.
    if (std::strcmp(a, "gpt-oss") == 0 || std::strcmp(a, "gptoss_moe") == 0) {
        cfg->expert_gating = 3;
        // YaRN RoPE: ggml multiplies cos/sin by mscale = 1 + 0.1*ln(1/freq_scale)
        // (attn_factor = 1). freq_scale = 1/factor. This scales Q and K, not the
        // attention-sink logits, so it cannot be folded into the KQ scale alone.
        f32 yarn_factor = 0.0f;
        if (arch_f32(g, a, "rope.scaling.factor", &yarn_factor) && yarn_factor > 1.0f) {
            cfg->rope_attn_mscale = 1.0f + 0.1f * std::log(yarn_factor);
            cfg->rope_yarn_freq_scale = 1.0f / yarn_factor;
            arch_f32(g, a, "rope.scaling.yarn_ext_factor", &cfg->rope_yarn_ext_factor);
            // ggml_rope_yarn_corr_dims: n_dims*ln(n_ctx_orig/(beta*2pi))/(2*ln(theta)),
            // floored at the start and ceiled at the end.
            u32 n_ctx_orig_u = 4096;
            arch_u32(g, a, "rope.scaling.original_context_length", &n_ctx_orig_u);
            const f32 n_ctx_orig = static_cast<f32>(n_ctx_orig_u);
            const f32 n_dims = static_cast<f32>(cfg->n_head_dim);
            const f32 log_base = std::log(cfg->rope_theta);
            auto corr_dim = [&](f32 beta) {
                return n_dims *
                       std::log(n_ctx_orig / (beta * 2.0f * 3.14159265358979323846f)) /
                       (2.0f * log_base);
            };
            cfg->rope_yarn_corr0 = std::max(0.0f, std::floor(corr_dim(32.0f)));
            cfg->rope_yarn_corr1 = std::min(n_dims - 1.0f, std::ceil(corr_dim(1.0f)));
        }
    }
    // deepseek2 MLA: low-rank compressed KV.
    if (std::strcmp(a, "deepseek2") == 0) {
        cfg->is_mla = true;
        // Gating: honour the GGUF key when present (1 softmax, 2 sigmoid,
        // 3 raw-logit top-k softmax, 4 sqrt-softplus); otherwise llama.cpp
        // defaults DeepSeek V2/V2.5 files to softmax. Sigmoid is only the
        // legacy GLM 4.7 Lite fallback (47/48 layers, vocab 154880).
        u32 gating = 1;
        if (arch_u32(g, a, "expert_gating_func", &gating)) {
            if (gating < 1 || gating > 4) gating = 1;
        } else {
            gating = ((cfg->n_layer == 47 || cfg->n_layer == 48) && cfg->n_vocab == 154880) ? 2 : 1;
        }
        cfg->expert_gating = gating;
        // expert_weights_norm is read above from metadata (default false); the
        // reference only normalises top-k weights when the file asks for it.
        arch_f32(g, a, "expert_weights_scale", &cfg->expert_weights_scale);
        if (!(cfg->expert_weights_scale > 0.0f)) cfg->expert_weights_scale = 1.0f;
        arch_u32(g, a, "attention.kv_lora_rank", &cfg->kv_lora);
        arch_u32(g, a, "attention.key_length", &cfg->head_k);
        arch_u32(g, a, "attention.value_length", &cfg->head_v);
        arch_u32(g, a, "rope.dimension_count", &cfg->n_rot);
        arch_u32(g, a, "leading_dense_block_count", &cfg->leading_dense);
        // YaRN attention-scale pre-factor (deepseek2). Mirrors the reference:
        //   freq_scale   = 1/sqrt(factor)
        //   log_mul      = yarn_log_multiplier / 0.1   (undo convert-script factor)
        //   attn_factor  = 1                             (deepseek2 yarn_attn_factor)
        //   mscale       = attn_factor*(1+0.1*log(1/freq_scale))
        //                  * (1+0.1*log_mul*log(1/freq_scale))
        //   kq_scale     = mscale^2 / sqrt(head_k)
        arch_f32(g, a, "rope.scaling.factor", &cfg->rope_yarn_factor);
        arch_f32(g, a, "rope.scaling.yarn_log_multiplier", &cfg->rope_yarn_log_mul);
        if (cfg->rope_yarn_factor > 0.0f && cfg->head_k > 0) {
            const f32 freq_scale = 1.0f / cfg->rope_yarn_factor;
            const f32 log_mul = cfg->rope_yarn_log_mul / 0.1f;
            const f32 lf = std::log(1.0f / freq_scale);
            // deepseek2 get_yarn_attn_factor() returns 1.0 (the cos/sin magnitude
            // cancels); the graph's attn_factor_org therefore equals 1.0.
            const f32 attn_factor_org = 1.0f;
            const f32 mscale = attn_factor_org * (1.0f + 0.1f * log_mul * lf);
            cfg->mla_kq_scale = mscale * mscale / std::sqrt(static_cast<f32>(cfg->head_k));
            cfg->rope_yarn_freq_scale = freq_scale;
            // YaRN NTK-by-parts ramp correction dims (beta_fast=32, beta_slow=1,
            // truncated) — mirrors ggml_rope_yarn_corr_dims.
            const f32 n_dims = static_cast<f32>(cfg->n_rot > 0 ? cfg->n_rot : cfg->head_k);
            const f32 n_ctx_orig = 4096.0f;  // deepseek2 GGUFs use 4096
            const f32 pi = 3.14159265358979323846f;
            auto corr_dim = [&](f32 n_rot_beta) {
                return n_dims * std::log(n_ctx_orig / (n_rot_beta * 2.0f * pi)) / (2.0f * std::log(10000.0f));
            };
            f32 start = std::floor(corr_dim(32.0f));
            f32 end = std::ceil(corr_dim(1.0f));
            cfg->rope_yarn_corr0 = std::max(0.0f, start);
            cfg->rope_yarn_corr1 = std::min(n_dims - 1.0f, end);
        }
    }
    // qwen35 Gated DeltaNet hybrid. Prefer metadata, fall back to tensor shapes
    // (the shapes are always present for the recurrent layers).
    if (std::strcmp(a, "qwen35") == 0 || std::strcmp(a, "qwen3_5") == 0 ||
        std::strcmp(a, "qwen35moe") == 0 || std::strcmp(a, "qwen4exp") == 0) {
        cfg->is_qwen35 = true;
        if (!arch_u32(g, a, "full_attention_interval", &cfg->full_attn_interval) ||
            cfg->full_attn_interval == 0)
            cfg->full_attn_interval = 4;
        arch_u32(g, a, "ssm.conv_kernel", &cfg->ssm_d_conv);
        arch_u32(g, a, "ssm.state_size", &cfg->ssm_d_state);
        arch_u32(g, a, "ssm.time_step_rank", &cfg->ssm_dt_rank);
        arch_u32(g, a, "ssm.group_count", &cfg->ssm_n_group);
        arch_u32(g, a, "ssm.inner_size", &cfg->ssm_d_inner);
        // rope dims for the full-attention layers (text 1-D M-RoPE -> RoPE).
        if (!arch_u32(g, a, "rope.dimension_count", &cfg->n_rot) || cfg->n_rot == 0)
            cfg->n_rot = cfg->n_head_dim;
        // Derive the SSM geometry from blk.0 tensor shapes when metadata is absent.
        if (const GgufTensor* t = g.tensor("blk.0.ssm_conv1d.weight")) {
            if (t->n_dims >= 2) {
                cfg->ssm_d_conv = static_cast<u32>(t->ne[0]);
                const u64 conv_dim = t->ne[1];
                if (const GgufTensor* o = g.tensor("blk.0.ssm_out.weight")) {
                    cfg->ssm_d_inner = static_cast<u32>(o->ne[0]);  // value_dim
                    if (cfg->ssm_d_state == 0) {
                        // head_v == head_k == ssm_norm length
                        if (const GgufTensor* nm = g.tensor("blk.0.ssm_norm.weight"))
                            cfg->ssm_d_state = static_cast<u32>(nm->ne[0]);
                    }
                    if (cfg->ssm_dt_rank == 0) {
                        if (const GgufTensor* a0 = g.tensor("blk.0.ssm_a"))
                            cfg->ssm_dt_rank = static_cast<u32>(a0->ne[0]);
                    }
                    const u64 key_dim = (conv_dim - cfg->ssm_d_inner) / 2;
                    if (cfg->ssm_d_state)
                        cfg->ssm_n_group = static_cast<u32>(key_dim / cfg->ssm_d_state);
                }
            }
        }
        if (cfg->ssm_d_conv == 0) cfg->ssm_d_conv = 4;
        if (cfg->ssm_d_state == 0) cfg->ssm_d_state = 128;
        if (cfg->ssm_dt_rank == 0) cfg->ssm_dt_rank = 32;
        if (cfg->ssm_n_group == 0) cfg->ssm_n_group = 16;
        if (cfg->ssm_d_inner == 0) cfg->ssm_d_inner = cfg->n_embd;
    }
    // nemotron_h Mamba2 hybrid.
    if (std::strcmp(a, "nemotron_h") == 0) {
        cfg->is_nemotron_h = true;
        arch_u32(g, a, "ssm.conv_kernel", &cfg->ssm_d_conv);
        arch_u32(g, a, "ssm.state_size", &cfg->ssm_d_state);
        arch_u32(g, a, "ssm.inner_size", &cfg->ssm_d_inner);
        arch_u32(g, a, "ssm.time_step_rank", &cfg->ssm_dt_rank);
        arch_u32(g, a, "ssm.group_count", &cfg->ssm_n_group);
        if (cfg->ssm_d_conv == 0) cfg->ssm_d_conv = 4;
        if (cfg->ssm_d_state == 0) cfg->ssm_d_state = 128;
        if (cfg->ssm_dt_rank == 0) cfg->ssm_dt_rank = 96;
        if (cfg->ssm_n_group == 0) cfg->ssm_n_group = 8;
        if (cfg->ssm_d_inner == 0) cfg->ssm_d_inner = cfg->n_embd;
    }
    // qwen4exp: Qwen Sparse Attention indexer, Gated Residual, n-gram PLE.
    if (std::strcmp(a, "qwen4exp") == 0) {
        cfg->is_qwen4exp = true;
        arch_u32(g, a, "hyper_connection.count", &cfg->hc_count);
        arch_u32(g, a, "hyper_connection.low_rank", &cfg->hc_low_rank);
        arch_u32(g, a, "attention.indexer.head_count", &cfg->indexer_n_head);
        arch_u32(g, a, "attention.indexer.key_length", &cfg->indexer_head_size);
        arch_u32(g, a, "attention.indexer.top_k", &cfg->indexer_top_k);
        arch_u32(g, a, "ple.ngram_size", &cfg->ple_ngram_size);
        arch_u32(g, a, "ple.heads_per_ngram", &cfg->ple_heads_per_ngram);
        arch_u32(g, a, "ple.conv_kernel", &cfg->ple_conv_kernel);
        arch_u32(g, a, "embedding_length_per_layer_input", &cfg->ple_embd_per_layer);
        if (arch_u32(g, a, "ple.layers", &cfg->ple_layer)) cfg->has_ple = true;
        if (cfg->hc_count == 0) cfg->hc_count = 4;
        if (cfg->hc_low_rank == 0) cfg->hc_low_rank = cfg->n_embd;
    }
    return true;
}

}  // namespace moksha
