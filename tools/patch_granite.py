"""Implement the four Granite scales and bind the family."""
import sys

def patch(path, pairs):
    s = open(path, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in s else "\n"
    for old, new in pairs:
        old = old.replace("\n", nl)
        new = new.replace("\n", nl)
        if s.count(old) != 1:
            sys.exit("%s: %d matches for: %s" % (path, s.count(old), old[:70]))
        s = s.replace(old, new)
    open(path, "w", encoding="utf-8", newline="").write(s)
    print("patched", path)

# 1. Config fields.
patch("src/gguf/arch_registry.h", [(
    "    bool is_gemma4 = false;",
    "    bool is_gemma4 = false;\n"
    "    // granite: four scalars the graph applies outside the weights.\n"
    "    bool is_granite = false;\n"
    "    f32 granite_attn_scale = 0.0f;  // 0 = 1/sqrt(head_dim)\n"
    "    f32 granite_embed_scale = 1.0f;\n"
    "    f32 granite_residual_scale = 1.0f;\n"
    "    f32 granite_logit_scale = 1.0f;",
)])

# 2. Registry: bind the family and read the scalars.
patch("src/gguf/arch_registry.cpp", [
    ('                           "inkling2_loop"};',
     '                           "inkling2_loop", "granite"};'),
    ('    // RoPE pairing per architecture; see arch_rope_norm.\n    cfg->rope_norm = arch_rope_norm(a);',
     '    // RoPE pairing per architecture; see arch_rope_norm.\n'
     '    cfg->rope_norm = arch_rope_norm(a);\n'
     '\n'
     '    // granite applies four scales outside the weights: the embedding is\n'
     '    // multiplied by 12, every residual branch by 0.22, the attention logits\n'
     '    // by 1/64 (instead of 1/sqrt(head_dim)) and the output logits by 10.\n'
     '    // Without them the file loads and answers with garbage.\n'
     '    if (std::strcmp(a, "granite") == 0) {\n'
     '        cfg->is_granite = true;\n'
     '        if (!arch_f32(g, a, "attention.scale", &cfg->granite_attn_scale))\n'
     '            cfg->granite_attn_scale = 0.0f;\n'
     '        if (!arch_f32(g, a, "embedding_scale", &cfg->granite_embed_scale))\n'
     '            cfg->granite_embed_scale = 1.0f;\n'
     '        if (!arch_f32(g, a, "residual_scale", &cfg->granite_residual_scale))\n'
     '            cfg->granite_residual_scale = 1.0f;\n'
     '        if (!arch_f32(g, a, "logit_scale", &cfg->granite_logit_scale))\n'
     '            cfg->granite_logit_scale = 1.0f;\n'
     '        std::fprintf(stderr,\n'
     '                     "moksha: granite scales: attention %.6g, embedding %.4g, residual %.4g, "\n'
     '                     "logits %.4g\\n",\n'
     '                     static_cast<double>(cfg->granite_attn_scale),\n'
     '                     static_cast<double>(cfg->granite_embed_scale),\n'
     '                     static_cast<double>(cfg->granite_residual_scale),\n'
     '                     static_cast<double>(cfg->granite_logit_scale));\n'
     '    }'),
])

# 3. Attention scale in both the single-token and the batch path.
patch("src/vm/engine.cpp", [
    ("    c.scale = 1.0f / std::sqrt(static_cast<f32>(cfg_.n_head_dim));\n    pool_.run(attn_task, &c, cfg_.n_head);",
     "    c.scale = cfg_.granite_attn_scale > 0.0f\n"
     "                  ? cfg_.granite_attn_scale\n"
     "                  : 1.0f / std::sqrt(static_cast<f32>(cfg_.n_head_dim));\n"
     "    pool_.run(attn_task, &c, cfg_.n_head);"),
])

# 4. Embedding scale on the standard token path.
patch("src/vm/engine.cpp", [(
    "    kern::dequant_row(tok_embd_.t, row, x_, cfg_.n_embd);\n"
    "    if (has_hadamard_) fwht_inverse(x_, cfg_.n_embd);",
    "    kern::dequant_row(tok_embd_.t, row, x_, cfg_.n_embd);\n"
    "    if (cfg_.granite_embed_scale != 1.0f) kern::vec_scale(x_, cfg_.granite_embed_scale, cfg_.n_embd);\n"
    "    if (has_hadamard_) fwht_inverse(x_, cfg_.n_embd);",
)])

# 5. Residual scale: every residual add goes through one helper.
s = open("src/vm/engine.cpp", encoding="utf-8", newline="").read()
n = s.count("kern::vec_add(x_, ")
s = s.replace("kern::vec_add(x_, down_, cfg_.n_embd);", "residual_add(down_, cfg_.n_embd);")
s = s.replace("kern::vec_add(x_, moe_out_, cfg_.n_embd);", "residual_add(moe_out_, cfg_.n_embd);")
s = s.replace("kern::vec_add(x_, proj_, cfg_.n_embd);", "residual_add(proj_, cfg_.n_embd);")
s = s.replace("kern::vec_add(x_, proj_, n_embd);", "residual_add(proj_, n_embd);")
s = s.replace("kern::vec_add(x_, down_, n_embd);", "residual_add(down_, n_embd);")
open("src/vm/engine.cpp", "w", encoding="utf-8", newline="").write(s)
print("residual sites rewritten:", n)

# 6. Logit scale after the head, both paths.
patch("src/vm/engine.cpp", [
    ("    if (want_logits_) gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, cfg_.n_embd);\n    ++stats_.tokens;",
     "    if (want_logits_) {\n"
     "        gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, cfg_.n_embd);\n"
     "        logit_scale_apply();\n"
     "    }\n"
     "    ++stats_.tokens;"),
])

# 7. The helper bodies, before attention().
patch("src/vm/engine.cpp", [(
    "void Engine::attention(u32 kv_slot, u32 pos, const f32* sinks) {",
    "// Granite scales every residual branch by the same factor. The helper is a\n"
    "// plain add for every other family (the scale defaults to 1.0).\n"
    "void Engine::residual_add(f32* branch, u32 n) {\n"
    "    const f32 s = cfg_.granite_residual_scale;\n"
    "    if (s == 1.0f) {\n"
    "        kern::vec_add(x_, branch, n);\n"
    "        return;\n"
    "    }\n"
    "    for (u32 i = 0; i < n; ++i) x_[i] += s * branch[i];\n"
    "}\n"
    "\n"
    "void Engine::logit_scale_apply() {\n"
    "    const f32 s = cfg_.granite_logit_scale;\n"
    "    if (s != 1.0f) kern::vec_scale(logits_, s, cfg_.n_vocab);\n"
    "}\n"
    "\n"
    "void Engine::attention(u32 kv_slot, u32 pos, const f32* sinks) {",
)])

# 8. Declarations.
patch("src/vm/engine.h", [(
    "    bool forward_batch(const u32* ids, u32 nt, u32 pos0);",
    "    bool forward_batch(const u32* ids, u32 nt, u32 pos0);\n"
    "    void residual_add(f32* branch, u32 n);\n"
    "    void logit_scale_apply();",
)])

print("done")
