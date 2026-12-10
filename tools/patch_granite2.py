"""Finish the granite patch: helpers, declarations, logit scale."""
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

patch("src/vm/engine.h", [(
    "    bool forward_batch(const u32* ids, u32 nt, u32 pos0);",
    "    bool forward_batch(const u32* ids, u32 nt, u32 pos0);\n"
    "    void residual_add(f32* branch, u32 n);\n"
    "    void logit_scale_apply();",
)])

patch("src/vm/engine.cpp", [
    (
        "    kern::rmsnorm(xb_, x_, out_norm_, cfg_.n_embd, cfg_.rms_eps);\n"
        "    if (want_logits_) gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, cfg_.n_embd);\n"
        "    ++stats_.tokens;",
        "    kern::rmsnorm(xb_, x_, out_norm_, cfg_.n_embd, cfg_.rms_eps);\n"
        "    if (want_logits_) {\n"
        "        gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, cfg_.n_embd);\n"
        "        logit_scale_apply();\n"
        "    }\n"
        "    ++stats_.tokens;",
    ),
    (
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
    ),
])
print("done")
