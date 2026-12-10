"""Insert the granite helpers and apply the logit scale to the standard head."""
import sys

p = "src/vm/engine.cpp"
s = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"

anchor = "void Engine::attention(u32 kv_slot, u32 pos, const f32* sinks) {"
if s.count(anchor) != 1:
    sys.exit("attention anchor: %d" % s.count(anchor))
if "void Engine::residual_add(" in s:
    print("helpers already present")
else:
    body = "\n".join([
        "// Granite scales every residual branch by the same factor. The helper is a",
        "// plain add for every other family (the scale defaults to 1.0).",
        "void Engine::residual_add(f32* branch, u32 n) {",
        "    const f32 s = cfg_.granite_residual_scale;",
        "    if (s == 1.0f) {",
        "        kern::vec_add(x_, branch, n);",
        "        return;",
        "    }",
        "    for (u32 i = 0; i < n; ++i) x_[i] += s * branch[i];",
        "}",
        "",
        "void Engine::logit_scale_apply() {",
        "    const f32 s = cfg_.granite_logit_scale;",
        "    if (s != 1.0f) kern::vec_scale(logits_, s, cfg_.n_vocab);",
        "}",
        "",
    ]).replace("\n", nl)
    s = s.replace(anchor, body + anchor)

old = "\n".join([
    "        gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, cfg_.n_embd);",
    "    ++stats_.tokens;",
]).replace("\n", nl)
new = "\n".join([
    "        gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, cfg_.n_embd);",
    "        logit_scale_apply();",
    "    ++stats_.tokens;",
]).replace("\n", nl)
if "logit_scale_apply();\n" + nl not in s:
    if s.count(old) < 1:
        sys.exit("logit site not found")
    s = s.replace(old, new, 1)
    print("logit scale applied to the first head site")
else:
    print("logit scale already applied")

open(p, "w", encoding="utf-8", newline="").write(s)
print("engine patched")
