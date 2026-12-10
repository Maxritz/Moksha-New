"""Implement prism.hadamard.gdn_v_grouped: tiled -> grouped ssm_out input."""
import sys

def patch(path, pairs):
    s = open(path, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in s else "\n"
    for old, new in pairs:
        old = old.replace("\n", nl)
        new = new.replace("\n", nl)
        if s.count(old) != 1:
            sys.exit("%s: %d matches for %s" % (path, s.count(old), old[:60]))
        s = s.replace(old, new)
    open(path, "w", encoding="utf-8", newline="").write(s)
    print("patched", path)

patch("src/gguf/arch_registry.h", [(
    "    bool is_granite = false;",
    "    bool is_granite = false;\n"
    "    // prism.hadamard.gdn_v_grouped: the ssm_out input is stored in tiled\n"
    "    // value-head order and must be permuted to grouped order before the fold.\n"
    "    bool gdn_v_grouped = false;",
)])

patch("src/vm/engine.cpp", [
    # 1. Read the flag instead of refusing it.
    (
        "        // gdn_v_grouped reorders the value heads of ssm_out before the rotation.\n"
        "        // This build has no such permutation, so a file that sets it would run\n"
        "        // with permuted inputs and answer with garbage. Refuse instead.\n"
        "        u32 gdn_grouped = 0;\n"
        "        if (gguf_.get_u32(\"prism.hadamard.gdn_v_grouped\", &gdn_grouped) && gdn_grouped != 0)\n"
        "            return fail(\"prism.hadamard.gdn_v_grouped needs the grouped GDN value layout, \"\n"
        "                        \"which this build does not implement\");",
        "        // gdn_v_grouped reorders the value heads of ssm_out before the rotation:\n"
        "        // tiled [hd, n_k, rep] -> grouped [hd, rep, n_k].\n"
        "        u32 gdn_grouped = 0;\n"
        "        if (gguf_.get_u32(\"prism.hadamard.gdn_v_grouped\", &gdn_grouped) && gdn_grouped != 0)\n"
        "            cfg_.gdn_v_grouped = true;",
    ),
    # 2. Scratch buffer next to ssm_o_.
    (
        "        ssm_o_ = arena_.alloc_array<f32>(value_dim);",
        "        ssm_o_ = arena_.alloc_array<f32>(value_dim);\n"
        "        if (cfg_.gdn_v_grouped) gdn_perm_ = arena_.alloc_array<f32>(value_dim);",
    ),
    # 3. Apply the permutation before the fold.
    (
        "    if (has_hadamard_) {\n"
        "        fwht_transform(ssm_o_, value_dim);  // folded ssm_out input\n"
        "    }",
        "    if (cfg_.gdn_v_grouped) gdn_group_permute(ssm_o_, value_dim);\n"
        "    if (has_hadamard_) {\n"
        "        fwht_transform(ssm_o_, value_dim);  // folded ssm_out input\n"
        "    }",
    ),
    # 4. The helper, before attention().
    (
        "void Engine::attention(u32 kv_slot, u32 pos, const f32* sinks) {",
        "// prism.hadamard.gdn_v_grouped: the ssm_out input is stored in tiled value-head\n"
        "// order [hd, n_k, rep]; the fold was rounded in grouped order [hd, rep, n_k].\n"
        "// Grouped entry j = h + hd*(r + rep*k) reads tiled entry h + hd*(k + nk*r).\n"
        "void Engine::gdn_group_permute(f32* x, u32 n) {\n"
        "    const u32 nv = cfg_.ssm_dt_rank, nk = cfg_.ssm_n_group;\n"
        "    if (!gdn_perm_ || nv == 0 || nk == 0 || nv % nk != 0 || n % nv != 0) return;\n"
        "    const u32 hd = n / nv, rep = nv / nk;\n"
        "    if (rep <= 1) return;\n"
        "    for (u32 k = 0; k < nk; ++k)\n"
        "        for (u32 r = 0; r < rep; ++r)\n"
        "            for (u32 h = 0; h < hd; ++h)\n"
        "                gdn_perm_[h + hd * (r + rep * k)] = x[h + hd * (k + nk * r)];\n"
        "    std::memcpy(x, gdn_perm_, static_cast<size_t>(n) * sizeof(f32));\n"
        "}\n"
        "\n"
        "void Engine::attention(u32 kv_slot, u32 pos, const f32* sinks) {",
    ),
])

patch("src/vm/engine.h", [
    ("    void residual_add(f32* branch, u32 n);",
     "    void residual_add(f32* branch, u32 n);\n"
     "    void gdn_group_permute(f32* x, u32 n);"),
    ("    f32* ssm_o_ = nullptr;       // [value_dim]",
     "    f32* ssm_o_ = nullptr;       // [value_dim]\n"
     "    f32* gdn_perm_ = nullptr;    // [value_dim] scratch for gdn_v_grouped"),
])
print("done")
