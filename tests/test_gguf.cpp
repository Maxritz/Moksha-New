// MOKSHA — Gate 0: GGUF parser contract test.
#include <cstdio>
#include <cstring>

#include "core/arena.h"
#include "gguf/arch_registry.h"
#include "gguf/gguf_reader.h"
#include "synthetic_gguf.h"

int main() {
    const char* path = "synthetic_test.gguf";
    synth::Spec spec;
    char err[512];
    if (!synth::write_model(path, spec, err, sizeof(err))) {
        std::printf("FAIL write_model: %s\n", err);
        return 1;
    }

    int fails = 0;
    auto check = [&](bool cond, const char* what) {
        if (!cond) {
            std::printf("FAIL %s\n", what);
            ++fails;
        } else {
            std::printf("ok   %s\n", what);
        }
    };

    moksha::Arena arena;
    check(arena.init(16ull << 20), "arena init");
    moksha::GgufFile g;
    check(g.open(path, arena, err, sizeof(err)), "gguf open");
    if (fails) return 1;

    check(g.version() == 3, "gguf version 3");
    check(g.n_tensors() == 23, "tensor count");
    check(g.alignment() == 32, "alignment 32");
    check(g.file_data() != nullptr && g.file_data_size() > 0, "data section mapped");

    moksha::ModelConfig cfg;
    check(moksha::arch_resolve(g, &cfg, err, sizeof(err)), "arch resolve");
    check(cfg.n_layer == spec.n_layer, "layer count");
    check(cfg.n_embd == spec.n_embd, "embedding length");
    check(cfg.n_head == spec.n_head && cfg.n_head_kv == spec.n_head_kv, "head counts");
    check(cfg.n_expert == spec.n_expert && cfg.n_expert_used == spec.top_k, "expert counts");
    check(cfg.n_ff == spec.n_ff, "ffn width");
    check(cfg.n_vocab == 261, "vocab size from token array");
    check(cfg.experts_packed, "packed expert layout");

    const moksha::GgufTensor* te = g.tensor("token_embd.weight");
    check(te && te->ne[0] == spec.n_embd && te->n_dims == 2, "token embedding shape");
    check(te && te->nbytes == static_cast<moksha::u64>(spec.n_embd) * cfg.n_vocab * 4,
          "token embedding bytes");

    const moksha::GgufTensor* ex = g.tensor("blk.0.ffn_gate_exps.weight");
    check(ex && ex->n_dims == 3 && ex->ne[2] == spec.n_expert, "expert tensor rank");
    check(ex && ex->expert_stride * spec.n_expert == ex->nbytes, "expert stride covers payload");
    check(ex && ex->type == spec.expert_type, "expert quantisation");

    const moksha::GgufTensor* dn = g.tensor("blk.1.ffn_down_exps.weight");
    check(dn && dn->ne[0] == spec.n_ff && dn->ne[1] == spec.n_embd, "down projection shape");

    const moksha::GgufString* toks = nullptr;
    moksha::u64 n_toks = 0;
    check(g.token_array(&toks, &n_toks) && n_toks == 261 && toks != nullptr, "token array");
    check(toks && toks[256].view() == "<|endoftext|>", "special token text");

    // Every tensor must point inside the mapping.
    bool inside = true;
    for (moksha::u32 i = 0; i < g.n_tensors(); ++i) {
        const moksha::GgufTensor* t = g.tensor_index(i);
        const moksha::u8* base = g.file_data();
        if (t->data < base || t->data + t->nbytes > base + g.file_data_size()) inside = false;
    }
    check(inside, "tensor pointers inside mapping");

    g.close();
    arena.release();
    std::remove(path);
    std::printf(fails ? "test_gguf: FAILED (%d)\n" : "test_gguf: PASSED\n", fails);
    return fails ? 1 : 0;
}
