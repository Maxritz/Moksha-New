// MOKSHA — engine-level parity between moe_batch() and the per-token moe loop.
//
// The grouped prefill expert step is decided inside moe_batch(): the routing copy,
// the counting sort, the tail group shorter than four, the per-token accumulation
// and the decline rules. test_gemv_nt covers the two kernels and nothing covered
// that wiring, so this test runs the same prompt through a fresh engine with the
// per-token loop (group 1) and through a second fresh engine with the grouped
// path (group 4), and requires every logit to match bit for bit.
//
// Two engines, not two prefills of one: reset() clears the KV ring, the routing
// cache and the hybrid recurrent state, so a second prefill in one engine would
// match, but a fresh engine keeps this test about grouping alone.
//
// The model is built here by the synthetic writer, with the expert layout this
// path needs (Q4_K gate/up, Q6_K down) and no model download, so the gate runs
// on every machine. The prompt is 14 tokens: three full groups of four and a
// two-token tail group. The test also counts the chunks moe_batch() served, so a
// decline cannot pass by comparing the per-token loop against itself.
//
// The decline rules get the same treatment: per-expert bias, SOFTMAX_WEIGHT
// gating (expert_gating 3), a baked expert store, a layer-dump path, weight
// loops and an expert type the grouped kernels do not take each make moe_batch()
// return false. For each one the test requires two things: the grouped path
// served no chunk, and the logits still match the per-token loop bit for bit. A
// rule that stopped declining would fail the first check, and a rule that
// declined but changed the arithmetic would fail the second.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "synthetic_gguf.h"
#include "vm/engine.h"

using moksha::f32;
using moksha::u32;
using moksha::u64;

namespace {
const u32 kIds[] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23};

struct Run {
    std::vector<f32> logits;
    u64 grouped_chunks = 0;
    bool finite = false;
};

// What a case turns on. `bias` and `expert_type` live in the model file, `gating`,
// `bake`, `loops` and `dump` are engine settings.
struct Case {
    const char* name;
    bool bias = false;
    u32 gating = 0;
    u32 bake_bits = 0;
    bool dump = false;
    u32 loops = 1;
    moksha::TensorType expert_type = moksha::TensorType::Q4_K;
    bool expect_grouped = false;
};

void set_dump_env(const char* path) {
#ifdef _WIN32
    _putenv_s("MOKSHA_LAYER_DUMP", path ? path : "");
#else
    if (path)
        setenv("MOKSHA_LAYER_DUMP", path, 1);
    else
        unsetenv("MOKSHA_LAYER_DUMP");
#endif
}

bool run(const char* path, u32 group, const Case& c, Run& out) {
    moksha::EngineOpts o;
    o.n_threads = 2;
    o.n_ctx = 128;
    o.bake_bits = c.bake_bits;
    o.loops = c.loops;
    set_dump_env(c.dump ? "synthetic_moe_dump.txt" : nullptr);
    moksha::Engine engine;
    char err[512];
    if (!engine.load(path, o, err, sizeof(err))) {
        std::printf("FAIL load: %s\n", err);
        set_dump_env(nullptr);
        return false;
    }
    engine.set_prefill_expert_group(group);
    if (c.gating) engine.set_expert_gating(c.gating);
    if (!engine.prefill(kIds, 14, err, sizeof(err))) {
        std::printf("FAIL prefill: %s\n", err);
        set_dump_env(nullptr);
        return false;
    }
    set_dump_env(nullptr);
    const f32* lg = engine.logits();
    if (!lg) {
        std::printf("FAIL no logits\n");
        return false;
    }
    out.logits.assign(lg, lg + engine.vocab());
    out.grouped_chunks = engine.moe_batch_runs();
    f32 energy = 0.0f;
    u32 bad = 0;
    for (f32 v : out.logits) {
        if (!std::isfinite(v)) ++bad;
        energy += v * v;
    }
    out.finite = (bad == 0) && energy > 0.0f;
    return true;
}

bool same(const std::vector<f32>& a, const std::vector<f32>& b, u32& at) {
    if (a.size() != b.size()) return false;
    for (u32 i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(f32)) != 0) {
            at = i;
            return false;
        }
    }
    return true;
}
}  // namespace

int main() {
    synth::Spec base;
    // moe_batch() is wired into the qwen35 batch path, so the model has to be a
    // qwen35moe one: the generic batch path refuses an MoE layer outright.
    base.arch = "qwen35moe";
    base.n_layer = 2;
    base.n_embd = 256;   // QK_K-aligned, the grouped path's requirement
    base.n_head = 4;
    base.n_head_kv = 2;
    base.n_ff = 512;
    base.n_expert = 8;
    base.top_k = 2;
    base.ctx = 128;
    base.expert_type = moksha::TensorType::Q4_K;
    base.down_type = moksha::TensorType::Q6_K;

    const Case cases[] = {
        {"grouped path runs", false, 0, 0, false, 1, moksha::TensorType::Q4_K, true},
        {"per-expert bias", true, 0, 0, false, 1, moksha::TensorType::Q4_K, false},
        {"expert_gating 3", false, 3, 0, false, 1, moksha::TensorType::Q4_K, false},
        {"baked experts", false, 0, 4, false, 1, moksha::TensorType::Q4_K, false},
        {"layer dump", false, 0, 0, true, 1, moksha::TensorType::Q4_K, false},
        {"weight loops", false, 0, 0, false, 2, moksha::TensorType::Q4_K, false},
        {"Q8_0 experts", false, 0, 0, false, 1, moksha::TensorType::Q8_0, false},
    };

    int fails = 0;
    auto check = [&](bool cond, const char* what) {
        std::printf("%s %s\n", cond ? "ok  " : "FAIL", what);
        if (!cond) ++fails;
    };

    for (const Case& c : cases) {
        synth::Spec spec = base;
        spec.expert_bias = c.bias;
        spec.expert_type = c.expert_type;
        // Q6_K down with Q4_K gate/up is the layout the grouped path takes; any
        // other expert type is a decline case, so down follows the gate.
        spec.down_type = c.expert_type == moksha::TensorType::Q4_K ? moksha::TensorType::Q6_K
                                                                   : moksha::TensorType::Unknown;
        const char* path = "synthetic_moe_batch.gguf";
        char err[512];
        if (!synth::write_model(path, spec, err, sizeof(err))) {
            std::printf("FAIL write_model(%s): %s\n", c.name, err);
            ++fails;
            continue;
        }
        Run plain;
        Run grouped;
        const bool ok = run(path, 1, c, plain) && run(path, 4, c, grouped);
        std::remove(path);
        std::remove("synthetic_moe_dump.txt");
        if (!ok) {
            ++fails;
            continue;
        }
        std::printf("     %s: %llu grouped chunks, %u logits\n", c.name,
                    static_cast<unsigned long long>(grouped.grouped_chunks),
                    static_cast<unsigned>(plain.logits.size()));
        if (c.expect_grouped) {
            check(grouped.grouped_chunks > 0, "moe_batch() served the chunk");
            check(plain.grouped_chunks == 0, "group 1 ran the per-token loop");
        } else {
            check(grouped.grouped_chunks == 0, "moe_batch() declined the chunk");
        }
        check(plain.finite && grouped.finite, "logits finite and not all zero");
        u32 at = 0;
        const bool eq = same(plain.logits, grouped.logits, at);
        check(eq, "0-byte logit difference");
        if (!eq) {
            std::printf("     logit %u: per-token %.9g grouped %.9g\n", at, plain.logits[at],
                        grouped.logits[at]);
        }
    }

    std::printf(fails ? "test_moe_batch_synth: FAILED (%d)\n" : "test_moe_batch_synth: PASSED\n",
                fails);
    return fails ? 1 : 0;
}
