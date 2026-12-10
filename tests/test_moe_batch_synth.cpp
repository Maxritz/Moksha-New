// MOKSHA — engine-level parity between moe_batch() and the per-token moe loop.
//
// The grouped prefill expert step is decided inside moe_batch(): the routing copy,
// the counting sort, the tail group shorter than four, the per-token accumulation
// and the decline rules. test_gemv_nt covers the two kernels and nothing covered
// that wiring, so this test runs the same prompt through a fresh engine with the
// per-token loop (group 1) and through a second fresh engine with the grouped
// path (group 4), and requires every logit to match bit for bit.
//
// Two engines, not two prefills of one: reset() clears the KV ring and the
// routing cache but not the hybrid recurrent state, so a second prefill in one
// engine would differ for a reason that has nothing to do with grouping.
//
// The model is built here by the synthetic writer, with the expert layout this
// path needs (Q4_K gate/up, Q6_K down) and no model download, so the gate runs
// on every machine. The prompt is 14 tokens: three full groups of four and a
// two-token tail group. The test also counts the chunks moe_batch() served, so a
// decline cannot pass by comparing the per-token loop against itself.
#include <cmath>
#include <cstdio>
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

bool run(const char* path, u32 group, Run& out) {
    moksha::EngineOpts o;
    o.n_threads = 2;
    o.n_ctx = 128;
    moksha::Engine engine;
    char err[512];
    if (!engine.load(path, o, err, sizeof(err))) {
        std::printf("FAIL load: %s\n", err);
        return false;
    }
    engine.set_prefill_expert_group(group);
    if (!engine.prefill(kIds, 14, err, sizeof(err))) {
        std::printf("FAIL prefill: %s\n", err);
        return false;
    }
    const f32* lg = engine.logits();
    if (!lg) {
        std::printf("FAIL no logits\n");
        return false;
    }
    out.logits.assign(lg, lg + engine.vocab());
    out.grouped_chunks = engine.moe_batch_runs();
    out.finite = true;
    f32 energy = 0.0f;
    u32 bad = 0;
    f32 mx = 0.0f;
    for (f32 v : out.logits) {
        if (!std::isfinite(v)) ++bad;
        if (std::fabs(v) > mx) mx = std::fabs(v);
        energy += v * v;
    }
    std::printf("     group %u: %u non-finite, max |logit| %.4g, energy %.4g\n", group, bad, mx,
                energy);
    out.finite = (bad == 0) && energy > 0.0f;
    return true;
}
}  // namespace

int main() {
    const char* path = "synthetic_moe_batch.gguf";
    synth::Spec spec;
    // moe_batch() is wired into the qwen35 batch path, so the model has to be a
    // qwen35moe one: the generic batch path refuses an MoE layer outright.
    spec.arch = "qwen35moe";
    spec.n_layer = 2;
    spec.n_embd = 256;   // QK_K-aligned, the grouped path's requirement
    spec.n_head = 4;
    spec.n_head_kv = 2;
    spec.n_ff = 512;
    spec.n_expert = 8;
    spec.top_k = 2;
    spec.ctx = 128;
    spec.expert_type = moksha::TensorType::Q4_K;
    spec.down_type = moksha::TensorType::Q6_K;
    char err[512];
    if (!synth::write_model(path, spec, err, sizeof(err))) {
        std::printf("FAIL write_model: %s\n", err);
        return 1;
    }

    Run plain;
    Run grouped;
    bool ok = run(path, 1, plain) && run(path, 4, grouped);
    std::remove(path);
    if (!ok) return 1;

    int fails = 0;
    auto check = [&](bool cond, const char* what) {
        std::printf("%s %s\n", cond ? "ok  " : "FAIL", what);
        if (!cond) ++fails;
    };
    check(plain.grouped_chunks == 0, "group 1 runs the per-token loop");
    check(grouped.grouped_chunks > 0, "group 4 runs moe_batch()");
    check(plain.finite && grouped.finite, "logits finite and not all zero");
    std::printf("     %u logits, %llu grouped chunks\n", static_cast<unsigned>(plain.logits.size()),
                static_cast<unsigned long long>(grouped.grouped_chunks));

    bool same = plain.logits.size() == grouped.logits.size();
    u32 at = 0;
    if (same) {
        for (u32 i = 0; i < plain.logits.size(); ++i) {
            if (std::memcmp(&plain.logits[i], &grouped.logits[i], sizeof(f32)) != 0) {
                same = false;
                at = i;
                break;
            }
        }
    }
    check(same, "0-byte logit difference");
    if (!same) {
        std::printf("     logit %u: per-token %.9g grouped %.9g\n", at, plain.logits[at],
                    grouped.logits[at]);
    }

    std::printf(fails ? "test_moe_batch_synth: FAILED (%d)\n" : "test_moe_batch_synth: PASSED\n",
                fails);
    return fails ? 1 : 0;
}
