// MOKSHA — engine-level equivalence of the grouped prefill expert step.
//
// test_gemv_nt covers the two grouped kernels. Nothing covered moe_batch()
// itself: the routing copy, the counting sort, the tail group shorter than four,
// the shared expert and the decline rules were guarded only by the end-to-end
// fingerprints. This test runs one prompt through a fresh engine with the
// per-token loop (expert group 1) and through a second fresh engine with the
// grouped path (group 4), and requires every logit to match bit for bit.
//
// Two engines, not two prefills of one engine, because reset() clears the KV
// ring, the routing cache and (since the qwen35moe norm fix) the hybrid
// recurrent state: a second prefill in one engine has to reproduce the first
// exactly, and this test checks that too. If reset() ever stops zeroing
// conv_state_/ssm_state_, the second pass starts from the first one's conv
// window and delta matrices and the repeat check fails.
//
// The prompt is 14 tokens, so the grouped run forms three full groups and one
// two-token tail group. The test also counts the chunks moe_batch() served:
// without that, a model whose expert types make the grouped path decline would
// compare the per-token loop against itself and pass, which is the failure this
// test exists to catch.
//
// Needs a real MoE model: a synthetic one is not in the tree, and the kernels
// need Q4_K gate/up plus Q4_K or Q6_K down. Pass the path as argv[1] or set
// MOKSHA_MINICPM_MODEL; without it the test prints SKIP and exits 77.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vm/engine.h"

using namespace moksha;

namespace {
// 14 tokens: a prefill chunk with three full groups of four and a tail of two.
const u32 kIds[] = {1000, 1001, 1002, 1003, 1004, 1005, 1006,
                    1007, 1008, 1009, 1010, 1011, 1012, 1013};

struct Run {
    std::vector<f32> logits;   // first prefill
    std::vector<f32> repeat;   // same prompt again, after reset()
    u64 grouped_chunks = 0;    // first prefill
    u64 repeat_chunks = 0;     // second prefill
};

// One fresh engine, two prefills of the same prompt with a reset() between.
bool run(const char* model, u32 group, Run& out) {
    EngineOpts opts;
    opts.n_threads = 4;
    opts.n_ctx = 64;
    opts.ram_gb = 4;  // the paged path, where the grouped reads matter most
    Engine eng;
    char err[512] = {0};
    if (!eng.load(model, opts, err, sizeof(err))) {
        std::printf("load failed: %s\n", err);
        return false;
    }
    eng.set_prefill_expert_group(group);
    if (!eng.prefill(kIds, 14, err, sizeof(err))) {
        std::printf("prefill failed: %s\n", err);
        return false;
    }
    const f32* lg = eng.logits();
    if (!lg) {
        std::printf("no logits after the prefill\n");
        return false;
    }
    out.logits.assign(lg, lg + eng.vocab());
    out.grouped_chunks = eng.moe_batch_runs();

    // Same engine, same prompt, second pass: reset() has to put the position, the
    // KV ring and the recurrent state back, so this must land on the same logits
    // as the first pass.
    eng.reset();
    if (!eng.prefill(kIds, 14, err, sizeof(err))) {
        std::printf("prefill failed after reset(): %s\n", err);
        return false;
    }
    const f32* lg2 = eng.logits();
    if (!lg2) {
        std::printf("no logits after the second prefill\n");
        return false;
    }
    out.repeat.assign(lg2, lg2 + eng.vocab());
    out.repeat_chunks = eng.moe_batch_runs() - out.grouped_chunks;
    return true;
}

bool same(const std::vector<f32>& a, const std::vector<f32>& b, const char* what) {
    if (a.size() != b.size()) {
        std::printf("FAILED: %s: %u logits against %u\n", what, static_cast<unsigned>(a.size()),
                    static_cast<unsigned>(b.size()));
        return false;
    }
    for (u32 i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(f32)) != 0) {
            std::printf("FAILED: %s: logit %u: %.9g against %.9g\n", what, i, a[i], b[i]);
            return false;
        }
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    const char* model = (argc > 1 && argv[1] && *argv[1])
                            ? argv[1]
                            : std::getenv("MOKSHA_MINICPM_MODEL");
    if (!model || !*model) {
        std::printf("SKIP: no model (pass one as argv[1] or set MOKSHA_MINICPM_MODEL)\n");
        return 77;
    }

    // Per-token loop: group 1 makes moe_batch() decline on every chunk.
    Run plain;
    if (!run(model, 1, plain)) return 1;
    if (plain.grouped_chunks != 0) {
        std::printf("FAILED: the grouped path ran with expert group 1 (%llu chunks)\n",
                    static_cast<unsigned long long>(plain.grouped_chunks));
        return 1;
    }

    // Grouped: one read of an expert's weights for up to four tokens.
    Run grouped;
    if (!run(model, 4, grouped)) return 1;
    if (grouped.grouped_chunks == 0) {
        // The equality below would then be the per-token loop against itself.
        std::printf("FAILED: moe_batch() declined every chunk on this model\n");
        return 1;
    }

    if (!same(plain.logits, grouped.logits, "per-token against grouped")) return 1;
    std::printf("ok   %u logits bit-identical, %llu grouped chunks served\n",
                static_cast<unsigned>(plain.logits.size()),
                static_cast<unsigned long long>(grouped.grouped_chunks));

    if (!same(plain.logits, plain.repeat, "per-token, prefill repeated after reset()")) return 1;
    if (!same(grouped.logits, grouped.repeat, "grouped, prefill repeated after reset()")) return 1;
    if (grouped.repeat_chunks == 0) {
        std::printf("FAILED: the second prefill served no grouped chunks\n");
        return 1;
    }
    std::printf("ok   prefill repeated after reset() gives the same logits (%llu grouped chunks "
                "in the second pass)\n",
                static_cast<unsigned long long>(grouped.repeat_chunks));
    std::printf("PASSED\n");
    return 0;
}
