// MOKSHA — engine-level equivalence of the grouped prefill expert step.
//
// test_gemv_nt covers the two grouped kernels. Nothing covered moe_batch()
// itself: the routing copy, the counting sort, the tail group shorter than four,
// the shared expert and the decline rules were guarded only by the end-to-end
// fingerprints. This test runs one prompt through a fresh engine with the
// per-token loop (expert group 1) and through a second fresh engine with the
// grouped path (group 4), and requires every logit to match bit for bit.
//
// Two engines, not two prefills of one engine: reset() clears the KV ring and
// the routing cache but not the hybrid recurrent state (conv_state_, ssm_state_),
// so a second prefill in one engine starts from the previous pass's state and
// would differ for a reason that has nothing to do with grouping.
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
    std::vector<f32> logits;
    u64 grouped_chunks = 0;
};

// One fresh engine, one prefill, the logits of the last position.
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

    for (u32 i = 0; i < plain.logits.size(); ++i) {
        if (std::memcmp(&plain.logits[i], &grouped.logits[i], sizeof(f32)) != 0) {
            std::printf("FAILED: logit %u: per-token %.9g grouped %.9g\n", i, plain.logits[i],
                        grouped.logits[i]);
            return 1;
        }
    }
    std::printf("%u logits bit-identical, %llu grouped chunks served\n",
                static_cast<unsigned>(plain.logits.size()),
                static_cast<unsigned long long>(grouped.grouped_chunks));
    std::printf("PASSED\n");
    return 0;
}
