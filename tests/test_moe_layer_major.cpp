// MOKSHA — engine-level parity check for the layer-major expert pass.
//
// moe_layer_major() reads each expert once for a whole prompt instead of once per
// token. It must not move a digit. This test asks the engine for the first routed
// layer's real activations (attention and ffn_norm from the trained weights, not
// synthetic rows), runs that layer's expert step the per-token way through moe()
// and then the layer-major way, and requires every activation to match bit for
// bit.
//
// Bit equality, not a tolerance: moe() sorts a token's picks by expert id and
// sums them in that order, and the layer-major pass visits experts in the same
// ascending order, so the floating-point additions are the same additions. A
// tolerance here would hide exactly the reordering bug this exists to catch.
//
// Needs a real routed model. Pass the path as argv[1] or set MOKSHA_MINICPM_MODEL;
// without one it prints SKIP and exits 77.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vm/engine.h"

using namespace moksha;

namespace {
// The same 14-token prompt test_moe_batch uses, so both tests exercise one shape.
const u32 kIds[] = {1000, 1001, 1002, 1003, 1004, 1005, 1006,
                    1007, 1008, 1009, 1010, 1011, 1012, 1013};
const u32 kN = sizeof(kIds) / sizeof(kIds[0]);
}  // namespace

int main(int argc, char** argv) {
    const char* model = (argc > 1 && argv[1] && *argv[1])
                            ? argv[1]
                            : std::getenv("MOKSHA_MINICPM_MODEL");
    if (!model || !*model) {
        std::printf("SKIP: no model (pass one as argv[1] or set MOKSHA_MINICPM_MODEL)\n");
        return 77;
    }

    EngineOpts opts;
    opts.n_threads = 4;
    opts.n_ctx = 64;
    opts.ram_gb = 4;  // a slot ring, where the repeated reads are the problem

    Engine eng;
    char err[512] = {0};
    if (!eng.load(model, opts, err, sizeof(err))) {
        std::printf("FAILED: load: %s\n", err);
        return 1;
    }

    err[0] = 0;
    if (!eng.self_check_moe_layer_major(kIds, kN, err, sizeof(err))) {
        std::printf("FAILED: layer-major expert pass differs from per-token moe(): %s\n", err);
        return 1;
    }

    std::printf("PASSED: %u tokens, one routed layer, every activation identical\n",
                static_cast<unsigned>(kN));
    return 0;
}
