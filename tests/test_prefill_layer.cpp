// MOKSHA — engine-level equivalence of the layer-major prefill.
//
// prefill_layered() runs the layer loop outside and the chunk loop inside, reads
// each expert once per chunk instead of once per token, and must not move a
// digit. The gate for that path is a bit-identical prefill. This test runs one
// prompt through two fresh engines, one with MOKSHA_PREFILL_LAYER=0 (chunked
// path) and one with MOKSHA_PREFILL_LAYER=1 (layered path), and requires every
// logit to match bit for bit.
//
// Two engines, not two prefills of one engine, so each run starts from a clean
// KV ring and a clean routing cache; the equality then comes from the arithmetic
// and not from a leftover state.
//
// The test also reads layered_prefills(): without that count, a model the path
// declines would compare the chunked path against itself and pass, which is the
// failure this test exists to catch. When the model declines the layered path the
// test prints SKIP and exits 77, because there is nothing to compare on a file
// whose arch has no layer-major path.
//
// Needs a real MoE model. Pass the path as argv[1], or set MOKSHA_PREFILL_MODEL
// or MOKSHA_MINICPM_MODEL; without one it prints SKIP and exits 77.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vm/engine.h"

using namespace moksha;

namespace {
// 40 tokens: one prefill chunk, enough tokens for the router to pick several
// experts per layer and for the expert pass to group them.
const u32 kIds[] = {
    1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009,
    1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017, 1018, 1019,
    1020, 1021, 1022, 1023, 1024, 1025, 1026, 1027, 1028, 1029,
    1030, 1031, 1032, 1033, 1034, 1035, 1036, 1037, 1038, 1039,
};
const u32 kN = sizeof(kIds) / sizeof(kIds[0]);

struct Run {
    std::vector<f32> logits;
    u64 layered = 0;  // prefills the layered path ran
};

void set_layer_env(const char* value) {
#ifdef _WIN32
    _putenv_s("MOKSHA_PREFILL_LAYER", value);
#else
    if (value)
        setenv("MOKSHA_PREFILL_LAYER", value, 1);
    else
        unsetenv("MOKSHA_PREFILL_LAYER");
#endif
}

// One fresh engine, the prompt prefilled once with the switch at `value`.
bool run(const char* model, const char* value, Run& out) {
    EngineOpts opts;
    opts.n_threads = 4;
    opts.n_ctx = 64;
    opts.ram_gb = 4;  // a slot ring, where the repeated reads are the problem
    Engine eng;
    char err[512] = {0};
    if (!eng.load(model, opts, err, sizeof(err))) {
        std::printf("load failed: %s\n", err);
        return false;
    }
    set_layer_env(value);
    if (!eng.prefill(kIds, kN, err, sizeof(err))) {
        std::printf("prefill failed with MOKSHA_PREFILL_LAYER=%s: %s\n", value, err);
        return false;
    }
    const f32* lg = eng.logits();
    if (!lg) {
        std::printf("no logits after the prefill\n");
        return false;
    }
    out.logits.assign(lg, lg + eng.vocab());
    out.layered = eng.layered_prefills();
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
    const char* model = (argc > 1 && argv[1] && *argv[1]) ? argv[1] : nullptr;
    if (!model || !*model) model = std::getenv("MOKSHA_PREFILL_MODEL");
    if (!model || !*model) model = std::getenv("MOKSHA_MINICPM_MODEL");
    if (!model || !*model) {
        std::printf("SKIP: no model (pass one as argv[1], or set MOKSHA_PREFILL_MODEL or "
                    "MOKSHA_MINICPM_MODEL)\n");
        return 77;
    }

    // Switch off: the chunked path, which is the reference here.
    Run off;
    if (!run(model, "0", off)) return 1;
    if (off.layered != 0) {
        std::printf("FAILED: the layered path ran with MOKSHA_PREFILL_LAYER=0 (%llu prefills)\n",
                    static_cast<unsigned long long>(off.layered));
        return 1;
    }

    // Switch on: the layer-major path.
    Run on;
    if (!run(model, "1", on)) return 1;
    if (on.layered == 0) {
        // The equality below would then be the chunked path against itself. The
        // engine prints the decline reason on stderr.
        std::printf("SKIP: this model declines the layered prefill, so there is nothing to compare\n");
        return 77;
    }

    if (!same(off.logits, on.logits, "chunked against layered prefill")) return 1;
    std::printf("PASSED: %u tokens, %u logits bit-identical, %llu layered prefill\n",
                static_cast<unsigned>(kN), static_cast<unsigned>(on.logits.size()),
                static_cast<unsigned long long>(on.layered));
    return 0;
}
