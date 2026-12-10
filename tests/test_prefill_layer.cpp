// MOKSHA — engine-level equivalence of the layer-major prefill.
//
// prefill_layered() runs the layer loop outside and the chunk loop inside, reads
// each expert once per chunk instead of once per token, and must not move a
// digit. The gate for that path is a bit-identical prefill. This test runs one
// prompt with MOKSHA_PREFILL_LAYER=0 (chunked path), =1 (layered path), and
// unset (default path), and requires every logit to match bit for bit. The
// default-path run also repeats the prompt after reset() and checks those logits.
//
// One run narrows the chunk with MOKSHA_PREFILL_BATCH=13, so the 40-token prompt
// becomes 13 + 13 + 12 + 2 tokens. That exercises the rule that never leaves a
// one-token chunk last and the per-chunk attention of a routed layer, which a
// single-chunk prompt cannot reach.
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
    std::vector<f32> repeat;
    u64 layered = 0;         // prefills the layered path ran
    u64 repeat_layered = 0;  // layered prefill count after the repeat
};

// An empty value is how this unset spells "no value": the engine reads an empty
// MOKSHA_PREFILL_LAYER as the default, which is what the unset run needs.
void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}

// One fresh engine, the prompt prefilled with the switch at `layer` (null = unset)
// and the chunk width at `batch` (0 = the build's default). If repeat is true, run
// the same prompt again after reset().
bool run(const char* model, const char* layer, u32 batch, bool repeat, Run& out) {
    EngineOpts opts;
    opts.n_threads = 4;
    opts.n_ctx = 64;
    opts.ram_gb = 4;  // a slot ring, where the repeated reads are the problem
    // The chunk width is read at load, so it has to be set before the engine
    // sizes its panels.
    char batch_s[16] = {0};
    std::snprintf(batch_s, sizeof batch_s, "%u", batch);
    set_env("MOKSHA_PREFILL_LAYER", layer);
    set_env("MOKSHA_PREFILL_BATCH", batch ? batch_s : nullptr);
    Engine eng;
    char err[512] = {0};
    if (!eng.load(model, opts, err, sizeof(err))) {
        std::printf("load failed: %s\n", err);
        return false;
    }
    if (!eng.prefill(kIds, kN, err, sizeof(err))) {
        std::printf("prefill failed with MOKSHA_PREFILL_LAYER=%s, batch %u: %s\n",
                    layer ? layer : "<unset>", batch, err);
        return false;
    }
    const f32* lg = eng.logits();
    if (!lg) {
        std::printf("no logits after the prefill\n");
        return false;
    }
    out.logits.assign(lg, lg + eng.vocab());
    out.layered = eng.layered_prefills();

    if (repeat) {
        eng.reset();
        if (!eng.prefill(kIds, kN, err, sizeof(err))) {
            std::printf("prefill failed after reset() with MOKSHA_PREFILL_LAYER=%s: %s\n",
                        layer ? layer : "<unset>", err);
            return false;
        }
        const f32* lg2 = eng.logits();
        if (!lg2) {
            std::printf("no logits after the prefill following reset()\n");
            return false;
        }
        out.repeat.assign(lg2, lg2 + eng.vocab());
        out.repeat_layered = eng.layered_prefills();
    }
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
    if (!run(model, "0", 0, false, off)) return 1;
    if (off.layered != 0) {
        std::printf("FAILED: the layered path ran with MOKSHA_PREFILL_LAYER=0 (%llu prefills)\n",
                    static_cast<unsigned long long>(off.layered));
        return 1;
    }

    // Switch on: the layer-major path.
    Run on;
    if (!run(model, "1", 0, false, on)) return 1;
    if (on.layered == 0) {
        // The equality below would then be the chunked path against itself. The
        // engine prints the decline reason on stderr.
        std::printf("SKIP: this model declines the layered prefill, so there is nothing to compare\n");
        return 77;
    }

    if (!same(off.logits, on.logits, "switch-off against layered prefill")) return 1;

    // The same path over several chunks (13 + 13 + 12 + 2 tokens): attention runs
    // per chunk and the expert pass still has to land on the same logits.
    Run chunks;
    if (!run(model, "1", 13, false, chunks)) return 1;
    if (chunks.layered == 0) {
        std::printf("FAILED: the layered path did not run at chunk width 13\n");
        return 1;
    }
    if (!same(off.logits, chunks.logits, "switch-off against layered prefill over four chunks"))
        return 1;

    // Unset is the default: it must take the layered path and match the same
    // switch-off reference, both before and after reset().
    Run defaults;
    if (!run(model, nullptr, 0, true, defaults)) return 1;
    if (defaults.layered == 0) {
        std::printf("FAILED: the layered path did not run with MOKSHA_PREFILL_LAYER unset\n");
        return 1;
    }
    if (defaults.repeat_layered != defaults.layered + 1) {
        std::printf("FAILED: reset prefill did not run the layered path (count %llu to %llu)\n",
                    static_cast<unsigned long long>(defaults.layered),
                    static_cast<unsigned long long>(defaults.repeat_layered));
        return 1;
    }
    if (!same(off.logits, defaults.logits, "switch-off against default prefill")) return 1;
    if (!same(off.logits, defaults.repeat, "switch-off against default prefill after reset()"))
        return 1;
    std::printf("PASSED: %u tokens, %u logits bit-identical across switch-off, layered, layered "
                "over four chunks, default, and default after reset()\n",
                static_cast<unsigned>(kN), static_cast<unsigned>(off.logits.size()));
    return 0;
}
