// MOKSHA — Gate B: paged runs must be bit-identical to resident runs.
//
// Routing and reduction order are decided by the Logical Cache (ascending
// expert id) and never by physical residency, so logits and route tables must
// compare byte-for-byte at 25% and 50% slot residency.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "synthetic_gguf.h"
#include "vm/engine.h"

using moksha::f32;
using moksha::u32;

namespace {

struct Run {
    std::vector<f32> logits;
    std::vector<std::vector<u32>> routes;
    moksha::u64 tokens = 0;
    moksha::u64 misses = 0;
    moksha::u64 evictions = 0;
};

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL %s\n", what);
        ++g_fails;
    } else {
        std::printf("ok   %s\n", what);
    }
}

bool run_model(const char* path, bool paged, bool zero_copy, moksha::u32 slots, Run& out) {
    moksha::Engine engine;
    moksha::EngineOpts o;
    o.n_threads = 2;
    o.paged = paged;
    o.zero_copy = zero_copy;
    o.slots = slots;
    o.n_ctx = 128;
    char err[512];
    if (!engine.load(path, o, err, sizeof(err))) {
        std::printf("FAIL load: %s\n", err);
        return false;
    }
    const char* prompt = "the quick brown fox jumps over the lazy dog";
    std::vector<moksha::u32> ids(std::strlen(prompt) + 16);
    const moksha::u32 n =
        engine.tokenizer().encode(prompt, ids.data(), static_cast<moksha::u32>(ids.size()));
    if (!engine.prefill(ids.data(), n, err, sizeof(err))) {
        std::printf("FAIL prefill: %s\n", err);
        return false;
    }
    for (int step = 0; step < 3; ++step) {
        const f32* lg = engine.logits();
        moksha::u32 best = 0;
        for (moksha::u32 v = 1; v < engine.vocab(); ++v) {
            if (lg[v] > lg[best]) best = v;
        }
        if (!engine.eval(best, engine.position())) {
            std::printf("FAIL eval\n");
            return false;
        }
    }
    out.logits.assign(engine.logits(), engine.logits() + engine.vocab());
    out.routes.resize(engine.config().n_layer);
    for (moksha::u32 l = 0; l < engine.config().n_layer; ++l) {
        const moksha::u32* r = nullptr;
        const moksha::u32 cnt = engine.last_routes(l, &r);
        out.routes[l].assign(r, r + cnt);
    }
    out.tokens = engine.stats().tokens;
    out.misses = engine.store().stats().misses.load();
    out.evictions = engine.store().stats().evictions.load();
    return true;
}

bool same_logits(const Run& a, const Run& b, const char* label) {
    const bool same = a.logits.size() == b.logits.size() &&
                      std::memcmp(a.logits.data(), b.logits.data(),
                                  a.logits.size() * sizeof(f32)) == 0;
    char msg[160];
    std::snprintf(msg, sizeof(msg), "%s: 0-byte logit diff (%zu logits)", label,
                  a.logits.size());
    check(same, msg);
    return same;
}

bool same_routes(const Run& a, const Run& b, const char* label) {
    bool same = a.routes.size() == b.routes.size();
    if (same) {
        for (size_t i = 0; i < a.routes.size(); ++i) {
            same = same && a.routes[i] == b.routes[i];
        }
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg), "%s: identical route tables (%zu layers)", label,
                  a.routes.size());
    check(same, msg);
    return same;
}

}  // namespace

int main() {
    const char* path = "synthetic_gateb.gguf";
    synth::Spec spec;
    spec.n_layer = 3;
    spec.n_expert = 4;
    spec.top_k = 2;
    char err[512];
    if (!synth::write_model(path, spec, err, sizeof(err))) {
        std::printf("FAIL write_model: %s\n", err);
        return 1;
    }

    Run resident;
    check(run_model(path, false, true, 0, resident), "resident run");
    if (g_fails) return 1;

    // Sanity: logits must be finite and not all zero.
    bool finite = true;
    f32 energy = 0.0f;
    for (f32 v : resident.logits) {
        finite = finite && std::isfinite(v);
        energy += v * v;
    }
    check(finite && energy > 0.0f, "resident logits sane");
    check(resident.tokens > 3, "forward passes counted");

    Run paged25, paged50;
    check(run_model(path, true, false, 1, paged25), "paged 25% run (1 slot)");
    check(run_model(path, true, false, 2, paged50), "paged 50% run (2 slots)");
    if (g_fails) return 1;

    std::printf("     paged25: misses %llu evictions %llu\n",
                (unsigned long long)paged25.misses, (unsigned long long)paged25.evictions);
    check(paged25.misses > 0 && paged25.evictions > 0, "paged run really streamed experts");

    same_logits(resident, paged25, "gate B @25%");
    same_routes(resident, paged25, "gate B @25%");
    same_logits(resident, paged50, "gate B @50%");
    same_routes(resident, paged50, "gate B @50%");

    // Determinism across independent runs with the same config.
    Run repeat;
    check(run_model(path, false, true, 0, repeat), "resident rerun");
    same_logits(resident, repeat, "repeatability");

    // Zero-copy paged mode must match resident byte-for-byte too.
    Run zerocopy;
    check(run_model(path, true, true, 4, zerocopy), "paged zero-copy run");
    same_logits(resident, zerocopy, "gate B zero-copy");
    same_routes(resident, zerocopy, "gate B zero-copy");

    // Second expert format (F16) through the same gate, exercising the F16 GEMV.
    synth::Spec spec16 = spec;
    spec16.expert_type = moksha::TensorType::F16;
    const char* path16 = "synthetic_gateb_f16.gguf";
    if (synth::write_model(path16, spec16, err, sizeof(err))) {
        Run r16, p16;
        check(run_model(path16, false, true, 0, r16), "f16 resident run");
        check(run_model(path16, true, false, 1, p16), "f16 paged 25% run");
        same_logits(r16, p16, "gate B f16 @25%");
        same_routes(r16, p16, "gate B f16 @25%");
        std::remove(path16);
    } else {
        check(false, "write f16 synthetic model");
    }

    std::remove(path);
    std::printf(g_fails ? "test_gateB: FAILED (%d)\n" : "test_gateB: PASSED\n", g_fails);
    return g_fails ? 1 : 0;
}
