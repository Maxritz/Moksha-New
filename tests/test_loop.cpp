// MOKSHA — weight-tied looping gate.
//
// Three claims are checked against the synthetic decoder:
//   1. loops = 1 is the plain decoder: bit-identical whatever the span, since
//      every layer must then own exactly one KV row.
//   2. loops > 1 actually re-runs the span (logits move) and stays deterministic
//      across independent loads, including when experts are streamed from slots.
//   3. Invalid loop geometry is refused at load instead of aborting mid-token.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "synthetic_gguf.h"
#include "vm/engine.h"

using moksha::f32;
using moksha::u32;

namespace {

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL %s\n", what);
        ++g_fails;
    } else {
        std::printf("ok   %s\n", what);
    }
}

struct Cfg {
    u32 loops = 1;
    u32 begin = 0;
    u32 end = 0;
    bool paged = false;
};

bool run_model(const char* path, const Cfg& c, std::vector<f32>& logits) {
    moksha::Engine engine;
    moksha::EngineOpts o;
    o.n_threads = 2;
    o.n_ctx = 128;
    o.paged = c.paged;
    o.zero_copy = !c.paged;
    o.slots = c.paged ? 2 : 0;
    o.loops = c.loops;
    o.loop_begin = c.begin;
    o.loop_end = c.end;
    char err[512];
    if (!engine.load(path, o, err, sizeof(err))) {
        std::printf("FAIL load: %s\n", err);
        return false;
    }
    const char* prompt = "the quick brown fox jumps";
    std::vector<u32> ids(std::strlen(prompt) + 16);
    const u32 n = engine.tokenizer().encode(prompt, ids.data(), static_cast<u32>(ids.size()));
    if (!engine.prefill(ids.data(), n, err, sizeof(err))) {
        std::printf("FAIL prefill: %s\n", err);
        return false;
    }
    for (int step = 0; step < 2; ++step) {
        const f32* lg = engine.logits();
        u32 best = 0;
        for (u32 v = 1; v < engine.vocab(); ++v) {
            if (lg[v] > lg[best]) best = v;
        }
        if (!engine.eval(best, engine.position())) {
            std::printf("FAIL eval\n");
            return false;
        }
    }
    logits.assign(engine.logits(), engine.logits() + engine.vocab());
    return true;
}

bool identical(const std::vector<f32>& a, const std::vector<f32>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(f32)) == 0;
}

double max_abs_diff(const std::vector<f32>& a, const std::vector<f32>& b) {
    if (a.size() != b.size()) return 1e9;
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return d;
}

void load_must_fail(const char* path, const Cfg& c, const char* what) {
    moksha::Engine engine;
    moksha::EngineOpts o;
    o.n_ctx = 128;
    o.loops = c.loops;
    o.loop_begin = c.begin;
    o.loop_end = c.end;
    char err[512];
    err[0] = 0;
    const bool ok = engine.load(path, o, err, sizeof(err));
    if (ok) {
        std::printf("FAIL %s (load succeeded)\n", what);
        ++g_fails;
        return;
    }
    if (!err[0]) {
        std::printf("FAIL %s (refused without a diagnostic)\n", what);
        ++g_fails;
        return;
    }
    std::printf("ok   %s (%s)\n", what, err);
}

}  // namespace

int main() {
    const char* path = "synthetic_loop.gguf";
    synth::Spec spec;
    spec.n_layer = 3;
    spec.n_expert = 4;
    spec.top_k = 2;
    char err[512];
    if (!synth::write_model(path, spec, err, sizeof(err))) {
        std::printf("FAIL write_model: %s\n", err);
        return 1;
    }

    // 1. loops = 1 is the plain decoder, so the span must not change anything.
    std::vector<f32> base, explicit_full, mid_span;
    check(run_model(path, Cfg{}, base), "loops=1 default run");
    if (g_fails) return 1;
    check(run_model(path, Cfg{1, 0, 3, false}, explicit_full), "loops=1 explicit full span");
    check(run_model(path, Cfg{1, 1, 3, false}, mid_span), "loops=1 mid span");
    check(identical(base, explicit_full), "loops=1 full span is bit-identical to default");
    check(identical(base, mid_span), "loops=1 mid span is bit-identical to default");

    // 2. loops > 1 re-runs the span and stays deterministic.
    std::vector<f32> twice, twice_again, twice_paged, thrice;
    check(run_model(path, Cfg{2, 0, 0, false}, twice), "loops=2 run");
    if (g_fails) return 1;
    bool finite = true;
    for (f32 v : twice) finite = finite && std::isfinite(v);
    check(finite, "loops=2 logits finite");
    const double d2 = max_abs_diff(base, twice);
    char msg[160];
    std::snprintf(msg, sizeof(msg), "loops=2 moved the logits (max |diff| %.6g)", d2);
    check(d2 > 0.0, msg);

    check(run_model(path, Cfg{2, 0, 0, false}, twice_again), "loops=2 rerun");
    check(identical(twice, twice_again), "loops=2 is deterministic across loads");

    check(run_model(path, Cfg{2, 0, 0, true}, twice_paged), "loops=2 paged copy run");
    check(identical(twice, twice_paged), "loops=2 paged copy matches resident");
    check(twice_paged.size() == twice.size(), "loops=2 paged logit count matches");

    check(run_model(path, Cfg{3, 1, 2, false}, thrice), "loops=3 on single-layer span");
    const double d3 = max_abs_diff(base, thrice);
    std::snprintf(msg, sizeof(msg), "loops=3 on [1,2) moved the logits (max |diff| %.6g)", d3);
    check(d3 > 0.0, msg);

    // 3. Bad geometry is a load-time error with a message.
    load_must_fail(path, Cfg{1, 2, 1, false}, "empty loop span refused");
    load_must_fail(path, Cfg{1, 0, 99, false}, "loop span past the last layer refused");
    load_must_fail(path, Cfg{65, 0, 0, false}, "loop count above the ceiling refused");

    std::remove(path);
    std::printf(g_fails ? "test_loop: FAILED (%d)\n" : "test_loop: PASSED\n", g_fails);
    return g_fails ? 1 : 0;
}
