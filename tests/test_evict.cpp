// MOKSHA — slot eviction policy: next-use and least-stale against LFU-with-aging.
//
// Every policy is pure cache state, so every configuration here must produce the
// resident run's logits byte-for-byte. The point of the test is the I/O counts:
// for the same model, prompt and slot ring, how many expert misses and evictions
// does each rule cause compared with LFU?
//
// Two models are swept, because the hint set has to be a minority of the expert
// pool for the rule to mean anything: a 4-expert toy (where the Fate predictor
// can hint every expert) and a 32-expert pool with top-4 routing.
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

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL %s\n", what);
        ++g_fails;
    }
}

struct Result {
    std::vector<f32> logits;
    u64 hits = 0;
    u64 misses = 0;
    u64 evictions = 0;
    u64 loads = 0;
    u64 protected_evictions = 0;
};

// Slots = 0 means resident (mmap) mode: the reference every paged run must match.
bool run_model(const char* path, u32 slots, moksha::EvictPolicy policy, Result& out) {
    moksha::Engine engine;
    moksha::EngineOpts o;
    o.n_threads = 2;
    o.n_ctx = 128;
    o.paged = slots > 0;
    o.zero_copy = slots == 0;
    o.slots = slots;
    o.evict = policy;
    char err[512];
    if (!engine.load(path, o, err, sizeof(err))) {
        std::printf("FAIL load: %s\n", err);
        return false;
    }
    const char* prompt = "the quick brown fox jumps over the lazy dog and then";
    std::vector<u32> ids(std::strlen(prompt) + 16);
    const u32 n = engine.tokenizer().encode(prompt, ids.data(), static_cast<u32>(ids.size()));
    if (!engine.prefill(ids.data(), n, err, sizeof(err))) {
        std::printf("FAIL prefill: %s\n", err);
        return false;
    }
    for (int step = 0; step < 6; ++step) {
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
    out.logits.assign(engine.logits(), engine.logits() + engine.vocab());
    const moksha::StoreStats& st = engine.store().stats();
    out.hits = st.hits.load();
    out.misses = st.misses.load();
    out.evictions = st.evictions.load();
    out.loads = st.loads.load();
    out.protected_evictions = st.protected_evictions.load();
    return true;
}

bool identical(const std::vector<f32>& a, const std::vector<f32>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(f32)) == 0;
}

struct Totals {
    u64 lfu = 0;
    u64 nu = 0;
    u64 ls = 0;
    u64 ev_lfu = 0;
    u64 ev_nu = 0;
    u64 ev_ls = 0;
    int rows = 0;
    int exact = 0;
};

bool sweep(const char* path, const char* label, const std::vector<u32>& ring, Totals& t) {
    Result resident;
    if (!run_model(path, 0, moksha::EvictPolicy::NextUse, resident)) return false;

    std::printf("\n%s\n", label);
    std::printf("%5s %10s %10s %8s %10s %8s %10s %10s\n", "slots", "miss_LFU", "miss_NU",
                "NU delta%", "miss_LS", "LS delta%", "evict_LFU", "evict_LS");
    for (u32 slots : ring) {
        Result lfu, nu, ls;
        if (!run_model(path, slots, moksha::EvictPolicy::Lfu, lfu)) return false;
        if (!run_model(path, slots, moksha::EvictPolicy::NextUse, nu)) return false;
        if (!run_model(path, slots, moksha::EvictPolicy::LeastStale, ls)) return false;

        if (identical(resident.logits, lfu.logits) && identical(resident.logits, nu.logits) &&
            identical(resident.logits, ls.logits) && identical(lfu.logits, nu.logits) &&
            identical(lfu.logits, ls.logits)) {
            ++t.exact;
        }
        auto pct = [&](u64 v) {
            return lfu.misses ? 100.0 * (static_cast<double>(v) - static_cast<double>(lfu.misses)) /
                                    static_cast<double>(lfu.misses)
                              : 0.0;
        };
        std::printf("%5u %10llu %10llu %7.1f%% %10llu %7.1f%% %10llu %10llu\n", slots,
                    (unsigned long long)lfu.misses, (unsigned long long)nu.misses, pct(nu.misses),
                    (unsigned long long)ls.misses, pct(ls.misses),
                    (unsigned long long)lfu.evictions, (unsigned long long)ls.evictions);
        t.lfu += lfu.misses;
        t.nu += nu.misses;
        t.ls += ls.misses;
        t.ev_lfu += lfu.evictions;
        t.ev_nu += nu.evictions;
        t.ev_ls += ls.evictions;
        ++t.rows;
    }
    auto total_pct = [&](u64 v) {
        return t.lfu ? 100.0 * (static_cast<double>(v) - static_cast<double>(t.lfu)) /
                           static_cast<double>(t.lfu)
                     : 0.0;
    };
    std::printf("%5s %10llu %10llu %7.1f%% %10llu %7.1f%% %10llu %10llu\n", "all",
                (unsigned long long)t.lfu, (unsigned long long)t.nu, total_pct(t.nu),
                (unsigned long long)t.ls, total_pct(t.ls), (unsigned long long)t.ev_lfu,
                (unsigned long long)t.ev_ls);
    char msg[160];
    std::snprintf(msg, sizeof(msg), "%s: %d slot counts bit-identical to the resident run",
                  label, t.rows);
    check(t.exact == t.rows, msg);
    return true;
}

}  // namespace

int main() {
    char err[512];

    // Toy pool: the predictor can name every expert, so protection saturates.
    const char* small = "synthetic_evict_small.gguf";
    synth::Spec s;
    s.n_layer = 3;
    s.n_expert = 4;
    s.top_k = 2;
    if (!synth::write_model(small, s, err, sizeof(err))) {
        std::printf("FAIL write_model(small): %s\n", err);
        return 1;
    }

    // Realistic pool: 32 experts, top-4 routing, so a hint is a minority.
    const char* wide = "synthetic_evict_wide.gguf";
    synth::Spec w;
    w.n_layer = 2;
    w.n_embd = 64;
    w.n_head = 4;
    w.n_head_kv = 2;
    w.n_ff = 64;
    w.n_expert = 32;
    w.top_k = 4;
    if (!synth::write_model(wide, w, err, sizeof(err))) {
        std::printf("FAIL write_model(wide): %s\n", err);
        return 1;
    }

    Totals small_totals, wide_totals;
    if (!sweep(small, "toy: 3 layers x 4 experts, top 2", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
               small_totals)) {
        return 1;
    }
    if (!sweep(wide, "wide: 2 layers x 32 experts, top 4", {2, 4, 8, 12, 16, 24, 32, 48},
               wide_totals)) {
        return 1;
    }

    std::remove(small);
    std::remove(wide);
    std::printf(g_fails ? "\ntest_evict: FAILED (%d)\n" : "\ntest_evict: PASSED\n", g_fails);
    return g_fails ? 1 : 0;
}
