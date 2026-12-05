// MOKSHA — T1 gate: Q4_0-compressed KV.
//
// (A) Determinism: a compressed resident run must be bit-identical to a
//     compressed paged run (compression is orthogonal to expert paging).
// (B) Fidelity: compressed logits must stay within a declared tolerance of the
//     FP32 run on the same model/prompt.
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

int g_fails = 0;
void check(bool cond, const char* what) {
    if (!cond) { std::printf("FAIL %s\n", what); ++g_fails; }
    else       { std::printf("ok   %s\n", what); }
}

struct Run {
    std::vector<f32> logits;
    moksha::u64 kv_bytes = 0;
    bool ok = false;
};

Run run_model(const char* path, bool paged, bool compressed) {
    Run r;
    moksha::Engine e;
    moksha::EngineOpts o;
    o.n_threads = 2;
    o.paged = paged;
    o.zero_copy = true;
    o.slots = paged ? 1 : 0;
    o.n_ctx = 128;
    o.kv_compressed = compressed;
    char err[512];
    if (!e.load(path, o, err, sizeof(err))) { std::printf("FAIL load: %s\n", err); return r; }
    const char* prompt = "the quick brown fox jumps over the lazy dog";
    std::vector<u32> ids(std::strlen(prompt) + 16);
    const u32 n = e.tokenizer().encode(prompt, ids.data(), (u32)ids.size());
    if (!e.prefill(ids.data(), n, err, sizeof(err))) { std::printf("FAIL prefill: %s\n", err); return r; }
    for (int s = 0; s < 3; ++s) {
        u32 best = 0;
        for (u32 v = 1; v < e.vocab(); ++v) if (e.logits()[v] > e.logits()[best]) best = v;
        if (!e.eval(best, e.position())) { std::printf("FAIL eval\n"); return r; }
    }
    r.logits.assign(e.logits(), e.logits() + e.vocab());
    r.kv_bytes = e.stats().kv_bytes;
    r.ok = true;
    return r;
}

f32 max_diff(const std::vector<f32>& a, const std::vector<f32>& b) {
    f32 m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::fabs(a[i] - b[i]) > m ? std::fabs(a[i] - b[i]) : m;
    return m;
}

}  // namespace

int main() {
    const char* path = "synthetic_kvq4.gguf";
    synth::Spec spec;
    spec.n_layer = 3;
    spec.n_embd = 128;   // head_dim = 128/4 = 32 (multiple of QK -> compression active)
    spec.n_head = 4;
    spec.n_head_kv = 2;
    spec.n_expert = 4;
    spec.top_k = 2;
    char err[512];
    if (!synth::write_model(path, spec, err, sizeof(err))) {
        std::printf("FAIL write_model: %s\n", err);
        return 1;
    }

    Run fp32 = run_model(path, false, false);
    Run cq_res = run_model(path, false, true);
    Run cq_pg = run_model(path, true, true);
    check(fp32.ok && cq_res.ok && cq_pg.ok, "all runs completed");
    if (g_fails) { std::remove(path); return 1; }

    // (A) determinism: compressed resident == compressed paged, byte-for-byte.
    const bool same = cq_res.logits.size() == cq_pg.logits.size() &&
                      std::memcmp(cq_res.logits.data(), cq_pg.logits.data(),
                                  cq_res.logits.size() * sizeof(f32)) == 0;
    check(same, "compressed resident == compressed paged (0-byte)");

    // Compression must actually be active: ring ~7.1x smaller than FP32.
    std::printf("     kv_bytes fp32 %llu vs kvq4 %llu\n",
                (unsigned long long)fp32.kv_bytes, (unsigned long long)cq_res.kv_bytes);
    check(cq_res.kv_bytes > 0 && cq_res.kv_bytes * 5 < fp32.kv_bytes,
          "compressed KV ring is >5x smaller than FP32");

    // (B) fidelity: relative drift bounded.
    const f32 d = max_diff(fp32.logits, cq_res.logits);
    f32 scale = 1.0f;
    for (f32 v : fp32.logits) scale = std::fabs(v) > scale ? std::fabs(v) : scale;
    const f32 rel = d / scale;
    std::printf("     FP32-vs-kvq4 max|diff| %.4g (rel %.4g)\n", d, rel);
    check(rel < 0.10f, "kvq4 logits within 10% of FP32");

    std::remove(path);
    std::printf(g_fails ? "test_kvcompress: FAILED (%d)\n" : "test_kvcompress: PASSED\n", g_fails);
    return g_fails ? 1 : 0;
}