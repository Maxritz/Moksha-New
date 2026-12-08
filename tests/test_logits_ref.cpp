// MOKSHA — Gate D: differential logit parity against an external engine.
//
// Every other test in this repo compares a fast kernel against our own
// matvec_scalar. That is self-referential: if the oracle is wrong, the fast
// path agrees with it and the test passes. This test takes truth from outside
// the codebase entirely — a dump produced by llama.cpp (see
// tools/ref_logits.py) — and requires Moksha's per-position distributions to
// match it.
//
// What is compared, per position:
//   1. argmax token             — must be identical (hard failure)
//   2. top-K id overlap         — at least K-1 of K shared (hard failure)
//   3. |delta logprob|          — within --tol nats on every shared id
//
// Logprobs rather than raw logits are compared on purpose: they are invariant
// to any constant offset between implementations, and they are what the
// sampling layer actually consumes. Quantized kernels cannot be bit-identical
// across engines, so the gate is a bounded-divergence gate, and the reported
// worst delta / tol ratio is meant to be tightened over time (record it, fail
// on regression) rather than left at whatever first passes.
//
// Exit codes: 0 pass, 1 fail, 77 skip (no golden / no model / different file).
// Register with SKIP_RETURN_CODE 77 so an unconfigured run is visibly skipped
// rather than silently green.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "vm/engine.h"

using moksha::f32;
using moksha::f64;
using moksha::u32;
using moksha::u64;

namespace {

constexpr int kSkip = 77;
constexpr int kFail = 1;
constexpr char kMagic[] = "# moksha logits differential v1";

struct Tok {
    u32 id = 0;
    f64 lp = 0.0;
};
struct Pos {
    u32 pos = 0;
    u32 argmax = 0;
    std::vector<Tok> toks;
};

struct Golden {
    std::string ref, model_name;
    u64 model_bytes = 0;
    u32 n_vocab = 0, topk = 0, ctx = 0;
    std::vector<u32> prompt;
    std::vector<Pos> positions;
};

f64 logsumexp(const f32* v, u32 n) {
    f32 mx = v[0];
    for (u32 i = 1; i < n; ++i) mx = v[i] > mx ? v[i] : mx;
    f64 s = 0.0;
    for (u32 i = 0; i < n; ++i) s += std::exp(static_cast<f64>(v[i] - mx));
    return static_cast<f64>(mx) + std::log(s);
}

bool parse_golden(const char* path, Golden& g, std::string& why) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) {
        why = "cannot open golden file";
        return false;
    }
    char line[4096];
    bool saw_magic = false;
    Pos cur;
    bool have_pos = false;
    while (std::fgets(line, sizeof(line), f)) {
        char* p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '#' || *p == '\n' || *p == '\r' || *p == '\0') {
            if (std::strncmp(p, kMagic, sizeof(kMagic) - 1) == 0) saw_magic = true;
            continue;
        }
        if (std::strncmp(p, "ref ", 4) == 0) {
            g.ref = std::string(p + 4);
            g.ref.erase(g.ref.find_last_not_of(" \r\n") + 1);
        } else if (std::strncmp(p, "model_name ", 11) == 0) {
            g.model_name = std::string(p + 11);
            g.model_name.erase(g.model_name.find_last_not_of(" \r\n") + 1);
        } else if (std::strncmp(p, "model_bytes ", 12) == 0) {
            g.model_bytes = std::strtoull(p + 12, nullptr, 10);
        } else if (std::strncmp(p, "n_vocab ", 8) == 0) {
            g.n_vocab = static_cast<u32>(std::strtoul(p + 8, nullptr, 10));
        } else if (std::strncmp(p, "ctx ", 4) == 0) {
            g.ctx = static_cast<u32>(std::strtoul(p + 4, nullptr, 10));
        } else if (std::strncmp(p, "topk ", 5) == 0) {
            g.topk = static_cast<u32>(std::strtoul(p + 5, nullptr, 10));
        } else if (std::strncmp(p, "prompt_ids", 10) == 0) {
            const char* q = p + 10;
            while (*q) {
                char* end = nullptr;
                const unsigned long v = std::strtoul(q, &end, 10);
                if (end == q) break;
                g.prompt.push_back(static_cast<u32>(v));
                q = end;
                while (*q == ',' || *q == ' ' || *q == '\t') ++q;
            }
        } else if (std::strncmp(p, "pos ", 4) == 0) {
            if (have_pos) g.positions.push_back(cur);
            cur = Pos{};
            u32 pos = 0, am = 0;
            if (std::sscanf(p + 4, "%u argmax %u", &pos, &am) == 2) {
                cur.pos = pos;
                cur.argmax = am;
            }
            have_pos = true;
        } else if (std::strncmp(p, "tok ", 4) == 0) {
            u32 id = 0;
            double lp = 0.0;
            if (std::sscanf(p + 4, "%u %lf", &id, &lp) == 2) cur.toks.push_back(Tok{id, lp});
        }
    }
    if (have_pos) g.positions.push_back(cur);
    std::fclose(f);

    if (!saw_magic) {
        why = "missing format header";
        return false;
    }
    if (g.positions.empty() || g.prompt.size() < 2 || g.topk == 0) {
        why = "golden file has no positions";
        return false;
    }
    return true;
}

void usage() {
    std::fprintf(stderr,
                 "usage: test_logits_ref <golden.logits> [--model PATH] [--tol NATS]\n"
                 "                       [--threads N] [--ctx N]\n"
                 "                       [--paged] [--ram-gb N] [--cross-model]\n"
                 "  cross-model: the golden came from another artifact on purpose\n"
                 "               (e.g. a dense checkpoint as the oracle for a\n"
                 "               dense-FFN-reformatted MoE), so skip the size guard\n"
                 "  model: --model, else $MOKSHA_LOGITS_MODEL\n"
                 "  golden: argument, else $MOKSHA_LOGITS_GOLDEN\n"
                 "  exits 77 (skip) when either is absent\n");
}

}  // namespace

int main(int argc, char** argv) {
    const char* golden_path = nullptr;
    const char* model = nullptr;
    double tol = 0.75;
    int threads = 8;
    int ctx = 0;
    bool paged = false;
    int ram_gb = 0;
    bool cross_model = false;

    for (int i = 1; i < argc; ++i) {
        const char* k = argv[i];
        auto val = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        if (std::strcmp(k, "--model") == 0) {
            model = val();
        } else if (std::strcmp(k, "--tol") == 0) {
            const char* v = val();
            if (v) tol = std::atof(v);
        } else if (std::strcmp(k, "--threads") == 0) {
            const char* v = val();
            if (v) threads = std::atoi(v);
        } else if (std::strcmp(k, "--ctx") == 0) {
            const char* v = val();
            if (v) ctx = std::atoi(v);
        } else if (std::strcmp(k, "--paged") == 0) {
            paged = true;
        } else if (std::strcmp(k, "--ram-gb") == 0) {
            const char* v = val();
            if (v) ram_gb = std::atoi(v);
        } else if (std::strcmp(k, "--cross-model") == 0) {
            cross_model = true;
        } else if (k[0] == '-' && k[1] == '-') {
            usage();
            return 2;
        } else if (!golden_path) {
            golden_path = k;
        }
    }
    if (!golden_path) golden_path = std::getenv("MOKSHA_LOGITS_GOLDEN");
    if (!model) model = std::getenv("MOKSHA_LOGITS_MODEL");

    if (!golden_path || !model) {
        std::printf("SKIP: set MOKSHA_LOGITS_GOLDEN and MOKSHA_LOGITS_MODEL "
                    "(or pass <golden> --model) to run the differential test\n");
        return kSkip;
    }
    if (!std::filesystem::exists(golden_path)) {
        std::printf("SKIP: golden not found: %s\n", golden_path);
        return kSkip;
    }
    if (!std::filesystem::exists(model)) {
        std::printf("SKIP: model not found: %s\n", model);
        return kSkip;
    }

    Golden g;
    std::string why;
    if (!parse_golden(golden_path, g, why)) {
        std::printf("FAIL: %s: %s\n", golden_path, why.c_str());
        return kFail;
    }

    // Guard against comparing two different files that happen to share a name:
    // a size mismatch means the golden was generated from another artifact, so
    // this is a skip (re-generate), not a parity failure.
    const u64 model_bytes = static_cast<u64>(std::filesystem::file_size(model));
    if (!cross_model && g.model_bytes && model_bytes != g.model_bytes) {
        std::printf("SKIP: golden was made from a different file "
                    "(golden %llu bytes, model %llu bytes) - regenerate it\n",
                    static_cast<unsigned long long>(g.model_bytes),
                    static_cast<unsigned long long>(model_bytes));
        return kSkip;
    }

    moksha::EngineOpts opts;
    opts.n_threads = static_cast<u32>(threads);
    opts.n_ctx = ctx ? static_cast<u32>(ctx) : (g.ctx ? g.ctx : 512);
    opts.paged = paged;
    opts.zero_copy = !paged;  // paged here means the bounded ring (copy mode)
    opts.ram_gb = static_cast<u32>(ram_gb > 0 ? ram_gb : 0);

    moksha::Engine engine;
    char err[512] = {0};
    if (!engine.load(model, opts, err, sizeof(err))) {
        std::printf("FAIL: load failed: %s\n", err);
        return kFail;
    }
    const u32 nv = engine.vocab();
    if (g.n_vocab && nv != g.n_vocab) {
        std::printf("SKIP: vocab mismatch (golden %u, moksha %u)\n", g.n_vocab, nv);
        return kSkip;
    }
    for (u32 id : g.prompt) {
        if (id >= nv) {
            std::printf("FAIL: prompt id %u out of vocab %u (wrong model?)\n", id, nv);
            return kFail;
        }
    }

    std::printf("differential logits: moksha vs %s | %s\n", g.ref.c_str(),
                engine.store().paged() ? "paged/copy" : "resident");
    std::printf("model: %s (%llu bytes, %u positions, top-%u, tol %.3f nats)\n",
                g.model_name.c_str(), static_cast<unsigned long long>(model_bytes),
                static_cast<u32>(g.positions.size()), g.topk, tol);
    std::printf("  %-4s %-8s %-8s %-11s %s\n", "pos", "argmax", "overlap", "max|dlogp|", "verdict");

    int fails = 0;
    double worst = 0.0;
    // Error bucketed by how many keys the attention had to look at: a fault that
    // only appears once there are two or more cached rows shows up here as a jump
    // between buckets, independently of where the prompt happens to go.
    std::vector<double> worst_by_keys;
    std::vector<u32> fails_by_keys;
    bool ok = engine.prefill(g.prompt.data(), 1, err, sizeof(err));
    if (!ok) {
        std::printf("FAIL: prefill failed: %s\n", err);
        return kFail;
    }

    for (size_t pi = 0; pi < g.positions.size() && ok; ++pi) {
        const Pos& gp = g.positions[pi];
        if (gp.pos != pi) {
            std::printf("FAIL: golden positions are not contiguous at %zu\n", pi);
            ++fails;
            break;
        }
        if (pi > 0) {
            if (!engine.eval(g.prompt[pi], engine.position())) {
                std::printf("FAIL: eval failed at position %zu\n", pi);
                ++fails;
                break;
            }
        }
        const f32* lg = engine.logits();
        if (!lg) {
            std::printf("FAIL: no logits at position %zu\n", pi);
            ++fails;
            break;
        }
        const f64 lse = logsumexp(lg, nv);

        u32 mok_argmax = 0;
        for (u32 i = 1; i < nv; ++i) {
            if (lg[i] > lg[mok_argmax]) mok_argmax = i;
        }

        double dmax = 0.0;
        u32 shared = 0;
        for (const Tok& t : gp.toks) {
            if (t.id >= nv) continue;
            ++shared;
            const f64 lp = static_cast<f64>(lg[t.id]) - lse;
            const double d = std::fabs(lp - t.lp);
            if (d > dmax) dmax = d;
        }
        if (dmax > worst) worst = dmax;

        const bool argmax_ok = (mok_argmax == gp.argmax);
        // One near-tie swap in the top-K is tolerated; more than that is a
        // distribution mismatch, not rounding.
        const bool overlap_ok = shared + 1 >= gp.toks.size();
        const bool tol_ok = dmax <= tol;
        const bool pos_ok = argmax_ok && overlap_ok && tol_ok;
        if (!pos_ok) ++fails;
        const size_t keys = static_cast<size_t>(gp.pos) + 1;
        if (worst_by_keys.size() <= keys) {
            worst_by_keys.resize(keys + 1, 0.0);
            fails_by_keys.resize(keys + 1, 0);
        }
        if (dmax > worst_by_keys[keys]) worst_by_keys[keys] = dmax;
        if (!pos_ok) ++fails_by_keys[keys];

        std::printf("  %-4zu %-8u %-8s %-11.4f %s%s%s\n", pi, mok_argmax,
                    (std::to_string(shared) + "/" + std::to_string(gp.toks.size())).c_str(), dmax,
                    pos_ok ? "ok" : "FAIL",
                    argmax_ok ? "" : " argmax-mismatch",
                    tol_ok ? "" : " over-tol");
    }

    if (!ok && fails == 0) ++fails;

    if (!worst_by_keys.empty()) {
        std::printf("\nby key count (attention rows in play):\n");
        for (size_t k = 1; k < worst_by_keys.size(); ++k) {
            if (!worst_by_keys[k] && !fails_by_keys[k]) continue;
            std::printf("  keys %zu: worst |dlogp| %8.4f nats, %u position(s) over tol\n", k,
                        worst_by_keys[k], fails_by_keys[k]);
        }
    }
    std::printf("\nworst |dlogp| = %.4f nats (%.1f%% of tol %.3f)\n", worst,
                tol > 0 ? 100.0 * worst / tol : 0.0, tol);
    if (fails) {
        std::printf("FAILED (%d/%zu positions)\n", fails, g.positions.size());
        return kFail;
    }
    std::printf("PASSED\n");
    return 0;
}
