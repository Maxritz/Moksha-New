// MOKSHA — differential-oracle logit dump (Gate D helper).
//
// Emits per-position top-K logprobs for a fixed token-id sequence in the
// line-oriented format read by tests/test_logits_ref.cpp.
//
// Token ids are fed directly rather than through the tokenizer, so a tokenizer
// disagreement cannot mask or fabricate a forward-pass mismatch: tokenizer
// parity is a separate gate from logit parity against an external engine.
//
// Every other test in this repo compares a fast kernel against our own
// matvec_scalar. That is self-referential: a wrong oracle passes everything.
// This tool exists so a reference implementation (llama.cpp) can define truth.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

#include "vm/engine.h"

using moksha::f32;
using moksha::f64;
using moksha::u32;
using moksha::u64;

namespace {

struct Cand {
    f32 logit;
    u32 id;
};

// Top-K by logit, ties broken by ascending id so the dump is byte-stable.
std::vector<Cand> top_k(const f32* logits, u32 n, u32 k) {
    std::vector<Cand> all(n);
    for (u32 i = 0; i < n; ++i) all[i] = Cand{logits[i], i};
    const auto better = [](const Cand& a, const Cand& b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.id < b.id;
    };
    if (k < n) {
        std::nth_element(all.begin(), all.begin() + k, all.end(), better);
        all.resize(k);
    }
    std::sort(all.begin(), all.end(), better);
    return all;
}

// log(sum(exp(v))), max-shifted so a peaked distribution cannot overflow.
f64 logsumexp(const f32* v, u32 n) {
    f32 mx = v[0];
    for (u32 i = 1; i < n; ++i) mx = v[i] > mx ? v[i] : mx;
    f64 s = 0.0;
    for (u32 i = 0; i < n; ++i) s += std::exp(static_cast<f64>(v[i] - mx));
    return static_cast<f64>(mx) + std::log(s);
}

const char* base_name(const char* path) {
    const char* b = path;
    for (const char* p = path; *p; ++p) {
        if (*p == '/' || *p == '\\') b = p + 1;
    }
    return b;
}

void usage() {
    std::fprintf(stderr,
                 "usage: moksha_logits --model PATH --ids 1,2,3 [options]\n"
                 "  --ctx N        context to allocate (default 512)\n"
                 "  --threads N    worker threads (default 8)\n"
                 "  --top-k K      logits per position (default 8)\n"
                 "  --kvq4         store KV in the Q4_0 ring (7.1x smaller)\n"
                 "  --out FILE     write here instead of stdout\n");
}

}  // namespace

int main(int argc, char** argv) {
    const char* model = nullptr;
    const char* ids_arg = nullptr;
    const char* out_path = nullptr;
    int ctx = 512;
    bool kvq4 = false;
    int threads = 8;
    int topk = 8;

    for (int i = 1; i < argc; ++i) {
        const char* k = argv[i];
        auto val = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        if (std::strcmp(k, "--model") == 0) {
            model = val();
        } else if (std::strcmp(k, "--ids") == 0) {
            ids_arg = val();
        } else if (std::strcmp(k, "--out") == 0) {
            out_path = val();
        } else if (std::strcmp(k, "--ctx") == 0) {
            const char* v = val();
            if (v) ctx = std::atoi(v);
        } else if (std::strcmp(k, "--threads") == 0) {
            const char* v = val();
            if (v) threads = std::atoi(v);
        } else if (std::strcmp(k, "--kvq4") == 0) {
            kvq4 = true;
        } else if (std::strcmp(k, "--top-k") == 0) {
            const char* v = val();
            if (v) topk = std::atoi(v);
        } else {
            usage();
            return 2;
        }
    }
    if (!model || !ids_arg || topk <= 0 || ctx <= 0 || threads <= 0) {
        usage();
        return 2;
    }

    std::vector<u32> ids;
    for (const char* p = ids_arg; *p;) {
        char* end = nullptr;
        const unsigned long v = std::strtoul(p, &end, 10);
        if (end == p) break;
        ids.push_back(static_cast<u32>(v));
        p = end;
        while (*p == ',' || *p == ' ' || *p == '\t') ++p;
    }
    if (ids.size() < 2) {
        std::fprintf(stderr, "error: --ids needs at least 2 token ids\n");
        return 2;
    }

    moksha::EngineOpts opts;
    opts.n_threads = static_cast<u32>(threads);
    opts.n_ctx = static_cast<u32>(ctx);
    opts.kv_compressed = kvq4;
    opts.paged = false;  // resident: the comparison is about math, not paging

    moksha::Engine engine;
    char err[512] = {0};
    if (!engine.load(model, opts, err, sizeof(err))) {
        std::fprintf(stderr, "load failed: %s\n", err);
        return 1;
    }

    std::FILE* out = stdout;
    if (out_path && !(out = std::fopen(out_path, "wb"))) {
        std::fprintf(stderr, "error: cannot open %s\n", out_path);
        return 1;
    }

    u64 model_bytes = 0;
    {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(model, ec);
        if (!ec) model_bytes = static_cast<u64>(sz);
    }

    const u32 nv = engine.vocab();
    std::fprintf(out, "# moksha logits differential v1\n");
    std::fprintf(out, "engine moksha\n");
    std::fprintf(out, "model_name %s\n", base_name(model));
    std::fprintf(out, "model_bytes %llu\n", static_cast<unsigned long long>(model_bytes));
    std::fprintf(out, "n_vocab %u\n", nv);
    std::fprintf(out, "ctx %d\n", ctx);
    std::fprintf(out, "topk %d\n", topk);
    std::fprintf(out, "prompt_ids");
    for (u32 id : ids) std::fprintf(out, " %u", id);
    std::fprintf(out, "\n");

    auto dump_pos = [&](u32 pos) -> bool {
        const f32* lg = engine.logits();
        if (!lg) {
            std::fprintf(stderr, "error: no logits at position %u\n", pos);
            return false;
        }
        const f64 lse = logsumexp(lg, nv);
        const std::vector<Cand> tk = top_k(lg, nv, static_cast<u32>(topk));
        std::fprintf(out, "pos %u argmax %u\n", pos, tk.empty() ? 0u : tk[0].id);
        for (const Cand& c : tk) {
            std::fprintf(out, "tok %u %.6f\n", c.id, static_cast<f64>(c.logit) - lse);
        }
        return true;
    };

    // Feed one token at a time so every position's distribution is captured.
    // prefill() only leaves logits for the LAST token of a batch, and eval()
    // keeps want_logits_ set, so this walks position by position.
    bool ok = engine.prefill(ids.data(), 1, err, sizeof(err));
    if (!ok) std::fprintf(stderr, "prefill failed: %s\n", err);
    if (ok) ok = dump_pos(0);
    for (u32 i = 1; ok && i < static_cast<u32>(ids.size()); ++i) {
        if (!engine.eval(ids[i], engine.position())) {
            std::fprintf(stderr, "eval failed at position %u\n", i);
            ok = false;
            break;
        }
        ok = dump_pos(i);
    }

    if (out != stdout) std::fclose(out);
    if (!ok) return 1;
    std::printf("wrote %zu positions x %d logits\n", ids.size(), topk);
    return 0;
}
