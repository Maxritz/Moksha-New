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
        "  --ctx N        context to allocate (default: --len, else 512)\n"
                 "  --threads N    worker threads (default 8)\n"
                 "  --top-k K      logits per position (default 8)\n"
                 "  --len N        repeat --ids cyclically until N tokens (8K prefill)\n"
                 "  --from N       only dump positions >= N; the prefix is batched\n"
                 "  --kvq4         store KV in the Q4_0 ring (7.1x smaller)\n"
        "  --paged        stream experts through the slot arena\n"
        "  --copy         copy experts into slots (implies --paged, and what the\n"
        "                 budget picks automatically when they do not fit)\n"
        "  --slots N      expert slots when paged (0 = from the RAM budget)\n"
        "  --ram-gb N     fit the whole load into N GiB (0 = free RAM)\n"
        "  --ahead        read the next layer's predicted experts during this one\n"
                 "  --bake 4|8     re-pack all routed experts into Q4_0/Q8_0 in RAM\n"
                 "  --out FILE     write here instead of stdout\n");
}

}  // namespace

int main(int argc, char** argv) {
    const char* model = nullptr;
    const char* ids_arg = nullptr;
    const char* out_path = nullptr;
    int ctx = 0;  // 0 = size it from the prompt
    bool kvq4 = false;
    int bake_bits = 0;
    int threads = 8;
    int topk = 8;
    bool paged = false;
    bool zero_copy = true;
    int slots = 0;
    int ram_gb = 0;
    bool ahead = false;
    int len_arg = 0;
    int from_arg = 0;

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
        } else if (std::strcmp(k, "--paged") == 0) {
            paged = true;
        } else if (std::strcmp(k, "--copy") == 0) {
            zero_copy = false;
            paged = true;
        } else if (std::strcmp(k, "--slots") == 0) {
            const char* v = val();
            if (v) slots = std::atoi(v);
        } else if (std::strcmp(k, "--ram-gb") == 0) {
            const char* v = val();
            if (v) ram_gb = std::atoi(v);
        } else if (std::strcmp(k, "--ahead") == 0) {
            ahead = true;
        } else if (std::strcmp(k, "--bake") == 0) {
            const char* v = val();
            if (v) bake_bits = std::atoi(v);
            if (bake_bits != 0 && bake_bits != 4 && bake_bits != 8) {
                std::fprintf(stderr, "--bake expects 0 (off), 4 (Q4_0) or 8 (Q8_0)\n");
                return 2;
            }
        } else if (std::strcmp(k, "--len") == 0) {
            const char* v = val();
            if (v) len_arg = std::atoi(v);
        } else if (std::strcmp(k, "--from") == 0) {
            const char* v = val();
            if (v) from_arg = std::atoi(v);
        } else if (std::strcmp(k, "--top-k") == 0) {
            const char* v = val();
            if (v) topk = std::atoi(v);
        } else {
            usage();
            return 2;
        }
    }
    if (!model || !ids_arg || topk <= 0 || ctx < 0 || threads <= 0) {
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
    // --len repeats the seed ids cyclically, so an 8K prefill needs neither an
    // 8K-long command line nor a fixture: both rings see exactly these ids.
    if (len_arg > 0 && static_cast<size_t>(len_arg) < ids.size()) {
        std::fprintf(stderr, "error: --len %d is shorter than the %zu seed ids\n",
                     len_arg, ids.size());
        return 2;
    }
    if (len_arg > 0) {
        const std::vector<u32> seed = ids;
        while (ids.size() < static_cast<size_t>(len_arg)) {
            ids.push_back(seed[ids.size() % seed.size()]);
        }
    }
    if (ctx == 0) ctx = static_cast<int>(std::max<size_t>(512, ids.size()));
    if (static_cast<size_t>(ctx) < ids.size()) {
        std::fprintf(stderr, "error: --ctx %d cannot hold %zu prompt tokens\n",
                     ctx, ids.size());
        return 2;
    }
    if (from_arg < 0 || (from_arg > 0 && static_cast<size_t>(from_arg) >= ids.size())) {
        std::fprintf(stderr, "error: --from %d is outside a %zu-token prompt\n", from_arg,
                     ids.size());
        return 2;
    }

    moksha::EngineOpts opts;
    opts.n_threads = static_cast<u32>(threads);
    opts.n_ctx = static_cast<u32>(ctx);
    opts.kv_compressed = kvq4;
    opts.bake_bits = static_cast<unsigned>(bake_bits > 0 ? bake_bits : 0);
    // Residency is a switch, not a different computation: the same ids through the
    // same weights must give the same dump whether the experts are mapped or
    // streamed, so the mode is recorded in the header and diffed line by line.
    opts.paged = paged;
    opts.zero_copy = zero_copy;
    opts.slots = static_cast<unsigned>(slots > 0 ? slots : 0);
    opts.ram_gb = static_cast<unsigned>(ram_gb > 0 ? ram_gb : 0);
    opts.ahead = ahead;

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
    std::fprintf(out, "mode %s\n",
                 engine.store().paged() ? (engine.store().zero_copy() ? "paged/zero-copy" : "paged/copy")
                                        : "resident");
    std::fprintf(out, "slots %u x %llu bytes\n", engine.store().slot_count(),
                 static_cast<unsigned long long>(engine.store().slot_bytes()));
    if (ids.size() > 64) {
        std::fprintf(out, "prompt_len %zu\nprompt_ids", ids.size());
        for (size_t k = 0; k < 16; ++k) std::fprintf(out, " %u", ids[k]);
        std::fprintf(out, " ...\n");
    } else {
        std::fprintf(out, "prompt_ids");
        for (u32 id : ids) std::fprintf(out, " %u", id);
        std::fprintf(out, "\n");
    }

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
    // The prefix goes through prefill() as one batch. Feeding 8K tokens one at a
    // time attends over the same positions but costs several times the wall
    // clock, and only the tail needs its distribution captured.
    const u32 first = static_cast<u32>(from_arg > 0 ? from_arg : 1);
    bool ok = engine.prefill(ids.data(), first, err, sizeof(err));
    if (!ok) std::fprintf(stderr, "prefill failed: %s\n", err);
    if (ok && from_arg == 0) ok = dump_pos(0);
    for (u32 i = first; ok && i < static_cast<u32>(ids.size()); ++i) {
        if (!engine.eval(ids[i], engine.position())) {
            std::fprintf(stderr, "eval failed at position %u\n", i);
            ok = false;
            break;
        }
        ok = dump_pos(i);
    }

    if (out != stdout) std::fclose(out);
    if (!ok) return 1;
    std::printf("wrote %zu positions x %d logits\n", ids.size() - first, topk);
    return 0;
}
