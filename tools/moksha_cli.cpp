// MOKSHA — CLI: inspect, single-shot completion, interactive chat, bench.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "core/telemetry.h"
#include "moksha.h"
#include "tokenizer/sampler.h"
#include "vm/engine.h"

using moksha::f32;
using moksha::f64;
using moksha::u32;
using moksha::u64;

namespace {

struct Args {
    const char* model = nullptr;
    const char* prompt = nullptr;
    int tokens = 128;
    std::string ids;
    f32 temp = 0.8f;
    int top_k = 40;
    f32 top_p = 0.95f;
    u64 seed = 0x9E3779B97F4A7C15ull;
    int threads = 0;   // 0 = auto (physical cores; 2x for K-quant models)
    bool paged = false;
    bool zero_copy = true;
    bool direct_io = false;  // --no-cache: read experts past the page cache
    int slots = 0;
    int ctx = 0;
    bool inspect = false;
    bool bench = false;
    bool greedy = false;
    const char* telemetry = nullptr;
    int loops = 1;
    int loop_begin = 0;
    int loop_end = 0;
    moksha::EvictPolicy evict = moksha::EvictPolicy::Lfu;
    bool kv_compressed = false;
    int bake = 0;  // 0 = source formats, 4 = Q4_0 bake, 8 = Q8_0 bake
    const char* drafter = nullptr;  // dflash block drafter (DSpark)
    bool spec = false;              // draft+verify instead of plain decode
    bool warm = false;
    int warm_gb = 12;
    int ram_gb = 0;  // 0 = fit to this machine's free RAM
    const char* expert_count = nullptr;  // write "layer expert count" lines here
    const char* expert_pin = nullptr;    // <path>[:<N>] best-N-per-layer to keep
};

void usage() {
    std::printf(
        "moksha %s — clean-room MoE GGUF inference (x86-64)\n"
        "usage: moksha_cli --model model.gguf [options]\n"
        "  --prompt TEXT      single-shot completion\n"
        "  --ids \"2,818,...\"  explicit token ids (bypasses the tokenizer)\n"
        "  --tokens N         max generated tokens (default 128)\n"
        "  --temp F           temperature (default 0.8, 0 = greedy)\n"
        "  --top-k N          top-k (default 40)\n"
        "  --top-p F          top-p (default 0.95)\n"
        "  --seed N           sampler seed\n"
        "  --threads N        worker threads incl. caller (default: auto)\n"
        "  --paged            stream experts through slot arena\n"
        "  --slots N          expert slots when paged\n"
        "  --copy             Regime B (copy experts into slots; implies --paged)\n"
        "  --no-cache         read experts with the page cache bypassed, so a paged\n"
        "                     run measures the drive (implies --paged --copy)\n"
        "  --ctx N            context length\n"
        "  --loops N          weight-tied loop passes over the loop span (default 1)\n"
        "  --ram-gb N         fit the whole load into N GiB (default: free RAM);\n"
        "                     streams experts automatically when they do not fit\n"
        "  --loop-begin N     first layer of the looped span (default 0)\n"
        "  --loop-end N       one past the last looped layer (default all layers)\n"
        "  --evict RULE       slot victim rule: lfu (default), next-use or least-stale\n"
        "  --kvq4             store KV in the Q4_0-compressed ring (7.1x smaller)\n"
        "  --bake 4|8         re-pack all routed experts into Q4_0/Q8_0 in RAM\n"
        "  --expert-count P   write per-(layer,expert) selection counts to P\n"
        "  --expert-pin P     keep the N most-selected experts of every layer\n"
        "                     resident, from the counts file P[:N] (default 8);\n"
        "                     needs a slot ring (--paged or --ram-gb), cache-only\n"
        "  --drafter PATH     attach a dflash (DSpark) block drafter to this model\n"
        "  --spec             decode by drafting blocks and verifying them greedily\n"
        "  --inspect          print GGUF tensor table and exit\n"
        "  --bench            run a decode benchmark and exit\n"
        "  --telemetry PATH   JSONL trace\n",
        MOKSHA_VERSION);
}

bool parse(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", what);
                return nullptr;
            }
            return argv[++i];
        };
        if (k == "--model") {
            a.model = next("--model");
        } else if (k == "--prompt") {
            a.prompt = next("--prompt");
        } else if (k == "--tokens") {
            const char* v = next("--tokens");
            if (v) a.tokens = std::atoi(v);
        } else if (k == "--ids") {
            a.ids = next("--ids");
        } else if (k == "--temp") {
            const char* v = next("--temp");
            if (v) a.temp = static_cast<f32>(std::atof(v));
        } else if (k == "--top-k") {
            const char* v = next("--top-k");
            if (v) a.top_k = std::atoi(v);
        } else if (k == "--top-p") {
            const char* v = next("--top-p");
            if (v) a.top_p = static_cast<f32>(std::atof(v));
        } else if (k == "--seed") {
            const char* v = next("--seed");
            if (v) a.seed = std::strtoull(v, nullptr, 10);
        } else if (k == "--threads") {
            const char* v = next("--threads");
            if (v) a.threads = std::atoi(v);
        } else if (k == "--paged") {
            a.paged = true;
        } else if (k == "--copy") {
            a.zero_copy = false;
            a.paged = true;  // copy mode only exists while streaming through slots
        } else if (k == "--no-cache") {
            // Cache-only: it decides where the bytes come from, never which bytes.
            a.direct_io = true;
            a.zero_copy = false;
            a.paged = true;
        } else if (k == "--warm") {
            a.warm = true;
            a.zero_copy = false;  // warm-up settles experts into slots
            a.paged = true;
        } else if (k == "--warm-gb") {
            const char* v = next("--warm-gb");
            if (v) a.warm_gb = std::atoi(v);
        } else if (k == "--ram-gb") {
            const char* v = next("--ram-gb");
            if (v) a.ram_gb = std::atoi(v);
        } else if (k == "--slots") {
            const char* v = next("--slots");
            if (v) a.slots = std::atoi(v);
        } else if (k == "--ctx") {
            const char* v = next("--ctx");
            if (v) a.ctx = std::atoi(v);
        } else if (k == "--loops") {
            const char* v = next("--loops");
            if (v) a.loops = std::atoi(v);
        } else if (k == "--loop-begin") {
            const char* v = next("--loop-begin");
            if (v) a.loop_begin = std::atoi(v);
        } else if (k == "--loop-end") {
            const char* v = next("--loop-end");
            if (v) a.loop_end = std::atoi(v);
        } else if (k == "--evict") {
            const char* v = next("--evict");
            if (!v) return false;
            const std::string rule = v;
            if (rule == "lfu") {
                a.evict = moksha::EvictPolicy::Lfu;
            } else if (rule == "next-use") {
                a.evict = moksha::EvictPolicy::NextUse;
            } else if (rule == "least-stale") {
                a.evict = moksha::EvictPolicy::LeastStale;
            } else {
                std::fprintf(stderr, "unknown eviction rule: %s (lfu, next-use, least-stale)\n",
                             rule.c_str());
                return false;
            }
        } else if (k == "--inspect") {
            a.inspect = true;
        } else if (k == "--kvq4") {
            a.kv_compressed = true;
        } else if (k == "--expert-count") {
            a.expert_count = next("--expert-count");
        } else if (k == "--expert-pin") {
            a.expert_pin = next("--expert-pin");
        } else if (k == "--drafter") {
            a.drafter = next("--drafter");
        } else if (k == "--spec") {
            a.spec = true;
        } else if (k == "--bake") {
            const char* v = next("--bake");
            if (!v) return false;
            a.bake = std::atoi(v);
            if (a.bake != 0 && a.bake != 4 && a.bake != 8) {
                std::fprintf(stderr, "--bake expects 0 (off), 4 (Q4_0) or 8 (Q8_0)\n");
                return false;
            }
        } else if (k == "--bench") {
            a.bench = true;
        } else if (k == "--greedy") {
            a.greedy = true;
        } else if (k == "--telemetry") {
            a.telemetry = next("--telemetry");
        } else if (k == "-h" || k == "--help") {
            usage();
            return false;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", k.c_str());
            usage();
            return false;
        }
        if (!a.model && k != "-h" && k != "--help") {
            // keep parsing; model is validated by the caller
        }
    }
    if (!a.model) {
        usage();
        return false;
    }
    return true;
}

void print_info(moksha::Engine& e) {
    const moksha::ModelConfig& c = e.config();
    const moksha::EngineStats& s = e.stats();
    std::printf("MOKSHA %s\n", MOKSHA_VERSION);
    std::printf("  arch      %s | layers %u | embd %u | heads %u/%u | head_dim %u\n", c.arch,
                c.n_layer, c.n_embd, c.n_head, c.n_head_kv, c.n_head_dim);
    if (c.n_expert) {
        std::printf("  experts   %u (top %u)", c.n_expert, c.n_expert_used);
        if (c.n_expert_shared) std::printf(" + %u shared", c.n_expert_shared);
        std::printf(" | ffn %u | vocab %u\n", c.n_ff, c.n_vocab);
    } else {
        std::printf("  experts   none (dense SwiGLU FFN)\n");
        std::printf("  ffn       %u | vocab %u\n", c.n_ff, c.n_vocab);
    }
    std::printf("  context   %u (trained %u) | pos %u\n", e.n_ctx(), c.n_ctx_train, e.position());
    if (s.budget_bytes) {
        const double g = 1024.0 * 1024.0 * 1024.0;
        const double ring = static_cast<double>(s.slots) * static_cast<double>(s.slot_bytes);
        const double arena = static_cast<double>(s.arena_bytes);
        std::printf("  budget    %.2f GiB = dense %.2f + kv %.2f + ring %.2f + scratch %.2f\n",
                    static_cast<double>(s.budget_bytes) / g, static_cast<double>(s.dense_bytes) / g,
                    static_cast<double>(s.kv_bytes) / g, ring / g,
                    (arena > ring ? arena - ring : 0.0) / g);
    }
    if (e.loops() > 1) {
        std::printf("  looping   %u passes over layers [%u, %u) | kv rows %u\n", e.loops(),
                    e.loop_begin(), e.loop_end(), e.kv_slots());
    }
    std::printf("  kernels   %s\n", e.kernel_table().isa);
    std::printf("  experts   %s", e.store().paged() ? (e.store().zero_copy() ? "paged/zero-copy" : "paged/copy")
                                                     : "resident/mmio");
    if (e.store().direct()) std::printf("+no-cache");
    if (e.store().paged() && !e.store().zero_copy()) {
        std::printf(" | slots %u x %.1f MiB | evict %s", e.store().slot_count(),
                    static_cast<double>(e.store().slot_bytes()) / (1024.0 * 1024.0),
                    e.store().eviction() == moksha::EvictPolicy::NextUse      ? "next-use"
                    : e.store().eviction() == moksha::EvictPolicy::LeastStale ? "least-stale"
                                                                             : "lfu");
    }
    std::printf("\n");
    if (e.decode_expert_count())
        std::printf("  census    decode distinct experts %u (%.2f GiB) | warm settle %.2fs\n",
                    e.decode_expert_count(),
                    static_cast<double>(e.decode_expert_count()) * e.store().slot_bytes() /
                        (1024.0 * 1024.0 * 1024.0),
                    e.warm_seconds());
    if (e.bake().active())
        std::printf("  bake      all experts -> %s | %.2f GiB resident | %.2fs at load\n",
                    moksha::type_name(e.bake().type()),
                    static_cast<double>(e.bake().bytes()) / (1024.0 * 1024.0 * 1024.0),
                    e.bake().seconds());
    std::printf("  memory    arena %.1f MiB | kv %.1f MiB | payload %.1f MiB\n",
                static_cast<double>(s.arena_bytes) / (1024.0 * 1024.0),
                static_cast<double>(s.kv_bytes) / (1024.0 * 1024.0),
                static_cast<double>(e.experts().total_payload_bytes()) / (1024.0 * 1024.0));
}

// Inspect works even for architectures this build cannot execute: it only parses
// the container, so new families can be studied before their kernels land.
int inspect_file(const char* path) {
    moksha::Arena arena;
    if (!arena.init(64ull << 20)) {
        std::fprintf(stderr, "inspect: cannot reserve arena\n");
        return 1;
    }
    moksha::GgufFile g;
    char err[512];
    if (!g.open(path, arena, err, sizeof(err))) {
        std::fprintf(stderr, "inspect: %s\n", err);
        return 1;
    }
    moksha::GgufString arch{};
    g.get_str("general.architecture", &arch);
    std::printf("GGUF v%u | %llu tensors | %llu metadata entries | alignment %llu\n",
                g.version(), (unsigned long long)g.n_tensors(),
                (unsigned long long)g.n_kv(), (unsigned long long)g.alignment());
    std::printf("arch %.*s | data %.2f MiB\n", static_cast<int>(arch.len), arch.data,
                static_cast<double>(g.file_data_size()) / (1024.0 * 1024.0));
    if (const char* needs = moksha::arch_requirement(std::string(arch.view()).c_str())) {
        std::printf("execution: unsupported by this build (needs %s)\n", needs);
    } else if (moksha::arch_supported(std::string(arch.view()).c_str())) {
        std::printf("execution: supported (llama-style dense or routed-expert decoder)\n");
    } else {
        std::printf("execution: unlisted family, refused at load "
                    "(set MOKSHA_ALLOW_UNLISTED_ARCH=1 to bind llama-style names)\n");
    }
    if (g.n_unsupported()) {
        std::printf("tensors:   %llu use quantisation this build cannot execute%s%.*s%s\n",
                    (unsigned long long)g.n_unsupported(),
                    g.first_unsupported() ? " (first: " : "",
                    g.first_unsupported() ? static_cast<int>(g.first_unsupported()->name.len) : 0,
                    g.first_unsupported() ? g.first_unsupported()->name.data : "",
                    g.first_unsupported() ? ")" : "");
    }
    std::printf("%-46s %-6s %-22s %10s\n", "tensor", "type", "shape", "MiB");
    const u32 limit = static_cast<u32>(std::min<moksha::u64>(g.n_tensors(), 4096));
    for (u32 i = 0; i < limit; ++i) {
        const moksha::GgufTensor* t = g.tensor_index(i);
        char shape[64];
        std::snprintf(shape, sizeof(shape), "%llu x %llu%s", (unsigned long long)t->ne[0],
                      (unsigned long long)t->ne[1],
                      t->n_dims > 2 ? (t->n_dims > 3 ? " x ..." : " x n_expert") : "");
        std::printf("%-46.*s %-6s %-22s %10.2f\n", static_cast<int>(t->name.len), t->name.data,
                    moksha::type_name(t->type), shape,
                    static_cast<double>(t->nbytes) / (1024.0 * 1024.0));
    }
    if (g.n_tensors() > limit) {
        std::printf("... %llu more tensors not shown\n",
                    (unsigned long long)(g.n_tensors() - limit));
    }
    return 0;
}

// Test hook: with MOKSHA_DUMP_IDS set, each generate/speculate run appends one
// "[ids] n n n" line holding the committed token ids, so tests/test_spec_identity
// can compare sequences exactly instead of comparing decoded text (two different
// ids can decode to the same bytes). The line starts with '[', which is how the
// harness already separates statistics from generated text, so it never leaks
// into the completion.
void dump_ids(const std::vector<moksha::u32>& ids) {
    if (!std::getenv("MOKSHA_DUMP_IDS")) return;
    std::printf("[ids]");
    for (moksha::u32 t : ids) std::printf(" %u", t);
    std::printf("\n");
}

// Test hook: with MOKSHA_DUMP_LOGITS set, each generate run appends one
// "[logits] <fnv1a> <steps>" line. The hash covers the raw bits of the prefill
// logits and then of every decoded step, so one turn collapses to one number.
// tests/test_cli_turns compares that number between the second turn of one
// process and a fresh single-turn run, which is the whole point of the per-turn
// reset; equal token ids alone would not show a moved logit bit.
u64 logit_fingerprint(u64 h, const f32* logits, u32 n) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(logits);
    const size_t bytes = sizeof(f32) * static_cast<size_t>(n);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;  // FNV-1a, same curve as moksha_bench's fingerprint
    }
    return h;
}

bool generate(moksha::Engine& e, moksha::Sampler& s, const std::string& prompt, int max_tokens,
              bool stream, const std::string& id_arg) {
    const moksha::Tokenizer& tok = e.tokenizer();
    std::vector<moksha::u32> ids(prompt.size() + 16);
    moksha::u32 n;
    if (!id_arg.empty()) {
        ids.clear();
        const char* p = id_arg.c_str();
        while (*p) {
            char* end = nullptr;
            const unsigned long v = std::strtoul(p, &end, 10);
            if (end == p) break;
            ids.push_back(static_cast<moksha::u32>(v));
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
        n = static_cast<moksha::u32>(ids.size());
    } else {
        n = tok.encode(prompt, ids.data(), static_cast<moksha::u32>(ids.size()));
    }
    char err[512];
    const f64 tp0 = moksha::now_s();
    if (!e.prefill(ids.data(), n, err, sizeof(err))) {
        std::fprintf(stderr, "error: %s\n", err);
        return false;
    }
    const f64 tp1 = moksha::now_s();
    if (stream) {
        std::fwrite(prompt.data(), 1, prompt.size(), stdout);
        std::fflush(stdout);
    }
    const bool dump_logits = std::getenv("MOKSHA_DUMP_LOGITS") != nullptr;
    u64 logit_fp = 14695981039346656037ull;
    if (dump_logits) logit_fp = logit_fingerprint(logit_fp, e.logits(), e.vocab());
    const f64 t0 = moksha::now_s();
    int emitted = 0;
    char buf[256];
    std::vector<moksha::u32> emitted_ids;
    for (int i = 0; i < max_tokens; ++i) {
        if (e.position() >= e.n_ctx()) break;
        const moksha::u32 next = s.pick(e.logits(), e.vocab());
        if (tok.is_eog(next)) break;
        emitted_ids.push_back(next);
        const moksha::u64 len = tok.decode_token(next, buf, sizeof(buf));
        if (stream && len) {
            std::fwrite(buf, 1, static_cast<size_t>(len), stdout);
            std::fflush(stdout);
        }
        ++emitted;
        if (!e.eval(next, e.position())) break;
        if (dump_logits) logit_fp = logit_fingerprint(logit_fp, e.logits(), e.vocab());
    }
    const f64 dt = moksha::now_s() - t0;
    if (stream) std::printf("\n");
    if (dt > 0.0 && emitted > 0) {
        std::printf("[%d tokens | %.2f tok/s | %.1f ms/token]\n", emitted,
                    static_cast<double>(emitted) / dt,
                    1000.0 * dt / static_cast<double>(emitted));
    }
    dump_ids(emitted_ids);
    if (dump_logits) std::printf("[logits] %016llx %d\n", (unsigned long long)logit_fp, emitted);
    if (n > 0 && tp1 > tp0)
        std::printf("[prefill %u tok | %.2f tok/s | %.1f ms/token]\n", n,
                    static_cast<double>(n) / (tp1 - tp0),
                    1000.0 * (tp1 - tp0) / static_cast<double>(n));
    if (e.decode_expert_count())
        std::fprintf(stderr, "[census] decode distinct experts %u (%.2f GiB) | warm %.2fs\n",
                     e.decode_expert_count(),
                     static_cast<double>(e.decode_expert_count()) * e.store().slot_bytes() /
                         (1024.0 * 1024.0 * 1024.0),
                     e.warm_seconds());
    return true;
}


// Speculative decode with a DSpark block drafter. Verification is greedy and
// sequential: a candidate is committed only when the target's own next token is
// identical, so the emitted sequence is exactly plain greedy's. The cost is one
// target forward per committed token, so this measures acceptance, not speed.
bool speculate(moksha::Engine& e, moksha::Sampler& s, const std::string& prompt, int max_tokens,
               bool stream) {
    const moksha::Tokenizer& tok = e.tokenizer();
    std::vector<moksha::u32> ids(prompt.size() + 16);
    const moksha::u32 n = tok.encode(prompt, ids.data(), static_cast<moksha::u32>(ids.size()));
    char err[512];
    const f64 tp0 = moksha::now_s();
    if (!e.prefill(ids.data(), n, err, sizeof(err))) {
        std::fprintf(stderr, "error: %s\n", err);
        return false;
    }
    const f64 tp1 = moksha::now_s();
    if (stream) {
        std::fwrite(prompt.data(), 1, prompt.size(), stdout);
        std::fflush(stdout);
    }
    u32 pos = e.position();
    u32 last = n ? ids[n - 1] : 0;
    std::vector<moksha::u32> cand(64);
    u64 blocks = 0, proposed = 0, accepted = 0;
    u32 slot_try[8] = {0}, slot_hit[8] = {0};
    f64 draft_s = 0.0;
    int emitted = 0;
    char buf[256];
    std::vector<moksha::u32> emitted_ids;
    auto emit = [&](moksha::u32 t) {
        emitted_ids.push_back(t);
        const moksha::u64 len = tok.decode_token(t, buf, sizeof(buf));
        if (stream && len) {
            std::fwrite(buf, 1, static_cast<size_t>(len), stdout);
            std::fflush(stdout);
        }
        ++emitted;
    };
    auto commit = [&](moksha::u32 t) -> bool {
        emit(t);
        if (!e.eval(t, pos)) return false;
        ++pos;
        last = t;
        return true;
    };
    const f64 t0 = moksha::now_s();
    bool done = false;
    while (!done && emitted < max_tokens && pos < e.n_ctx()) {
        moksha::u32 next = s.pick(e.logits(), e.vocab());
        if (tok.is_eog(next)) break;
        const u32 ncand = e.draft_propose(last, cand.data());
        draft_s += e.drafter().last_seconds();
        if (ncand) ++blocks;
        proposed += ncand;
        u32 i = 0;
        while (i < ncand) {
            const bool hit = cand[i] == next;
            if (i < 8) {
                ++slot_try[i];
                if (hit) ++slot_hit[i];
            }
            if (!hit) break;
            if (!commit(next)) { done = true; break; }
            ++accepted;
            ++i;
            if (emitted >= max_tokens || pos >= e.n_ctx()) { done = true; break; }
            next = s.pick(e.logits(), e.vocab());
            if (tok.is_eog(next)) { done = true; break; }
        }
        if (done) break;
        if (!commit(next)) break;
    }
    const f64 dt = moksha::now_s() - t0;
    if (stream) std::printf("\n");
    if (dt > 0.0 && emitted > 0) {
        std::printf("[%d tokens | %.2f tok/s | %.1f ms/token]\n", emitted,
                    static_cast<double>(emitted) / dt,
                    1000.0 * dt / static_cast<double>(emitted));
    }
    std::printf("[spec blocks %llu | proposed %llu | accepted %llu (%.0f%%) | draft %.1f ms/block]\n",
                (unsigned long long)blocks, (unsigned long long)proposed,
                (unsigned long long)accepted,
                proposed ? 100.0 * static_cast<double>(accepted) / static_cast<double>(proposed) : 0.0,
                blocks ? 1000.0 * draft_s / static_cast<double>(blocks) : 0.0);
    if (blocks) {
        const moksha::Dflash::Prof& pf = e.drafter().prof();
        const double nb = static_cast<double>(blocks);
        std::printf("[draft split] block %.1f (proj %.1f @ %.1f GB/s, attn %.1f) | "
                    "lm head %.1f | markov %.1f ms/block\n",
                    1000.0 * pf.block_s / nb, 1000.0 * pf.proj_s / nb,
                    pf.proj_s > 0.0 ? static_cast<double>(pf.proj_bytes) / pf.proj_s / 1e9 : 0.0,
                    1000.0 * pf.attn_s / nb, 1000.0 * pf.head_s / nb,
                    1000.0 * pf.markov_s / nb);
    }
    std::printf("[spec slots]");
    for (u32 k = 0; k < 8; ++k) {
        if (!slot_try[k]) continue;
        std::printf(" %u:%u/%u", k + 1, slot_hit[k], slot_try[k]);
    }
    std::printf("\n");
    dump_ids(emitted_ids);
    if (n > 0 && tp1 > tp0)
        std::printf("[prefill %u tok | %.2f tok/s | %.1f ms/token]\n", n,
                    static_cast<double>(n) / (tp1 - tp0),
                    1000.0 * (tp1 - tp0) / static_cast<double>(n));
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) return 2;

    moksha::EngineOpts o;
    o.n_threads = static_cast<u32>(a.threads > 0 ? a.threads : 0);
    o.paged = a.paged;
    o.zero_copy = a.zero_copy;
    o.direct_io = a.direct_io;
    o.slots = static_cast<u32>(a.slots > 0 ? a.slots : 0);
    o.n_ctx = static_cast<u32>(a.ctx > 0 ? a.ctx : 0);
    o.telemetry = a.telemetry;
    o.loops = static_cast<u32>(a.loops > 0 ? a.loops : 1);
    o.loop_begin = static_cast<u32>(a.loop_begin > 0 ? a.loop_begin : 0);
    o.loop_end = static_cast<u32>(a.loop_end > 0 ? a.loop_end : 0);
    o.evict = a.evict;
    o.kv_compressed = a.kv_compressed;
    o.bake_bits = static_cast<u32>(a.bake > 0 ? a.bake : 0);
    o.warm = a.warm;
    o.warm_gb = static_cast<u32>(a.warm_gb > 0 ? a.warm_gb : 0);
    o.ram_gb = static_cast<u32>(a.ram_gb > 0 ? a.ram_gb : 0);

    if (a.inspect) return inspect_file(a.model);

    moksha::Engine e;
    // Load-time and cache-only: residency decides which experts sit in the ring,
    // never what a forward pass computes, so the logits cannot move.
    if (a.expert_count) e.set_expert_count_path(a.expert_count);
    if (a.expert_pin) e.set_expert_pin(a.expert_pin);
    char err[512];
    if (!e.load(a.model, o, err, sizeof(err))) {
        std::fprintf(stderr, "load failed: %s\n", err);
        return 1;
    }
    if (a.drafter) {
        if (!e.attach_drafter(a.drafter, err, sizeof(err))) {
            std::fprintf(stderr, "drafter failed: %s\n", err);
            return 1;
        }
        const moksha::Dflash::Params& dp = e.drafter().params();
        std::printf("drafter    %s | %uL | block %u | taps", a.drafter, dp.n_layer, dp.block_size);
        for (u32 t = 0; t < dp.n_taps; ++t) std::printf(" %u%s", dp.tap[t], dp.tap_final[t] ? "(final)" : "");
        std::printf(" | vocab %u", dp.n_vocab);
        const u64 packed = e.drafter().packed_bytes();
        if (packed)
            std::printf(" | markov_w2 Q8_0 %.1f MiB (%.2f s)",
                        static_cast<double>(packed) / (1024.0 * 1024.0),
                        e.drafter().pack_seconds());
        std::printf("\n");
    }
    print_info(e);

    moksha::SamplerConfig sc;
    sc.temp = a.temp;
    sc.top_k = static_cast<u32>(a.top_k > 0 ? a.top_k : 0);
    sc.top_p = a.top_p;
    sc.seed = a.seed;
    sc.greedy = a.greedy || a.temp <= 0.0f;
    moksha::Sampler s;
    s.init(sc);
    s.reserve(e.vocab());

    if (a.bench) {
        e.reset();
        const bool ok = generate(e, s, "The quick brown fox", 32, false, "");
        const moksha::EngineStats& st = e.stats();
        std::printf(
            "{\"kind\":\"bench\",\"prefill_s\":%.4f,\"decode_s\":%.4f,\"tokens\":%llu,"
            "\"expert_loads\":%llu,\"eval\":\"%s\"}\n",
            st.prefill_s, st.decode_s, (unsigned long long)st.tokens,
            (unsigned long long)e.store().stats().loads.load(), ok ? "ok" : "error");
        return ok ? 0 : 1;
    }

    // MOKSHA_SHOW_IDS=1 prints the prompt token ids and exits: the reference
    // tools take ids, so this is how a prompt crosses into them.
    if (std::getenv("MOKSHA_SHOW_IDS")) {
        const moksha::Tokenizer& tk = e.tokenizer();
        std::vector<moksha::u32> tid(a.prompt ? std::strlen(a.prompt) + 16 : 0);
        const moksha::u32 tn = a.prompt ? tk.encode(a.prompt, tid.data(), static_cast<moksha::u32>(tid.size())) : 0;
        for (moksha::u32 i = 0; i < tn; ++i) std::printf("%u%s", tid[i], i + 1 < tn ? "," : "");
        std::fputc(10, stdout);
        return 0;
    }

    if (a.prompt) {
        const bool ok = a.spec ? speculate(e, s, a.prompt, a.tokens, true)
                               : generate(e, s, a.prompt, a.tokens, true, a.ids);
        return ok ? 0 : 1;
    }

    std::printf("\ninteractive mode — blank line exits, /reset clears context\n");
    std::string line;
    while (true) {
        std::printf("> ");
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) break;
        if (line == "/reset") {
            e.reset();
            continue;
        }
        if (!generate(e, s, line, a.tokens, true, a.ids)) break;
        e.reset();  // each turn is independent (no chat template yet)
    }
    return 0;
}
