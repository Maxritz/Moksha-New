// MOKSHA — C ABI bridge.
#include "moksha.h"

#include <cstdio>
#include <cstring>
#include <new>
#include <string_view>
#include <vector>

#include "tokenizer/sampler.h"
#include "vm/engine.h"

struct moksha_ctx {
    moksha::Engine engine;
    moksha::Sampler sampler;
    // Reused across tokenize/eval/generate calls so a per-token eval loop does
    // not allocate after the first call.
    mutable std::vector<moksha::u32> scratch;
};

namespace {
void set_err(char* err, size_t len, const char* msg) {
    if (err && len) std::snprintf(err, len, "%s", msg ? msg : "");
}
}  // namespace

extern "C" {

moksha_ctx* moksha_load(const char* path, const moksha_opts* o, char* err, size_t err_len) {
    if (!path) {
        set_err(err, err_len, "moksha_load: null path");
        return nullptr;
    }
    auto* ctx = new (std::nothrow) moksha_ctx();
    if (!ctx) {
        set_err(err, err_len, "moksha_load: out of memory");
        return nullptr;
    }
    moksha::EngineOpts eo;
    eo.n_threads = (o && o->n_threads > 0) ? static_cast<unsigned>(o->n_threads) : 1;
    eo.paged = o && o->paged;
    eo.zero_copy = !o || o->zero_copy != 0;
    eo.slots = o && o->slots > 0 ? static_cast<unsigned>(o->slots) : 0;
    eo.n_ctx = o && o->n_ctx > 0 ? static_cast<unsigned>(o->n_ctx) : 0;
    eo.telemetry = o ? o->telemetry : nullptr;
    eo.loops = (o && o->loops > 0) ? static_cast<unsigned>(o->loops) : 1;
    eo.loop_begin = (o && o->loop_begin > 0) ? static_cast<unsigned>(o->loop_begin) : 0;
    eo.loop_end = (o && o->loop_end > 0) ? static_cast<unsigned>(o->loop_end) : 0;
    // 0 is "engine default" so a zero-initialised caller gets the current rule;
    // 1 and 2 opt into the next-use and least-stale victim choices for A/B
    // measurement.
    eo.evict = (o && o->evict == 1)   ? moksha::EvictPolicy::NextUse
               : (o && o->evict == 2) ? moksha::EvictPolicy::LeastStale
                                      : moksha::EvictPolicy::Lfu;
    eo.kv_compressed = o && o->kv_compressed;
    eo.bake_bits = (o && (o->bake == 4 || o->bake == 8)) ? static_cast<unsigned>(o->bake) : 0;
    if (!ctx->engine.load(path, eo, err, err_len)) {
        delete ctx;
        return nullptr;
    }
    moksha::SamplerConfig sc;
    ctx->sampler.init(sc);
    ctx->sampler.reserve(ctx->engine.vocab());
    return ctx;
}

void moksha_free(moksha_ctx* ctx) { delete ctx; }

const char* moksha_arch(const moksha_ctx* ctx) {
    return ctx ? ctx->engine.config().arch : "";
}
int moksha_n_ctx(const moksha_ctx* ctx) {
    return ctx ? static_cast<int>(ctx->engine.n_ctx()) : 0;
}
int moksha_vocab(const moksha_ctx* ctx) {
    return ctx ? static_cast<int>(ctx->engine.vocab()) : 0;
}
int moksha_position(const moksha_ctx* ctx) {
    return ctx ? static_cast<int>(ctx->engine.position()) : 0;
}
int moksha_n_expert(const moksha_ctx* ctx) {
    return ctx ? static_cast<int>(ctx->engine.config().n_expert) : 0;
}
int moksha_loops(const moksha_ctx* ctx) {
    return ctx ? static_cast<int>(ctx->engine.loops()) : 0;
}
double moksha_mem_used_mb(const moksha_ctx* ctx) {
    return ctx ? static_cast<double>(ctx->engine.stats().arena_bytes) / (1024.0 * 1024.0) : 0.0;
}

int moksha_eval(moksha_ctx* ctx, const int* tokens, int n_tokens, char* err, size_t err_len) {
    if (!ctx || !tokens || n_tokens <= 0) {
        set_err(err, err_len, "moksha_eval: invalid arguments");
        return -1;
    }
    ctx->scratch.resize(static_cast<size_t>(n_tokens));
    for (int i = 0; i < n_tokens; ++i) {
        ctx->scratch[static_cast<size_t>(i)] = static_cast<moksha::u32>(tokens[i]);
    }
    if (!ctx->engine.prefill(ctx->scratch.data(), static_cast<moksha::u32>(n_tokens), err,
                             err_len)) {
        return -1;
    }
    return 0;
}

const float* moksha_logits(const moksha_ctx* ctx, int* n_logits) {
    if (!ctx) {
        if (n_logits) *n_logits = 0;
        return nullptr;
    }
    if (n_logits) *n_logits = static_cast<int>(ctx->engine.vocab());
    return ctx->engine.logits();
}

void moksha_reset(moksha_ctx* ctx) {
    if (ctx) ctx->engine.reset();
}

int moksha_tokenize(const moksha_ctx* ctx, const char* text, int* out, int out_cap) {
    if (!ctx || !text || !out || out_cap <= 0) return 0;
    ctx->scratch.resize(static_cast<size_t>(out_cap));
    const moksha::u32 n =
        ctx->engine.tokenizer().encode(text, ctx->scratch.data(), static_cast<moksha::u32>(out_cap));
    for (moksha::u32 i = 0; i < n; ++i) out[i] = static_cast<int>(ctx->scratch[i]);
    return static_cast<int>(n);
}

int moksha_detokenize(const moksha_ctx* ctx, int token, char* out, int out_cap) {
    if (!ctx || !out || out_cap <= 0) return 0;
    return static_cast<int>(
        ctx->engine.tokenizer().decode_token(static_cast<moksha::u32>(token), out,
                                             static_cast<moksha::u64>(out_cap)));
}

int moksha_generate(moksha_ctx* ctx, const char* prompt, int max_tokens, float temp, int top_k,
                    float top_p, void (*on_text)(const char*, size_t, void*), void* user,
                    char* err, size_t err_len) {
    if (!ctx || !prompt || max_tokens <= 0) {
        set_err(err, err_len, "moksha_generate: invalid arguments");
        return -1;
    }
    moksha::Engine& e = ctx->engine;
    const moksha::Tokenizer& tok = e.tokenizer();
    const size_t plen = std::strlen(prompt);
    ctx->scratch.resize(plen + 16);
    const moksha::u32 n = tok.encode(std::string_view(prompt, plen), ctx->scratch.data(),
                                    static_cast<moksha::u32>(ctx->scratch.size()));
    if (!e.prefill(ctx->scratch.data(), n, err, err_len)) return -1;

    moksha::SamplerConfig cfg;
    cfg.temp = temp;
    cfg.top_k = top_k > 0 ? static_cast<moksha::u32>(top_k) : 0;
    cfg.top_p = top_p;
    cfg.greedy = temp <= 0.0f;
    ctx->sampler.init(cfg);

    int emitted = 0;
    char buf[256];
    for (int i = 0; i < max_tokens; ++i) {
        const moksha::u32 next = ctx->sampler.pick(e.logits(), e.vocab());
        if (tok.is_eog(next)) break;
        const moksha::u64 len = tok.decode_token(next, buf, sizeof(buf));
        if (on_text && len) on_text(buf, static_cast<size_t>(len), user);
        ++emitted;
        if (e.position() >= e.n_ctx()) break;
        if (!e.eval(next, e.position())) break;
    }
    return emitted;
}

}  // extern "C"
