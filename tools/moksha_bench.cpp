// MOKSHA — roofline / throughput probe (Gate M0 helper).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>  // after windows.h: EmptyWorkingSet and GetProcessMemoryInfo
#endif

#include "core/telemetry.h"
#include "core/topology.h"
#include "pal/pal.h"
#include "vm/engine.h"

using moksha::f32;
using moksha::f64;
using moksha::u32;
using moksha::u64;

namespace {

u32 argmax(const f32* v, u32 n) {
    u32 best = 0;
    for (u32 i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

// FNV-1a over the raw logits bytes. Two runs agree only if every logit bit
// agrees, which is what "resident == paged" has to mean on a real file.
//
// What `fingerprint` covers, exactly: one snapshot of the whole logit vector
// (vocab floats, raw bits, no rounding and no top-k) taken after the prefill and
// again after every decoded step. It covers nothing else -- not routing, not
// cache hits, not the KV bytes. So `fingerprint` equal means every logit bit at
// every step was equal, which is stricter than the top-8 at six decimals that a
// logits dump shows: a single ulp anywhere in 248k floats moves it. When it
// differs but the dumped numbers do not, `fp_pre` (prefill snapshot only) says
// whether the divergence is in the prompt pass, and `fpnum`/`fpout` say whether
// anything that decides output moved.
u64 fnv1a(u64 h, const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

// Numeric fingerprint: the top-k (token id, logprob rounded to 1e-4) at the same
// steps the raw logits hash covers. The raw hash answers "did any bit move" --
// the strict question a same_fp_as invariant asks. This one answers the useful
// question when something did move: whether the numbers that decide the next
// token moved, and by how much. Being logprob-based it is also invariant to a
// constant shift of the logit vector, which a legal reduction reordering can
// produce without changing a single probability.
u64 fpn_step(u64 h, const f32* lg, u32 nv, u32 k) {
    if (nv == 0 || k == 0) return h;
    if (k > 16) k = 16;
    f32 mx = lg[0];
    for (u32 i = 1; i < nv; ++i) {
        if (lg[i] > mx) mx = lg[i];
    }
    f64 s = 0.0;
    for (u32 i = 0; i < nv; ++i) s += std::exp(static_cast<f64>(lg[i] - mx));
    const f64 lse = static_cast<f64>(mx) + std::log(s);
    // The k largest by value; k is tiny next to the vocabulary, so clarity beats
    // the extra pass here.
    u32 ids[16];
    u32 got = 0;
    for (u32 j = 0; j < k; ++j) {
        u32 best = 0;
        bool found = false;
        for (u32 i = 0; i < nv; ++i) {
            bool taken = false;
            for (u32 p = 0; p < got; ++p) {
                if (ids[p] == i) { taken = true; break; }
            }
            if (taken) continue;
            if (!found || lg[i] > lg[best]) { best = i; found = true; }
        }
        if (!found) break;
        ids[got++] = best;
    }
    for (u32 j = 0; j < got; ++j) {
        const long long q = static_cast<long long>(
            std::llround((static_cast<f64>(lg[ids[j]]) - lse) * 1e4));
        h = fnv1a(h, &ids[j], sizeof(u32));
        h = fnv1a(h, &q, sizeof(q));
    }
    return h;
}

}  // namespace

int main(int argc, char** argv) {
    const char* model = nullptr;
    const char* prompt_text = "The quick brown fox jumps over the lazy dog.";
    int threads = 0;  // 0 = model-aware auto
    bool paged = false;
    bool zero_copy = true;
    bool direct_io = false;
    int slots = 0;
    int steps = 24;
    int loops = 1;
    int loop_begin = 0;
    int loop_end = 0;
    moksha::EvictPolicy evict = moksha::EvictPolicy::Lfu;
    bool kv_compressed = false;
    int bake_bits = 0;  // 0 = source formats, 4 = Q4_0 bake, 8 = Q8_0 bake
    int ctx_tokens = 0;
    const char* expert_count = nullptr;  // write "/layer expert count" lines here
    int expert_group = 0;  // prefill tokens per expert read; 0 = engine default
    const char* expert_pin = nullptr;    // <path>[:<N>] best-N-per-layer to keep resident
    int ctx = 0;   // fitted context override; 0 = fit from the model and RAM
    int ram_gb = 0;  // 0 = fit to this machine's free RAM
    bool prefetch = true;  // speculative expert reads ahead of the layer that needs them
    const char* dense_probe_path = nullptr;
    int dense_probe_every = 1;
    // Evict the whole working set every N decoded tokens (0 = never). A token
    // count rather than a timer: the eviction count is then a function of the
    // configuration, so a faster run re-faults the same number of times a slow
    // one does and the fault rate stops measuring elapsed time.
    int trim_every = 0;
    // Prefill is chunked into slices of this many tokens with a flush between
    // them. Without it eviction only ever started at decode, so the load and the
    // whole prompt were resident while the weights faulted in: a 32K fp32 KV
    // ring plus a stray pass over the model is what put the peak 4.4 GiB over
    // the budget, not the decode. The flush also happens once before the first
    // token, so the launched-but-untouched KV ring is not part of the peak.
    int trim_slice = 64;
    int trims_prefill = 0;
    int trims = 0;  // decode-phase flushes

    for (int i = 1; i < argc; ++i) {
        const char* k = argv[i];
        auto val = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        if (std::strcmp(k, "--model") == 0) {
            model = val();
        } else if (std::strcmp(k, "--prompt") == 0) {
            prompt_text = val();
            if (!prompt_text) return 2;
        } else if (std::strcmp(k, "--threads") == 0) {
            const char* v = val();
            if (v) threads = std::atoi(v);
        } else if (std::strcmp(k, "--paged") == 0) {
            paged = true;
        } else if (std::strcmp(k, "--copy") == 0) {
            zero_copy = false;
        } else if (std::strcmp(k, "--no-cache") == 0) {
            // Read expert bytes past the page cache, so the counters describe the
            // drive. Implies paged + copy; the result is unchanged either way.
            direct_io = true;
            paged = true;
            zero_copy = false;
        } else if (std::strcmp(k, "--slots") == 0) {
            const char* v = val();
            if (v) slots = std::atoi(v);
        } else if (std::strcmp(k, "--kvq4") == 0) {
            kv_compressed = true;
        } else if (std::strcmp(k, "--bake") == 0) {
            const char* v = val();
            if (v) bake_bits = std::atoi(v);
            if (bake_bits != 0 && bake_bits != 4 && bake_bits != 8) {
                std::fprintf(stderr, "--bake expects 0 (off), 4 (Q4_0) or 8 (Q8_0)\n");
                return 2;
            }
        } else if (std::strcmp(k, "--ram-gb") == 0) {
            const char* v = val();
            if (v) ram_gb = std::atoi(v);
        } else if (std::strcmp(k, "--no-prefetch") == 0) {
            prefetch = false;
        } else if (std::strcmp(k, "--ctx") == 0) {
            const char* v = val();
            if (v) ctx = std::atoi(v);
        } else if (std::strcmp(k, "--ctx-tokens") == 0) {
            const char* v = val();
            if (v) ctx_tokens = std::atoi(v);
        } else if (std::strcmp(k, "--expert-group") == 0) {
            const char* v = val();
            if (v) expert_group = std::atoi(v);
        } else if (std::strcmp(k, "--expert-count") == 0) {
            expert_count = val();
        } else if (std::strcmp(k, "--expert-pin") == 0) {
            expert_pin = val();
        } else if (std::strcmp(k, "--dense-probe") == 0) {
            dense_probe_path = val();
        } else if (std::strcmp(k, "--dense-probe-every") == 0) {
            const char* v = val();
            if (v) dense_probe_every = std::atoi(v);
        } else if (std::strcmp(k, "--trim-every") == 0) {
            const char* v = val();
            if (v) trim_every = std::atoi(v);
        } else if (std::strcmp(k, "--trim-slice") == 0) {
            const char* v = val();
            if (v) trim_slice = std::atoi(v);
        } else if (std::strcmp(k, "--steps") == 0) {
            const char* v = val();
            if (v) steps = std::atoi(v);
        } else if (std::strcmp(k, "--evict") == 0) {
            const char* v = val();
            if (v && std::strcmp(v, "lfu") == 0) {
                evict = moksha::EvictPolicy::Lfu;
            } else if (v && std::strcmp(v, "next-use") == 0) {
                evict = moksha::EvictPolicy::NextUse;
            } else if (v && std::strcmp(v, "least-stale") == 0) {
                evict = moksha::EvictPolicy::LeastStale;
            } else {
                std::fprintf(stderr, "--evict expects lfu, next-use or least-stale\n");
                return 2;
            }
        } else if (std::strcmp(k, "--loops") == 0) {
            const char* v = val();
            if (v) loops = std::atoi(v);
        } else if (std::strcmp(k, "--loop-begin") == 0) {
            const char* v = val();
            if (v) loop_begin = std::atoi(v);
        } else if (std::strcmp(k, "--loop-end") == 0) {
            const char* v = val();
            if (v) loop_end = std::atoi(v);
        } else {
            std::fprintf(stderr, "unknown argument %s\n", k);
            return 2;
        }
    }
    if (!model) {
        std::fprintf(stderr,
                     "usage: moksha_bench --model M.gguf [--prompt TEXT] [--threads N] [--paged] [--copy] [--slots N]\n"
                     "                    [--evict lfu|next-use|least-stale] [--loops N] [--loop-begin N] "
                     "[--loop-end N]\n"
                     "                    [--steps N] [--trim-every N] [--trim-slice N]\n"
                     "                    [--ctx N] [--ctx-tokens N] [--ram-gb N] [--no-prefetch]\n"
                     "                    [--no-cache]\n"
                     "  --no-cache        read experts with the page cache bypassed (implies\n"
                     "                    --paged --copy) so a run measures the device\n"
                     "                    [--dense-probe CSV] [--dense-probe-every N] [--bake 0|4|8]\n"
                     "  --ctx N           positions to reserve (0 = fit to the model and --ram-gb)\n"
                     "  --ctx-tokens N    repeat the prompt up to N tokens (this is prompt LENGTH,\n"
                     "                    not the context reservation; a 4096-token prompt is\n"
                     "                    ~310 s of prefill at 8 threads on a 21 GB MoE)\n"
                     "  --expert-group N  prefill tokens per expert read (1 = per token, max 64)\n"
                     "  --expert-count P  write per-(layer,expert) selection counts to P\n"
                     "  --expert-pin P    keep the N most-selected experts of every layer\n"
                     "                    resident, from the counts file P[:N] (default 8).\n"
                     "                    Needs a slot ring (--paged or --ram-gb); cache-only,\n"
                     "                    so logits cannot change. MOKSHA_EXPERT_COUNT and\n"
                     "                    MOKSHA_EXPERT_PIN do the same thing from the env.\n");
        return 2;
    }

    const moksha::Topology& topo = moksha::topology_detect();
    char isa[128];
    std::printf("cpu        %s (%u cores: %u P / %u E)\n", topo.model, topo.n_cores, topo.n_perf,
                topo.n_eff);
    std::printf("isa        %s\n", moksha::isa_string(topo.isa, isa, sizeof(isa)));
    std::printf("memory     %.1f GiB total / %.1f GiB available\n",
                static_cast<double>(topo.mem_total) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(topo.mem_available) / (1024.0 * 1024.0 * 1024.0));

    moksha::EngineOpts o;
    o.n_threads = static_cast<u32>(threads > 0 ? threads : 0);
    o.paged = paged;
    o.zero_copy = zero_copy;
    o.direct_io = direct_io;
    o.slots = static_cast<u32>(slots > 0 ? slots : 0);
    o.evict = evict;
    o.loops = static_cast<u32>(loops > 0 ? loops : 1);
    o.loop_begin = static_cast<u32>(loop_begin > 0 ? loop_begin : 0);
    o.loop_end = static_cast<u32>(loop_end > 0 ? loop_end : 0);
    o.kv_compressed = kv_compressed;
    o.bake_bits = static_cast<moksha::u32>(bake_bits > 0 ? bake_bits : 0);
    o.n_ctx = static_cast<moksha::u32>(ctx > 0 ? ctx : 0);
    o.ram_gb = static_cast<moksha::u32>(ram_gb > 0 ? ram_gb : 0);
    o.prefetch = prefetch;
    o.dense_probe_path = dense_probe_path;
    o.dense_probe_every = static_cast<u32>(dense_probe_every > 0 ? dense_probe_every : 1);

    if (dense_probe_path) {
        std::fprintf(stderr,
                     "dense probe: writing per-layer FFN-down CSV to %s (masked GEMVs add major overhead; do not use this run for throughput)\n",
                     dense_probe_path);
    }
    moksha::Engine e;
    // Both are load-time and cache-only: they decide which experts sit in the
    // ring, never what a forward pass computes, so the logits cannot move.
    if (expert_count) e.set_expert_count_path(expert_count);
    if (expert_pin) e.set_expert_pin(expert_pin);
    if (expert_group > 0) e.set_prefill_expert_group(static_cast<u32>(expert_group));
    char err[512];
    err[0] = 0;
    const auto load_t0 = std::chrono::steady_clock::now();
    if (!e.load(model, o, err, sizeof(err))) {
        // One line, because a bare refusal hides that a run was attempted and
        // with what. It carries the flags, how long the attempt took, the store
        // counters (all zero, since no expert was ever asked for) and the reason.
        const double sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
        const moksha::StoreStats& st = e.store().stats();
        // The counters a completed run would have printed. Every one is zero here:
        // the run stopped before it asked for a single expert.
        std::printf("experts    loads %llu | %.1f MiB | prefetched %llu | hits %llu | misses %llu | "
                    "evictions %llu\n",
                    (unsigned long long)st.loads.load(),
                    static_cast<double>(st.bytes_read.load()) / (1024.0 * 1024.0),
                    (unsigned long long)st.prefetched.load(), (unsigned long long)st.hits.load(),
                    (unsigned long long)st.misses.load(),
                    (unsigned long long)st.evictions.load());
        // One line for the stop: what was attempted, with what, how long it took
        // and why it ended, so a refusal cannot be mistaken for no attempt.
        std::printf("stopped    %s | attempted %s | mode %s%s%s | slots %d | steps %d | "
                    "threads %d | after %.2f s\n",
                    err[0] ? err : "load failed without a reason", model,
                    paged ? "paged" : "resident", zero_copy ? "+map" : "+copy",
                    direct_io ? "+no-cache" : "", slots, steps, threads, sec);
        return 1;
    }
    const moksha::ModelConfig& c = e.config();
    std::printf("model      %s | %uL | embd %u | %u experts top-%u | %s | prefetch %s\n", c.arch,
                c.n_layer, c.n_embd, c.n_expert, c.n_expert_used,
                e.store().paged() ? "paged" : "resident", prefetch ? "on" : "off");
    {
        const moksha::EngineStats& s = e.stats();
        const double g = 1024.0 * 1024.0 * 1024.0;
        const double ring = static_cast<double>(s.slots) * static_cast<double>(s.slot_bytes);
        const double arena = static_cast<double>(s.arena_bytes);
        std::printf("budget     %.2f GiB = dense %.2f + kv %.2f + ring %.2f + scratch %.2f | %u slots\n",
                    static_cast<double>(s.budget_bytes) / g, static_cast<double>(s.dense_bytes) / g,
                    static_cast<double>(s.kv_bytes) / g, ring / g,
                    (arena > ring ? arena - ring : 0.0) / g, s.slots);
    }
    std::printf("kernels    %s\n", e.kernel_table().isa);
    if (e.bake().active())
        std::printf("bake       all experts -> %s | %.2f GiB resident | %.2fs at load\n",
                    moksha::type_name(e.bake().type()),
                    static_cast<double>(e.bake().bytes()) / (1024.0 * 1024.0 * 1024.0),
                    e.bake().seconds());

    const char* prompt = prompt_text;
    std::vector<moksha::u32> ids(std::strlen(prompt) + 16);
    const moksha::u32 n0 = e.tokenizer().encode(prompt, ids.data(), static_cast<moksha::u32>(ids.size()));
    // Long-context probe: repeat the prompt ids up to --ctx-tokens (bounded by
    // the fitted context) so prefill throughput and KV bytes at 2K/4K/8K are
    // measurable. This is how KV-compression (T1) and context claims are checked.
    std::vector<moksha::u32> prompt_ids(ids.begin(), ids.begin() + n0);
    if (ctx_tokens > 0 && static_cast<u32>(ctx_tokens) > n0) {
        const u32 target = std::min<u32>(ctx_tokens, e.n_ctx());
        prompt_ids.reserve(target);
        while (prompt_ids.size() < target) {
            for (moksha::u32 t : std::vector<moksha::u32>(ids.begin(), ids.begin() + n0)) {
                if (prompt_ids.size() >= target) break;
                prompt_ids.push_back(t);
            }
        }
    }
    const u32 n = static_cast<moksha::u32>(prompt_ids.size());
    // Drop every page this process holds, so the next tokens fault their weights
    // back in. Returns false where the platform has no equivalent, which counts
    // as no flush applied: the eviction cadence gate must not be satisfied by a
    // flush that did not happen.
    auto flush = [&]() -> bool {
#if defined(_WIN32)
        return EmptyWorkingSet(GetCurrentProcess()) != 0;
#else
        return false;
#endif
    };
    const f64 t0 = moksha::now_s();
    if (trim_every > 0) {
        // Before the first token, not only between slices: the KV ring is
        // allocated and zeroed at load, so with a 32K context it is already the
        // largest resident object in the process before prefill starts.
        if (flush()) ++trims_prefill;
    }
    const u32 slice = trim_every > 0 && trim_slice > 0 ? static_cast<u32>(trim_slice) : n;
    for (u32 done = 0; done < n;) {
        const u32 take = std::min<u32>(slice, n - done);
        if (!e.prefill(prompt_ids.data() + done, take, err, sizeof(err))) {
            std::fprintf(stderr, "prefill failed: %s\n", err);
            return 1;
        }
        done += take;
        // Between slices only; the last slice stays resident and decode's own
        // cadence flushes it. A prompt of n tokens therefore applies
        // 1 + floor((n-1)/slice) prefill flushes = ceil(n/slice).
        if (trim_every > 0 && done < n) {
            if (flush()) ++trims_prefill;
        }
    }
    const f64 prefill_s = moksha::now_s() - t0;

    u64 fp = 1469598103934665603ull;
    u64 fpn = 1469598103934665603ull;
    // Prefill-only snapshots, kept apart from the running hashes so a divergence
    // can be attributed to the prompt pass or to a later step.
    const u64 fp_pre = fnv1a(1469598103934665603ull, e.logits(), sizeof(f32) * e.vocab());
    const u64 fpn_pre = fpn_step(1469598103934665603ull, e.logits(), e.vocab(), 8);
    fp = fnv1a(fp, e.logits(), sizeof(f32) * e.vocab());
    fpn = fpn_step(fpn, e.logits(), e.vocab(), 8);
    const f64 t1 = moksha::now_s();
    int decoded = 0;
    std::vector<moksha::u32> picked;
    for (int i = 0; i < steps; ++i) {
        if (e.position() >= e.n_ctx()) break;
        const moksha::u32 next = argmax(e.logits(), e.vocab());
        if (e.tokenizer().is_eog(next)) break;
        picked.push_back(next);
        if (!e.eval(next, e.position())) break;
        fp = fnv1a(fp, e.logits(), sizeof(f32) * e.vocab());
        fpn = fpn_step(fpn, e.logits(), e.vocab(), 8);
        ++decoded;
        if (trim_every > 0 && decoded % trim_every == 0) {
            if (flush()) ++trims;
        }
    }
    const f64 decode_s = moksha::now_s() - t1;
    const moksha::StoreStats& st = e.store().stats();

    std::printf("prefill    %u tokens in %.3f s (%.2f tok/s)\n", n, prefill_s,
                n / (prefill_s > 0 ? prefill_s : 1.0));
    std::printf("decode     %d tokens in %.3f s (%.2f tok/s, %.1f ms/token)\n", decoded, decode_s,
                decoded / (decode_s > 0 ? decode_s : 1.0),
                1000.0 * decode_s / (decoded > 0 ? decoded : 1));
    if (trim_every > 0) {
        // Both phases named: a decode that stopped early silently applied fewer
        // flushes, and a rate measured over those tokens is not the same number
        // as one measured with the full cadence. The slice is printed so the
        // prefill count can be predicted from the prompt length.
        std::printf("evict      trims=%d every=%d slice=%d prefill=%d decode=%d tokens\n",
                    trims + trims_prefill, trim_every, trim_slice, trims_prefill, trims);
    }
    std::printf("experts    loads %llu | %.1f MiB | prefetched %llu | hits %llu | misses %llu | "
                "evictions %llu | protected %llu\n",
                (unsigned long long)st.loads.load(),
                static_cast<double>(st.bytes_read.load()) / (1024.0 * 1024.0),
                (unsigned long long)st.prefetched.load(),
                (unsigned long long)st.hits.load(), (unsigned long long)st.misses.load(),
                (unsigned long long)st.evictions.load(),
                (unsigned long long)st.protected_evictions.load());
    std::printf("geometry   loops %u (span %u..%u) | kv slots %u | ctx %u\n",
                e.loops(), e.loop_begin(), e.loop_end(), e.kv_slots(), e.n_ctx());
    const moksha::EngineStats& es = e.stats();
    const double reuse = es.reuse_slots ? 100.0 * static_cast<double>(es.reuse_hits) /
                                              static_cast<double>(es.reuse_slots)
                                        : 0.0;
    const double look = es.lookahead_slots ? 100.0 * static_cast<double>(es.lookahead_hits) /
                                                 static_cast<double>(es.lookahead_slots)
                                           : 0.0;
    std::printf("hint       cross-token reuse %.1f%% (%llu/%llu) | cross-layer lookahead "
                "%.1f%% (%llu/%llu)\n",
                reuse, (unsigned long long)es.reuse_hits, (unsigned long long)es.reuse_slots,
                look, (unsigned long long)es.lookahead_hits,
                (unsigned long long)es.lookahead_slots);
    const double peak_rss_mb =
        static_cast<double>(moksha::pal::peak_rss_bytes()) / (1024.0 * 1024.0);
    // End-of-run resident set: what is still held after the last token, not
    // the high-water mark. A paged store hands pages back, so this is the
    // only number that can show what paging bought on a given model.
    const double rss_mb = static_cast<double>(moksha::pal::rss_bytes()) /
                           (1024.0 * 1024.0);
    std::printf("memory     arena %.1f MiB | kv %.1f MiB | rss %.1f MiB | peak rss %.1f MiB "
                "(process)\n",
                static_cast<double>(e.stats().arena_bytes) / (1024.0 * 1024.0),
                static_cast<double>(e.stats().kv_bytes) / (1024.0 * 1024.0), rss_mb,
                peak_rss_mb);
    // Output fingerprint: the emitted token ids only. This is the one that
    // answers "did the answer change" -- it cannot move unless a token did.
    u64 fpo = 1469598103934665603ull;
    for (moksha::u32 t : picked) fpo = fnv1a(fpo, &t, sizeof(t));

    // Same shape as before, plus the two extra fields, so existing greps for
    // "fingerprint" keep working.
    std::printf("fingerprint %016llx | fp_pre %016llx | fpnum %016llx | fpnum_pre %016llx"
                " | fpout %016llx | tokens",
                (unsigned long long)fp, (unsigned long long)fp_pre, (unsigned long long)fpn,
                (unsigned long long)fpn_pre, (unsigned long long)fpo);
    for (moksha::u32 t : picked) std::printf(" %u", t);
    std::printf("\n");
    std::printf(
        "{\"kind\":\"m0\",\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,\"arena_mb\":%.1f,"
        "\"kv_mb\":%.1f,\"loads\":%llu,\"bytes\":%llu,\"fp\":\"%016llx\",\"fpn\":\"%016llx\","
        "\"fp_pre\":\"%016llx\",\"fpn_pre\":\"%016llx\",\"fpout\":\"%016llx\",\"misses\":%llu,"
        "\"evictions\":%llu,\"rss_mb\":%.1f,\"peak_rss_mb\":%.1f}\n",
        n / (prefill_s > 0 ? prefill_s : 1.0), decoded / (decode_s > 0 ? decode_s : 1.0),
        static_cast<double>(e.stats().arena_bytes) / (1024.0 * 1024.0),
        static_cast<double>(e.stats().kv_bytes) / (1024.0 * 1024.0),
        (unsigned long long)st.loads.load(), (unsigned long long)st.bytes_read.load(),
        (unsigned long long)fp, (unsigned long long)fpn,
        (unsigned long long)fp_pre, (unsigned long long)fpn_pre, (unsigned long long)fpo,
        (unsigned long long)st.misses.load(),
        (unsigned long long)st.evictions.load(), rss_mb, peak_rss_mb);
    return 0;
}
