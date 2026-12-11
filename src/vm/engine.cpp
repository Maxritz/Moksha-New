// MOKSHA — engine implementation: tensor binding + decoder forward pass.
#include "vm/engine.h"

#include <algorithm>
#include <array>
#include <functional>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/telemetry.h"
#include "core/topology.h"
#include "pal/pal.h"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace moksha {
namespace {

u64 align64(u64 v) { return (v + 63) / 64 * 64; }

// Env-gated expert-path profiler (MOKSHA_PROFILE=1). The destructor prints at
// exit; the timers are only armed when the env var is set.
struct Prof {
    f64 router = 0, acquire = 0, gemv = 0, act = 0, acc = 0;
    f64 b_gemm = 0, b_attn = 0, b_tok = 0;  // batch-path split (forward_batch)
    f64 b_norm = 0, b_wo = 0, b_head = 0, pre_wall = 0;  // rest of the prefill wall
    f64 dec_gemv = 0;                        // decode-path gemv total
    u64 calls = 0;
    ~Prof() {
        if (std::getenv("MOKSHA_PROFILE"))
            std::fprintf(stderr,
                         "PROFILE experts=%llu router=%.3fs acquire=%.3fs gemv=%.3fs "
                         "act=%.3fs acc=%.3fs | batch gemm=%.3fs attn=%.3fs tok=%.3fs | "
                         "decode gemv=%.3fs\n",
                         static_cast<unsigned long long>(calls), router, acquire, gemv, act,
                         acc, b_gemm, b_attn, b_tok, dec_gemv);
        if (std::getenv("MOKSHA_PROFILE"))
        std::fprintf(stderr,
                     "STAGE wall=%.3fs gemm=%.3fs tok=%.3fs attn=%.3fs norm=%.3fs "
                     "wo=%.3fs head=%.3fs other=%.3fs\n",
                     pre_wall, b_gemm, b_tok, b_attn, b_norm, b_wo, b_head,
                     pre_wall - (b_gemm + b_tok + b_attn + b_norm + b_wo + b_head));
    }
};
static Prof g_prof;
static inline bool prof_on() {
    static const bool v = std::getenv("MOKSHA_PROFILE") != nullptr;
    return v;
}

// Deep, opt-in Qwen3.5 function trace. Accumulate by layer and phase instead of
// emitting per-token log lines, so the trace itself does not flood stderr or
// distort the measured hot path. MOKSHA_TRACE=1 enables it.
struct TraceLayer {
    f64 linear_aux = 0, linear_proj = 0, linear_conv = 0, linear_state = 0, linear_out = 0;
    f64 full_qg = 0, full_kv = 0, full_rope_store = 0, full_attn = 0, full_gate = 0, full_wo = 0;
    f64 norm = 0, rotation = 0, residual = 0;
    f64 ffn_gateup = 0, ffn_act = 0, ffn_down = 0;
    u32 linear_calls = 0, full_calls = 0, ffn_calls = 0;
};
struct TraceMatmul {
    f64 ptq1_gemv_s = 0, other_gemv_s = 0, ptq1_gemm_s = 0, other_gemm_s = 0;
    u64 ptq1_gemv_calls = 0, other_gemv_calls = 0, ptq1_gemm_calls = 0, other_gemm_calls = 0;
    u64 ptq1_gemv_bytes = 0, other_gemv_bytes = 0, ptq1_gemm_bytes = 0, other_gemm_bytes = 0;
    u64 ptq1_gemm_token_bytes = 0;
    u64 ptq1_gemv_products = 0, other_gemv_products = 0;
    u64 ptq1_gemm_products = 0, other_gemm_products = 0;
    // Expert path: gemv_gate_up/gemv_down call the kernel directly, so without
    // these the trace reports attention bytes only and the expert stream -- the
    // larger half of a MoE token -- is invisible.
    f64 moe_s = 0;
    u64 moe_calls = 0, moe_bytes = 0, moe_products = 0;
    // Synchronisation trap (RUN-011): per-task busy seconds summed over workers,
    // and the dispatch walls they were measured against. busy/(wall*threads) is
    // the utilisation printed on the MoE row.
    f64 moe_busy_s = 0, moe_wall_s = 0;
    u32 moe_threads = 1;
};
struct TraceStage {
    std::array<TraceLayer, 256> layer{};
    TraceMatmul matmul{};
    f64 embedding = 0, final_norm = 0, output_head = 0, wall_s = 0;
    u64 embedded_tokens = 0, output_calls = 0;
};
struct DeepTrace {
    static constexpr u32 kLayers = 256;
    TraceStage prefill{}, decode{};
    static void print_stage(const char* name, const TraceStage& stage) {
        const TraceMatmul& m = stage.matmul;
        auto rate = [](u64 n, f64 sec) { return sec > 0 ? n / sec / 1.0e9 : 0.0; };
        std::fprintf(stderr,
                     "TRACE CPU stage=%s wall=%.4fs tokens=%llu embed=%.4fs "
                     "final_norm=%.4fs output_head=%.4fs (%llu calls)\n",
                     name, stage.wall_s, static_cast<unsigned long long>(stage.embedded_tokens),
                     stage.embedding, stage.final_norm, stage.output_head,
                     static_cast<unsigned long long>(stage.output_calls));

        struct Component { const char* name; u64 instances; f64 sec; };
        std::array<Component, 14> components{};
        f64 linear_proj_s = 0, linear_conv_s = 0, linear_state_s = 0, linear_out_s = 0;
        f64 full_proj_s = 0, full_body_s = 0;
        f64 ffn_gateup_s = 0, ffn_down_s = 0, ffn_act_s = 0, housekeeping_s = 0;
        u64 linear_calls = 0, full_calls = 0, ffn_calls = 0, layer_tokens = 0;
        for (u32 l = 0; l < kLayers; ++l) {
            const TraceLayer& t = stage.layer[l];
            linear_proj_s += t.linear_aux + t.linear_proj;
            linear_conv_s += t.linear_conv;
            linear_state_s += t.linear_state;
            linear_out_s += t.linear_out;
            full_proj_s += t.full_qg + t.full_kv + t.full_wo;
            full_body_s += t.full_rope_store + t.full_attn + t.full_gate;
            ffn_gateup_s += t.ffn_gateup;
            ffn_down_s += t.ffn_down;
            ffn_act_s += t.ffn_act;
            housekeeping_s += t.norm + t.rotation + t.residual;
            linear_calls += t.linear_calls;
            full_calls += t.full_calls;
            ffn_calls += t.ffn_calls;
            layer_tokens += t.linear_calls + t.full_calls + t.ffn_calls;
        }
        const f64 accounted = stage.embedding + stage.final_norm + stage.output_head +
                              linear_proj_s + linear_conv_s + linear_state_s + linear_out_s +
                              full_proj_s +
                              full_body_s + ffn_gateup_s + ffn_down_s + ffn_act_s + housekeeping_s;
        components = {{{"ffn-gate-up", ffn_calls, ffn_gateup_s},
                       {"ffn-down", ffn_calls, ffn_down_s},
                       {"ffn-activation", ffn_calls, ffn_act_s},
                       {"linear-projections", linear_calls, linear_proj_s},
                       {"linear-conv", linear_calls, linear_conv_s},
                       {"linear-state", linear_calls, linear_state_s},
                       {"linear-output", linear_calls, linear_out_s},
                       {"full-attn-projections", full_calls, full_proj_s},
                       {"full-attn-body", full_calls, full_body_s},
                       {"norm/rotation/residual", layer_tokens, housekeeping_s},
                       {"output-head", stage.output_calls, stage.output_head},
                       {"embedding", stage.embedded_tokens, stage.embedding},
                       {"final-norm", stage.output_calls ? 1u : 0u, stage.final_norm},
                       {"unclassified", 0, stage.wall_s - accounted}}};
        std::sort(components.begin(), components.end(),
                  [](const Component& a, const Component& b) { return a.sec > b.sec; });
        std::fprintf(stderr, "TRACE stage=%s component instances %%wall host_ms avg_us\n", name);
        for (const Component& c : components) {
            const f64 pct = stage.wall_s > 0 ? 100.0 * c.sec / stage.wall_s : 0.0;
            const f64 avg_us = c.instances ? c.sec * 1.0e6 / c.instances : 0.0;
            std::fprintf(stderr, "TRACE   %-23s %6llu %6.1f%% %9.2f %9.2f\n", c.name,
                         static_cast<unsigned long long>(c.instances), pct, c.sec * 1000.0, avg_us);
        }

        auto print_kernel = [&](const char* label, u64 calls, u64 weight_bytes, u64 products,
                                f64 sec, const char* extra = "") {
            if (!calls) return;
            std::fprintf(stderr,
                         "TRACE stage=%s kernel=%-10s calls=%llu weights=%.1fMiB "
                         "weight-token-dots=%.3fG host_ms=%.2f avg_us=%.2f equiv_Gdot/s=%.2f%s\n",
                         name, label, static_cast<unsigned long long>(calls),
                         weight_bytes / 1048576.0, products / 1.0e9, sec * 1000.0,
                         sec * 1.0e6 / calls, rate(products, sec), extra);
        };
        print_kernel("PTQ1 GEMV", m.ptq1_gemv_calls, m.ptq1_gemv_bytes,
                     m.ptq1_gemv_products, m.ptq1_gemv_s);
        print_kernel("other GEMV", m.other_gemv_calls, m.other_gemv_bytes,
                     m.other_gemv_products, m.other_gemv_s);
        print_kernel("PTQ1 GEMM", m.ptq1_gemm_calls, m.ptq1_gemm_bytes,
                     m.ptq1_gemm_products, m.ptq1_gemm_s);
        print_kernel("other GEMM", m.other_gemm_calls, m.other_gemm_bytes,
                     m.other_gemm_products, m.other_gemm_s);
        // The trap's reading, on the row it belongs to. moe_util is task time over
        // the dispatch walls of this stage, so it is comparable across thread
        // counts; moe_par is the same number as an effective thread count.
        char moe_util[192] = "";
        if (m.moe_wall_s > 0.0 && m.moe_threads > 0) {
            const f64 util = 100.0 * m.moe_busy_s / (m.moe_wall_s * m.moe_threads);
            std::snprintf(moe_util, sizeof(moe_util),
                          " moe_util=%.1f%% moe_par=%.2f moe_busy_ms=%.2f moe_wall_ms=%.2f "
                          "moe_threads=%u",
                          util, util * m.moe_threads / 100.0, m.moe_busy_s * 1000.0,
                          m.moe_wall_s * 1000.0, m.moe_threads);
        }
        print_kernel("MoE GEMV", m.moe_calls, m.moe_bytes, m.moe_products, m.moe_s, moe_util);
        for (u32 l = 0; l < kLayers; ++l) {
            const TraceLayer& t = stage.layer[l];
            if (!t.linear_calls && !t.full_calls && !t.ffn_calls) continue;
            std::fprintf(stderr,
                         "TRACE stage=%s layer=%u linear[%u] aux=%.4f proj=%.4f conv=%.4f "
                         "state=%.4f out=%.4f | full[%u] qg=%.4f kv=%.4f rope/store=%.4f "
                         "attn=%.4f gate=%.4f wo=%.4f | norm=%.4f rotation=%.4f "
                         "residual=%.4f | ffn[%u] gateup=%.4f act=%.4f down=%.4f s\n",
                         name, l, t.linear_calls, t.linear_aux, t.linear_proj, t.linear_conv,
                         t.linear_state, t.linear_out, t.full_calls, t.full_qg, t.full_kv,
                         t.full_rope_store, t.full_attn, t.full_gate, t.full_wo,
                         t.norm, t.rotation, t.residual, t.ffn_calls, t.ffn_gateup,
                         t.ffn_act, t.ffn_down);
        }
    }
    ~DeepTrace() {
        if (!std::getenv("MOKSHA_TRACE")) return;
        print_stage("prefill", prefill);
        print_stage("decode", decode);
    }
};
static DeepTrace g_trace;
static inline TraceStage& trace_stage(bool prefilling) {
    return prefilling ? g_trace.prefill : g_trace.decode;
}
static inline bool trace_on() {
    static const bool v = std::getenv("MOKSHA_TRACE") != nullptr;
    return v;
}

// ARD Phase 1 (MOKSHA_ARD=1): exact-zero density of the dense FFN down-input
// (`act_`). This is Gate A1 (useful zero density) measured BEFORE any selective
// execution — the spec's Gate 3 requires physical omission, and row-major W_down
// still streams every block, so this only tells us whether the opportunity
// exists at all (it can only pay on the compute-bound small model).
struct ArdProf {
    u64 down_elems = 0, down_zeros = 0;
    u64 gate_elems = 0, gate_zeros = 0;
    u64 ffn_calls = 0;
    ~ArdProf() {
        if (std::getenv("MOKSHA_ARD"))
            std::fprintf(stderr,
                         "ARD ffn_calls=%llu down zeros=%llu/%llu (%.2f%%) | "
                         "gate zeros=%llu/%llu (%.2f%%)\n",
                         static_cast<unsigned long long>(ffn_calls),
                         static_cast<unsigned long long>(down_zeros),
                         static_cast<unsigned long long>(down_elems),
                         down_elems ? 100.0 * down_zeros / down_elems : 0.0,
                         static_cast<unsigned long long>(gate_zeros),
                         static_cast<unsigned long long>(gate_elems),
                         gate_elems ? 100.0 * gate_zeros / gate_elems : 0.0);
    }
};
static ArdProf g_ard;
static inline bool ard_on() {
    static const bool v = std::getenv("MOKSHA_ARD") != nullptr;
    return v;
}

// Minimal reader for the Kraken expert-popularity sidecar
// (`<model>.krakenexperts.json`): per layer, the experts in descending mass.
static void parse_sidecar(const char* path, u32 n_layer, u32 n_hot, u32* out) {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return;
    std::fseek(fp, 0, SEEK_END);
    const long sz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (sz <= 0) {
        std::fclose(fp);
        return;
    }
    std::vector<char> buf(static_cast<size_t>(sz) + 1);
    const size_t got = std::fread(buf.data(), 1, static_cast<size_t>(sz), fp);
    std::fclose(fp);
    buf[got] = 0;
    const char* p = buf.data();
    u32 cur = 0, j = 0;
    char* end = nullptr;
    while (*p) {
        if (p[0] == '"' && p[1] == 'l' && !std::strncmp(p, "\"layer\"", 7)) {
            p += 7;
            while (*p && *p != ':') ++p;
            if (*p == ':') ++p;
            cur = static_cast<u32>(std::strtoul(p, &end, 10));
            p = end;
            j = 0;
        } else if (p[0] == '"' && p[1] == 'e' && p[2] == '"' && p[3] == ':') {
            p += 4;
            const u32 e = static_cast<u32>(std::strtoul(p, &end, 10));
            p = end;
            if (cur < n_layer && j < n_hot) out[static_cast<u64>(cur) * n_hot + j++] = e;
        } else {
            ++p;
        }
    }
}

struct GemvJob {
    TensorType t = TensorType::Unknown;
    const u8* w = nullptr;
    const f32* x = nullptr;
    f32* y = nullptr;
    u32 rows = 0;
    u32 cols = 0;
    u32 chunk = 1;
    u64 row_bytes = 0;
    // Pre-quantized activation (integer-dot path): set when the caller has
    // already quantized x once, so tasks must not re-quantize it.
    const block_q8_0* xq = nullptr;
    const i32* xsums = nullptr;
};

void gemv_task(void* raw, u32 idx, u32) {
    GemvJob* j = static_cast<GemvJob*>(raw);
    const u32 r0 = idx * j->chunk;
    if (r0 >= j->rows) return;
    const u32 nr = std::min(j->chunk, j->rows - r0);
    const u8* wc = j->w + static_cast<u64>(r0) * j->row_bytes;
    if (j->xq) {
        kern::box::gemv_q(j->t, wc, j->xq, j->xsums, j->y + r0, nr, j->cols);
        return;
    }
    kern::matvec(j->t, wc, j->x, j->y + r0, nr, j->cols);
}

// SITU split across the pool. The body is the exact scalar formula, so every
// element lands on the same bits as the single-threaded loop; only the ownership
// of ranges changes.
struct SituJob {
    f32* out = nullptr;
    const f32* g = nullptr;
    const f32* u = nullptr;
    u32 n = 0, chunk = 1;
    f32 scale = 1.0f, gate_beta = 4.0f, up_beta = 25.0f;
};
void situ_task(void* raw, u32 idx, u32) {
    SituJob* j = static_cast<SituJob*>(raw);
    const u32 s = idx * j->chunk;
    if (s >= j->n) return;
    const u32 e = j->chunk >= j->n - s ? j->n : s + j->chunk;
    kern::situ(j->out + s, j->g + s, j->u + s, e - s, j->scale, j->gate_beta, j->up_beta);
}

// Parallel-for over nt tokens: spreads the per-token work (rope/norm/swiglu)
// across the pool so the token GROUP scales with cores, not just the GEMM rows.
void parallel_tokens_impl(const std::function<void(u32)>& fn, u32 nt, ThreadPool& pool) {
    if (pool.size() <= 1 || nt < 4) { for (u32 t = 0; t < nt; ++t) fn(t); return; }
    auto thunk = [](void* c, u32 idx, u32) {
        (*static_cast<const std::function<void(u32)>*>(c))(idx);
    };
    pool.run(thunk, const_cast<std::function<void(u32)>*>(&fn), nt);  // &fn valid: run blocks
}

struct GemmJob {
    const u8* w = nullptr;
    const f32* x = nullptr;
    f32* y = nullptr;
    u32 rows = 0, cols = 0, nt = 0, chunk = 1;
    u64 row_bytes = 0;
    TensorType t = TensorType::Q8_0;

    const kern::avx2::Int8Side* side = nullptr;  // [block][token] int8 side
};
// Every tensor type the batch branch admits must have a worker case below. The
// batch list is gated on this table, so a type can never reach the Q8_0 reader
// and be read as another block type.
// The legacy 4/5-bit blocks share the int8 batched kernel and the single
// activation quantise that feeds it.
bool int8_family(TensorType t) {
    return t == TensorType::Q4_0 || t == TensorType::Q4_1 || t == TensorType::Q5_0 ||
           t == TensorType::Q5_1;
}

bool batch_has_worker(TensorType t) {
    switch (t) {
        // Only types with a proven batched-vs-GEMV run. PTQ1_0 and Q1_0 have
        // worker cases but no file in the set exercises them, so they stay on
        // the per-token path until one does.
        case TensorType::Q8_0:
        case TensorType::Q4_K:
        case TensorType::Q4_0:
        case TensorType::Q4_1:
        case TensorType::Q5_0:
        case TensorType::Q5_1:
            return true;
        default:
            return false;
    }
}


// Multi-token GEMM for every remaining quant type: each weight row is
// dequantized ONCE and dotted against all nt activation rows. Streaming W is
// what a GEMV costs, so nt tokens here cost ~1 + nt/rows of one GEMV instead of
// nt of them (the drafter's 7-slot LM head was 7 sequential full passes).
struct GemmMultiJob {
    const u8* w = nullptr;
    const f32* x = nullptr;  // [nt][cols]
    f32* y = nullptr;        // [nt][rows]
    u32 rows = 0, cols = 0, nt = 0, chunk = 1;
    u64 row_bytes = 0;
    TensorType t = TensorType::Q8_0;
};
void gemm_multi_task(void* raw, u32 idx, u32) {
    GemmMultiJob* j = static_cast<GemmMultiJob*>(raw);
    const u32 r0 = idx * j->chunk;
    if (r0 >= j->rows) return;
    const u32 nr = std::min(j->chunk, j->rows - r0);
    static thread_local std::vector<f32> row;
    if (row.size() < j->cols) row.resize(j->cols);
    for (u32 r = 0; r < nr; ++r) {
        const u8* wrow = j->w + static_cast<u64>(r0 + r) * j->row_bytes;
        kern::dequant_row(j->t, wrow, row.data(), j->cols);
        for (u32 i = 0; i < j->nt; ++i) {
            j->y[static_cast<u64>(i) * j->rows + r0 + r] =
                kern::dot_f32(row.data(), j->x + static_cast<u64>(i) * j->cols, j->cols);
        }
    }
}
void gemm_task(void* raw, u32 idx, u32) {
    GemmJob* j = static_cast<GemmJob*>(raw);
    const u32 r0 = idx * j->chunk;
    if (r0 >= j->rows) return;
    const u32 nr = std::min(j->chunk, j->rows - r0);
    if (j->t == TensorType::PTQ1_0) {
        const auto& kt = kern::table();
        auto fn = kt.ptq1_gemm_tile4 ? kern::avx2::gemm_ptq1_0_avx512_t4
                  : kt.ptq1_avx512 ? kern::avx2::gemm_ptq1_0_avx512
                                   : kern::avx2::gemm_ptq1_0;
        fn(j->w + static_cast<u64>(r0) * j->row_bytes, j->x,
           j->y, nr, j->cols, j->nt, r0, j->rows);
    }
    else if (j->t == TensorType::Q4_K)
        kern::box::matmul_q4_K_batch_rows(j->w + static_cast<u64>(r0) * j->row_bytes, j->x, j->y,
                                          r0, nr, j->cols, j->nt, j->rows);
    else if (j->t == TensorType::Q1_0)
        kern::avx2::gemm_q1_0(j->w + static_cast<u64>(r0) * j->row_bytes, j->x, j->y,
                              nr, j->cols, j->nt, r0, j->rows);
    else if (j->t == TensorType::Q4_0)
        kern::avx2::gemm_q4_0(j->w + static_cast<u64>(r0) * j->row_bytes, j->x, j->y,
                              nr, j->cols, j->nt, r0, j->rows, j->side);
    else if (j->t == TensorType::Q4_1)
        kern::avx2::gemm_q4_1(j->w + static_cast<u64>(r0) * j->row_bytes, j->x, j->y,
                              nr, j->cols, j->nt, r0, j->rows, j->side);
    else if (j->t == TensorType::Q5_0)
        kern::avx2::gemm_q5_0(j->w + static_cast<u64>(r0) * j->row_bytes, j->x, j->y,
                              nr, j->cols, j->nt, r0, j->rows, j->side);
    else if (j->t == TensorType::Q5_1)
        kern::avx2::gemm_q5_1(j->w + static_cast<u64>(r0) * j->row_bytes, j->x, j->y,
                              nr, j->cols, j->nt, r0, j->rows, j->side);
    else if (j->t == TensorType::Q8_0) {
        static const bool q8_old = std::getenv("MOKSHA_NO_Q8_GEMM") != nullptr;
        if (q8_old)
            kern::box::matmul_q8_0_batch_rows(j->w + static_cast<u64>(r0) * j->row_bytes, j->x,
                                              j->y, r0, nr, j->cols, j->nt, j->rows);
        else
            kern::avx2::gemm_q8_0(j->w + static_cast<u64>(r0) * j->row_bytes, j->x, j->y,
                                  nr, j->cols, j->nt, r0, j->rows, j->side);
    }
    else {
        std::fprintf(stderr, "gemm_task: no batched worker for tensor type %d", static_cast<int>(j->t));
        std::fputc(10, stderr);
        std::abort();
    }
}

// Fused expert GEMV: task idx maps to expert e = idx % k, chunk c = idx / k, so
// consecutive tasks are different experts (all k experts' misses overlap) while
// each task is still one contiguous matvec over its expert's rows.
struct GateUpJob {
    TensorType tg = TensorType::Unknown;
    TensorType tu = TensorType::Unknown;
    const u8* const* wg = nullptr;
    const u8* const* wu = nullptr;
    const f32* x = nullptr;
    f32* const* gu = nullptr;
    f32* const* uu = nullptr;
    u32 k = 0;
    u32 rows = 0;
    u32 cols = 0;
    u32 chunk = 1;
    u64 rb = 0;
    const block_q8_0* xq = nullptr;  // shared pre-quantized x (or nullptr)
    const i32* xsums = nullptr;
};

void gate_up_task(void* raw, u32 idx, u32) {
    GateUpJob* j = static_cast<GateUpJob*>(raw);
    const u32 e = idx % j->k;
    const u32 r0 = (idx / j->k) * j->chunk;
    if (r0 >= j->rows) return;
    const u32 nr = std::min(j->chunk, j->rows - r0);
    if (j->xq) {
        kern::box::gemv_q(j->tg, j->wg[e] + static_cast<u64>(r0) * j->rb, j->xq, j->xsums,
                          j->gu[e] + r0, nr, j->cols);
        kern::box::gemv_q(j->tu, j->wu[e] + static_cast<u64>(r0) * j->rb, j->xq, j->xsums,
                          j->uu[e] + r0, nr, j->cols);
        return;
    }
    kern::matvec(j->tg, j->wg[e] + static_cast<u64>(r0) * j->rb, j->x, j->gu[e] + r0, nr, j->cols);
    kern::matvec(j->tu, j->wu[e] + static_cast<u64>(r0) * j->rb, j->x, j->uu[e] + r0, nr, j->cols);
}

// One expert's gate/up for a group of chunk tokens: a single read of the two
// matrices serves every token in the group. Numerically each token is the old
// per-token call, so this only changes how many times the bytes are read.
struct GateUpNtJob {
    const u8* wg = nullptr;
    const u8* wu = nullptr;
    const block_q8_0* xq[4] = {nullptr, nullptr, nullptr, nullptr};
    const i32* sums[4] = {nullptr, nullptr, nullptr, nullptr};
    f32* gu[4] = {nullptr, nullptr, nullptr, nullptr};
    f32* uu[4] = {nullptr, nullptr, nullptr, nullptr};
    u32 rows = 0, cols = 0, nt = 0, chunk = 1;
    u64 rb = 0;
};

void gate_up_nt_task(void* raw, u32 idx, u32) {
    GateUpNtJob* j = static_cast<GateUpNtJob*>(raw);
    const u32 r0 = idx * j->chunk;
    if (r0 >= j->rows) return;
    const u32 nr = std::min(j->chunk, j->rows - r0);
    f32* gu[4];
    f32* uu[4];
    for (u32 t = 0; t < j->nt; ++t) {
        gu[t] = j->gu[t] + r0;
        uu[t] = j->uu[t] + r0;
    }
    kern::box::gemv_q4_K_q_nt(j->wg + static_cast<u64>(r0) * j->rb, j->xq, j->sums, gu, nr,
                              j->cols, j->nt);
    kern::box::gemv_q4_K_q_nt(j->wu + static_cast<u64>(r0) * j->rb, j->xq, j->sums, uu, nr,
                              j->cols, j->nt);
}

// One expert's down matrix for a group of chunk tokens: each token brings its own
// activation, so the read of W is what gets shared.
struct DownNtJob {
    TensorType td = TensorType::Unknown;
    const u8* wd = nullptr;
    const block_q8_0* xq[4] = {nullptr, nullptr, nullptr, nullptr};
    const i32* sums[4] = {nullptr, nullptr, nullptr, nullptr};
    f32* y[4] = {nullptr, nullptr, nullptr, nullptr};
    u32 rows = 0, cols = 0, nt = 0, chunk = 1;
    u64 rb = 0;
};

void down_nt_task(void* raw, u32 idx, u32) {
    DownNtJob* j = static_cast<DownNtJob*>(raw);
    const u32 r0 = idx * j->chunk;
    if (r0 >= j->rows) return;
    const u32 nr = std::min(j->chunk, j->rows - r0);
    f32* y[4];
    for (u32 t = 0; t < j->nt; ++t) y[t] = j->y[t] + r0;
    const void* w = j->wd + static_cast<u64>(r0) * j->rb;
    if (j->td == TensorType::Q6_K)
        kern::box::gemv_q6_K_q_nt(w, j->xq, j->sums, y, nr, j->cols, j->nt);
    else
        kern::box::gemv_q4_K_q_nt(w, j->xq, j->sums, y, nr, j->cols, j->nt);
}

struct DownJob {
    TensorType td = TensorType::Unknown;
    const u8* const* wd = nullptr;
    const f32* const* x = nullptr;
    f32* const* y = nullptr;
    u32 k = 0;
    u32 rows = 0;
    u32 cols = 0;
    u32 chunk = 1;
    u64 rb = 0;
    // Per-expert pre-quantized inputs (or nullptr): expert e at e * (cols/32).
    const block_q8_0* xq2 = nullptr;
    const i32* xsums2 = nullptr;
};

void down_task(void* raw, u32 idx, u32) {
    DownJob* j = static_cast<DownJob*>(raw);
    const u32 e = idx % j->k;
    const u32 r0 = (idx / j->k) * j->chunk;
    if (r0 >= j->rows) return;
    const u32 nr = std::min(j->chunk, j->rows - r0);
    if (j->xq2) {
        const u32 nb = j->cols / QK;
        kern::box::gemv_q(j->td, j->wd[e] + static_cast<u64>(r0) * j->rb,
                          j->xq2 + static_cast<u64>(e) * nb,
                          j->xsums2 + static_cast<u64>(e) * (j->cols / 16),
                          j->y[e] + r0, nr, j->cols);
        return;
    }
    kern::matvec(j->td, j->wd[e] + static_cast<u64>(r0) * j->rb, j->x[e], j->y[e] + r0, nr,
                 j->cols);
}

struct AttnCtx {
    const f32* q = nullptr;
    const KvCache* kv = nullptr;
    u32 kv_slot = 0;
    f32* out = nullptr;
    f32* scores = nullptr;    // n_workers * n_ctx
    f32* kbuf = nullptr;      // n_workers * head_dim (dequant scratch)
    f32* vbuf = nullptr;      // n_workers * head_dim
    const f32* sinks = nullptr;  // n_head sink logits (or nullptr)
    u32 n_head = 0;
    u32 n_head_kv = 0;
    u32 hd = 0;
    u32 n_ctx = 0;
    u32 pos = 0;
    u32 swa = 0;              // sliding window (0 = full)
    f32 scale = 1.0f;
};

void attn_task(void* raw, u32 h, u32 worker) {
    AttnCtx* c = static_cast<AttnCtx*>(raw);
    const u32 rep = c->n_head / c->n_head_kv;
    const u32 kvh = h / (rep ? rep : 1);
    const f32* qh = c->q + static_cast<u64>(h) * c->hd;
    f32* sc = c->scores + static_cast<u64>(worker) * c->n_ctx;
    f32* kb = c->kbuf + static_cast<u64>(worker) * c->hd;
    f32* vb = c->vbuf + static_cast<u64>(worker) * c->hd;
    const u32 n = c->pos + 1;
    const u32 t0 = (c->swa && n > c->swa) ? (n - c->swa) : 0;  // SWA window start
    const u64 khd = static_cast<u64>(kvh) * c->hd;
    for (u32 t = t0; t < n; ++t) {
        // Uncompressed caches hand out the row itself: no copy per key.
        const f32* kr = c->kv->k(c->kv_slot, t);
        if (kr) kr += khd;
        else { c->kv->load_k(c->kv_slot, t, kvh, kb); kr = kb; }
        sc[t] = kern::dot_f32(qh, kr, c->hd) * c->scale;
    }
    // Attention sinks: append the per-head sink logit as an extra always-present
    // element in the softmax denominator (it has no value, so contributes 0 to
    // the output). p_i = exp(s_i) / (exp(sink) + sum_j exp(s_j)).
    u32 m = n - t0;
    if (c->sinks) { sc[n] = c->sinks[h]; ++m; }
    kern::softmax_inplace(sc + t0, m);
    f32* oh = c->out + static_cast<u64>(h) * c->hd;
    for (u32 i = 0; i < c->hd; ++i) oh[i] = 0.0f;
    for (u32 t = t0; t < n; ++t) {
        const f32 w = sc[t];
        if (w == 0.0f) continue;
        const f32* vr = c->kv->v(c->kv_slot, t);
        if (vr) vr += khd;
        else { c->kv->load_v(c->kv_slot, t, kvh, vb); vr = vb; }
        for (u32 i = 0; i < c->hd; ++i) oh[i] += w * vr[i];
    }
}

// Flattened batch attention: one task per (token, KV head). With GQA the `rep`
// query heads sharing a KV head reuse the same K/V rows -> rep x fewer KV loads
// (the KV traffic is the dominant attention cost on prefill).
struct BatchAttnCtx {
    const f32* bq = nullptr;    // [nt * q_dim]
    f32* battn = nullptr;       // [nt * q_dim]
    const KvCache* kv = nullptr;
    u32 kv_slot = 0, pos0 = 0, nt = 0;
    f32* scores = nullptr;      // per-worker * rep * (n_ctx+1)
    f32* kbuf = nullptr;        // per-worker * hd
    f32* vbuf = nullptr;
    const f32* sinks = nullptr;
    u32 n_head = 0, n_head_kv = 0, hd = 0, n_ctx = 0, swa = 0;
    f32 scale = 1.0f;
    u32 q_dim = 0;
};

void attn_batch_task(void* raw, u32 idx, u32 worker) {
    BatchAttnCtx* c = static_cast<BatchAttnCtx*>(raw);
    const u32 nkv = c->n_head_kv ? c->n_head_kv : c->n_head;
    const u32 kvh = idx % nkv;
    const u32 t = idx / nkv;
    const u32 rep = c->n_head / nkv;
    const u32 H = c->n_ctx + 1;
    // One score row of length n_ctx per query head this task owns.
    f32* sc = c->scores + static_cast<u64>(worker) * rep * H;
    f32* kb = c->kbuf + static_cast<u64>(worker) * c->hd;
    f32* vb = c->vbuf + static_cast<u64>(worker) * c->hd;
    const u32 pos = c->pos0 + t;
    const u32 n = pos + 1;
    const u32 t0 = (c->swa && n > c->swa) ? (n - c->swa) : 0;
    const u32 m = (n - t0) + (c->sinks ? 1u : 0u);
    // First pass: scores for all rep heads, loading each K row once.
    for (u32 tt = t0; tt < n; ++tt) {
        c->kv->load_k(c->kv_slot, tt, kvh, kb);
        for (u32 r = 0; r < rep; ++r) {
            const u32 h = kvh * rep + r;
            const f32* qh = c->bq + static_cast<u64>(t) * c->q_dim + static_cast<u64>(h) * c->hd;
            sc[static_cast<u64>(r) * H + tt] = kern::dot_f32(qh, kb, c->hd) * c->scale;
        }
    }
    for (u32 r = 0; r < rep; ++r) {
        const u32 h = kvh * rep + r;
        f32* sr = sc + static_cast<u64>(r) * H;
        if (c->sinks) sr[n] = c->sinks[h];
        kern::softmax_inplace(sr + t0, m);
    }
    // Second pass: weighted V sum, again loading each V row once for all reps.
    for (u32 r = 0; r < rep; ++r) {
        const u32 h = kvh * rep + r;
        f32* oh = c->battn + static_cast<u64>(t) * c->q_dim + static_cast<u64>(h) * c->hd;
        for (u32 i = 0; i < c->hd; ++i) oh[i] = 0.0f;
    }
    for (u32 tt = t0; tt < n; ++tt) {
        c->kv->load_v(c->kv_slot, tt, kvh, vb);
        for (u32 r = 0; r < rep; ++r) {
            const u32 h = kvh * rep + r;
            const f32 w = sc[static_cast<u64>(r) * H + tt];
            if (w == 0.0f) continue;
            f32* oh = c->battn + static_cast<u64>(t) * c->q_dim + static_cast<u64>(h) * c->hd;
            for (u32 i = 0; i < c->hd; ++i) oh[i] += w * vb[i];
        }
    }
}

// Blocked prefill attention with an online softmax. One task owns a block of
// query tokens for one KV head. attn_batch_task reads every K/V row once per
// query token; here a row is read once per block, so the KV bytes and (on a
// compressed cache) the dequant calls both fall by the block size. That
// re-read was the dominant cost of a long-prompt prefill.
// Attention wall-clock probe: MOKSHA_ATTN_PROF=1 prints the total time spent in
// the attention dispatches when the process exits. Diagnostic only.
struct AttnProf {
    double t_pre = 0.0, t_dec = 0.0;
    unsigned long long n_pre = 0, n_dec = 0;
    ~AttnProf() {
        if (!std::getenv("MOKSHA_ATTN_PROF")) return;
        std::fprintf(stderr, "attn prof: prefill %.3f s in %llu calls, decode %.3f s in %llu calls\n",
                     t_pre, n_pre, t_dec, n_dec);
    }
};
AttnProf g_attn_prof;

struct BlockAttnCtx {
    const f32* bq = nullptr;
    f32* battn = nullptr;
    const KvCache* kv = nullptr;
    u32 kv_slot = 0, pos0 = 0, nt = 0, blk = 8, kc = 64;
    const f32* sinks = nullptr;
    u32 n_head = 0, n_head_kv = 0, hd = 0, n_ctx = 0, swa = 0, q_dim = 0;
    f32 scale = 1.0f;
};

void attn_block_task(void* raw, u32 idx, u32) {
    BlockAttnCtx* c = static_cast<BlockAttnCtx*>(raw);
    const u32 nkv = c->n_head_kv ? c->n_head_kv : c->n_head;
    const u32 rep = c->n_head / nkv;
    const u32 kvh = idx % nkv;
    const u32 tq0 = (idx / nkv) * c->blk;
    if (tq0 >= c->nt) return;
    const u32 tn = std::min(c->blk, c->nt - tq0);
    const u32 hd = c->hd, kc = c->kc;
    const u32 R = tn * rep;  // one row per (token, query head in this kv group)
    if (R == 0 || R > 64 || hd > 256) return;
    const u64 row_stride = static_cast<u64>(nkv) * hd;
    thread_local std::vector<f32> scratch;
    const u64 need = static_cast<u64>(R) * (hd + kc) + static_cast<u64>(kc) * hd;
    if (scratch.size() < need) scratch.resize(need);
    f32* acc = scratch.data();
    f32* sc = acc + static_cast<u64>(R) * hd;
    f32* kbuf = sc + static_cast<u64>(R) * kc;
    f32 mx[64], ls[64];
    for (u32 r = 0; r < R; ++r) {
        mx[r] = c->sinks ? c->sinks[kvh * rep + r % rep] : -INFINITY;
        ls[r] = c->sinks ? 1.0f : 0.0f;
        f32* a = acc + static_cast<u64>(r) * hd;
        for (u32 i = 0; i < hd; ++i) a[i] = 0.0f;
    }
    const u32 nlast = c->pos0 + tq0 + tn;  // keys 0 .. nlast-1 exist
    const u32 k0 = (c->swa && nlast > c->swa) ? (nlast - c->swa) : 0;
    for (u32 ks = k0; ks < nlast; ks += kc) {
        const u32 ke = std::min(nlast, ks + kc);
        const f32* kraw = c->kv->k(c->kv_slot, ks);
        const f32* vraw = c->kv->v(c->kv_slot, ks);
        if (!kraw) {
            for (u32 k = ks; k < ke; ++k)
                c->kv->load_k(c->kv_slot, k, kvh, kbuf + static_cast<u64>(k - ks) * hd);
        }
        // Scores: one query row at a time, keys ascending. Each score is the
        // same dot_f32 call, so no bit moves; the row order only lets q stay
        // in registers for the whole segment and drops the per-pair causal
        // branch in favour of the row's key bound.
        if (!kraw) {
            for (u32 k = ks; k < ke; ++k)
                c->kv->load_k(c->kv_slot, k, kvh, kbuf + static_cast<u64>(k - ks) * hd);
        }
        for (u32 r = 0; r < R; ++r) {
            const u32 t = r / rep;
            const u32 ke_r = std::min(ke, c->pos0 + tq0 + t + 1);
            if (ke_r <= ks) continue;
            const u32 h = kvh * rep + r % rep;
            const f32* q = c->bq + static_cast<u64>(tq0 + t) * c->q_dim +
                           static_cast<u64>(h) * hd;
            f32* sr = sc + static_cast<u64>(r) * kc;
            for (u32 k = ks; k < ke_r; ++k) {
                const f32* kr = kraw ? kraw + static_cast<u64>(k - ks) * row_stride +
                                           static_cast<u64>(kvh) * hd
                                     : kbuf + static_cast<u64>(k - ks) * hd;
                sr[k - ks] = kern::dot_f32(q, kr, hd) * c->scale;
            }
        }
        for (u32 r = 0; r < R; ++r) {
            const u32 t = r / rep;
            const u32 ke_r = std::min(ke, c->pos0 + tq0 + t + 1);
            if (ke_r <= ks) continue;
            f32* sr = sc + static_cast<u64>(r) * kc;
            f32 m = mx[r];
            for (u32 k = ks; k < ke_r; ++k) m = std::max(m, sr[k - ks]);
            const f32 corr = (mx[r] == -INFINITY) ? 0.0f : std::exp(mx[r] - m);
            f32* a = acc + static_cast<u64>(r) * hd;
            if (corr != 1.0f)
                for (u32 i = 0; i < hd; ++i) a[i] *= corr;
            f32 l = ls[r] * corr;
            kern::exp_neg_inplace(sr, ke_r - ks);
            for (u32 k = ks; k < ke_r; ++k) l += sr[k - ks];
            mx[r] = m;
            ls[r] = l;
        }
        // AV: one V block read serves two query rows of the same token. Each
        // row still adds p[k]*v[k] in key order, so no bit changes.
        if (!vraw) {
            for (u32 k = ks; k < ke; ++k)
                c->kv->load_v(c->kv_slot, k, kvh, kbuf + static_cast<u64>(k - ks) * hd);
        }
        const f32* vbase = vraw ? vraw + static_cast<u64>(kvh) * hd : kbuf;
        const u64 vstep = vraw ? row_stride : hd;
        for (u32 r = 0; r < R;) {
            const u32 t = r / rep;
            const u32 ke_r = std::min(ke, c->pos0 + tq0 + t + 1);
            if (ke_r <= ks) {
                ++r;
                continue;
            }
            if (r % rep + 3 < rep && r + 3 < R) {
                kern::avx2::attn_av_quad(sc + static_cast<u64>(r) * kc,
                                         sc + static_cast<u64>(r + 1) * kc,
                                         sc + static_cast<u64>(r + 2) * kc,
                                         sc + static_cast<u64>(r + 3) * kc, vbase, vstep,
                                         acc + static_cast<u64>(r) * hd,
                                         acc + static_cast<u64>(r + 1) * hd,
                                         acc + static_cast<u64>(r + 2) * hd,
                                         acc + static_cast<u64>(r + 3) * hd, hd, ke_r - ks);
                r += 4;
            } else if (r % rep + 1 < rep && r + 1 < R) {
                kern::avx2::attn_av_pair(sc + static_cast<u64>(r) * kc,
                                         sc + static_cast<u64>(r + 1) * kc, vbase, vstep,
                                         acc + static_cast<u64>(r) * hd,
                                         acc + static_cast<u64>(r + 1) * hd, hd, ke_r - ks);
                r += 2;
            } else {
                kern::avx2::attn_av_row(sc + static_cast<u64>(r) * kc, vbase, vstep,
                                        acc + static_cast<u64>(r) * hd, hd, ke_r - ks);
                ++r;
            }
        }
    }
    for (u32 r = 0; r < R; ++r) {
        const u32 t = r / rep;
        const u32 h = kvh * rep + r % rep;
        f32* o = c->battn + static_cast<u64>(tq0 + t) * c->q_dim + static_cast<u64>(h) * hd;
        const f32 inv = ls[r] > 0.0f ? 1.0f / ls[r] : 0.0f;
        const f32* a = acc + static_cast<u64>(r) * hd;
        for (u32 i = 0; i < hd; ++i) o[i] = a[i] * inv;
    }
}

}  // namespace

bool Engine::load(const char* path, const EngineOpts& opts, char* err, u64 err_len) {
    unload();
    if (err && err_len) err[0] = 0;
    // Keep a more specific message produced by a subsystem (e.g. the arch
    // requirement diagnostics) instead of overwriting it with a generic one.
    auto fail = [&](const char* msg) {
        if (err && err_len && err[0] == 0) std::snprintf(err, err_len, "engine: %s", msg);
        unload();
        return false;
    };
    opts_ = opts;
    if (opts_.dense_probe_path) {
        dense_probe_fp_ = std::fopen(opts_.dense_probe_path, "wb");
        if (!dense_probe_fp_) return fail("cannot open dense probe CSV output");
        std::fprintf(dense_probe_fp_,
                     "position,phase,layer,weight_type,ffn_width,exact_zero_fraction,mean_abs,p50_abs,p90_abs,p99_abs,target_sparsity,threshold,measured_sparsity,retained_l1_fraction,active_256_panel_fraction,estimated_q4k_weight_skip_fraction,masked_output_relative_l2\n");
    }

    if (!meta_arena_.init(64ull << 20)) return fail("cannot reserve metadata arena");
    if (!gguf_.open(path, meta_arena_, err, err_len)) {
        unload();
        return false;
    }
    if (!arch_resolve(gguf_, &cfg_, err, err_len)) return fail("architecture resolution failed");

    // Kraken sidecar: per-layer hot-expert popularity (optional).
    {
        const std::string sp = std::string(path) + ".krakenexperts.json";
        FILE* fp = std::fopen(sp.c_str(), "rb");
        if (fp) {
            std::fclose(fp);
            sidecar_n_ = 16;
            sidecar_hot_ = meta_arena_.alloc_array<u32>(static_cast<u64>(cfg_.n_layer) * sidecar_n_);
            if (sidecar_hot_) parse_sidecar(sp.c_str(), cfg_.n_layer, sidecar_n_, sidecar_hot_);
        }
    }

    // Vulkan-native relayout: the writer pads each matrix to whole tiles and
    // stores it tile-major, so the bytes are not in row-major order. Reading
    // such a file as row-major runs without an error and answers with
    // repeated garbage, which is exactly what the first _vk test did.
    if (const GgufKv* vk = gguf_.kv("vulkan_native.layout")) {
        (void)vk;
        u32 tr = 0, tc = 0, tbc = 0;
        gguf_.get_u32("vulkan_native.tile_rows", &tr);
        gguf_.get_u32("vulkan_native.tile_cols", &tc);
        gguf_.get_u32("vulkan_native.tile_block_cols", &tbc);
        std::snprintf(err, err_len,
                      "this file is tile-swizzled for Vulkan native layout: %ux%u tiles, %u block "
                      "column(s); this build reads row-major tensors only",
                      tr, tc, tbc);
        return false;
    }

    // prism.hadamard (Bonsai folded weights): read the activation-rotation params.
    if (gguf_.kv("prism.hadamard.block_size")) {
        // gdn_v_grouped reorders the value heads of ssm_out before the rotation:
        // tiled [hd, n_k, rep] -> grouped [hd, rep, n_k].
        u32 gdn_grouped = 0;
        if (gguf_.get_u32("prism.hadamard.gdn_v_grouped", &gdn_grouped) && gdn_grouped != 0)
            cfg_.gdn_v_grouped = true;
        has_hadamard_ = true;
        if (std::getenv("MOKSHA_NO_FOLD")) has_hadamard_ = false;  // diagnostic: run the file unfolded
        u32 bs = 0;
        if (gguf_.get_u32("prism.hadamard.block_size", &bs)) hadamard_block_ = bs;
        if (const GgufKv* w = gguf_.kv("prism.hadamard.sign_widths")) {
            if (w->value.type == GGUF_ARRAY) {
                const u32* sw = static_cast<const u32*>(w->value.arr_data);
                const u64 nw = w->value.arr_count;
                u32 off = 0;
                for (u64 i = 0; i < nw && hadamard_n_sign_widths_ < 8; ++i) {
                    hadamard_sign_widths_[hadamard_n_sign_widths_] = sw[i];
                    hadamard_sign_offsets_[hadamard_n_sign_widths_] = off;
                    off += sw[i];
                    ++hadamard_n_sign_widths_;
                }
            }
        }
        if (const GgufKv* s = gguf_.kv("prism.hadamard.sign_values")) {
            if (s->value.type == GGUF_ARRAY && s->value.arr_count) {
                const i32* sv = static_cast<const i32*>(s->value.arr_data);
                const u64 n = s->value.arr_count;
                hadamard_signs_ = meta_arena_.alloc_array<f32>(n);
                if (hadamard_signs_) for (u64 i = 0; i < n; ++i) hadamard_signs_[i] = sv[i] < 0 ? -1.0f : 1.0f;
            }
        }
        std::fprintf(stderr, "moksha: prism.hadamard block=%u sign widths=%u signs=%p\n",
                     hadamard_block_, hadamard_n_sign_widths_, (void*)hadamard_signs_);
    }
    if (const GgufTensor* bad = gguf_.first_unsupported()) {
        if (err && err_len) {
            std::snprintf(err, err_len,
                          "engine: tensor '%.*s' uses %s quantisation which this build cannot "
                          "execute (%llu such tensor(s); try --inspect to see the layout)",
                          static_cast<int>(bad->name.len), bad->name.data, type_name(bad->type),
                          static_cast<unsigned long long>(gguf_.n_unsupported()));
        }
        unload();
        return false;
    }
    if (!tok_.init(gguf_, meta_arena_, err, err_len)) return fail("tokenizer init failed");
    const bool dense = cfg_.n_expert == 0;
    if (!dense && !experts_.build(gguf_, cfg_, meta_arena_, err, err_len)) {
        return fail("expert index failed");
    }
    if (!dense && !logical_.init(cfg_, meta_arena_, err, err_len)) {
        return fail("logical cache failed");
    }

    q_dim_ = cfg_.n_head * cfg_.n_head_dim;
    kv_dim_ = cfg_.n_head_kv * cfg_.n_head_dim;
    if (q_dim_ == 0 || kv_dim_ == 0) return fail("invalid attention dimensions");
    if (cfg_.n_head % cfg_.n_head_kv != 0) return fail("head_count is not a multiple of head_count_kv");
    n_max_ff_ = dense ? cfg_.n_ff : experts_.n_ff();
    if (n_max_ff_ == 0) return fail(dense ? "invalid feed-forward width" : "invalid expert feed-forward width");

    // Auto thread count (opts.n_threads == 0): K-quant dense weights are
    // dequant-compute-bound so their decode scales with SMT (measured Qwen3-8B
    // Q4_K: 16t 3.20 -> 32t 4.06 tok/s), while Q8_0 decode is cache-bound and
    // regresses on SMT (Llama 16t 21.9 -> 32t 18.5). Resolve HERE, before the
    // per-worker buffers are sized, so they always match the pool width.
    u32 nt;
    if (opts.n_threads > 0) {
        nt = std::min<u32>(opts.n_threads, 64u);
    } else {
        const Topology& topo = topology_detect();
        const u32 logical = std::max<u32>(1, topo.n_cores);
        const u32 phys = std::max<u32>(1, logical / 2);  // assume SMT (2 threads/core)
        nt = phys;
        // Peek the first layer's ffn_down quant type from the open GGUF.
        if (cfg_.n_layer > 0) {
            char nm[64];
            std::snprintf(nm, sizeof(nm), "blk.0.ffn_down.weight");
            const GgufTensor* t = gguf_.tensor(nm);
            if (t) {
                switch (static_cast<TensorType>(t->type)) {
                    case TensorType::Q2_K: case TensorType::Q3_K: case TensorType::Q4_K:
                    case TensorType::Q5_K: case TensorType::Q6_K: case TensorType::IQ4_XS:
                        nt = std::min<u32>(logical, 32u);
                        break;
                    case TensorType::PTQ1_0:
                        // PTQ1 GEMV is much slower single-threaded; on small
                        // containers `logical/2` can incorrectly collapse a
                        // 2-vCPU allocation to one worker. Use at least two,
                        // but keep the SMT-aware default on larger hosts.
                        nt = std::min<u32>(logical, std::max<u32>(2u, phys));
                        break;
                    default: break;
                }
            }
        }
    }
    // Small dense models are pool-overhead-bound, not compute/bandwidth-bound:
    // every token fires ~n_layer*5 small GEMVs, and each pool_.run() pays a
    // notify_all (wakes all workers) + yield. Measured Qwen3.5-0.8B (n_embd
    // 1024): decode 4t 25.7 / 8t 24.1 / 16t 22.4, prefill 4t 31.4 / 16t 26.6.
    // Past ~8 threads the per-GEMV wakeup cost dominates the tiny GEMVs, so cap
    // the pool for small dense models regardless of the requested --threads.
    if (dense && cfg_.n_embd <= 1024u) nt = std::min<u32>(nt, 8u);
    pool_.init(nt);
    // Build the kernel table (topology probe, ISA dispatch) now rather than on
    // the first matvec, so the decode path performs no one-time allocation.
    (void)kern::table();

    // Slot geometry (mirrors PhysicalStore's layout).
    u64 max_part = 0;
    for (u32 l = 0; l < experts_.n_layer(); ++l) {
        for (u32 p = 0; p < kExpertParts; ++p) {
            const GgufTensor* t = experts_.tensor(l, p);
            if (t && t->expert_stride > max_part) max_part = t->expert_stride;
        }
    }
    const u64 slot_bytes = align64(max_part) * kExpertParts;

    // RAM budget: one number the whole load is fitted to. Dense (non-expert)
    // weights are executed straight out of the mapping on every token, so they
    // cannot be streamed and come off the top; the rest is the reserve the KV
    // ring and the expert ring share. --ram-gb pins the number, so a 16 or 32 GiB
    // machine is reproducible on a larger one instead of depending on what this
    // box happens to have free.
    const u64 hw_avail = pal::mem_available_bytes();
    const u64 budget = opts.ram_gb ? (static_cast<u64>(opts.ram_gb) << 30) : hw_avail;
    const u64 expert_total = dense ? 0 : experts_.total_payload_bytes();
    const u64 file_bytes = gguf_.mapping_size();
    const u64 dense_bytes = file_bytes > expert_total ? file_bytes - expert_total : 0;
    constexpr f64 kGiB = 1024.0 * 1024.0 * 1024.0;
    if (dense_bytes > budget) {
        if (err && err_len) {
            std::snprintf(err, err_len,
                          "engine: %.2f GiB of dense weights exceed the %.1f GiB budget; "
                          "expert streaming cannot shrink a dense model",
                          static_cast<double>(dense_bytes) / kGiB,
                          static_cast<double>(budget) / kGiB);
        }
        unload();
        return false;
    }
    const u64 reserve = budget - dense_bytes;
    // A model whose experts do not fit the reserve streams by default: resident
    // mode would leave the page cache to thrash, which is slower than a ring. Copy
    // mode, because only that bounds what stays resident.
    // Weight policy: the engine runs every weight in the quantisation the file
    // carries. The only place that rewrites weights is `--bake`, which dequantises
    // a row and re-packs it at a wider width. That is opt-in, and MOKSHA_NO_DEQUANT=1
    // forbids it outright, so a mixed-precision experiment cannot creep into a run
    // that is supposed to stay bit-exact on the original quants.
    if (opts.bake_bits != 0 && std::getenv("MOKSHA_NO_DEQUANT")) {
        std::snprintf(err, err_len,
                      "MOKSHA_NO_DEQUANT=1 forbids the load-time re-pack; drop --bake %u and "
                      "run the file in its original quantisation",
                      opts.bake_bits);
        return false;
    }
    const bool baked_model = !dense && opts.bake_bits != 0;
    bool paged = opts.paged;
    bool zero_copy = opts.zero_copy;
    if (!paged && !baked_model && expert_total && file_bytes > reserve) {
        paged = true;
        zero_copy = false;
    }
    if (!paged) zero_copy = true;  // resident mode always executes over the mapping
    u32 slots = 0;

    // Weight-tied looping geometry. The looped span keeps one KV row per
    // (layer, pass); everything outside the span runs once.
    u32 loops = opts.loops ? opts.loops : 1;
    if (loops > kMaxLoops) {
        if (err && err_len) {
            std::snprintf(err, err_len, "engine: loop count %u exceeds the supported maximum %u",
                          loops, kMaxLoops);
        }
        unload();
        return false;
    }
    const u32 lb = opts.loop_begin;
    const u32 le = opts.loop_end ? opts.loop_end : cfg_.n_layer;
    if (lb >= le || le > cfg_.n_layer) {
        if (err && err_len) {
            std::snprintf(err, err_len,
                          "engine: loop span [%u, %u) is empty or outside the %u-layer model", lb,
                          le, cfg_.n_layer);
        }
        unload();
        return false;
    }
    loops_ = loops;
    loop_begin_ = lb;
    loop_end_ = le;
    kv_slots_ = cfg_.n_layer + (loops - 1) * (le - lb);
    if (cfg_.is_inkling) {
        // One KV row per application, not per layer: the middle layers run
        // ink_passes times and every application writes its own keys.
        loops_ = cfg_.ink_passes;
        loop_begin_ = cfg_.ink_loop_start;
        loop_end_ = cfg_.ink_loop_end;
        const u32 span = loop_end_ - loop_begin_;
        kv_slots_ = span * loops_ + (cfg_.n_layer - span);
    }

    // Per-slot KV geometry. Gemma 4 mixes sliding-window layers (small head_dim)
    // with full-attention layers (large head_dim); every other family uses one
    // uniform geometry, so the arrays are constant for them.
    std::vector<u32> slot_nkv(kv_slots_), slot_hd(kv_slots_);
    auto slot_layer = [&](u32 s) -> u32 {
        if (s < loop_begin_) return s;
        const u32 span = loop_end_ - loop_begin_;
        if (s < loop_begin_ + span * loops_) return loop_begin_ + (s - loop_begin_) / loops_;
        return loop_end_ + (s - (loop_begin_ + span * loops_));
    };
    u64 kv_dim_sum = 0, kv_blocks_sum = 0;
    u32 kv_dim_max = 0;
    for (u32 s = 0; s < kv_slots_; ++s) {
        const u32 l = slot_layer(s);
        const u32 nkv = cfg_.layer_n_head_kv[l] ? cfg_.layer_n_head_kv[l] : cfg_.n_head_kv;
        const u32 hd = cfg_.layer_head_dim[l] ? cfg_.layer_head_dim[l] : cfg_.n_head_dim;
        slot_nkv[s] = nkv;
        slot_hd[s] = hd;
        kv_dim_sum += static_cast<u64>(nkv) * hd;
        kv_blocks_sum += static_cast<u64>(nkv) * (hd / QK);
        kv_dim_max = std::max(kv_dim_max, nkv * hd);
    }
    kv_dim_ = kv_dim_max;
    // Sliding-window applications only read the last n_swa keys, so their slot
    // holds a window ring instead of the context. inkling2_loop writes one slot
    // per application and 36 of its 48 applications are sliding; every other
    // family keeps the full ring.
    std::vector<u32> slot_win(kv_slots_, 0);
    if (cfg_.is_inkling) {
        const u32 span = loop_end_ - loop_begin_;
        for (u32 s = 0; s < kv_slots_; ++s) {
            u32 l;
            if (s < loop_begin_) {
                l = s;
            } else if (s < loop_begin_ + span * loops_) {
                // forward_inkling enumerates pass-major: pass, then layer.
                l = loop_begin_ + (s - loop_begin_) % span;
            } else {
                l = loop_end_ + (s - (loop_begin_ + span * loops_));
            }
            slot_win[s] = cfg_.layer_sliding[l] ? cfg_.n_swa : 0;
        }
    }

    // Context budget. KV is FP32 by default, or Q4_0-compressed (7.1x smaller)
    // when --kvq4 is set; either way fit it to a third of free memory.
    u32 n_ctx = opts.n_ctx ? opts.n_ctx : std::min<u32>(cfg_.n_ctx_train, 4096);
    n_ctx = std::min<u32>(n_ctx, cfg_.n_ctx_train ? cfg_.n_ctx_train : 4096);
    const bool kvq = opts_.kv_compressed && (cfg_.n_head_dim % QK) == 0;
    // Q4_0 blocks are 32 elements wide, so a model whose head_dim is not a
    // multiple of 32 cannot use the compressed ring. Say so instead of quietly
    // spending 7.1x the KV memory the caller asked about.
    if (opts_.kv_compressed && !kvq) {
        std::fprintf(stderr,
                     "moksha: note: --kvq4 needs a head_dim that is a multiple of %u; this "
                     "model's head_dim is %u, so the KV ring stays FP32\n",
                     QK, cfg_.n_head_dim);
    }
    const bool mla = cfg_.is_mla;
    const u64 mla_row = mla ? (u64(cfg_.kv_lora) + cfg_.n_rot) : 0;  // f32 per pos per layer
    const u64 kv_per_pos = mla
        ? mla_row * kv_slots_ * sizeof(f32)
        : (kvq ? 2ull * kv_blocks_sum * sizeof(block_q4_0)
               : 2ull * kv_dim_sum * sizeof(f32));
    const u64 kv_budget = reserve / 3;
    if (kv_per_pos && kv_per_pos * n_ctx > kv_budget) {
        n_ctx = static_cast<u32>(std::max<u64>(64, kv_budget / kv_per_pos));
    }
    if (n_ctx > 131072) n_ctx = 131072;
    if (n_ctx < 16) return fail("context too small for available RAM");
    n_ctx_ = n_ctx;

    // Exact cache bytes: per-slot positions, so a windowed slot costs the
    // window and not the context.
    u64 kv_bytes = 0;
    if (mla) {
        kv_bytes = mla_row * kv_slots_ * n_ctx_ * sizeof(f32);
    } else {
        for (u32 s = 0; s < kv_slots_; ++s) {
            const u32 np = slot_win[s] && slot_win[s] < n_ctx_ ? slot_win[s] : n_ctx_;
            kv_bytes += kvq ? 2ull * slot_nkv[s] * (slot_hd[s] / QK) * np * sizeof(block_q4_0)
                            : 2ull * slot_nkv[s] * slot_hd[s] * np * sizeof(f32);
        }
    }

    u64 need = 0;
    need += kv_bytes;
    need += align64((u64)cfg_.n_vocab * sizeof(f32));
    need += align64((u64)(n_ctx_ + 1) * sizeof(f32) * nt);  // scores (+1 sink slot)
    need += 2ull * nt * cfg_.n_head_dim * sizeof(f32);  // attention k/v scratch
    if (mla) {
        need += (u64)cfg_.n_head * cfg_.kv_lora * 2 * sizeof(f32);  // qabs + acc
        need += (u64(cfg_.kv_lora) + cfg_.n_rot) * sizeof(f32);      // kvc
        need += (u64)n_ctx * sizeof(f32) * nt;                       // mla scores
    }
    if (cfg_.is_qwen35) {
        const u32 key_dim = cfg_.ssm_n_group * cfg_.ssm_d_state;
        const u32 value_dim = cfg_.ssm_d_inner;
        const u32 conv_dim = 2u * key_dim + value_dim;
        need += (u64)cfg_.n_layer * (cfg_.ssm_d_conv - 1) * conv_dim * sizeof(f32);  // conv state
        need += (u64)cfg_.n_layer * cfg_.ssm_dt_rank * cfg_.ssm_d_state * cfg_.ssm_d_state * sizeof(f32);  // ssm state
        need += (2ull * cfg_.n_head * cfg_.n_head_dim + 2ull * conv_dim + 2ull * value_dim +
                 key_dim * 2 + cfg_.ssm_dt_rank * 3) * sizeof(f32);  // scratch
    }
    if (cfg_.is_nemotron_h) {
        const u32 d_inner = cfg_.ssm_d_inner;
        const u32 n_group = cfg_.ssm_n_group;
        const u32 d_state = cfg_.ssm_d_state;
        const u32 n_head = cfg_.ssm_dt_rank;
        const u32 head_v = d_inner / n_head;
        const u32 conv_dim = d_inner + 2u * n_group * d_state;
        const u32 d_in_proj = 2u * d_inner + 2u * n_group * d_state + n_head;
        need += (u64)cfg_.n_layer * n_head * d_state * head_v * sizeof(f32);  // ssm state
        need += (u64)cfg_.n_layer * (cfg_.ssm_d_conv - 1) * conv_dim * sizeof(f32);  // conv state
        need += ((u64)d_in_proj + conv_dim + d_inner) * sizeof(f32);  // scratch
    }
    need += 32ull << 20;  // activations, route tables, norms, alignment slack
    // Batched-prefill panels: 11 arrays of B * max(dim) floats (see alloc below).
    {
        const u64 Bm = 256;
        const u64 dim_max = std::max<u64>(cfg_.n_embd, std::max<u64>(q_dim_, kv_dim_));
        need += Bm * (4ull * dim_max + 2ull * q_dim_ + 2ull * kv_dim_ +
                      3ull * std::max<u32>(n_max_ff_, 1) + dim_max) * sizeof(f32);
    }
    if (cfg_.is_gemma4) {
        const u32 ple_w = cfg_.n_embd_per_layer * cfg_.n_layer;
        u32 qkv_max = 0;
        for (u32 l = 0; l < cfg_.n_layer; ++l) {
            const u32 hd = cfg_.layer_head_dim[l];
            qkv_max = std::max(qkv_max, cfg_.n_head * hd + 2u * cfg_.layer_n_head_kv[l] * hd);
        }
        need += (3ull * ple_w + cfg_.n_embd + qkv_max) * sizeof(f32);
        need += cfg_.n_embd * sizeof(f32);  // g_tmp_
    }
    if (cfg_.is_inkling) {
        const u64 apps = kv_slots_;
        const u64 taps = cfg_.ink_conv_taps ? cfg_.ink_conv_taps - 1 : 0;
        need += apps * 4ull * taps * cfg_.n_embd * sizeof(f32);  // convolution histories
        need += (2ull * cfg_.ink_states + 2ull) * cfg_.n_embd * sizeof(f32);  // stack/prelude/bank/hold
        need += 12ull * cfg_.n_embd * sizeof(f32);  // in/mix/msgs/prev
        need += (cfg_.n_head * cfg_.ink_rel_len + 2ull * cfg_.n_head + 2ull * q_dim_) * sizeof(f32);
        need += (cfg_.ink_gate_rank + 2ull * cfg_.n_head * cfg_.n_head_dim) * sizeof(f32);
        need += (u64)n_ctx_ * cfg_.n_head * sizeof(f32);  // per-head attention scores
    }
    // Expert ring: whatever the budget has left after the dense weights, the KV
    // ring and the fixed scratch. Sized here rather than from a fixed fraction of
    // free RAM, so the load either fits the budget or the ring shrinks to fit it.
    slots = opts.slots;
    if (!dense && paged && !zero_copy && slots == 0) {
        // Leave the page cache something. The dense weights are mapped, not
        // resident, so every dense read on every token wants cache. Without
        // this hold-back a pinned budget would hand all of it to the ring.
        const u64 hold = std::min<u64>(2ull << 30, reserve / 10);
        const u64 usable = reserve > hold ? reserve - hold : 0;
        u64 left = usable > need ? usable - need : 0;
        if (opts.warm && opts.warm_gb) {
            const u64 cap = static_cast<u64>(opts.warm_gb) << 30;
            if (left > cap) left = cap;
        }
        u64 s = slot_bytes ? left / slot_bytes : 0;
        const u64 model_slots = static_cast<u64>(cfg_.n_layer) * cfg_.n_expert;
        // One slot per (layer, expert) is the whole model: beyond that the extra
        // slots could never be filled. The u16 index caps the ring at 65535.
        if (s > model_slots) s = model_slots;
        if (s > 65535) s = 65535;
        slots = static_cast<u32>(s < 4 ? 4 : s);
    }
    if (slots == 0) slots = 4;
    if (!dense && paged && !zero_copy) {
        // Say the ring out loud: a ring below the model is the case the user
        // pays for, and it is invisible from the stats line alone.
        const u64 model_slots = static_cast<u64>(cfg_.n_layer) * cfg_.n_expert;
        const double ring_gib = static_cast<double>((u64)slots * slot_bytes) / kGiB;
        std::fprintf(stderr,
                     "moksha: ring: %u slots x %.2f MiB = %.2f GiB; model has %llu "
                     "(layer, expert) pairs%s\n",
                     slots, static_cast<double>(slot_bytes) / (1024.0 * 1024.0), ring_gib,
                     static_cast<unsigned long long>(model_slots),
                     slots < model_slots ? " (ring below the whole model)" : "");
    }
    need += align64((u64)slots * slot_bytes) + (u64)slots * 128ull;
    if (!arena_.init(need)) return fail("cannot reserve engine arena");

    layers_ = arena_.alloc_array<Layer>(cfg_.n_layer);
    if (!layers_) return fail("out of arena for layers");
    for (u32 i = 0; i < cfg_.n_layer; ++i) layers_[i] = Layer{};

    if (!mla) {
        if (!kv_.init(arena_, kv_slots_, n_ctx_, slot_nkv.data(), slot_hd.data(),
                      slot_win.data(), kvq, err, err_len)) {
            return fail("kv cache init failed");
        }
    } else {
        const u64 mla_bytes = (u64)kv_slots_ * n_ctx_ * (cfg_.kv_lora + cfg_.n_rot) * sizeof(f32);
        mla_cache_ = static_cast<f32*>(arena_.alloc0(mla_bytes, 64));
        mla_qabs_ = arena_.alloc_array<f32>((u64)cfg_.n_head * cfg_.kv_lora);
        mla_acc_ = arena_.alloc_array<f32>((u64)cfg_.n_head * cfg_.kv_lora);
        mla_kvc_ = arena_.alloc_array<f32>(cfg_.kv_lora + cfg_.n_rot);
        mla_scores_ = arena_.alloc_array<f32>((u64)n_ctx_ * nt);
        const u32 nope_mla = cfg_.head_k - cfg_.n_rot;
        mla_wb_ = arena_.alloc_array<f32>((u64)std::max<u32>(nope_mla, cfg_.head_v) * cfg_.kv_lora);
        if (!mla_cache_ || !mla_qabs_ || !mla_acc_ || !mla_kvc_ || !mla_scores_ || !mla_wb_)
            return fail("out of arena for MLA cache/scratch");
    }

    if (cfg_.is_qwen35) {
        const u32 hd = cfg_.n_head_dim;
        const u32 key_dim = cfg_.ssm_n_group * cfg_.ssm_d_state;
        const u32 value_dim = cfg_.ssm_d_inner;
        const u32 conv_dim = 2u * key_dim + value_dim;
        qg_full_ = arena_.alloc_array<f32>(2u * cfg_.n_head * hd);
        ssm_qkv_ = arena_.alloc_array<f32>(conv_dim);
        ssm_z_ = arena_.alloc_array<f32>(value_dim);
        ssm_beta_ = arena_.alloc_array<f32>(cfg_.ssm_dt_rank);
        ssm_alpha_ = arena_.alloc_array<f32>(cfg_.ssm_dt_rank);
        ssm_g_ = arena_.alloc_array<f32>(cfg_.ssm_dt_rank);
        ssm_q_ = arena_.alloc_array<f32>(key_dim);
        ssm_k_ = arena_.alloc_array<f32>(key_dim);
        ssm_v_ = arena_.alloc_array<f32>(value_dim);
        ssm_o_ = arena_.alloc_array<f32>(value_dim);
        if (cfg_.gdn_v_grouped) gdn_perm_ = arena_.alloc_array<f32>(value_dim);
        conv_state_bytes_ =
            (u64)cfg_.n_layer * (cfg_.ssm_d_conv - 1) * conv_dim * sizeof(f32);
        ssm_state_bytes_ =
            (u64)cfg_.n_layer * cfg_.ssm_dt_rank * cfg_.ssm_d_state * cfg_.ssm_d_state * sizeof(f32);
        conv_state_ = static_cast<f32*>(arena_.alloc0(conv_state_bytes_, 64));
        ssm_state_ = static_cast<f32*>(arena_.alloc0(ssm_state_bytes_, 64));
        if (!qg_full_ || !ssm_qkv_ || !ssm_z_ || !ssm_beta_ || !ssm_alpha_ || !ssm_g_ || !ssm_q_ ||
            !ssm_k_ || !ssm_v_ || !ssm_o_ || !conv_state_ || !ssm_state_)
            return fail("out of arena for qwen35 scratch/state");
    }

    if (cfg_.is_nemotron_h) {
        const u32 d_inner = cfg_.ssm_d_inner;
        const u32 n_group = cfg_.ssm_n_group;
        const u32 d_state = cfg_.ssm_d_state;
        const u32 n_head = cfg_.ssm_dt_rank;
        const u32 head_v = d_inner / n_head;
        const u32 conv_dim = d_inner + 2u * n_group * d_state;
        const u32 d_in_proj = 2u * d_inner + 2u * n_group * d_state + n_head;
        nm_zxBCdt_ = arena_.alloc_array<f32>(d_in_proj);
        nm_conv_ = arena_.alloc_array<f32>(conv_dim);
        nm_y_ = arena_.alloc_array<f32>(d_inner);
        nm_state_bytes_ = (u64)cfg_.n_layer * n_head * d_state * head_v * sizeof(f32);
        nm_conv_state_bytes_ =
            (u64)cfg_.n_layer * (cfg_.ssm_d_conv - 1) * conv_dim * sizeof(f32);
        nm_state_ = static_cast<f32*>(arena_.alloc0(nm_state_bytes_, 64));
        nm_conv_state_ = static_cast<f32*>(arena_.alloc0(nm_conv_state_bytes_, 64));
        if (!nm_zxBCdt_ || !nm_conv_ || !nm_y_ || !nm_state_ || !nm_conv_state_)
            return fail("out of arena for nemotron_h scratch/state");
    }

    if (cfg_.is_gemma4 && cfg_.n_embd_per_layer) {
        const u32 ple_w = cfg_.n_embd_per_layer * cfg_.n_layer;
        g_ple_ = arena_.alloc_array<f32>(ple_w);
        g_ple_tok_ = arena_.alloc_array<f32>(ple_w);
        g_ple_proj_ = arena_.alloc_array<f32>(ple_w);
        g_pe_in_ = arena_.alloc_array<f32>(cfg_.n_embd);
        if (!g_ple_ || !g_ple_tok_ || !g_ple_proj_ || !g_pe_in_)
            return fail("out of arena for gemma4 scratch");
    }
    if (cfg_.is_gemma4) {
        u32 qkv_max = 0;
        for (u32 l = 0; l < cfg_.n_layer; ++l) {
            const u32 hd = cfg_.layer_head_dim[l];
            qkv_max = std::max(qkv_max, cfg_.n_head * hd + 2u * cfg_.layer_n_head_kv[l] * hd);
        }
        g_qkv_ = arena_.alloc_array<f32>(qkv_max);
        if (!g_qkv_) return fail("out of arena for gemma4 qkv scratch");
        g_tmp_ = arena_.alloc_array<f32>(cfg_.n_embd);
        if (!g_tmp_) return fail("out of arena for gemma4 router scratch");
    }

    if (cfg_.is_inkling) {
        const u32 n = cfg_.n_embd;
        ink_stack_ = arena_.alloc_array<f32>(static_cast<u64>(cfg_.ink_states) * n);
        ink_bank_ = arena_.alloc_array<f32>(static_cast<u64>(cfg_.ink_states) * n);
        ink_pre_ = arena_.alloc_array<f32>(static_cast<u64>(cfg_.ink_states) * n);
        ink_hold_ = arena_.alloc_array<f32>(n);
        ink_prev_ = arena_.alloc_array<f32>(n);
        ink_in_ = arena_.alloc_array<f32>(3ull * n);
        ink_mix_ = arena_.alloc_array<f32>(3ull * n);
        ink_msgs_ = arena_.alloc_array<f32>(4ull * n);
        ink_tmp_ = arena_.alloc_array<f32>(4ull * n);
        ink_rel_ = arena_.alloc_array<f32>(static_cast<u64>(cfg_.n_head) * cfg_.ink_rel_len);
        ink_sink_ = arena_.alloc_array<f32>(cfg_.n_head);
        ink_ctx_ = arena_.alloc_array<f32>(q_dim_);
        ink_gate_ = arena_.alloc_array<f32>(q_dim_);
        ink_guc_ = arena_.alloc_array<f32>(cfg_.ink_gate_rank);
        ink_kbuf_ = arena_.alloc_array<f32>(q_dim_);
        ink_vbuf_ = arena_.alloc_array<f32>(q_dim_);
        ink_scores_ = arena_.alloc_array<f32>(static_cast<u64>(n_ctx_) * cfg_.n_head);
        const u64 taps = cfg_.ink_conv_taps ? cfg_.ink_conv_taps - 1 : 0;
        ink_hist_bytes_ = static_cast<u64>(kv_slots_) * 4ull * taps * n * sizeof(f32);
        ink_hist_ = static_cast<f32*>(arena_.alloc0(ink_hist_bytes_, 64));
        if (!ink_stack_ || !ink_bank_ || !ink_pre_ || !ink_hold_ || !ink_prev_ || !ink_in_ ||
            !ink_mix_ || !ink_msgs_ || !ink_tmp_ || !ink_rel_ || !ink_sink_ || !ink_ctx_ ||
            !ink_gate_ || !ink_guc_ || !ink_kbuf_ || !ink_vbuf_ || !ink_scores_ || !ink_hist_)
            return fail("out of arena for inkling scratch");
        if (cfg_.ink_states > kMaxInkStates) return fail("inkling block stack is too deep");
    }

    const bool baked = !dense && opts.bake_bits != 0;
    if (!dense) {
        StoreConfig sc;
        // A baked model never reads the checkpoint's expert bytes again, so the
        // store is only a bookkeeping shell: no slots, no streaming, no eviction.
        sc.paged = baked ? false : paged;
        sc.zero_copy = baked ? true : zero_copy;
        sc.n_slots = slots;
        sc.evict = opts.evict;
        // No-cache reads only mean something on a copied, paged slot.
        sc.direct = !baked && opts.direct_io && sc.paged && !sc.zero_copy;
        if (opts.direct_io && !sc.direct) {
            std::fprintf(stderr,
                         "direct reads: need --paged and --copy, ignored in this mode\n");
        }
        if (!store_.init(gguf_, experts_, arena_, sc, err, err_len)) {
            return fail("expert store init failed");
        }
        // A paged miss is copied as 128 KiB chunks over this pool.
        store_.attach_pool(&pool_);
    }
    if (baked) {
        // Re-pack every expert slab into RAM once. Refused (not downgraded) when
        // it does not fit, so a half-baked store can never serve tokens.
        if (!bake_.init(experts_, opts.bake_bits, &pool_, err, err_len)) return false;
    }

    if (!resolve_tensors(err, err_len)) return fail("tensor binding failed");

    // Expert-residence experiment (env-gated, cache-only). Counting is free when
    // the table is empty; pinning keeps the most-selected experts resident.
    if (!expert_count_path_.empty() || !expert_pin_spec_.empty() ||
        std::getenv("MOKSHA_EXPERT_COUNT") || std::getenv("MOKSHA_EXPERT_PIN"))
        expert_hits_.assign(static_cast<u64>(cfg_.n_layer) * std::max<u32>(1, cfg_.n_expert), 0);
    if (!expert_pin_spec_.empty() || std::getenv("MOKSHA_EXPERT_PIN")) apply_expert_pins();

    // Activations. x_ holds the whole prefill batch: forward_batch() writes
    // x_ + t*n_embd for every token in the chunk, so sizing it for one token
    // let a 60-token chunk run hundreds of KB past its end -- straight through
    // proj_/q_/k_/v_/scores_/kbuf_/vbuf_ and the batch panels themselves. With
    // the token loop running in parallel that is an order-dependent race, which
    // is why prefill was reproducible at one thread and not at sixteen.
    // Test hook: MOKSHA_PREFILL_BATCH=N clamps the chunk size, so one binary can
    // run the batched path (N=256), a mixed path (N=16) and the per-token path
    // (N=1) against each other. That A/B is how the batched logits were checked
    // bit for bit; it must be set before this allocation, which sizes x_ by it.
    // The cap is 256 because that is what the panels below are reserved at.
    if (const char* pb = std::getenv("MOKSHA_PREFILL_BATCH")) {
        const int v = std::atoi(pb);
        if (v > 0) prefill_batch_max_ = static_cast<u32>(std::min(v, 256));
    }
    if (const char* dp = std::getenv("MOKSHA_LAYER_DUMP")) {
        dump_path_ = dp;
        dump_pos_ = 1;
        dump_layers_ = 2;
        if (const char* v = std::getenv("MOKSHA_LAYER_DUMP_POS")) dump_pos_ = static_cast<u32>(std::atoi(v));
        if (const char* v = std::getenv("MOKSHA_LAYER_DUMP_N")) dump_layers_ = static_cast<u32>(std::atoi(v));
    }
    x_ = arena_.alloc_array<f32>(static_cast<u64>(prefill_batch_max_) * cfg_.n_embd);
    xb_ = arena_.alloc_array<f32>(cfg_.n_embd);
    proj_ = arena_.alloc_array<f32>(cfg_.n_embd);
    moe_out_ = arena_.alloc_array<f32>(cfg_.n_embd);
    down_ = arena_.alloc_array<f32>(cfg_.n_embd);
    q_ = arena_.alloc_array<f32>(q_dim_);
    k_ = arena_.alloc_array<f32>(kv_dim_);
    v_ = arena_.alloc_array<f32>(kv_dim_);
    attn_ = arena_.alloc_array<f32>(q_dim_);
    gu_ = arena_.alloc_array<f32>(n_max_ff_);
    uu_ = arena_.alloc_array<f32>(n_max_ff_);
    act_ = arena_.alloc_array<f32>(n_max_ff_);
    nz_idx_ = arena_.alloc_array<u32>(n_max_ff_);  // ARD Track A sparse down-input
    nz_val_ = arena_.alloc_array<f32>(n_max_ff_);
    if (!dense) {
        gu2_ = arena_.alloc_array<f32>(static_cast<u64>(kMaxRoute) * n_max_ff_);
        uu2_ = arena_.alloc_array<f32>(static_cast<u64>(kMaxRoute) * n_max_ff_);
        act2_ = arena_.alloc_array<f32>(static_cast<u64>(kMaxRoute) * n_max_ff_);
        down2_ = arena_.alloc_array<f32>(static_cast<u64>(kMaxRoute) * cfg_.n_embd);
        if (!gu2_ || !uu2_ || !act2_ || !down2_) return fail("out of arena for fused expert scratch");
    }
    // Dense models have no experts; allocate one slot so the pointers stay valid
    // (arena allocations of size 0 return null).
    router_ = arena_.alloc_array<f32>(std::max<u32>(1, cfg_.n_expert));
    used_ = arena_.alloc_array<u8>(std::max<u32>(1, cfg_.n_expert));
    logits_ = arena_.alloc_array<f32>(cfg_.n_vocab);
    scores_ = arena_.alloc_array<f32>(static_cast<u64>(n_ctx_ + 1) * nt);  // +1 for sink logit
    // Batch-attention scores: per worker, `rep` query heads each with n_ctx+1.
    {
        const u32 rep = cfg_.n_head / std::max<u32>(1, cfg_.n_head_kv);
        bscores_ = arena_.alloc_array<f32>(static_cast<u64>(n_ctx_ + 1) * rep * nt);
    }
    kbuf_ = arena_.alloc_array<f32>(static_cast<u64>(nt) * cfg_.n_head_dim);
    vbuf_ = arena_.alloc_array<f32>(static_cast<u64>(nt) * cfg_.n_head_dim);
    // Batched-prefill panels (dense standard decoders only). Sized to the batch
    // cap; forward_batch() chunks larger prompts to this width.
    {
        const u32 B = prefill_batch_max_;
        // Widest row any batched stage writes: the dense FFN, the routed expert
        // width, or a hybrid model's conv/gate projection (which is wider than
        // an expert). Sizing on the expert width alone overruns on qwen35moe.
        const u32 conv_dim = 2u * cfg_.ssm_n_group * cfg_.ssm_d_state + cfg_.ssm_d_inner;
        const u32 panel = std::max(std::max(n_max_ff_, cfg_.n_ff), std::max(conv_dim, cfg_.ssm_d_inner));
        bx_ = arena_.alloc_array<f32>(static_cast<u64>(B) * cfg_.n_embd);
        bxb_ = arena_.alloc_array<f32>(static_cast<u64>(B) * cfg_.n_embd);
        bq_ = arena_.alloc_array<f32>(static_cast<u64>(B) * q_dim_);
        bk_ = arena_.alloc_array<f32>(static_cast<u64>(B) * kv_dim_);
        bv_ = arena_.alloc_array<f32>(static_cast<u64>(B) * kv_dim_);
        battn_ = arena_.alloc_array<f32>(static_cast<u64>(B) * q_dim_);
        bproj_ = arena_.alloc_array<f32>(static_cast<u64>(B) * cfg_.n_embd);
        bgu_ = arena_.alloc_array<f32>(static_cast<u64>(B) * panel);
        buu_ = arena_.alloc_array<f32>(static_cast<u64>(B) * panel);
        bact_ = arena_.alloc_array<f32>(static_cast<u64>(B) * panel);
        bdown_ = arena_.alloc_array<f32>(static_cast<u64>(B) * cfg_.n_embd);
        if (!bx_ || !bxb_ || !bq_ || !bk_ || !bv_ || !battn_ || !bproj_ || !bgu_ || !buu_ ||
            !bact_ || !bdown_)
            return fail("out of arena for batched-prefill panels");
    }
    pred_ = arena_.alloc_array<u32>(kMaxRoute);
    route_lists_ = arena_.alloc_array<u32*>(cfg_.n_layer);
    route_counts_ = arena_.alloc_array<u32>(cfg_.n_layer);
    if (!x_ || !xb_ || !proj_ || !moe_out_ || !down_ || !q_ || !k_ || !v_ || !attn_ || !gu_ ||
        !uu_ || !act_ || !router_ || !used_ || !logits_ || !scores_ || !kbuf_ || !vbuf_ ||
        !pred_ || !route_lists_ || !route_counts_) {
        return fail("out of arena for activations");
    }
    std::memset(route_counts_, 0, static_cast<u64>(cfg_.n_layer) * sizeof(u32));
    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        route_lists_[l] = arena_.alloc_array<u32>(kMaxRoute);
        if (!route_lists_[l]) return fail("out of arena for route tables");
    }
    // Prefill expert grouping (off unless asked for; the README records why: it
    // removes a third of the expert bytes and no measurable time on this box).
    // The union bitmap and the staged list are sized once here, so the prefill
    // path allocates nothing.
    group_prefill_ = [] {
        const char* e = std::getenv("MOKSHA_PREFILL_GROUP");
        return e && *e && *e != '0';
    }();
    // Tokens per expert weight read in the prefill expert step (1 = off). Above
    // the 4 the grouped kernel has, the group runs as 4-token tiles with the
    // expert pinned, so the device read falls to one per group.
    // MOKSHA_PREFILL_EXPERT_GROUP overrides it.
    expert_group_ = 4;
    if (const char* e = std::getenv("MOKSHA_PREFILL_EXPERT_GROUP")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 64) expert_group_ = static_cast<u32>(v);
    }
    if (!dense) {
        stage_seen_ = static_cast<u8*>(arena_.alloc0(std::max<u32>(1, cfg_.n_expert), 64));
        stage_list_ = arena_.alloc_array<u32>(kStageMax);
        if (!stage_seen_ || !stage_list_) return fail("out of arena for expert staging");
    }

    // Post-prefill warm-up bitmap (one byte per (layer,expert)).
    if (opts_.warm && !dense) {
        warm_map_ = static_cast<u8*>(arena_.alloc0(
            static_cast<u64>(cfg_.n_layer) * cfg_.n_expert, 64));
        if (!warm_map_) return fail("out of arena for warm map");
        dec_map_ = static_cast<u8*>(arena_.alloc0(
            static_cast<u64>(cfg_.n_layer) * cfg_.n_expert, 64));
        if (!dec_map_) return fail("out of arena for decode census");
    }
    std::memset(logits_, 0, static_cast<u64>(cfg_.n_vocab) * sizeof(f32));

    stats_.arena_bytes = arena_.used();
    stats_.bake_bytes = bake_.bytes();
    stats_.bake_s = bake_.seconds();
    stats_.kv_bytes = kv_.bytes();
    stats_.slot_bytes = slot_bytes;
    stats_.slots = paged && !zero_copy ? slots : 0;
    stats_.budget_bytes = budget;
    stats_.dense_bytes = dense_bytes;
    stats_.load_s = 0;
    stats_.tokens = 0;
    pos_ = 0;
    pred_n_ = 0;

    if (opts_.telemetry) telemetry().open(opts_.telemetry);
    ready_ = true;
    return true;
}

void Engine::unload() {
    ready_ = false;
    if (dense_probe_fp_) {
        std::fclose(dense_probe_fp_);
        dense_probe_fp_ = nullptr;
    }
    prefilling_ = decoding_ = false;
    pool_.shutdown();
    bake_.reset();
    store_.reset();
    logical_ = LogicalCache{};
    experts_ = ExpertIndex{};
    tok_ = Tokenizer{};
    gguf_.close();
    arena_.release();
    meta_arena_.release();
    layers_ = nullptr;
    tok_embd_ = Mat{};
    out_w_ = Mat{};
    out_norm_ = nullptr;
    x_ = xb_ = proj_ = moe_out_ = down_ = q_ = k_ = v_ = attn_ = nullptr;
    gu_ = uu_ = act_ = router_ = nullptr;
    used_ = nullptr;
    logits_ = scores_ = bscores_ = nullptr;
    kbuf_ = vbuf_ = nullptr;
    bx_ = bxb_ = bq_ = bk_ = bv_ = battn_ = bproj_ = bgu_ = buu_ = bact_ = bdown_ = nullptr;
    pred_ = nullptr;
    route_lists_ = nullptr;
    route_counts_ = nullptr;
    mla_cache_ = mla_qabs_ = mla_acc_ = mla_kvc_ = mla_scores_ = mla_wb_ = nullptr;
    qg_full_ = ssm_qkv_ = ssm_z_ = ssm_beta_ = ssm_alpha_ = ssm_g_ = nullptr;
    ssm_q_ = ssm_k_ = ssm_v_ = ssm_o_ = nullptr;
    conv_state_ = ssm_state_ = nullptr;
    conv_state_bytes_ = ssm_state_bytes_ = 0;
    nm_zxBCdt_ = nm_conv_ = nm_y_ = nm_state_ = nm_conv_state_ = nullptr;
    nm_state_bytes_ = nm_conv_state_bytes_ = 0;
    ink_stack_ = ink_bank_ = ink_pre_ = ink_hold_ = ink_prev_ = nullptr;
    ink_in_ = ink_mix_ = ink_msgs_ = ink_tmp_ = nullptr;
    ink_rel_ = ink_sink_ = ink_rel_bias_ = nullptr;
    ink_ctx_ = ink_gate_ = ink_guc_ = ink_kbuf_ = ink_vbuf_ = ink_scores_ = ink_hist_ = nullptr;
    ink_hist_bytes_ = 0;
    ink_stack_n_ = 0;
    hadamard_signs_ = nullptr;
    has_hadamard_ = false;
    q_dim_ = kv_dim_ = n_ctx_ = pos_ = 0;
    sidecar_hot_ = nullptr;
    sidecar_n_ = 0;
    loops_ = 1;
    loop_begin_ = loop_end_ = kv_slots_ = 0;
    n_max_ff_ = 0;
    cfg_ = ModelConfig{};
    stats_ = EngineStats{};
    out_tied_ = false;
}

void Engine::vector_from_tensor(const GgufTensor* t, f32*& dst, u32 expect) {
    dst = nullptr;
    if (!t || !expect) return;
    dst = arena_.alloc_array<f32>(expect);
    if (!dst) return;
    const u32 n = static_cast<u32>(std::min<u64>(expect, t->n_elements));
    kern::dequant_row(t->type, t->data, dst, n);
    for (u32 i = n; i < expect; ++i) dst[i] = 0.0f;
}

bool Engine::resolve_gemma4_tensors(char* err, u64 err_len) {
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "engine: %s", msg);
        return false;
    };
    auto bind = [&](const GgufTensor* t, Mat& m, u32 cols, u32 rows, const char* what) -> bool {
        if (!t) {
            if (err && err_len) std::snprintf(err, err_len, "engine: missing %s", what);
            return false;
        }
        const u64 got_rows = t->n_dims >= 2 ? t->ne[1] : 1;
        if (t->n_dims < 1 || t->ne[0] != cols || got_rows != rows) {
            if (err && err_len)
                std::snprintf(err, err_len, "engine: %s shape mismatch (got %llux%llu)", what,
                              static_cast<unsigned long long>(t->ne[0]),
                              static_cast<unsigned long long>(t->ne[1]));
            return false;
        }
        m.p = t->data;
        m.t = t->type;
        m.cols = cols;
        m.rows = rows;
        return true;
    };

    const GgufTensor* te = gguf_.tensor("token_embd.weight");
    if (!te || te->ne[0] != cfg_.n_embd) return fail("missing token_embd.weight");
    tok_embd_ = Mat{te->data, te->type, static_cast<u32>(te->ne[1]), static_cast<u32>(te->ne[0])};

    const GgufTensor* ow = gguf_.tensor("output.weight");
    if (ow) {
        if (!bind(ow, out_w_, cfg_.n_embd, cfg_.n_vocab, "output")) return false;
        out_tied_ = false;
    } else {
        out_w_ = tok_embd_;
        out_tied_ = true;
    }
    vector_from_tensor(gguf_.tensor("output_norm.weight"), out_norm_, cfg_.n_embd);
    if (!out_norm_) return fail("missing output_norm.weight");

    const u32 ple_w = cfg_.n_embd_per_layer * cfg_.n_layer;
    if (cfg_.n_embd_per_layer) {
        if (!bind(gguf_.tensor("per_layer_token_embd.weight"), g_ple_tok_embd_, ple_w,
                  cfg_.n_vocab, "per_layer_token_embd"))
            return false;
        if (!bind(gguf_.tensor("per_layer_model_proj.weight"), g_ple_model_proj_, cfg_.n_embd,
                  ple_w, "per_layer_model_proj"))
            return false;
        vector_from_tensor(gguf_.tensor("per_layer_proj_norm.weight"), g_ple_proj_norm_,
                           cfg_.n_embd_per_layer);
        if (!g_ple_proj_norm_) return fail("missing per_layer_proj_norm.weight");
    }
    if (cfg_.n_rot) {
        vector_from_tensor(gguf_.tensor("rope_freqs.weight"), g_rope_freqs_, cfg_.n_rot / 2);
        if (!g_rope_freqs_) return fail("missing rope_freqs.weight");
    }

    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        Layer& L = layers_[l];
        char nm[160];
        const u32 hd = cfg_.layer_head_dim[l];
        const u32 q_dim = cfg_.n_head * hd;
        const u32 kv_dim = cfg_.layer_n_head_kv[l] * hd;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", l);
        vector_from_tensor(gguf_.tensor(nm), L.attn_norm, cfg_.n_embd);
        std::snprintf(nm, sizeof(nm), "blk.%u.post_attention_norm.weight", l);
        vector_from_tensor(gguf_.tensor(nm), L.attn_post_norm, cfg_.n_embd);
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_norm.weight", l);
        vector_from_tensor(gguf_.tensor(nm), L.ffn_norm, cfg_.n_embd);
        std::snprintf(nm, sizeof(nm), "blk.%u.post_ffw_norm.weight", l);
        vector_from_tensor(gguf_.tensor(nm), L.ffn_post_norm, cfg_.n_embd);
        if (!L.attn_norm || !L.attn_post_norm || !L.ffn_norm || !L.ffn_post_norm)
            return fail("missing gemma4 layer norms");

        const bool has_kv = cfg_.layer_has_kv[l];
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_qkv.weight", l);
        const GgufTensor* qkv = has_kv ? gguf_.tensor(nm) : nullptr;
        if (qkv) {
            // Fused [Q; K; V] projection (some Gemma 4 conversions).
            if (!bind(qkv, L.wqkv, cfg_.n_embd, q_dim + 2u * kv_dim, "attn_qkv")) return false;
        } else {
            std::snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", l);
            if (!bind(gguf_.tensor(nm), L.wq, cfg_.n_embd, q_dim, "attn_q")) return false;
            if (has_kv) {
                std::snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", l);
                if (!bind(gguf_.tensor(nm), L.wk, cfg_.n_embd, kv_dim, "attn_k")) return false;
                std::snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", l);
                if (gguf_.tensor(nm)) {
                    if (!bind(gguf_.tensor(nm), L.wv, cfg_.n_embd, kv_dim, "attn_v")) return false;
                } else {
                    L.wv = L.wk;  // no v_proj: the reference uses K as V
                }
            }
        }
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", l);
        if (!bind(gguf_.tensor(nm), L.wo, q_dim, cfg_.n_embd, "attn_output")) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", l);
        vector_from_tensor(gguf_.tensor(nm), L.q_norm, hd);
        if (has_kv) {
            std::snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", l);
            vector_from_tensor(gguf_.tensor(nm), L.k_norm, hd);
            if (!L.k_norm) return fail("missing gemma4 k norm");
        }
        if (!L.q_norm) return fail("missing gemma4 q norm");

        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate.weight", l);
        const GgufTensor* fg = gguf_.tensor(nm);
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_up.weight", l);
        const GgufTensor* fu = gguf_.tensor(nm);
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", l);
        const GgufTensor* fd = gguf_.tensor(nm);
        if (!fg || !fu || !fd) return fail("missing gemma4 FFN tensors");
        const u32 ff = static_cast<u32>(fu->ne[1]);
        if (!bind(fg, L.ffn_gate, cfg_.n_embd, ff, "ffn_gate") ||
            !bind(fu, L.ffn_up, cfg_.n_embd, ff, "ffn_up") ||
            !bind(fd, L.ffn_down, ff, cfg_.n_embd, "ffn_down"))
            return false;
        L.has_dense_ffn = true;
        if (ff > n_max_ff_) n_max_ff_ = ff;

        if (cfg_.n_expert) {
            std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp.weight", l);
            const GgufTensor* gi = gguf_.tensor(nm);
            if (gi) {
                if (!bind(gi, L.gate_inp, cfg_.n_embd, cfg_.n_expert, "ffn_gate_inp"))
                    return false;
                std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp.scale", l);
                vector_from_tensor(gguf_.tensor(nm), L.gate_inp_scale, cfg_.n_embd);
                std::snprintf(nm, sizeof(nm), "blk.%u.pre_ffw_norm_2.weight", l);
                vector_from_tensor(gguf_.tensor(nm), L.ffn_pre_norm_2, cfg_.n_embd);
                std::snprintf(nm, sizeof(nm), "blk.%u.post_ffw_norm_1.weight", l);
                vector_from_tensor(gguf_.tensor(nm), L.ffn_post_norm_1, cfg_.n_embd);
                std::snprintf(nm, sizeof(nm), "blk.%u.post_ffw_norm_2.weight", l);
                vector_from_tensor(gguf_.tensor(nm), L.ffn_post_norm_2, cfg_.n_embd);
                std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_up_exps.weight", l);
                L.gate_up_exps = gguf_.tensor(nm);
                std::snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.weight", l);
                L.down_exps = gguf_.tensor(nm);
                if (!L.gate_up_exps || !L.down_exps)
                    return fail("gemma4 MoE expects fused ffn_gate_up_exps");
                const u32 e_ff = static_cast<u32>(L.gate_up_exps->ne[1] / 2);
                if (2u * e_ff > n_max_ff_) n_max_ff_ = 2u * e_ff;
                std::snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.scale", l);
                vector_from_tensor(gguf_.tensor(nm), L.down_exps_scale, cfg_.n_expert);
                if (!L.gate_inp_scale || !L.ffn_pre_norm_2 || !L.ffn_post_norm_1 ||
                    !L.ffn_post_norm_2)
                    return fail("missing gemma4 MoE tensors");
            }
        }

        if (cfg_.n_embd_per_layer) {
            std::snprintf(nm, sizeof(nm), "blk.%u.inp_gate.weight", l);
            if (!bind(gguf_.tensor(nm), L.g_inp_gate, cfg_.n_embd, cfg_.n_embd_per_layer,
                      "inp_gate"))
                return false;
            std::snprintf(nm, sizeof(nm), "blk.%u.proj.weight", l);
            if (!bind(gguf_.tensor(nm), L.g_proj, cfg_.n_embd_per_layer, cfg_.n_embd, "proj"))
                return false;
            std::snprintf(nm, sizeof(nm), "blk.%u.post_norm.weight", l);
            vector_from_tensor(gguf_.tensor(nm), L.g_post_norm, cfg_.n_embd);
            if (!L.g_post_norm) return fail("missing gemma4 per-layer post norm");
        }
        std::snprintf(nm, sizeof(nm), "blk.%u.layer_output_scale.weight", l);
        if (const GgufTensor* os = gguf_.tensor(nm)) {
            if (os->n_elements >= 1)
                L.out_scale = reinterpret_cast<const f32*>(os->data)[0];
        } else {
            L.out_scale = 1.0f;
        }
    }
    return true;
}

bool Engine::resolve_tensors(char* err, u64 err_len) {
    if (cfg_.is_gemma4) return resolve_gemma4_tensors(err, err_len);
    if (cfg_.is_inkling) return resolve_inkling_tensors(err, err_len);
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "engine: %s", msg);
        return false;
    };

    const GgufTensor* te = gguf_.tensor("token_embd.weight");
    if (!te || te->ne[0] != cfg_.n_embd) return fail("missing token_embd.weight");
    tok_embd_ = Mat{te->data, te->type, static_cast<u32>(te->ne[1]), static_cast<u32>(te->ne[0])};

    const GgufTensor* ow = gguf_.tensor("output.weight");
    if (ow) {
        if (ow->ne[0] != cfg_.n_embd || ow->ne[1] != cfg_.n_vocab) {
            return fail("output.weight shape mismatch");
        }
        out_w_ = Mat{ow->data, ow->type, static_cast<u32>(ow->ne[1]), static_cast<u32>(ow->ne[0])};
        out_tied_ = false;
    } else {
        out_w_ = tok_embd_;
        out_tied_ = true;
    }

    const GgufTensor* on = gguf_.tensor("output_norm.weight");
    if (on) {
        vector_from_tensor(on, out_norm_, cfg_.n_embd);
        if (!out_norm_) return fail("out of arena for output_norm");
    } else if (!cfg_.is_qwen4exp) {
        // qwen4exp normalises through output_hc_norm instead.
        return fail("missing output_norm.weight");
    }

    auto bind = [&](const GgufTensor* t, Mat& m, u32 cols, u32 rows, const char* what) -> bool {
        if (!t) {
            if (err && err_len) std::snprintf(err, err_len, "engine: missing %s", what);
            return false;
        }
        const u64 got_rows = t->n_dims >= 2 ? t->ne[1] : 1;  // 1-D vectors are 1-row
        if (t->n_dims < 1 || t->ne[0] != cols || got_rows != rows) {
            if (err && err_len) {
                std::snprintf(err, err_len, "engine: %s shape mismatch (got %llux%llu)", what,
                              static_cast<unsigned long long>(t->ne[0]),
                              static_cast<unsigned long long>(t->ne[1]));
            }
            return false;
        }
        m.p = t->data;
        m.t = t->type;
        m.cols = cols;
        m.rows = rows;
        return true;
    };

    // Optional shared expert (deepseek2-style). The MLA branch below returns
    // early, so it must call this too; the generic path calls it after the
    // dense/MoE router binding.
    auto bind_shexp = [&](u32 l, Layer& L) -> bool {
        char nm[160];
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_up_shexp.weight", l);
        const GgufTensor* su = gguf_.tensor(nm);
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_down_shexp.weight", l);
        const GgufTensor* sd = gguf_.tensor(nm);
        if (!su || !sd) return true;  // no shared expert
        const u32 ff = static_cast<u32>(su->ne[1]);
        if (!bind(su, L.shexp_up, cfg_.n_embd, ff, "ffn_up_shexp") ||
            !bind(sd, L.shexp_down, ff, cfg_.n_embd, "ffn_down_shexp")) {
            return fail("shared expert shape mismatch");
        }
        // The gate is optional: nemotron_h_moe's shared expert is SiLU(up).
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_shexp.weight", l);
        if (const GgufTensor* sg = gguf_.tensor(nm)) {
            if (!bind(sg, L.shexp_gate, cfg_.n_embd, ff, "ffn_gate_shexp")) return false;
        }
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp_shexp.weight", l);
        const GgufTensor* sr = gguf_.tensor(nm);
        if (sr && !bind(sr, L.shexp_router, cfg_.n_embd, 1, "ffn_gate_inp_shexp")) return false;
        L.has_shexp = true;
        if (ff > n_max_ff_) n_max_ff_ = ff;
        return true;
    };

    if (cfg_.is_qwen4exp) {
        auto bind2 = [&](const char* n, Mat& m) -> bool {
            const GgufTensor* t = gguf_.tensor(n);
            if (!t || t->n_dims < 2) return true;
            return bind(t, m, static_cast<u32>(t->ne[0]), static_cast<u32>(t->ne[1]), n);
        };
        if (!bind2("per_layer_token_embd.weight", ple_per_layer_embd) ||
            !bind2("ple_conv1d.weight", ple_conv1d) ||
            !bind2("ple_key.weight", ple_key) ||
            !bind2("ple_value.weight", ple_value) ||
            !bind2("ple_query.weight", ple_query) ||
            !bind2("output_hc_up.weight", output_hc_up) ||
            !bind2("output_hc_down.weight", output_hc_down))
            return false;
        vector_from_tensor(gguf_.tensor("ple_norm_conv.weight"), ple_norm_conv, cfg_.ple_embd_per_layer);
        vector_from_tensor(gguf_.tensor("ple_norm_key.weight"), ple_norm_key, cfg_.ple_embd_per_layer);
        vector_from_tensor(gguf_.tensor("ple_norm_query.weight"), ple_norm_query, cfg_.ple_embd_per_layer);
        vector_from_tensor(gguf_.tensor("output_hc_norm.weight"), output_hc_norm,
                           cfg_.hc_count * cfg_.n_embd);
        if (!ple_per_layer_embd.p) return fail("missing qwen4exp per_layer_token_embd");
    }

    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        Layer& L = layers_[l];
        char name[160];

        std::snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l);
        vector_from_tensor(gguf_.tensor(name), L.attn_norm, cfg_.n_embd);
        std::snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l);
        vector_from_tensor(gguf_.tensor(name), L.ffn_norm, cfg_.n_embd);
        if (!L.ffn_norm) {
            // gpt-oss names it post_attention_norm.
            std::snprintf(name, sizeof(name), "blk.%u.post_attention_norm.weight", l);
            vector_from_tensor(gguf_.tensor(name), L.ffn_norm, cfg_.n_embd);
        }
        if (!L.attn_norm || !L.ffn_norm) {
            if (cfg_.is_qwen4exp) {
                // qwen4exp normalises through hc_attn_norm / hc_ffn_norm.
            } else if (cfg_.is_nemotron_h && L.attn_norm && !L.ffn_norm) {
                // nemotron_h reuses attn_norm for its FFN blocks.
                L.ffn_norm = L.attn_norm;
            } else {
                return fail("missing layer norms");
            }
        }
        // bitnet: optional sub-norms on the attention and SwiGLU outputs.
        std::snprintf(name, sizeof(name), "blk.%u.attn_sub_norm.weight", l);
        vector_from_tensor(gguf_.tensor(name), L.attn_sub_norm, cfg_.n_embd);
        std::snprintf(name, sizeof(name), "blk.%u.ffn_sub_norm.weight", l);
        vector_from_tensor(gguf_.tensor(name), L.ffn_sub_norm, cfg_.n_ff);

        // gpt-oss per-head attention sinks.
        if (cfg_.has_attn_sinks) {
            std::snprintf(name, sizeof(name), "blk.%u.attn_sinks.weight", l);
            vector_from_tensor(gguf_.tensor(name), L.attn_sinks, cfg_.n_head);
        }

        // deepseek2 MLA: low-rank compressed-KV attention projections.
        if (cfg_.is_mla) {
            const u32 nope = cfg_.head_k - cfg_.n_rot;
            const u32 q_dim_mla = cfg_.n_head * cfg_.head_k;
            const u32 kvb_cols = cfg_.n_head * (nope + cfg_.head_v);
            std::snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
            if (!bind(gguf_.tensor(name), L.wq, cfg_.n_embd, q_dim_mla, "attn_q")) return false;
            std::snprintf(name, sizeof(name), "blk.%u.attn_kv_a_mqa.weight", l);
            if (!bind(gguf_.tensor(name), L.wkv_a, cfg_.n_embd, cfg_.kv_lora + cfg_.n_rot, "attn_kv_a_mqa")) return false;
            std::snprintf(name, sizeof(name), "blk.%u.attn_kv_a_norm.weight", l);
            vector_from_tensor(gguf_.tensor(name), L.kv_a_norm, cfg_.kv_lora);
            std::snprintf(name, sizeof(name), "blk.%u.attn_kv_b.weight", l);
            if (!bind(gguf_.tensor(name), L.wkv_b, cfg_.kv_lora, kvb_cols, "attn_kv_b")) return false;
            std::snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
            if (!bind(gguf_.tensor(name), L.wo, cfg_.n_head * cfg_.head_v, cfg_.n_embd, "attn_output")) return false;
            // FFN (dense for leading_dense layers, else MoE).
            if (cfg_.n_expert && l >= cfg_.leading_dense) {
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.weight", l);
                const GgufTensor* gi = gguf_.tensor(name);
                if (!gi) return fail("missing ffn_gate_inp.weight (metadata says MoE)");
                if (!bind(gi, L.gate_inp, cfg_.n_embd, cfg_.n_expert, "ffn_gate_inp")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.bias", l);
                vector_from_tensor(gguf_.tensor(name), L.gate_inp_bias, cfg_.n_expert);
            } else {
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
                const GgufTensor* fg = gguf_.tensor(name);
                std::snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
                const GgufTensor* fu = gguf_.tensor(name);
                std::snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
                const GgufTensor* fd = gguf_.tensor(name);
                if (!fg || !fu || !fd) return fail("missing dense FFN tensors (ffn_gate/up/down)");
                const u32 ff = static_cast<u32>(fg->ne[1]);
                if (!bind(fg, L.ffn_gate, cfg_.n_embd, ff, "ffn_gate") ||
                    !bind(fu, L.ffn_up, cfg_.n_embd, ff, "ffn_up") ||
                    !bind(fd, L.ffn_down, ff, cfg_.n_embd, "ffn_down")) return false;
                L.has_dense_ffn = true;
                if (ff > n_max_ff_) n_max_ff_ = ff;
            }
            if (!bind_shexp(l, L)) return false;
            continue;
        }

        if (cfg_.is_qwen4exp) {
            auto bind2 = [&](const char* n, Mat& m) -> bool {
                const GgufTensor* t = gguf_.tensor(n);
                if (!t || t->n_dims < 2) return true;
                return bind(t, m, static_cast<u32>(t->ne[0]), static_cast<u32>(t->ne[1]), n);
            };
            char nm[64];
            std::snprintf(nm, sizeof(nm), "blk.%u.hc_attn_up.weight", l);
            if (!bind2(nm, L.hc_attn_up)) return false;
            std::snprintf(nm, sizeof(nm), "blk.%u.hc_attn_down_inject.weight", l);
            if (!bind2(nm, L.hc_attn_down_inject)) return false;
            std::snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_up.weight", l);
            if (!bind2(nm, L.hc_ffn_up)) return false;
            std::snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_down_inject.weight", l);
            if (!bind2(nm, L.hc_ffn_down_inject)) return false;
            std::snprintf(nm, sizeof(nm), "blk.%u.hc_attn_norm.weight", l);
            vector_from_tensor(gguf_.tensor(nm), L.hc_attn_norm, cfg_.hc_count * cfg_.n_embd);
            std::snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_norm.weight", l);
            vector_from_tensor(gguf_.tensor(nm), L.hc_ffn_norm, cfg_.hc_count * cfg_.n_embd);
            std::snprintf(nm, sizeof(nm), "blk.%u.attn_qkv_gate.weight", l);
            if (gguf_.tensor(nm)) {
                if (!bind2(nm, L.wqkv_gate_fused)) return false;
                std::snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.weight", l);
                if (!bind2(name, L.ssm_conv1d)) return false;
                std::snprintf(name, sizeof(name), "blk.%u.ssm_dt.bias", l);
                vector_from_tensor(gguf_.tensor(name), L.ssm_dt, cfg_.ssm_dt_rank);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_a", l);
                vector_from_tensor(gguf_.tensor(name), L.ssm_a, cfg_.ssm_dt_rank);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_norm.weight", l);
                vector_from_tensor(gguf_.tensor(name), L.ssm_norm, cfg_.ssm_d_state);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_out.weight", l);
                if (!bind2(name, L.ssm_out)) return false;
                std::snprintf(name, sizeof(name), "blk.%u.ssm_beta_alpha.weight", l);
                if (!bind2(name, L.ssm_beta_alpha)) return false;
            } else {
                std::snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
                if (!bind2(name, L.wq)) return false;
                std::snprintf(name, sizeof(name), "blk.%u.attn_k.weight", l);
                if (!bind2(name, L.wk)) return false;
                std::snprintf(name, sizeof(name), "blk.%u.attn_v.weight", l);
                if (!bind2(name, L.wv)) return false;
                std::snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
                if (!bind2(name, L.wo)) return false;
                std::snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", l);
                vector_from_tensor(gguf_.tensor(name), L.q_norm, cfg_.n_head_dim);
                std::snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", l);
                vector_from_tensor(gguf_.tensor(name), L.k_norm, cfg_.n_head_dim);
                std::snprintf(name, sizeof(name), "blk.%u.indexer_q_proj.weight", l);
                if (!bind2(name, L.indexer_q)) return false;
                std::snprintf(name, sizeof(name), "blk.%u.indexer_k_proj.weight", l);
                if (!bind2(name, L.indexer_k)) return false;
                std::snprintf(name, sizeof(name), "blk.%u.indexer_q_norm.weight", l);
                vector_from_tensor(gguf_.tensor(name), L.indexer_q_norm, cfg_.indexer_head_size);
                std::snprintf(name, sizeof(name), "blk.%u.indexer_k_norm.weight", l);
                vector_from_tensor(gguf_.tensor(name), L.indexer_k_norm, cfg_.indexer_head_size);
            }
            std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.weight", l);
            const GgufTensor* gi = gguf_.tensor(name);
            if (gi) {
                if (!bind(gi, L.gate_inp, cfg_.n_embd, cfg_.n_expert, "ffn_gate_inp")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.bias", l);
                vector_from_tensor(gguf_.tensor(name), L.gate_inp_bias, cfg_.n_expert);
            }
            if (!bind_shexp(l, L)) return false;
            continue;
        }

        // qwen35 Gated DeltaNet hybrid: recurrent layers carry the SSM tensors,
        // every full_attn_interval-th layer is a gated full-attention block.
        if (cfg_.is_qwen35) {
            const u32 hd = cfg_.n_head_dim;
            const bool is_recr = ((l + 1) % cfg_.full_attn_interval) != 0;
            if (is_recr) {
                const u32 key_dim = cfg_.ssm_n_group * cfg_.ssm_d_state;
                const u32 value_dim = cfg_.ssm_d_inner;
                const u32 conv_dim = 2u * key_dim + value_dim;
                std::snprintf(name, sizeof(name), "blk.%u.attn_qkv.weight", l);
                if (!bind(gguf_.tensor(name), L.wqkv, cfg_.n_embd, conv_dim, "attn_qkv")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.attn_gate.weight", l);
                if (!bind(gguf_.tensor(name), L.wqkv_gate, cfg_.n_embd, value_dim, "attn_gate")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.weight", l);
                if (!bind(gguf_.tensor(name), L.ssm_conv1d, cfg_.ssm_d_conv, conv_dim, "ssm_conv1d")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.ssm_dt.bias", l);
                vector_from_tensor(gguf_.tensor(name), L.ssm_dt, cfg_.ssm_dt_rank);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_a", l);
                vector_from_tensor(gguf_.tensor(name), L.ssm_a, cfg_.ssm_dt_rank);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_alpha.weight", l);
                if (!bind(gguf_.tensor(name), L.ssm_alpha, cfg_.n_embd, cfg_.ssm_dt_rank, "ssm_alpha")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.ssm_beta.weight", l);
                if (!bind(gguf_.tensor(name), L.ssm_beta, cfg_.n_embd, cfg_.ssm_dt_rank, "ssm_beta")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.ssm_norm.weight", l);
                vector_from_tensor(gguf_.tensor(name), L.ssm_norm, cfg_.ssm_d_state);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_out.weight", l);
                if (!bind(gguf_.tensor(name), L.ssm_out, value_dim, cfg_.n_embd, "ssm_out")) return false;
                // Per-expert FFN bias, if the file has one. The routed weights come
                // from the expert index and this branch skips the generic MoE
                // binding below, so a recurrent layer would otherwise drop it.
                if (cfg_.n_expert) {
                    auto bind_exbias = [&](const char* fmt, Mat& m) {
                        std::snprintf(name, sizeof(name), fmt, l);
                        const GgufTensor* t = gguf_.tensor(name);
                        if (t && t->n_dims >= 2)
                            (void)bind(t, m, static_cast<u32>(t->ne[0]), static_cast<u32>(t->ne[1]),
                                       name);
                    };
                    bind_exbias("blk.%u.ffn_gate_exps.bias", L.gate_exps_bias);
                    bind_exbias("blk.%u.ffn_up_exps.bias", L.up_exps_bias);
                    bind_exbias("blk.%u.ffn_down_exps.bias", L.down_exps_bias);
                }
            } else {
                const u32 qg_dim = 2u * cfg_.n_head * hd;
                const u32 kvh_dim = cfg_.n_head_kv * hd;
                std::snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
                if (!bind(gguf_.tensor(name), L.wq, cfg_.n_embd, qg_dim, "attn_q")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.attn_k.weight", l);
                if (!bind(gguf_.tensor(name), L.wk, cfg_.n_embd, kvh_dim, "attn_k")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.attn_v.weight", l);
                if (!bind(gguf_.tensor(name), L.wv, cfg_.n_embd, kvh_dim, "attn_v")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
                if (!bind(gguf_.tensor(name), L.wo, cfg_.n_head * hd, cfg_.n_embd, "attn_output")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", l);
                vector_from_tensor(gguf_.tensor(name), L.q_norm, hd);
                std::snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", l);
                vector_from_tensor(gguf_.tensor(name), L.k_norm, hd);
            }
            if (cfg_.n_expert && l >= cfg_.leading_dense) {
                // qwen35moe: routed experts (ExpertIndex) + optional shared expert.
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.weight", l);
                const GgufTensor* gi = gguf_.tensor(name);
                if (!gi) return fail("missing ffn_gate_inp.weight (metadata says MoE)");
                if (!bind(gi, L.gate_inp, cfg_.n_embd, cfg_.n_expert, "ffn_gate_inp")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.bias", l);
                vector_from_tensor(gguf_.tensor(name), L.gate_inp_bias, cfg_.n_expert);
                if (!bind_shexp(l, L)) return false;
            } else {
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
                const GgufTensor* fg = gguf_.tensor(name);
                std::snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
                const GgufTensor* fu = gguf_.tensor(name);
                std::snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
                const GgufTensor* fd = gguf_.tensor(name);
                if (!fg || !fu || !fd) return fail("missing dense FFN tensors (ffn_gate/up/down)");
                const u32 ff = static_cast<u32>(fg->ne[1]);
                if (!bind(fg, L.ffn_gate, cfg_.n_embd, ff, "ffn_gate") ||
                    !bind(fu, L.ffn_up, cfg_.n_embd, ff, "ffn_up") ||
                    !bind(fd, L.ffn_down, ff, cfg_.n_embd, "ffn_down")) return false;
                L.has_dense_ffn = true;
                if (ff > n_max_ff_) n_max_ff_ = ff;
            }
            continue;
        }

        // nemotron_h: each layer is an ssm (Mamba2), attention, or FFN block.
        if (cfg_.is_nemotron_h) {
            const u32 d_inner = cfg_.ssm_d_inner;
            const u32 n_group = cfg_.ssm_n_group;
            const u32 d_state = cfg_.ssm_d_state;
            const u32 n_head = cfg_.ssm_dt_rank;
            const u32 conv_dim = d_inner + 2u * n_group * d_state;
            const u32 d_in_proj = 2u * d_inner + 2u * n_group * d_state + n_head;
            char nm[64];
            std::snprintf(nm, sizeof(nm), "blk.%u.ssm_in.weight", l);
            if (gguf_.tensor(nm)) {
                std::snprintf(name, sizeof(name), "blk.%u.ssm_in.weight", l);
                if (!bind(gguf_.tensor(name), L.ssm_in, cfg_.n_embd, d_in_proj, "ssm_in")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.weight", l);
                if (!bind(gguf_.tensor(name), L.ssm_conv1d, cfg_.ssm_d_conv, conv_dim, "ssm_conv1d")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.bias", l);
                vector_from_tensor(gguf_.tensor(name), L.ssm_conv1d_b, conv_dim);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_dt.bias", l);
                vector_from_tensor(gguf_.tensor(name), L.ssm_dt, n_head);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_a", l);
                vector_from_tensor(gguf_.tensor(name), L.ssm_a, n_head);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_d", l);
                vector_from_tensor(gguf_.tensor(name), L.ssm_d, n_head);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_norm.weight", l);
                vector_from_tensor(gguf_.tensor(name), L.ssm_norm, d_inner);
                std::snprintf(name, sizeof(name), "blk.%u.ssm_out.weight", l);
                if (!bind(gguf_.tensor(name), L.ssm_out, d_inner, cfg_.n_embd, "ssm_out")) return false;
                // Per-expert FFN bias, if the file has one. The routed weights come
                // from the expert index and the generic MoE binding below is skipped
                // by this branch, so the bias has to be bound here or a recurrent
                // layer would silently drop it.
                if (cfg_.n_expert) {
                    auto bind_exbias = [&](const char* fmt, Mat& m) {
                        std::snprintf(name, sizeof(name), fmt, l);
                        const GgufTensor* t = gguf_.tensor(name);
                        if (t && t->n_dims >= 2)
                            (void)bind(t, m, static_cast<u32>(t->ne[0]), static_cast<u32>(t->ne[1]),
                                       name);
                    };
                    bind_exbias("blk.%u.ffn_gate_exps.bias", L.gate_exps_bias);
                    bind_exbias("blk.%u.ffn_up_exps.bias", L.up_exps_bias);
                    bind_exbias("blk.%u.ffn_down_exps.bias", L.down_exps_bias);
                }
                continue;  // ssm layer: no attn/ffn
            }
            std::snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", l);
            if (gguf_.tensor(nm)) {
                const u32 hd = cfg_.n_head_dim;
                std::snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
                if (!bind(gguf_.tensor(name), L.wq, cfg_.n_embd, cfg_.n_head * hd, "attn_q")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.attn_k.weight", l);
                if (!bind(gguf_.tensor(name), L.wk, cfg_.n_embd, cfg_.n_head_kv * hd, "attn_k")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.attn_v.weight", l);
                if (!bind(gguf_.tensor(name), L.wv, cfg_.n_embd, cfg_.n_head_kv * hd, "attn_v")) return false;
                std::snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
                if (!bind(gguf_.tensor(name), L.wo, cfg_.n_head * hd, cfg_.n_embd, "attn_output")) return false;
            } else {
                std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.weight", l);
                const GgufTensor* gi = gguf_.tensor(name);
                if (gi) {
                    // nemotron_h_moe: routed experts + optional shared expert.
                    if (!bind(gi, L.gate_inp, cfg_.n_embd, cfg_.n_expert, "ffn_gate_inp")) return false;
                    std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.bias", l);
                    vector_from_tensor(gguf_.tensor(name), L.gate_inp_bias, cfg_.n_expert);
                    if (!bind_shexp(l, L)) return false;
                } else {
                    std::snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
                    const GgufTensor* fu = gguf_.tensor(name);
                    std::snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
                    const GgufTensor* fd = gguf_.tensor(name);
                    if (!fu || !fd) {
                        if (err && err_len) std::snprintf(err, err_len, "engine: missing FFN tensors (ffn_up/down) at layer %u", l);
                        return false;
                    }
                    const u32 ff = static_cast<u32>(fu->ne[1]);
                    if (!bind(fu, L.ffn_up, cfg_.n_embd, ff, "ffn_up") ||
                        !bind(fd, L.ffn_down, ff, cfg_.n_embd, "ffn_down")) return false;
                    L.has_dense_ffn = true;  // no gate: relu² FFN
                    if (ff > n_max_ff_) n_max_ff_ = ff;
                }
            }
            continue;
        }

        std::snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
        if (!bind(gguf_.tensor(name), L.wq, cfg_.n_embd, q_dim_, "attn_q")) return false;
        std::snprintf(name, sizeof(name), "blk.%u.attn_k.weight", l);
        if (!bind(gguf_.tensor(name), L.wk, cfg_.n_embd, kv_dim_, "attn_k")) return false;
        std::snprintf(name, sizeof(name), "blk.%u.attn_v.weight", l);
        if (!bind(gguf_.tensor(name), L.wv, cfg_.n_embd, kv_dim_, "attn_v")) return false;
        std::snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
        if (!bind(gguf_.tensor(name), L.wo, q_dim_, cfg_.n_embd, "attn_output")) return false;

        if (cfg_.n_expert) {
            std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.weight", l);
            const GgufTensor* gi = gguf_.tensor(name);
            if (!gi) return fail("missing ffn_gate_inp.weight (metadata says MoE)");
            if (!bind(gi, L.gate_inp, cfg_.n_embd, cfg_.n_expert, "ffn_gate_inp")) return false;
            std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.bias", l);
            vector_from_tensor(gguf_.tensor(name), L.gate_inp_bias, cfg_.n_expert);
        } else {
            std::snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
            const GgufTensor* fg = gguf_.tensor(name);
            std::snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
            const GgufTensor* fu = gguf_.tensor(name);
            std::snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
            const GgufTensor* fd = gguf_.tensor(name);
            if (!fg || !fu || !fd) return fail("missing dense FFN tensors (ffn_gate/up/down)");
            const u32 ff = static_cast<u32>(fg->ne[1]);
            if (!bind(fg, L.ffn_gate, cfg_.n_embd, ff, "ffn_gate") ||
                !bind(fu, L.ffn_up, cfg_.n_embd, ff, "ffn_up") ||
                !bind(fd, L.ffn_down, ff, cfg_.n_embd, "ffn_down")) {
                return false;
            }
            L.has_dense_ffn = true;
            if (ff > n_max_ff_) n_max_ff_ = ff;
        }

        // Optional per-head QK norms (Qwen3 family).
        std::snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", l);
        vector_from_tensor(gguf_.tensor(name), L.q_norm, cfg_.n_head_dim);
        std::snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", l);
        vector_from_tensor(gguf_.tensor(name), L.k_norm, cfg_.n_head_dim);

        // Optional attention biases (Qwen2 family; gpt-oss adds attn_output.bias).
        std::snprintf(name, sizeof(name), "blk.%u.attn_q.bias", l);
        vector_from_tensor(gguf_.tensor(name), L.bq, q_dim_);
        std::snprintf(name, sizeof(name), "blk.%u.attn_k.bias", l);
        vector_from_tensor(gguf_.tensor(name), L.bk, kv_dim_);
        std::snprintf(name, sizeof(name), "blk.%u.attn_v.bias", l);
        vector_from_tensor(gguf_.tensor(name), L.bv, kv_dim_);
        std::snprintf(name, sizeof(name), "blk.%u.attn_output.bias", l);
        vector_from_tensor(gguf_.tensor(name), L.bo, cfg_.n_embd);

        // gpt-oss: per-expert FFN biases (one bias vector per expert).
        if (cfg_.n_expert) {
            auto bind2 = [&](const char* n, Mat& m) -> void {
                const GgufTensor* t = gguf_.tensor(n);
                if (t && t->n_dims >= 2)
                    (void)bind(t, m, static_cast<u32>(t->ne[0]), static_cast<u32>(t->ne[1]), n);
            };
            std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_exps.bias", l);
            bind2(name, L.gate_exps_bias);
            std::snprintf(name, sizeof(name), "blk.%u.ffn_up_exps.bias", l);
            bind2(name, L.up_exps_bias);
            std::snprintf(name, sizeof(name), "blk.%u.ffn_down_exps.bias", l);
            bind2(name, L.down_exps_bias);
        }

        // Optional shared expert.
        if (!bind_shexp(l, L)) return false;
    }
    return true;
}

void Engine::prefetch_layer(u32 l) {
#if defined(__x86_64__) || defined(_M_X64)
    if (l >= cfg_.n_layer) return;
    const Layer& L = layers_[l];
    auto pf = [](const Mat& m) {
        if (m.p) _mm_prefetch(static_cast<const char*>(m.p), _MM_HINT_T0);
    };
    pf(L.wq); pf(L.wk); pf(L.wv); pf(L.wo);
    pf(L.ffn_gate); pf(L.ffn_up); pf(L.ffn_down);
    if (L.gate_inp.p) pf(L.gate_inp);
#else
    (void)l;
#endif
}

// Rows per task for the fused expert GEMV. Tasks are (expert, chunk) pairs in a
// single pool job, so this sets both the parallelism and how many bytes one
// kernel call streams: k * ceil(rows/chunk) tasks over k whole experts.
u32 moe_chunk(u32 rows, u32 k, u32 threads) {
    // One chunk per thread measured best (and 16-48 are within noise of each
    // other); coarser tasks starve the pool when k < threads. MOKSHA_MOE_SPLIT
    // overrides it for experiments.
    u32 split = threads ? threads : 1;
    if (const char* e = std::getenv("MOKSHA_MOE_SPLIT")) {
        const int v = std::atoi(e);
        if (v > 0) split = static_cast<u32>(v);
    }
    if (split == 0) split = 1;
    return std::max<u32>(1, (rows + split - 1) / split);
}

// True when the integer-dot path can serve this GEMV (quantize + gemv_q).
// K-quants need super-block alignment; legacy Q4_0/Q4_1/Q5_0/Q5_1 need 32.
bool qpath(TensorType t, u32 cols) {
    if (!kern::box::supports_q(t) || cols % QK != 0) return false;
    switch (t) {
        case TensorType::Q4_K:
        case TensorType::Q5_K:
        case TensorType::Q6_K:
        case TensorType::Q2_K:
        case TensorType::Q3_K:
            return cols % QK_K == 0;
        default:
            return true;
    }
}

void Engine::gemv(TensorType t, const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    if (rows == 0 || cols == 0) return;
    const f64 _tg = prof_on() ? now_s() : 0.0;
    const u64 row_bytes = type_row_bytes(t, cols);
    TraceStage* trace = trace_on() ? &trace_stage(prefilling_) : nullptr;
    const f64 trace_t = trace ? now_s() : 0.0;
    auto record_trace = [&]() {
        if (!trace) return;
        TraceMatmul& m = trace->matmul;
        if (t == TensorType::PTQ1_0) {
            m.ptq1_gemv_s += now_s() - trace_t;
            ++m.ptq1_gemv_calls;
            m.ptq1_gemv_bytes += static_cast<u64>(rows) * row_bytes;
            m.ptq1_gemv_products += static_cast<u64>(rows) * cols;
        } else {
            m.other_gemv_s += now_s() - trace_t;
            ++m.other_gemv_calls;
            m.other_gemv_bytes += static_cast<u64>(rows) * row_bytes;
            m.other_gemv_products += static_cast<u64>(rows) * cols;
        }
    };
    const u64 work = static_cast<u64>(rows) * cols;
    // Integer-dot path: quantize the activation ONCE here; every thread task
    // reuses it via gemv_q instead of re-quantizing the same vector.
    const bool use_q = qpath(t, cols);
    if (use_q) {
        xq_.resize(cols / QK);
        xsums_.resize(cols / 16);
        kern::box::quantize_q8_0_sums(x, xq_.data(), xsums_.data(), cols);
    }
    if (pool_.size() <= 1 || work < 1ull << 17 || row_bytes == 0) {
        if (use_q)
            kern::box::gemv_q(t, w, xq_.data(), xsums_.data(), y, rows, cols);
        else
            kern::matvec(t, w, x, y, rows, cols);
        record_trace();
        if (prof_on()) g_prof.dec_gemv += now_s() - _tg;
        return;
    }
    GemvJob job;
    job.t = t;
    job.w = static_cast<const u8*>(w);
    job.x = x;
    job.y = y;
    job.rows = rows;
    job.cols = cols;
    job.row_bytes = row_bytes;
    if (use_q) {
        job.xq = xq_.data();
        job.xsums = xsums_.data();
    }
    // Scale fan-out with work as well as pool width so small dense GEMVs do
    // not pay for excessive task dispatch; retain shared activation quantization.
    // PTQ1 GEMV is a uniform streaming kernel: one contiguous row range per
    // worker keeps each worker's activation/LUT data hot and avoids repeated
    // short task hand-offs. Other quantized kernels retain extra chunks for
    // balancing their uneven per-row decode cost.
    const u32 max_tasks = t == TensorType::PTQ1_0 ? pool_.size() : pool_.size() * 4;
    const u32 want = std::min<u32>(max_tasks,
                                   std::max<u32>(1, static_cast<u32>(work >> 15)));
    job.chunk = std::max<u32>(1, (rows + want - 1) / want);
    const u32 tasks = (rows + job.chunk - 1) / job.chunk;
    pool_.run(gemv_task, &job, tasks);
    record_trace();
    if (prof_on()) g_prof.dec_gemv += now_s() - _tg;
}

// Gate-0 dense FFN probe. The normal dense output is supplied by the caller;
// masked outputs are recomputed with the same weights/kernel so this measures
// per-projection approximation error, not end-to-end sequence divergence.
void Engine::probe_dense_down(u32 layer, u32 position, TensorType type, const void* weights,
                              const f32* input, const f32* dense_output, u32 rows, u32 cols) {
    if (!dense_probe_fp_ || !input || !dense_output || !weights || cols == 0 || rows == 0) return;
    const u32 every = std::max<u32>(1, opts_.dense_probe_every);
    if (position % every != 0) return;

    std::vector<f32> magnitudes(cols);
    f64 sum_abs = 0.0, base_sq = 0.0;
    u64 exact_zeros = 0;
    for (u32 i = 0; i < cols; ++i) {
        magnitudes[i] = std::fabs(input[i]);
        sum_abs += magnitudes[i];
        if (input[i] == 0.0f) ++exact_zeros;
    }
    for (u32 i = 0; i < rows; ++i) base_sq += static_cast<f64>(dense_output[i]) * dense_output[i];
    std::sort(magnitudes.begin(), magnitudes.end());
    auto percentile = [&](f64 p) -> f32 {
        const size_t idx = static_cast<size_t>(p * static_cast<f64>(cols - 1));
        return magnitudes[idx];
    };
    const f64 mean_abs = sum_abs / cols;
    const f32 p50 = percentile(0.50), p90 = percentile(0.90), p99 = percentile(0.99);
    const f32 targets[] = {0.10f, 0.20f, 0.30f, 0.40f, 0.50f};
    std::vector<f32> masked(cols), approx(rows);
    constexpr u32 kPanel = 256;
    const u32 n_panels = (cols + kPanel - 1) / kPanel;
    for (f32 target : targets) {
        const f32 threshold = percentile(target);
        f64 kept_l1 = 0.0;
        u64 zeros = 0, active_panels = 0;
        for (u32 i = 0; i < cols; ++i) {
            const f32 v = std::fabs(input[i]) < threshold ? 0.0f : input[i];
            masked[i] = v;
            if (v == 0.0f) ++zeros;
            else kept_l1 += std::fabs(v);
        }
        for (u32 p = 0; p < n_panels; ++p) {
            const u32 begin = p * kPanel;
            const u32 end = std::min<u32>(cols, begin + kPanel);
            bool any = false;
            for (u32 i = begin; i < end; ++i) any |= masked[i] != 0.0f;
            if (any) ++active_panels;
        }
        gemv(type, weights, masked.data(), approx.data(), rows, cols);
        f64 diff_sq = 0.0;
        for (u32 i = 0; i < rows; ++i) {
            const f64 d = static_cast<f64>(approx[i]) - dense_output[i];
            diff_sq += d * d;
        }
        const f64 rel = std::sqrt(diff_sq / std::max<f64>(base_sq, 1e-30));
        const f64 panel_active = static_cast<f64>(active_panels) / n_panels;
        const f64 q4k_skip = type == TensorType::Q4_K ? 1.0 - panel_active : 0.0;
        std::fprintf(dense_probe_fp_,
                     "%u,%s,%u,%s,%u,%.9g,%.9g,%.9g,%.9g,%.9g,%.3f,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                     position, prefilling_ ? "prefill" : "decode", layer, type_name(type), cols,
                     static_cast<f64>(exact_zeros) / cols, mean_abs, p50, p90, p99,
                     static_cast<double>(target), threshold, static_cast<f64>(zeros) / cols,
                     sum_abs > 0.0 ? kept_l1 / sum_abs : 1.0, panel_active, q4k_skip, rel);
    }
    std::fflush(dense_probe_fp_);
}

void Engine::gemm(TensorType t, const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                  u32 nt, bool exact) {
    if (nt == 0 || rows == 0 || cols == 0) return;
    if (nt == 1) { gemv(t, w, x, y, rows, cols); return; }
    // The layered prefill (prefill_layered) asks for the per-token GEMV: its
    // batch kernels are not bit-identical to gemv on every type and shape (Q4_K
    // at 2560 columns differs), and that path's gate is identical logits.
    if (exact) {
        for (u32 i = 0; i < nt; ++i)
            gemv(t, w, x + static_cast<u64>(i) * cols, y + static_cast<u64>(i) * rows, rows, cols);
        return;
    }
    TraceStage* trace = trace_on() ? &trace_stage(prefilling_) : nullptr;
    const f64 trace_t = trace ? now_s() : 0.0;
    const u64 row_bytes_trace = type_row_bytes(t, cols);
    auto record_gemm_trace = [&]() {
        if (!trace) return;
        TraceMatmul& m = trace->matmul;
        if (t == TensorType::PTQ1_0) {
            m.ptq1_gemm_s += now_s() - trace_t;
            ++m.ptq1_gemm_calls;
            m.ptq1_gemm_bytes += static_cast<u64>(rows) * row_bytes_trace;
            m.ptq1_gemm_token_bytes += static_cast<u64>(rows) * row_bytes_trace * nt;
            m.ptq1_gemm_products += static_cast<u64>(rows) * cols * nt;
        } else {
            m.other_gemm_s += now_s() - trace_t;
            ++m.other_gemm_calls;
            m.other_gemm_bytes += static_cast<u64>(rows) * row_bytes_trace;
            m.other_gemm_products += static_cast<u64>(rows) * cols * nt;
        }
    };
    if ((t == TensorType::PTQ1_0 || t == TensorType::Q1_0) && !kern::table().avx2) {
        for (u32 i = 0; i < nt; ++i)
            gemv(t, w, x + static_cast<u64>(i) * cols,
                 y + static_cast<u64>(i) * rows, rows, cols);
        return;
    }
    kern::avx2::Int8Side int8side;
    // MOKSHA_NO_Q4_GEMM=1 keeps the 4/5-bit family on the per-token GEMV, so both paths can be
    // measured on the same binary.
    // Q8_0 rides the same int8 side and the same tile as the 4/5-bit family:
    // one uint8 x int8 dot per block instead of the f32 dequant the batch
    // emitter used to issue.
    const bool side_family = int8_family(t) || t == TensorType::Q8_0;
    const bool int8_batch = side_family && cols % QK == 0 && nt >= 2 &&
                             (t == TensorType::Q8_0 ||
                              std::getenv("MOKSHA_NO_Q4_GEMM") == nullptr);
    if (int8_batch) {
        const u32 nb4 = cols / QK;
        xq4_.resize(static_cast<u64>(nt) * cols);
        xd4_.resize(static_cast<u64>(nb4) * nt);
        xs4_.resize(static_cast<u64>(nb4) * nt);
        const f64 q_t0 = now_s();
        kern::avx2::quantize_int8_side(x, xq4_.data(), xd4_.data(), xs4_.data(), cols, nt);
        if (std::getenv("MOKSHA_Q4_PROF")) {
            static u32 calls = 0;
            if (calls < 24) {
                std::fprintf(stderr, "q4prof nt=%u rows=%u cols=%u quant=%g ms",
                             nt, rows, cols, (now_s() - q_t0) * 1000.0);
                std::fputc(10, stderr);
            }
            ++calls;
        }
        xp4_.resize(static_cast<u64>(nb4) * nt);
        for (u64 i = 0; i < static_cast<u64>(nb4) * nt; ++i)
            xp4_[i] = xd4_[i] * static_cast<f32>(xs4_[i]);
        int8side.q = xq4_.data();
        int8side.d = xd4_.data();
        int8side.sx = xs4_.data();
        int8side.prod = xp4_.data();
    }
    // MOKSHA_NO_BATCH_GEMM=1 forces every type onto the per-token GEMV while the
    // attention path stays batched, so both matmul paths can be compared.
    const bool batch_off = std::getenv("MOKSHA_NO_BATCH_GEMM") != nullptr;
    if (!batch_off && batch_has_worker(t) && (!int8_family(t) || int8_batch)) {
        const u64 row_bytes = type_row_bytes(t, cols);
        const u64 work = static_cast<u64>(rows) * cols * nt;
        if (pool_.size() <= 1 || work < (1ull << 17)) {
            if (t == TensorType::PTQ1_0) {
                const auto& kt = kern::table();
                if (kt.ptq1_gemm_tile4)
                    kern::avx2::gemm_ptq1_0_avx512_t4(w, x, y, rows, cols, nt, 0, rows);
                else if (kt.ptq1_avx512)
                    kern::avx2::gemm_ptq1_0_avx512(w, x, y, rows, cols, nt, 0, rows);
                else
                    kern::avx2::gemm_ptq1_0(w, x, y, rows, cols, nt, 0, rows);
            }
            else if (t == TensorType::Q4_K)
                kern::box::matmul_q4_K_batch(w, x, y, rows, cols, nt);
            else if (t == TensorType::Q1_0)
                kern::avx2::gemm_q1_0(w, x, y, rows, cols, nt, 0, rows);
            else if (t == TensorType::Q4_0)
                kern::avx2::gemm_q4_0(w, x, y, rows, cols, nt, 0, rows, &int8side);
            else if (t == TensorType::Q4_1)
                kern::avx2::gemm_q4_1(w, x, y, rows, cols, nt, 0, rows, &int8side);
            else if (t == TensorType::Q5_0)
                kern::avx2::gemm_q5_0(w, x, y, rows, cols, nt, 0, rows, &int8side);
            else if (t == TensorType::Q5_1)
                kern::avx2::gemm_q5_1(w, x, y, rows, cols, nt, 0, rows, &int8side);
            else if (t == TensorType::Q8_0) {
                static const bool q8_old = std::getenv("MOKSHA_NO_Q8_GEMM") != nullptr;
                if (q8_old)
                    kern::box::matmul_q8_0_batch(w, x, y, rows, cols, nt);
                else
                    kern::avx2::gemm_q8_0(w, x, y, rows, cols, nt, 0, rows,
                                          int8_batch ? &int8side : nullptr);
            }
            else {
                std::fprintf(stderr, "gemm: no serial worker for tensor type %d", static_cast<int>(t));
                std::fputc(10, stderr);
                std::abort();
            }
            record_gemm_trace();
            return;
        }
        GemmJob job;
        job.w = static_cast<const u8*>(w);
        job.x = x;
        job.y = y;
        job.rows = rows;
        job.cols = cols;
        job.nt = nt;
        job.row_bytes = row_bytes;
        job.t = t;
        if (int8_batch) job.side = &int8side;
        const u32 want = pool_.size() * 4;
        job.chunk = std::max<u32>(1, (rows + want - 1) / want);
        const u32 tasks = (rows + job.chunk - 1) / job.chunk;
        pool_.run(gemm_task, &job, tasks);
        record_gemm_trace();
        return;
    }
    // Small token groups (draft verification, speculative head slots) on any
    // other type: one pass over W, nt dots per row.
    if (nt <= 16 && kern::has_gemv(t)) {
        GemmMultiJob job;
        job.w = static_cast<const u8*>(w);
        job.x = x;
        job.y = y;
        job.rows = rows;
        job.cols = cols;
        job.nt = nt;
        job.row_bytes = type_row_bytes(t, cols);
        job.t = t;
        const u32 want = std::max<u32>(1, pool_.size() * 4);
        job.chunk = std::max<u32>(1, (rows + want - 1) / want);
        const u32 tasks = (rows + job.chunk - 1) / job.chunk;
        if (pool_.size() > 1 && static_cast<u64>(rows) * cols >= (1ull << 16))
            pool_.run(gemm_multi_task, &job, tasks);
        else
            for (u32 i = 0; i < tasks; ++i) gemm_multi_task(&job, i, 0);
        record_gemm_trace();
        return;
    }
    // Fallback: per-token.
    for (u32 i = 0; i < nt; ++i)
        gemv(t, w, x + static_cast<u64>(i) * cols, y + static_cast<u64>(i) * rows, rows, cols);
}

void Engine::gemv_gate_up(TensorType tg, TensorType tu, const u8* const* wg,
                          const u8* const* wu, const f32* x, f32* const* gu, f32* const* uu,
                          u32 k, u32 rows, u32 cols) {
    if (k == 0 || rows == 0 || cols == 0) return;
    const u64 rb = type_row_bytes(tg, cols);
    const u32 chunk = moe_chunk(rows, k, pool_.size());
    const u32 tasks = k * ((rows + chunk - 1) / chunk);
    // Gate and up share the input: one quantize serves all k experts.
    const bool use_q = qpath(tg, cols) && qpath(tu, cols);
    if (use_q) {
        xq_.resize(cols / QK);
        xsums_.resize(cols / 16);
        kern::box::quantize_q8_0_sums(x, xq_.data(), xsums_.data(), cols);
    }
    const f64 t_tr = trace_on() ? now_s() : 0.0;
    const u64 ru = type_row_bytes(tu, cols);
    // busy/wall come from the pool's trap; the serial path has no barrier to wait
    // at, so it passes nothing and records itself as one thread at 100%.
    auto record_moe = [&](f64 busy_s = -1.0, f64 wall_s = 0.0, u32 threads = 1) {
        if (!trace_on()) return;
        TraceMatmul& m = trace_stage(prefilling_).matmul;
        const f64 elapsed = now_s() - t_tr;
        m.moe_s += elapsed;
        m.moe_calls += k;
        m.moe_bytes += static_cast<u64>(k) * rows * (rb + ru);
        m.moe_products += static_cast<u64>(k) * rows * cols * 2;
        if (busy_s < 0.0 || wall_s <= 0.0) {
            busy_s = elapsed;
            wall_s = elapsed;
            threads = 1;
        }
        m.moe_busy_s += busy_s;
        m.moe_wall_s += wall_s;
        m.moe_threads = threads;
    };
    if (pool_.size() <= 1 || static_cast<u64>(k) * rows * cols < (1ull << 17)) {
        for (u32 e = 0; e < k; ++e) {
            if (use_q) {
                kern::box::gemv_q(tg, wg[e], xq_.data(), xsums_.data(), gu[e], rows, cols);
                kern::box::gemv_q(tu, wu[e], xq_.data(), xsums_.data(), uu[e], rows, cols);
            } else {
                kern::matvec(tg, wg[e], x, gu[e], rows, cols);
                kern::matvec(tu, wu[e], x, uu[e], rows, cols);
            }
        }
        record_moe();
        return;
    }
    GateUpJob job;
    job.tg = tg;
    job.tu = tu;
    job.wg = wg;
    job.wu = wu;
    job.x = x;
    job.gu = gu;
    job.uu = uu;
    job.k = k;
    job.rows = rows;
    job.cols = cols;
    job.chunk = chunk;
    job.rb = rb;
    if (use_q) {
        job.xq = xq_.data();
        job.xsums = xsums_.data();
    }
    pool_.run(gate_up_task, &job, tasks);
    {
        const auto& tm = pool_.last_timing();
        record_moe(tm.busy_s, tm.wall_s, tm.threads);
    }
}

void Engine::gemv_gate_up_nt(TensorType tg, TensorType tu, const u8* wg, const u8* wu,
                             const f32* const* xs, f32* const* gu, f32* const* uu, u32 rows,
                             u32 cols, u32 nt) {
    if (rows == 0 || cols == 0 || nt == 0 || !wg || !wu) return;
    // Only Q4_K has the grouped kernel; anything else runs one token at a time.
    if (nt == 1 || tg != TensorType::Q4_K || tu != TensorType::Q4_K || cols % QK_K != 0) {
        for (u32 t = 0; t < nt; ++t) {
            gemv(tg, wg, xs[t], gu[t], rows, cols);
            gemv(tu, wu, xs[t], uu[t], rows, cols);
        }
        return;
    }
    const u32 nb = cols / QK;
    const u32 ns = cols / 16;
    bxq_.resize(static_cast<u64>(nt) * nb);
    bxsums_.resize(static_cast<u64>(nt) * ns);
    // One quantize per token, shared by both matrices and all tasks.
    for (u32 t = 0; t < nt; ++t)
        kern::box::quantize_q8_0_sums(xs[t], bxq_.data() + static_cast<u64>(t) * nb,
                                      bxsums_.data() + static_cast<u64>(t) * ns, cols);
    GateUpNtJob job;
    job.wg = wg;
    job.wu = wu;
    job.rows = rows;
    job.cols = cols;
    job.nt = nt;
    job.rb = type_row_bytes(tg, cols);
    const u32 want = std::max<u32>(1, pool_.size());
    job.chunk = std::max<u32>(1, (rows + want - 1) / want);
    for (u32 t = 0; t < nt; ++t) {
        job.xq[t] = bxq_.data() + static_cast<u64>(t) * nb;
        job.sums[t] = bxsums_.data() + static_cast<u64>(t) * ns;
        job.gu[t] = gu[t];
        job.uu[t] = uu[t];
    }
    const u32 tasks = (rows + job.chunk - 1) / job.chunk;
    if (pool_.size() > 1)
        pool_.run(gate_up_nt_task, &job, tasks);
    else
        for (u32 i = 0; i < tasks; ++i) gate_up_nt_task(&job, i, 0);
}

void Engine::gemv_down_nt(TensorType td, const u8* wd, const f32* const* xs, f32* const* ys,
                          u32 rows, u32 cols, u32 nt) {
    if (rows == 0 || cols == 0 || nt == 0 || !wd) return;
    const bool q = (td == TensorType::Q6_K || td == TensorType::Q4_K) && cols % QK_K == 0;
    if (nt == 1 || !q) {
        for (u32 t = 0; t < nt; ++t) gemv(td, wd, xs[t], ys[t], rows, cols);
        return;
    }
    const u32 nb = cols / QK;
    const u32 ns = cols / 16;
    bxq_.resize(static_cast<u64>(nt) * nb);
    bxsums_.resize(static_cast<u64>(nt) * ns);
    for (u32 t = 0; t < nt; ++t)
        kern::box::quantize_q8_0_sums(xs[t], bxq_.data() + static_cast<u64>(t) * nb,
                                      bxsums_.data() + static_cast<u64>(t) * ns, cols);
    DownNtJob job;
    job.td = td;
    job.wd = wd;
    job.rows = rows;
    job.cols = cols;
    job.nt = nt;
    job.rb = type_row_bytes(td, cols);
    const u32 want = std::max<u32>(1, pool_.size());
    job.chunk = std::max<u32>(1, (rows + want - 1) / want);
    for (u32 t = 0; t < nt; ++t) {
        job.xq[t] = bxq_.data() + static_cast<u64>(t) * nb;
        job.sums[t] = bxsums_.data() + static_cast<u64>(t) * ns;
        job.y[t] = ys[t];
    }
    const u32 tasks = (rows + job.chunk - 1) / job.chunk;
    if (pool_.size() > 1)
        pool_.run(down_nt_task, &job, tasks);
    else
        for (u32 i = 0; i < tasks; ++i) down_nt_task(&job, i, 0);
}

void Engine::gemv_down(TensorType td, const u8* const* wd, const f32* const* x, f32* const* y,
                       u32 k, u32 rows, u32 cols) {
    if (k == 0 || rows == 0 || cols == 0) return;
    const u64 rb = type_row_bytes(td, cols);
    const u32 chunk = moe_chunk(rows, k, pool_.size());
    const u32 tasks = k * ((rows + chunk - 1) / chunk);
    // Each expert has its own activation: quantize each once (k quantizes, not
    // one per thread task), then fan out over the row chunks.
    const bool use_q = qpath(td, cols);
    const u32 nb = cols / QK, ns = cols / 16;
    if (use_q) {
        xq2_.resize(static_cast<u64>(k) * nb);
        xsums2_.resize(static_cast<u64>(k) * ns);
        for (u32 e = 0; e < k; ++e)
            kern::box::quantize_q8_0_sums(x[e], xq2_.data() + static_cast<u64>(e) * nb,
                                          xsums2_.data() + static_cast<u64>(e) * ns, cols);
    }
    const f64 t_tr = trace_on() ? now_s() : 0.0;
    auto record_moe = [&](f64 busy_s = -1.0, f64 wall_s = 0.0, u32 threads = 1) {
        if (!trace_on()) return;
        TraceMatmul& m = trace_stage(prefilling_).matmul;
        const f64 elapsed = now_s() - t_tr;
        m.moe_s += elapsed;
        m.moe_calls += k;
        m.moe_bytes += static_cast<u64>(k) * rows * rb;
        m.moe_products += static_cast<u64>(k) * rows * cols;
        if (busy_s < 0.0 || wall_s <= 0.0) {
            busy_s = elapsed;
            wall_s = elapsed;
            threads = 1;
        }
        m.moe_busy_s += busy_s;
        m.moe_wall_s += wall_s;
        m.moe_threads = threads;
    };
    if (pool_.size() <= 1 || static_cast<u64>(k) * rows * cols < (1ull << 17)) {
        for (u32 e = 0; e < k; ++e) {
            if (use_q)
                kern::box::gemv_q(td, wd[e], xq2_.data() + static_cast<u64>(e) * nb,
                                  xsums2_.data() + static_cast<u64>(e) * ns, y[e], rows, cols);
            else
                kern::matvec(td, wd[e], x[e], y[e], rows, cols);
        }
        record_moe();
        return;
    }
    DownJob job;
    job.td = td;
    job.wd = wd;
    job.x = x;
    job.y = y;
    job.k = k;
    job.rows = rows;
    job.cols = cols;
    job.chunk = chunk;
    job.rb = rb;
    if (use_q) {
        job.xq2 = xq2_.data();
        job.xsums2 = xsums2_.data();
    }
    pool_.run(down_task, &job, tasks);
    {
        const auto& tm = pool_.last_timing();
        record_moe(tm.busy_s, tm.wall_s, tm.threads);
    }
}

// Granite scales every residual branch by a constant. For every other family
// the scale is 1.0 and this is the plain vector add it replaced.
// Same rule for the batched prefill, which adds into a token row instead of x_.
void Engine::residual_add_to(f32* dst, const f32* branch, u32 n) {
    const f32 s = cfg_.granite_residual_scale;
    if (s == 1.0f) {
        kern::vec_add(dst, branch, n);
        return;
    }
    for (u32 i = 0; i < n; ++i) dst[i] += branch[i] * s;
}

void Engine::residual_add(f32* branch, u32 n) {
    const f32 s = cfg_.granite_residual_scale;
    if (s == 1.0f) {
        kern::vec_add(x_, branch, n);
        return;
    }
    for (u32 i = 0; i < n; ++i) x_[i] += s * branch[i];
}

// Token embedding into `dst`, with the granite embedding scale (12x) applied.
// A no-op for every other family, whose scale is 1.0.
void Engine::embed_row(u32 token, f32* dst) {
    const u8* row =
        static_cast<const u8*>(tok_embd_.p) + static_cast<u64>(token) * tok_embd_.row_bytes();
    kern::dequant_row(tok_embd_.t, row, dst, cfg_.n_embd);
    if (cfg_.granite_embed_scale != 1.0f) kern::vec_scale(dst, cfg_.granite_embed_scale, cfg_.n_embd);
}

void Engine::logit_scale_apply() {
    const f32 s = cfg_.granite_logit_scale;
    // HF divides: logits = logits / logits_scaling. The file stores the divisor.
    if (s != 1.0f) kern::vec_scale(logits_, 1.0f / s, cfg_.n_vocab);
}
// prism.hadamard.gdn_v_grouped: the ssm_out input is stored in tiled value-head
// order [hd, n_k, rep]; the fold was rounded in grouped order [hd, rep, n_k].
// Grouped entry j = h + hd*(r + rep*k) reads tiled entry h + hd*(k + nk*r).
void Engine::gdn_group_permute(f32* x, u32 n) {
    const u32 nv = cfg_.ssm_dt_rank, nk = cfg_.ssm_n_group;
    if (!gdn_perm_ || nv == 0 || nk == 0 || nv % nk != 0 || n % nv != 0) return;
    const u32 hd = n / nv, rep = nv / nk;
    if (rep <= 1) return;
    for (u32 k = 0; k < nk; ++k)
        for (u32 r = 0; r < rep; ++r)
            for (u32 h = 0; h < hd; ++h)
                gdn_perm_[h + hd * (r + rep * k)] = x[h + hd * (k + nk * r)];
    std::memcpy(x, gdn_perm_, static_cast<size_t>(n) * sizeof(f32));
}

void Engine::attention(u32 kv_slot, u32 pos, const f32* sinks) {
    AttnCtx c;
    c.q = q_;
    c.kv = &kv_;
    c.kv_slot = kv_slot;
    c.out = attn_;
    c.scores = scores_;
    c.kbuf = kbuf_;
    c.vbuf = vbuf_;
    c.n_head = cfg_.n_head;
    c.n_head_kv = cfg_.n_head_kv;
    c.hd = cfg_.n_head_dim;
    c.n_ctx = n_ctx_;
    c.pos = pos;
    c.swa = cfg_.n_swa;
    c.sinks = sinks;
    c.scale = cfg_.granite_attn_scale > 0.0f
                  ? cfg_.granite_attn_scale
                  : 1.0f / std::sqrt(static_cast<f32>(cfg_.n_head_dim));
    pool_.run(attn_task, &c, cfg_.n_head);
}

// Stage one layer's experts for a prefill chunk: route every token, take the
// union of its selections, and load each of those experts once before the token
// step runs. moe() then hits those slots instead of re-reading an expert that
// another token of the same chunk already read.
//
// Two properties matter. First, routing here only has to *agree* with moe()
// about which experts are used: a different pick costs one extra miss, never a
// different number, because nothing in moe() reads these arrays. Second, the
// staged experts are pinned, so the token step's own acquires cannot evict them;
// if the union does not fit the ring with room to spare, the layer is left to the
// old path instead of filling the ring with pins.
void Engine::stage_chunk_experts(u32 layer, const f32* xb, u32 nt) {
    stage_n_ = 0;
    if (!group_prefill_ || !stage_seen_ || !stage_list_) return;
    if (!store_.paged() || store_.zero_copy() || bake_.active()) return;
    const Layer& L = layers_[layer];
    const u32 ne = cfg_.n_expert;
    u32 k = cfg_.n_expert_used ? cfg_.n_expert_used : 1;
    if (!ne || !L.gate_inp.p || k > kMaxRoute || nt == 0) return;
    if (k > ne) k = ne;
    // Room for the union plus the token step's k acquires and a margin, or skip.
    if (store_.slot_count() <= k + 64) return;
    const u32 limit = std::min<u32>(kStageMax, store_.slot_count() - k - 64);
    std::memset(stage_seen_, 0, ne);
    u32 picked[kMaxRoute];
    for (u32 t = 0; t < nt; ++t) {
        gemv(L.gate_inp.t, L.gate_inp.p, xb + static_cast<u64>(t) * cfg_.n_embd, router_, ne,
             cfg_.n_embd);
        if (L.gate_inp_bias) kern::vec_add(router_, L.gate_inp_bias, ne);
        for (u32 i = 0; i < k; ++i) {
            f32 best = -3.402823466e+38f;
            u32 id = ne;
            for (u32 e = 0; e < ne; ++e) {
                bool taken = false;
                for (u32 j = 0; j < i; ++j) {
                    if (picked[j] == e) {
                        taken = true;
                        break;
                    }
                }
                if (taken) continue;
                if (router_[e] > best) {
                    best = router_[e];
                    id = e;
                }
            }
            if (id >= ne) id = 0;  // same fallback as moe(): never an invalid id
            picked[i] = id;
            if (!stage_seen_[id]) {
                if (stage_n_ >= limit) return;  // union too wide: leave this layer alone
                stage_seen_[id] = 1;
                stage_list_[stage_n_++] = id;
            }
        }
    }
    for (u32 i = 0; i < stage_n_; ++i) {
        const u32 e = stage_list_[i];
        if (!store_.has_expert(layer, e)) (void)store_.acquire(layer, e, 0);
        store_.pin(layer, e);
    }
}

void Engine::release_chunk_experts(u32 layer) {
    for (u32 i = 0; i < stage_n_; ++i) store_.unpin(layer, stage_list_[i]);
    stage_n_ = 0;
}

// Prefill expert batch: the expert loop outside the token loop.
//
// The expert step is bound by the weight stream, not by the arithmetic: at 6 GiB
// the trace puts 42% of the prefill in it, and 4 and 16 threads differ far less
// than the core count (46.0 -> 18.7 s for 4x the threads), which is what a
// bandwidth ceiling looks like. The bytes are re-read because moe() runs per
// token: the same expert's gate/up pair is streamed once for every token that
// picked it. Routing the chunk first makes one read serve the whole group.
//
// The numbers cannot move. Routing here is moe()'s code on the same router
// output; moe() sorts sel/w by expert id (LogicalCache::order_ascending) before
// it accumulates, so visiting experts in ascending order keeps every token's
// addition in the same order as before; and the per-token sum is built in its
// own buffer, so the adds it sees are the same adds in the same sequence.
// Anything moe() does that this does not reproduce (dense FFN, shared expert,
// per-expert bias, SOFTMAX_WEIGHT gating, bake, weight loops, a dump path) makes
// it decline, and the caller falls back to the per-token loop.
bool Engine::moe_batch(u32 layer, u32 nt) {
    Layer& L = layers_[layer];
    const u32 G = expert_group_;
    if (G < 2 || nt < 2 || !cfg_.n_expert || L.has_dense_ffn) return false;
    if (bake_.active() || !dump_path_.empty() || loops_ != 1) return false;
    if (cfg_.expert_gating == 3 || L.gate_exps_bias.p || L.up_exps_bias.p || L.down_exps_bias.p)
        return false;
    const u32 ne = cfg_.n_expert;
    u32 k = cfg_.n_expert_used ? cfg_.n_expert_used : 1;
    if (k > ne) k = ne;
    if (k > kMaxRoute) return false;
    const GgufTensor* tg_ = experts_.tensor(layer, 0);
    const GgufTensor* tu_ = experts_.tensor(layer, 1);
    const GgufTensor* td_ = experts_.tensor(layer, 2);
    if (!tg_ || !tu_ || !td_) return false;
    const TensorType tg = tg_->type;
    const TensorType tu = tu_->type;
    const TensorType td = td_->type;
    if (tg != TensorType::Q4_K || tu != TensorType::Q4_K) return false;
    if (td != TensorType::Q6_K && td != TensorType::Q4_K) return false;
    const u32 eN = cfg_.n_embd;
    const u32 ff = experts_.n_ff_layer(layer);
    if (ff == 0 || eN % QK_K != 0) return false;

    bxsel_.assign(static_cast<u64>(nt) * k, 0);
    bxw_.assign(static_cast<u64>(nt) * k, 0.0f);
    bxcontrib_.assign(static_cast<u64>(nt) * eN, 0.0f);
    bxact_.resize(static_cast<u64>(G) * ff);
    bxgu_.resize(static_cast<u64>(G) * ff);
    bxuu_.resize(static_cast<u64>(G) * ff);
    bxdown_.resize(static_cast<u64>(G) * eN);
    bxcnt_.assign(ne + 1, 0);
    bxord_.resize(static_cast<u64>(nt) * k);

    // Route every token: moe()'s routing, unchanged.
    const u32 gating = cfg_.expert_gating;
    for (u32 t = 0; t < nt; ++t) {
        const f32* xin = bxb_ + static_cast<u64>(t) * eN;
        gemv(L.gate_inp.t, L.gate_inp.p, xin, router_, ne, eN);
        if (L.gate_inp_bias) kern::vec_add(router_, L.gate_inp_bias, ne);
        for (u32 d = 0; d < ne; ++d) {
            if (!std::isfinite(router_[d])) router_[d] = 0.0f;
        }
        switch (gating) {
            case 2:
                for (u32 d = 0; d < ne; ++d)
                    router_[d] = 1.0f / (1.0f + std::exp(-router_[d]));
                break;
            case 4:
                for (u32 d = 0; d < ne; ++d) {
                    const f32 v = router_[d];
                    router_[d] = std::sqrt(v > 20.0f ? v : std::log1p(std::exp(v)));
                }
                break;
            default:
                kern::softmax_inplace(router_, ne);
                break;
        }
        std::memset(used_, 0, ne);
        u32 sel[kMaxRoute];
        f32 w[kMaxRoute];
        for (u32 i = 0; i < k; ++i) {
            f32 best = -1.0f;
            u32 best_id = ne;
            for (u32 e = 0; e < ne; ++e) {
                if (used_[e]) continue;
                if (router_[e] > best) {
                    best = router_[e];
                    best_id = e;
                }
            }
            if (best_id >= ne) best_id = 0;
            used_[best_id] = 1;
            sel[i] = best_id;
            w[i] = best;
        }
        if (cfg_.norm_topk_prob) {
            f32 sum = 0.0f;
            for (u32 i = 0; i < k; ++i) sum += w[i];
            if (sum > 0.0f) {
                for (u32 i = 0; i < k; ++i) w[i] /= sum;
            }
        }
        if (cfg_.expert_weights_scale != 0.0f && cfg_.expert_weights_scale != 1.0f) {
            for (u32 i = 0; i < k; ++i) w[i] *= cfg_.expert_weights_scale;
        }
        if (!expert_hits_.empty()) {
            for (u32 i = 0; i < k; ++i)
                ++expert_hits_[static_cast<u64>(layer) * ne + sel[i]];
        }
        LogicalCache::order_ascending(sel, w, k);
        for (u32 i = 0; i < k; ++i) {
            bxsel_[static_cast<u64>(t) * k + i] = sel[i];
            bxw_[static_cast<u64>(t) * k + i] = w[i];
        }
    }

    // Counting sort: expert -> the (token, rank) slots that picked it.
    const u32 ns = nt * k;
    for (u32 j = 0; j < ns; ++j) ++bxcnt_[bxsel_[j] + 1];
    for (u32 e = 0; e < ne; ++e) bxcnt_[e + 1] += bxcnt_[e];
    {
        std::vector<u32> cur(bxcnt_.begin(), bxcnt_.end() - 1);
        for (u32 j = 0; j < ns; ++j) bxord_[cur[bxsel_[j]]++] = j;
    }

    // The grouped kernels take 2..4 tokens. A bigger group still runs as one
    // expert read: the slot stays pinned for the whole group, so the tiled
    // passes hit the ring instead of the device.
    std::vector<const f32*> xs(G);
    std::vector<f32*> gu(G), uu(G), act(G), downs(G);
    for (u32 e = 0; e < ne; ++e) {
        for (u32 s = bxcnt_[e]; s < bxcnt_[e + 1]; s += G) {
            const u32 g = std::min<u32>(G, bxcnt_[e + 1] - s);
            const u8* wg = store_.acquire(layer, e, 0);
            const u8* wu = store_.acquire(layer, e, 1);
            const u8* wd = store_.acquire(layer, e, 2);
            if (!wg || !wu || !wd) return false;
            store_.pin(layer, e);
            for (u32 j = 0; j < g; ++j) {
                const u32 slot = bxord_[s + j];
                xs[j] = bxb_ + static_cast<u64>(slot / k) * eN;
                gu[j] = bxgu_.data() + static_cast<u64>(j) * ff;
                uu[j] = bxuu_.data() + static_cast<u64>(j) * ff;
                act[j] = bxact_.data() + static_cast<u64>(j) * ff;
            }
            for (u32 t0 = 0; t0 < g; t0 += 4) {
                const u32 g4 = std::min<u32>(4, g - t0);
                gemv_gate_up_nt(tg, tu, wg, wu, xs.data() + t0, gu.data() + t0, uu.data() + t0,
                                ff, eN, g4);
                for (u32 j = t0; j < t0 + g4; ++j) {
                    kern::swiglu(act[j], gu[j], uu[j], ff);
                    if (has_hadamard_) fwht_transform(act[j], ff);
                    downs[j] = bxdown_.data() + static_cast<u64>(j) * eN;
                }
                // One read of the down matrix for the whole tile as well.
                gemv_down_nt(td, wd, act.data() + t0, downs.data() + t0, eN, ff, g4);
            }
            for (u32 j = 0; j < g; ++j) {
                const u32 slot = bxord_[s + j];
                const f32 weight = bxw_[slot];
                f32* c = bxcontrib_.data() + static_cast<u64>(slot / k) * eN;
                const f32* dv = downs[j];
                for (u32 d = 0; d < eN; ++d) c[d] += weight * dv[d];
            }
            store_.unpin(layer, e);
        }
    }

    // Shared expert, if the model has one: per token, after the routed sum, in
    // the same order moe() adds it.
    if (L.has_shexp) {
        const u32 sff = L.shexp_up.rows;
        const u32 S = std::min<u32>(expert_group_, 4);
        // The shared expert is one matmul per token, so it gets the routed step's
        // treatment: one read of its gate/up pair and one of its down matrix per
        // group of up to four tokens. With group 1 the helpers forward to the
        // single-token GEMVs, so that setting is still the old path, token for
        // token, and the parity tests keep comparing something.
        const u64 nbuf = static_cast<u64>(4) * std::max(ff, sff);
        bxgu_.resize(nbuf);
        bxuu_.resize(nbuf);
        bxact_.resize(nbuf);
        bxdown_.resize(static_cast<u64>(4) * eN);
        for (u32 t0 = 0; t0 < nt; t0 += S) {
            const u32 g = std::min<u32>(S, nt - t0);
            const f32* xs[4];
            f32* gu[4];
            f32* uu[4];
            f32* ac[4];
            f32* dn[4];
            for (u32 j = 0; j < g; ++j) {
                xs[j] = bxb_ + static_cast<u64>(t0 + j) * eN;
                gu[j] = bxgu_.data() + static_cast<u64>(j) * sff;
                uu[j] = bxuu_.data() + static_cast<u64>(j) * sff;
                ac[j] = bxact_.data() + static_cast<u64>(j) * sff;
                dn[j] = bxdown_.data() + static_cast<u64>(j) * eN;
            }
            if (L.shexp_gate.p) {
                gemv_gate_up_nt(L.shexp_gate.t, L.shexp_up.t,
                                static_cast<const u8*>(L.shexp_gate.p),
                                static_cast<const u8*>(L.shexp_up.p), xs, gu, uu, sff, eN, g);
                for (u32 j = 0; j < g; ++j) kern::swiglu(ac[j], gu[j], uu[j], sff);
            } else {
                // No gate (relu/sigmoid FFN): the up matrix is the only read, so
                // batching it buys nothing the GEMVs do not already share.
                for (u32 j = 0; j < g; ++j) {
                    gemv(L.shexp_up.t, L.shexp_up.p, xs[j], uu[j], sff, eN);
                    for (u32 i = 0; i < sff; ++i) {
                        const f32 v = uu[j][i];
                        ac[j][i] = v / (1.0f + std::exp(-v));
                    }
                }
            }
            gemv_down_nt(L.shexp_down.t, static_cast<const u8*>(L.shexp_down.p), ac, dn, eN, sff,
                         g);
            for (u32 j = 0; j < g; ++j) {
                f32 sw = 1.0f;
                if (L.shexp_router.ok()) {
                    f32 r = 0.0f;
                    gemv(L.shexp_router.t, L.shexp_router.p, xs[j], &r, 1, eN);
                    sw = 1.0f / (1.0f + std::exp(-r));
                }
                f32* c = bxcontrib_.data() + static_cast<u64>(t0 + j) * eN;
                for (u32 d = 0; d < eN; ++d) c[d] += sw * dn[j][d];
            }
        }
    }

    for (u32 t = 0; t < nt; ++t) {
        kern::vec_add(bx_ + static_cast<u64>(t) * eN,
                      bxcontrib_.data() + static_cast<u64>(t) * eN, eN);
        const u32* sel = bxsel_.data() + static_cast<u64>(t) * k;
        logical_.record(layer, sel, k);
        route_counts_[layer] = k;
        if (route_lists_[layer]) std::memcpy(route_lists_[layer], sel, k * sizeof(u32));
        if (prefilling_ && warm_map_) {
            u8* wm = warm_map_ + static_cast<u64>(layer) * ne;
            for (u32 i = 0; i < k; ++i) {
                if (!wm[sel[i]]) {
                    wm[sel[i]] = 1;
                    ++warm_count_;
                }
            }
        }
        if (decoding_ && dec_map_) {
            u8* dm = dec_map_ + static_cast<u64>(layer) * ne;
            for (u32 i = 0; i < k; ++i) {
                if (!dm[sel[i]]) {
                    dm[sel[i]] = 1;
                    ++dec_count_;
                }
            }
        }
    }
    ++bx_runs_;
    return true;
}

// Layer-major expert pass: one read per (layer, expert) for a whole prompt.
//
// moe() routes and computes one token at a time, so an expert picked by many
// tokens is streamed once per token. Here the routing runs over all n tokens
// first, the picks are inverted into a token list per expert, and each expert is
// acquired once for its list. The arithmetic is moe()'s: gemv gate/up, swiglu,
// gemv down, and w * down added into that token's row. A token's picks were
// sorted by expert id (order_ascending, as moe() does) and this visits experts in
// ascending id order, so a token's sum is built in the same sequence and lands on
// the same bits.
//
// It declines what it cannot reproduce: a dense layer, a shared expert, per-expert
// biases, SOFTMAX_WEIGHT gating, the hadamard rotation, a bake, a dump path and a
// looped span all stay on moe().
bool Engine::moe_layer_major(u32 layer, u32 n, const char** why, f32* out, const f32* in) {
    auto no = [&](const char* m) {
        if (why) *why = m;
        return false;
    };
    if (!ready_ || layer >= cfg_.n_layer || !cfg_.n_expert || n < 2)
        return no("no such layer, or fewer than 2 tokens");
    Layer& L = layers_[layer];
    if (L.has_dense_ffn) return no("dense layer");
    if (bake_.active()) return no("baked experts");
    if (!dump_path_.empty()) return no("layer dump active");
    if (loops_ != 1) return no("looped span");
    if (has_hadamard_) return no("hadamard rotation");
    if (cfg_.expert_gating == 3) return no("softmax-weight gating");
    if (L.gate_exps_bias.p || L.up_exps_bias.p || L.down_exps_bias.p) return no("per-expert bias");
    const u32 ne = cfg_.n_expert;
    u32 k = cfg_.n_expert_used ? cfg_.n_expert_used : 1;
    if (k > ne) k = ne;
    if (k > kMaxRoute || k == 0) return no("top-k too large");
    // The rows come from the caller: the layered prefill stages a whole prompt, and
    // the scratch row arrays only hold one chunk.
    if (!in) {
        if (n > prefill_batch_max_) return no("prompt longer than one chunk");
        in = bxb_;
    }
    if (!out && n > prefill_batch_max_) return no("no output rows for this prompt");
    const GgufTensor* tg_ = experts_.tensor(layer, 0);
    const GgufTensor* tu_ = experts_.tensor(layer, 1);
    const GgufTensor* td_ = experts_.tensor(layer, 2);
    if (!tg_ || !tu_ || !td_) return no("expert tensors missing");
    const TensorType tg = tg_->type;
    const TensorType tu = tu_->type;
    const TensorType td = td_->type;
    const u32 eN = cfg_.n_embd;
    const u32 ff = experts_.n_ff_layer(layer);
    if (ff == 0) return no("no expert width");

    lm_sel_.assign(static_cast<u64>(n) * k, 0);
    lm_w_.assign(static_cast<u64>(n) * k, 0.0f);
    lm_contrib_.assign(static_cast<u64>(n) * eN, 0.0f);
    // The shared expert can be narrower or wider than a routed one; both use these.
    const u32 sff = L.has_shexp ? L.shexp_up.rows : 0;
    const u32 wff = std::max(ff, sff);
    lm_gu_.resize(wff);
    lm_uu_.resize(wff);
    lm_act_.resize(wff);
    lm_down_.resize(eN);
    lm_start_.assign(ne + 1, 0);
    lm_tok_.assign(static_cast<u64>(n) * k, 0);

    // Route every token with moe()'s code, then sort its picks by expert id.
    const u32 gating = cfg_.expert_gating;
    for (u32 t = 0; t < n; ++t) {
        const f32* xin = in + static_cast<u64>(t) * eN;
        gemv(L.gate_inp.t, L.gate_inp.p, xin, router_, ne, eN);
        if (L.gate_inp_bias) kern::vec_add(router_, L.gate_inp_bias, ne);
        for (u32 d = 0; d < ne; ++d) {
            if (!std::isfinite(router_[d])) router_[d] = 0.0f;
        }
        switch (gating) {
            case 2:
                for (u32 d = 0; d < ne; ++d)
                    router_[d] = 1.0f / (1.0f + std::exp(-router_[d]));
                break;
            case 4:
                for (u32 d = 0; d < ne; ++d) {
                    const f32 v = router_[d];
                    router_[d] = std::sqrt(v > 20.0f ? v : std::log1p(std::exp(v)));
                }
                break;
            default:
                kern::softmax_inplace(router_, ne);
                break;
        }
        std::memset(used_, 0, ne);
        u32 sel[kMaxRoute];
        f32 w[kMaxRoute];
        for (u32 i = 0; i < k; ++i) {
            f32 best = -1.0f;
            u32 best_id = ne;
            for (u32 e = 0; e < ne; ++e) {
                if (used_[e]) continue;
                if (router_[e] > best) {
                    best = router_[e];
                    best_id = e;
                }
            }
            if (best_id >= ne) best_id = 0;
            used_[best_id] = 1;
            sel[i] = best_id;
            w[i] = best;
        }
        if (cfg_.norm_topk_prob) {
            f32 sum = 0.0f;
            for (u32 i = 0; i < k; ++i) sum += w[i];
            if (sum > 0.0f) {
                for (u32 i = 0; i < k; ++i) w[i] /= sum;
            }
        }
        if (cfg_.expert_weights_scale != 0.0f && cfg_.expert_weights_scale != 1.0f) {
            for (u32 i = 0; i < k; ++i) w[i] *= cfg_.expert_weights_scale;
        }
        if (!expert_hits_.empty()) {
            for (u32 i = 0; i < k; ++i)
                ++expert_hits_[static_cast<u64>(layer) * ne + sel[i]];
        }
        LogicalCache::order_ascending(sel, w, k);
        for (u32 i = 0; i < k; ++i) {
            lm_sel_[static_cast<u64>(t) * k + i] = sel[i];
            lm_w_[static_cast<u64>(t) * k + i] = w[i];
        }
    }

    // Counting sort by expert id. Tokens are appended in ascending order, so one
    // expert's list reads its tokens in the order they were routed.
    for (u32 q = 0; q < n * k; ++q) ++lm_start_[lm_sel_[q] + 1];
    for (u32 e = 0; e < ne; ++e) lm_start_[e + 1] += lm_start_[e];
    {
        std::vector<u32> fill(lm_start_.begin(), lm_start_.end() - 1);
        for (u32 q = 0; q < n * k; ++q) lm_tok_[fill[lm_sel_[q]]++] = q;
    }

    // One acquire per expert, then its whole token list.
    for (u32 e = 0; e < ne; ++e) {
        const u32 b0 = lm_start_[e], b1 = lm_start_[e + 1];
        if (b0 == b1) continue;
        const u8* wg = store_.acquire(layer, e, 0);
        const u8* wu = store_.acquire(layer, e, 1);
        const u8* wd = store_.acquire(layer, e, 2);
        if (!wg || !wu || !wd) return no("an expert failed to load");
        for (u32 q = b0; q < b1; ++q) {
            const u32 flat = lm_tok_[q];
            const u32 t = flat / k;
            const u32 i = flat % k;
            const f32* xin = in + static_cast<u64>(t) * eN;
            gemv(tg, wg, xin, lm_gu_.data(), ff, eN);
            gemv(tu, wu, xin, lm_uu_.data(), ff, eN);
            kern::swiglu(lm_act_.data(), lm_gu_.data(), lm_uu_.data(), ff);
            gemv(td, wd, lm_act_.data(), lm_down_.data(), eN, ff);
            const f32 weight = lm_w_[static_cast<u64>(t) * k + i];
            f32* c = lm_contrib_.data() + static_cast<u64>(t) * eN;
            for (u32 d = 0; d < eN; ++d) c[d] += weight * lm_down_[d];
        }
    }

    // The shared expert is per token, not per expert, and moe() adds it after the
    // routed sum. Same order here: every routed term is already in the row.
    if (L.has_shexp) {
        for (u32 t = 0; t < n; ++t) {
            const f32* xin = in + static_cast<u64>(t) * eN;
            f32 sw = 1.0f;
            if (L.shexp_router.ok()) {
                f32 r = 0.0f;
                gemv(L.shexp_router.t, L.shexp_router.p, xin, &r, 1, eN);
                sw = 1.0f / (1.0f + std::exp(-r));
            }
            gemv(L.shexp_up.t, L.shexp_up.p, xin, lm_uu_.data(), sff, eN);
            if (L.shexp_gate.p) {
                gemv(L.shexp_gate.t, L.shexp_gate.p, xin, lm_gu_.data(), sff, eN);
                kern::swiglu(lm_act_.data(), lm_gu_.data(), lm_uu_.data(), sff);
            } else {
                for (u32 i = 0; i < sff; ++i) {
                    const f32 v = lm_uu_[i];
                    lm_act_[i] = v / (1.0f + std::exp(-v));
                }
            }
            gemv(L.shexp_down.t, L.shexp_down.p, lm_act_.data(), lm_down_.data(), eN, sff);
            f32* c = lm_contrib_.data() + static_cast<u64>(t) * eN;
            for (u32 d = 0; d < eN; ++d) c[d] += sw * lm_down_[d];
        }
    }

    f32* xout = out ? out : x_;
    for (u32 t = 0; t < n; ++t) {
        kern::vec_add(xout + static_cast<u64>(t) * eN,
                      lm_contrib_.data() + static_cast<u64>(t) * eN, eN);
    }

    // Same bookkeeping moe() and moe_batch() do after their expert step. This path
    // is the default prefill, so without it the logical cache, the route tables,
    // the post-prefill warm map and the expert-count file would all stay empty on
    // a prefill that never reaches moe().
    for (u32 t = 0; t < n; ++t) {
        const u32* sel = lm_sel_.data() + static_cast<u64>(t) * k;
        logical_.record(layer, sel, k);
        route_counts_[layer] = k;
        if (route_lists_[layer]) std::memcpy(route_lists_[layer], sel, k * sizeof(u32));
        if (prefilling_ && warm_map_) {
            u8* wm = warm_map_ + static_cast<u64>(layer) * ne;
            for (u32 i = 0; i < k; ++i) {
                if (!wm[sel[i]]) {
                    wm[sel[i]] = 1;
                    ++warm_count_;
                }
            }
        }
        if (decoding_ && dec_map_) {
            u8* dm = dec_map_ + static_cast<u64>(layer) * ne;
            for (u32 i = 0; i < k; ++i) {
                if (!dm[sel[i]]) {
                    dm[sel[i]] = 1;
                    ++dec_count_;
                }
            }
        }
    }
    return true;
}

// Test hook for the layer-major expert pass. It embeds the prompt, runs the real
// attention path up to the first routed layer (run_layer_chunk returns false
// there, after writing that layer's ffn inputs into bxb_), then runs the expert
// step twice: once through moe() for each token and once through
// moe_layer_major(). The two must agree bit for bit.
bool Engine::self_check_moe_layer_major(const u32* ids, u32 n, char* err, u64 err_len) {
    auto fail = [&](const char* m) {
        if (err && err_len) std::snprintf(err, err_len, "%s", m);
        return false;
    };
    if (!ready_) return fail("not loaded");
    if (!ids || n < 2 || n > prefill_batch_max_) return fail("need 2 to prefill_batch_max tokens");
    if (cfg_.n_expert == 0) return fail("not a MoE model");

    u32 first = cfg_.n_layer;
    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        if (!layers_[l].has_dense_ffn) {
            first = l;
            break;
        }
    }
    if (first >= cfg_.n_layer) return fail("no routed layer");

    const u32 eN = cfg_.n_embd;
    for (u32 t = 0; t < n; ++t) {
        const u8* row = static_cast<const u8*>(tok_embd_.p) +
                        static_cast<u64>(ids[t]) * tok_embd_.row_bytes();
        embed_row(ids[t], x_ + static_cast<u64>(t) * eN);
    }
    for (u32 l = 0; l < first; ++l) {
        if (!run_layer_chunk(l, l, x_, n, 0)) return fail("a leading dense layer declined");
    }
    if (run_layer_chunk(first, first, x_, n, 0)) return fail("the first routed layer did not decline");

    const u64 rows = static_cast<u64>(n) * eN;
    std::vector<f32> base(x_, x_ + rows);   // residual before the expert step
    std::vector<f32> xin(bxb_, bxb_ + rows);  // that layer's ffn inputs
    std::vector<f32> per_token(base);

    // Path A: moe() once per token, exactly as the decode path runs it.
    for (u32 t = 0; t < n; ++t) {
        const f32* xin_t = xin.data() + static_cast<u64>(t) * eN;
        f32* dst = per_token.data() + static_cast<u64>(t) * eN;
        for (u32 d = 0; d < eN; ++d) x_[d] = dst[d];
        if (!moe(first, xin_t)) return fail("moe() failed");
        for (u32 d = 0; d < eN; ++d) dst[d] = x_[d];
    }

    // Path B: one pass over the prompt.
    for (u64 i = 0; i < rows; ++i) x_[i] = base[i];
    std::memcpy(bxb_, xin.data(), static_cast<size_t>(rows) * sizeof(f32));
    const char* why = "no reason given";
    if (!moe_layer_major(first, n, &why)) {
        if (err && err_len) std::snprintf(err, err_len, "moe_layer_major declined: %s", why);
        return false;
    }

    for (u32 t = 0; t < n; ++t) {
        for (u32 d = 0; d < eN; ++d) {
            const u32 idx = t * eN + d;
            if (std::memcmp(&x_[idx], &per_token[idx], sizeof(f32)) != 0) {
                if (err && err_len) {
                    std::snprintf(err, err_len,
                                  "token %u dim %u: %.9g against %.9g", t, d,
                                  static_cast<double>(x_[idx]),
                                  static_cast<double>(per_token[idx]));
                }
                return false;
            }
        }
    }
    return true;
}

bool Engine::moe(u32 layer, const f32* xin) {
    Layer& L = layers_[layer];

    // gpt-oss: per-expert bias vector at expert e's offset within a [width, n_expert] F32 tensor.
    auto add_expert_bias = [](const Mat& m, u32 e, f32* dst, u32 n) {
        if (!m.p || m.t != TensorType::F32) return;
        const f32* b = static_cast<const f32*>(m.p) + static_cast<u64>(e) * m.cols;
        for (u32 i = 0; i < n; ++i) dst[i] += b[i];
    };

    // Dense decoder (llama/mistral-style, or leading_dense MLA layers): one SwiGLU FFN, no routing.
    if (!cfg_.n_expert || L.has_dense_ffn) {
        const u32 ff = L.ffn_up.rows;
        TraceLayer* trace = trace_on() && cfg_.is_qwen35 && layer < DeepTrace::kLayers
                                ? &trace_stage(prefilling_).layer[layer]
                                : nullptr;
        if (trace) ++trace->ffn_calls;
        f64 phase_t = trace ? now_s() : 0.0;
        gemv(L.ffn_up.t, L.ffn_up.p, xin, uu_, ff, cfg_.n_embd);
        if (L.ffn_gate.p) gemv(L.ffn_gate.t, L.ffn_gate.p, xin, gu_, ff, cfg_.n_embd);
        if (trace) { trace->ffn_gateup += now_s() - phase_t; phase_t = now_s(); }
        if (L.ffn_gate.p) {
            kern::swiglu(act_, gu_, uu_, ff);
        } else {
            // nemotron_h: relu² activation (no gate)
            for (u32 i = 0; i < ff; ++i) { const f32 v = uu_[i]; act_[i] = v > 0.0f ? v * v : 0.0f; }
        }
        // ARD Phase 1 (Gate A1): exact-zero density of the down-input, measured
        // fused with activation production (no separate scan in the hot path
        // unless MOKSHA_ARD is set).
        if (ard_on()) {
            ++g_ard.ffn_calls;
            g_ard.down_elems += ff;
            for (u32 i = 0; i < ff; ++i) if (act_[i] == 0.0f) ++g_ard.down_zeros;
            if (L.ffn_gate.p) {
                g_ard.gate_elems += ff;
                for (u32 i = 0; i < ff; ++i) if (gu_[i] == 0.0f) ++g_ard.gate_zeros;
            }
        }
        if (L.ffn_sub_norm)
            kern::rmsnorm(act_, act_, L.ffn_sub_norm, ff, cfg_.rms_eps);
        if (has_hadamard_) fwht_transform(act_, ff);  // folded ffn_down input
        if (trace) { trace->ffn_act += now_s() - phase_t; phase_t = now_s(); }
        // ARD Track A (Phase 3, opt-in MOKSHA_ARD_SPARSE=1): ReLU² FFNs are ~89%
        // exact-zero at the down-input. Build the nonzero list once and run a
        // sparse down GEMV that skips ~89% of the weight blocks. Exact (zeros
        // contribute exactly 0), so greedy parity is preserved. Only for NVFP4
        // down weights (the sparse kernel's type); other types fall through.
        static const bool ard_sparse = [] { const char* e = std::getenv("MOKSHA_ARD_SPARSE"); return e && *e; }();
        if (ard_sparse && !L.ffn_gate.p && L.ffn_down.t == TensorType::NVFP4 && !has_hadamard_) {
            u32 nnz = 0;
            for (u32 i = 0; i < ff; ++i) {
                const f32 v = act_[i];
                if (v != 0.0f) { nz_idx_[nnz] = i; nz_val_[nnz] = v; ++nnz; }
            }
            kern::avx2::gemv_nvfp4_sparse(L.ffn_down.p, act_, down_, cfg_.n_embd, ff,
                                          nz_idx_, nz_val_, nnz);
        } else {
            gemv(L.ffn_down.t, L.ffn_down.p, act_, down_, cfg_.n_embd, ff);
        }
        if (trace) trace->ffn_down += now_s() - phase_t;
        probe_dense_down(layer, pos_, L.ffn_down.t, L.ffn_down.p, act_, down_, cfg_.n_embd, ff);
        residual_add(down_, cfg_.n_embd);
        route_counts_[layer] = 0;
        return true;
    }

    const f64 t_r0 = prof_on() ? now_s() : 0.0;
    gemv(L.gate_inp.t, L.gate_inp.p, xin, router_, cfg_.n_expert, cfg_.n_embd);
    if (L.gate_inp_bias) kern::vec_add(router_, L.gate_inp_bias, cfg_.n_expert);
    for (u32 d = 0; d < cfg_.n_expert; ++d) {
        if (!std::isfinite(router_[d])) router_[d] = 0.0f;
    }
    const u32 gating = cfg_.expert_gating;
    switch (gating) {
        case 2:
            // DeepSeek-V2/V3: per-expert sigmoid gate (no cross-expert normalisation).
            for (u32 d = 0; d < cfg_.n_expert; ++d) router_[d] = 1.0f / (1.0f + std::exp(-router_[d]));
            break;
        case 3:
            // Raw logits select the experts; softmax is applied to the top-k
            // weights only, after selection (llama.cpp SOFTMAX_WEIGHT).
            break;
        case 4:
            // sqrt(softplus(logits)) (legacy; no current arch selects it).
            for (u32 d = 0; d < cfg_.n_expert; ++d) {
                const f32 v = router_[d];
                router_[d] = std::sqrt(v > 20.0f ? v : std::log1p(std::exp(v)));
            }
            break;
        default:
            kern::softmax_inplace(router_, cfg_.n_expert);
            break;
    }

    u32 k = cfg_.n_expert_used ? cfg_.n_expert_used : 1;
    if (k > cfg_.n_expert) k = cfg_.n_expert;
    // arch_resolve() already refuses files above this limit; never clamp here.
    if (k > kMaxRoute) return false;

    std::memset(used_, 0, cfg_.n_expert);
    u32 sel[kMaxRoute];
    f32 w[kMaxRoute];
    for (u32 i = 0; i < k; ++i) {
        f32 best = -1.0f;
        u32 best_id = cfg_.n_expert;
        for (u32 e = 0; e < cfg_.n_expert; ++e) {
            if (used_[e]) continue;
            if (router_[e] > best) {
                best = router_[e];
                best_id = e;
            }
        }
        if (best_id >= cfg_.n_expert) best_id = 0;  // never emit an invalid id
        used_[best_id] = 1;
        sel[i] = best_id;
        w[i] = best;
    }
    if (gating == 3) kern::softmax_inplace(w, k);
    if (cfg_.norm_topk_prob) {
        f32 sum = 0.0f;
        for (u32 i = 0; i < k; ++i) sum += w[i];
        if (sum > 0.0f) {
            for (u32 i = 0; i < k; ++i) w[i] /= sum;
        }
    }
    if (cfg_.expert_weights_scale != 0.0f && cfg_.expert_weights_scale != 1.0f) {
        for (u32 i = 0; i < k; ++i) w[i] *= cfg_.expert_weights_scale;
    }
    if (!expert_hits_.empty()) {
        for (u32 i = 0; i < k; ++i)
            ++expert_hits_[static_cast<u64>(layer) * cfg_.n_expert + sel[i]];
    }
    LogicalCache::order_ascending(sel, w, k);
    if (prof_on()) g_prof.router += now_s() - t_r0;

    // Hint diagnostics (cache-only accounting, no effect on the result). The
    // previous pass over this layer is still in route_lists_[layer].
    const u32 prev_n = route_counts_[layer];
    if (prev_n) {
        for (u32 i = 0; i < k; ++i) {
            for (u32 j = 0; j < prev_n; ++j) {
                if (route_lists_[layer][j] == sel[i]) {
                    ++stats_.reuse_hits;
                    break;
                }
            }
        }
        stats_.reuse_slots += k;
    }
    if (pred_n_) {
        const u32 pn = std::min(pred_n_, k);
        for (u32 i = 0; i < k; ++i) {
            for (u32 j = 0; j < pn; ++j) {
                if (pred_[j] == sel[i]) {
                    ++stats_.lookahead_hits;
                    break;
                }
            }
        }
        stats_.lookahead_slots += k;
    }

    // Next-use hints for the slot eviction rule, before anything can evict: the
    // experts this layer actually needs plus the ones the Fate predictor expected
    // for it. Slots holding either are the last to be chosen as victims.
    //
    // Note what this can and cannot buy: the store only protects slots whose
    // layer is the one running (physical_store.cpp pick_victim), and a slot that
    // a later token could reuse at this layer is evicted long before the layer
    // runs again. Feeding the previous pass's selection in as well was measured
    // on both real checkpoints and changed no miss or eviction count, so it is
    // not done here — see README "Measured on real checkpoints".
    // A baked model has every expert resident, so there is nothing to hint or
    // prefetch; the store would otherwise still issue per-expert file advice.
    const bool baked = bake_.active();
    if (!baked) store_.hint(layer, sel, k);

    // Fate lookahead prefetch computed at the previous layer. The eviction hint
    // only takes the top `k` predictions: that is how many experts the layer can
    // consume, so protecting more would protect slots that cannot be used before
    // the next eviction anyway. Prefetch still warms the full predicted list.
    if (pred_n_) {
        if (!baked) {
            store_.hint(layer, pred_, std::min(pred_n_, k));
            if (opts_.prefetch) store_.prefetch(layer, pred_, pred_n_, &pool_);
        }
        pred_n_ = 0;
    }
    // Kraken sidecar: the file's per-layer popularity order is a ready-made
    // residency/prefetch hint (advisory only, never changes the result).
    // Prefetch the NEXT layer so its expert reads overlap this layer's compute.
    if (sidecar_n_ && !baked) {
        const u32* hot = sidecar_hot_ + static_cast<u64>(layer) * sidecar_n_;
        store_.hint(layer, hot, sidecar_n_);
        if (opts_.prefetch && layer + 1 < cfg_.n_layer)
            store_.prefetch(layer + 1, sidecar_hot_ + static_cast<u64>(layer + 1) * sidecar_n_,
                            sidecar_n_, &pool_);
    }

    std::memset(moe_out_, 0, static_cast<u64>(cfg_.n_embd) * sizeof(f32));
    const TensorType tg = baked ? bake_.type() : experts_.tensor(layer, 0)->type;
    const TensorType tu = baked ? bake_.type() : experts_.tensor(layer, 1)->type;
    const TensorType td = baked ? bake_.type() : experts_.tensor(layer, 2)->type;
    // Expert payload source: the resident bake when enabled, else the store.
    auto wpart = [&](u32 e, u32 p) -> const u8* {
        return baked ? bake_.part(layer, e, p) : store_.acquire(layer, e, p);
    };

    // Read exactly this layer's width: layers may differ, and using the
    // model-wide maximum here would read past the expert slab.
    const u32 ff = experts_.n_ff_layer(layer);
    // Fused acquire-all-then-compute needs k slots resident at once; a ring
    // smaller than k would evict a just-acquired expert mid-use, so fall back
    // to the serial per-expert path there (tiny test rings only).
    const bool fuse = !store_.paged() || store_.zero_copy() || store_.slot_count() >= k;
    if (!fuse) {
        for (u32 i = 0; i < k; ++i) {
            const u32 e = sel[i];
            const f64 t_a0 = prof_on() ? now_s() : 0.0;
            const u8* wg = wpart(e, 0);
            const u8* wu = wpart(e, 1);
            const u8* wd = wpart(e, 2);
            if (prof_on()) g_prof.acquire += now_s() - t_a0;
            if (!wg || !wu || !wd) return false;
            const f64 t_g0 = prof_on() ? now_s() : 0.0;
            gemv(tg, wg, xin, gu_, ff, cfg_.n_embd);
            gemv(tu, wu, xin, uu_, ff, cfg_.n_embd);
            if (prof_on()) g_prof.gemv += now_s() - t_g0;
            if (L.gate_exps_bias.p) add_expert_bias(L.gate_exps_bias, e, gu_, ff);
            if (L.up_exps_bias.p) add_expert_bias(L.up_exps_bias, e, uu_, ff);
            if (gating == 3)
                kern::swiglu_oai(act_, gu_, uu_, ff);
            else
                kern::swiglu(act_, gu_, uu_, ff);
            if (prof_on()) g_prof.act += now_s() - t_g0;
            const f64 t_d0 = prof_on() ? now_s() : 0.0;
            gemv(td, wd, act_, down_, cfg_.n_embd, ff);
            if (prof_on()) g_prof.gemv += now_s() - t_d0;
            if (L.down_exps_bias.p) add_expert_bias(L.down_exps_bias, e, down_, cfg_.n_embd);
            const f32 weight = w[i];
            const f64 t_c0 = prof_on() ? now_s() : 0.0;
            for (u32 d = 0; d < cfg_.n_embd; ++d) moe_out_[d] += weight * down_[d];
            if (prof_on()) { g_prof.acc += now_s() - t_c0; ++g_prof.calls; }
        }
    } else {
    // Acquire every routed expert's parts up front so the fused GEMV has all
    // weight pointers and the experts' page faults overlap.
    const u8* wg_[kMaxRoute];
    const u8* wu_[kMaxRoute];
    const u8* wd_[kMaxRoute];
    f32* gu_p_[kMaxRoute];
    f32* uu_p_[kMaxRoute];
    f32* act_p_[kMaxRoute];
    f32* down_p_[kMaxRoute];
    const f64 t_a0 = prof_on() ? now_s() : 0.0;
    for (u32 i = 0; i < k; ++i) {
        const u32 e = sel[i];
        wg_[i] = wpart(e, 0);
        wu_[i] = wpart(e, 1);
        wd_[i] = wpart(e, 2);
        if (!wg_[i] || !wu_[i] || !wd_[i]) {
            // A rejected part means the expert index is inconsistent. Abort the
            // token instead of summing a partial set and returning plausible
            // but wrong logits.
            return false;
        }
        gu_p_[i] = gu2_ + static_cast<u64>(i) * n_max_ff_;
        uu_p_[i] = uu2_ + static_cast<u64>(i) * n_max_ff_;
        act_p_[i] = act2_ + static_cast<u64>(i) * n_max_ff_;
        down_p_[i] = down2_ + static_cast<u64>(i) * cfg_.n_embd;
        store_.pin(layer, e);  // hold it: the next acquire must not evict it
    }
    if (prof_on()) g_prof.acquire += now_s() - t_a0;
    // Fused gate+up GEMV: all k experts in one parallel job (shared input xin).
    const f64 t_g0 = prof_on() ? now_s() : 0.0;
    gemv_gate_up(tg, tu, wg_, wu_, xin, gu_p_, uu_p_, k, ff, cfg_.n_embd);
    if (prof_on()) g_prof.gemv += now_s() - t_g0;
    // Per-expert gate/up bias + activation.
    const f64 t_act0 = prof_on() ? now_s() : 0.0;
    for (u32 i = 0; i < k; ++i) {
        const u32 e = sel[i];
        if (L.gate_exps_bias.p) add_expert_bias(L.gate_exps_bias, e, gu_p_[i], ff);
        if (L.up_exps_bias.p) add_expert_bias(L.up_exps_bias, e, uu_p_[i], ff);
        if (gating == 3)  // gpt-oss SOFTMAX_WEIGHT -> OAI clamped SwiGLU
            kern::swiglu_oai(act_p_[i], gu_p_[i], uu_p_[i], ff);
        else
            kern::swiglu(act_p_[i], gu_p_[i], uu_p_[i], ff);
    }
    if (prof_on()) g_prof.act += now_s() - t_act0;
    // Fused down GEMV: all k experts in one parallel job (per-expert input act).
    const f64 t_d0 = prof_on() ? now_s() : 0.0;
    gemv_down(td, wd_, act_p_, down_p_, k, cfg_.n_embd, ff);
    if (prof_on()) g_prof.gemv += now_s() - t_d0;
    // Down bias + weighted accumulate.
    const f64 t_c0 = prof_on() ? now_s() : 0.0;
    for (u32 i = 0; i < k; ++i) {
        const u32 e = sel[i];
        if (L.down_exps_bias.p) add_expert_bias(L.down_exps_bias, e, down_p_[i], cfg_.n_embd);
        const f32 weight = w[i];
        for (u32 d = 0; d < cfg_.n_embd; ++d) moe_out_[d] += weight * down_p_[i][d];
    }
    if (prof_on()) {
        g_prof.acc += now_s() - t_c0;
        g_prof.calls += k;
    }
    for (u32 i = 0; i < k; ++i) store_.unpin(layer, sel[i]);
    }

    if (!dump_path_.empty() && pos_ < dump_pos_ && layer < dump_layers_) {
        std::fprintf(stderr, "probe: sel L%u", layer);
        for (u32 i = 0; i < k; ++i) std::fprintf(stderr, " %u:%.6f", sel[i], static_cast<double>(w[i]));
        std::fprintf(stderr, "\n");
    }
    dump_node(pos_, layer, "moe_routed", moe_out_, cfg_.n_embd);
    if (L.has_shexp) {
        f32 sw = 1.0f;
        if (L.shexp_router.ok()) {
            f32 r = 0.0f;
            gemv(L.shexp_router.t, L.shexp_router.p, xin, &r, 1, cfg_.n_embd);
            sw = 1.0f / (1.0f + std::exp(-r));
        }
        const u32 ff = L.shexp_up.rows;
        gemv(L.shexp_up.t, L.shexp_up.p, xin, uu_, ff, cfg_.n_embd);
        if (L.shexp_gate.p) {
            gemv(L.shexp_gate.t, L.shexp_gate.p, xin, gu_, ff, cfg_.n_embd);
            kern::swiglu(act_, gu_, uu_, ff);
        } else {
            for (u32 i = 0; i < ff; ++i) {
                const f32 v = uu_[i];
                act_[i] = v / (1.0f + std::exp(-v));  // SiLU(up), no gate
            }
        }
        gemv(L.shexp_down.t, L.shexp_down.p, act_, down_, cfg_.n_embd, ff);
        dump_node(pos_, layer, "shexp", down_, cfg_.n_embd);
        for (u32 d = 0; d < cfg_.n_embd; ++d) moe_out_[d] += sw * down_[d];
        if (!dump_path_.empty())
            std::fprintf(stderr, "probe: shexp gate L%u sw %.6f\n", layer, static_cast<double>(sw));
    }
    dump_node(pos_, layer, "moe_out", moe_out_, cfg_.n_embd);

    residual_add(moe_out_, cfg_.n_embd);

    logical_.record(layer, sel, k);
    route_counts_[layer] = k;
    if (route_lists_[layer]) std::memcpy(route_lists_[layer], sel, k * sizeof(u32));
    // Post-prefill warm-up: record the experts this prompt token selected.
    if (prefilling_ && warm_map_) {
        u8* wm = warm_map_ + static_cast<u64>(layer) * cfg_.n_expert;
        for (u32 i = 0; i < k; ++i) {
            if (!wm[sel[i]]) { wm[sel[i]] = 1; ++warm_count_; }
        }
    }
    // Decode census: distinct experts per layer across generated tokens.
    if (decoding_ && dec_map_) {
        u8* dm = dec_map_ + static_cast<u64>(layer) * cfg_.n_expert;
        for (u32 i = 0; i < k; ++i) {
            if (!dm[sel[i]]) { dm[sel[i]] = 1; ++dec_count_; }
        }
    }
    pred_n_ = logical_.predict(layer + 1, pred_, kMaxRoute);
    return true;
}

// YaRN NTK-by-parts RoPE (deepseek2): rotates consecutive pairs (i, i+1),
// matching ggml's GGML_ROPE_TYPE_NORM. Pure rotation (magnitude 1.0); the
// cos/sin mscale cancels for deepseek2 and is folded into the KQ scale.
static void mla_rope_yarn(f32* v, u32 n_rot, u32 pos, f32 theta, f32 freq_scale,
                          f32 corr0, f32 corr1, f32 ext_factor) {
    const u32 half = n_rot / 2;
    const f32 theta_scale = std::pow(theta, -2.0f / static_cast<f32>(n_rot));
    const f32 denom = std::max(0.001f, corr1 - corr0);
    for (u32 i = 0; i < half; ++i) {
        const f32 inv = std::pow(theta_scale, static_cast<f32>(i));  // theta^(-2i/n_rot)
        const f32 theta_extrap = static_cast<f32>(pos) * inv;
        const f32 theta_interp = freq_scale * theta_extrap;
        const f32 y = (static_cast<f32>(i) - corr0) / denom;         // i0/2 == i
        const f32 ramp = 1.0f - std::min(1.0f, std::max(0.0f, y));
        const f32 ramp_mix = ramp * ext_factor;
        const f32 ang = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        const f32 c = std::cos(ang), s = std::sin(ang);
        const f32 a = v[2 * i];
        const f32 b = v[2 * i + 1];
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
}

// MLA (deepseek2) forward: absorbed low-rank KV attention.
bool Engine::forward_mla(u32 token, u32 pos) {
    if (token >= cfg_.n_vocab || pos >= n_ctx_) return false;
    const u32 nope = cfg_.head_k - cfg_.n_rot;
    const u32 hk = cfg_.head_k, hvv = cfg_.head_v, kr = cfg_.n_rot, kl = cfg_.kv_lora;
    const u8* row = static_cast<const u8*>(tok_embd_.p) + static_cast<u64>(token) * tok_embd_.row_bytes();
    embed_row(token, x_);

    auto run_layer = [&](u32 l, u32 kv_slot) -> bool {
        Layer& L = layers_[l];
        kern::rmsnorm(xb_, x_, L.attn_norm, cfg_.n_embd, cfg_.rms_eps);
        // q = Wq·xb  [n_head*head_k]
        gemv(L.wq.t, L.wq.p, xb_, q_, cfg_.n_head * hk, cfg_.n_embd);
        // partial RoPE on q_pe (last n_rot dims of each head)
        const bool yarn = cfg_.rope_yarn_freq_scale > 0.0f;
        const f32 freq_scale = yarn ? cfg_.rope_yarn_freq_scale : 1.0f;
        const f32 ext = yarn ? 1.0f : 0.0f;
        for (u32 h = 0; h < cfg_.n_head; ++h) {
            f32* qpe = q_ + (u64)h * hk + nope;
            mla_rope_yarn(qpe, kr, pos, cfg_.rope_theta, freq_scale,
                          cfg_.rope_yarn_corr0, cfg_.rope_yarn_corr1, ext);
        }
        // kv_cmpr_pe = Wkv_a·xb  [kv_lora + n_rot]
        gemv(L.wkv_a.t, L.wkv_a.p, xb_, mla_kvc_, kl + kr, cfg_.n_embd);
        // normalize the compressed-KV part (attn_kv_a_norm), not the k_pe tail
        if (L.kv_a_norm) kern::rmsnorm(mla_kvc_, mla_kvc_, L.kv_a_norm, kl, cfg_.rms_eps);
        // RoPE k_pe (single shared head)
        mla_rope_yarn(mla_kvc_ + kl, kr, pos, cfg_.rope_theta, freq_scale,
                      cfg_.rope_yarn_corr0, cfg_.rope_yarn_corr1, ext);
        // store compressed KV for this position
        f32* dst = mla_cache_ + ((u64)kv_slot * n_ctx_ + pos) * (kl + kr);
        std::memcpy(dst, mla_kvc_, (u64)(kl + kr) * sizeof(f32));
        mla_attention(kv_slot, pos, L);
        gemv(L.wo.t, L.wo.p, attn_, proj_, cfg_.n_embd, cfg_.n_head * hvv);
        residual_add(proj_, cfg_.n_embd);
        kern::rmsnorm(xb_, x_, L.ffn_norm, cfg_.n_embd, cfg_.rms_eps);
        return moe(l, xb_);
    };

    for (u32 l = 0; l < loop_begin_; ++l) if (!run_layer(l, l)) return false;
    const u32 span = loop_end_ - loop_begin_;
    for (u32 r = 0; r < loops_; ++r)
        for (u32 i = 0; i < span; ++i)
            if (!run_layer(loop_begin_ + i, loop_begin_ + i * loops_ + r)) return false;
    for (u32 l = loop_end_; l < cfg_.n_layer; ++l)
        if (!run_layer(l, loop_begin_ + span * loops_ + (l - loop_end_))) return false;

    kern::rmsnorm(xb_, x_, out_norm_, cfg_.n_embd, cfg_.rms_eps);
    if (want_logits_) {
        gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, cfg_.n_embd);
        logit_scale_apply();
    }
    ++stats_.tokens;
    ++pos_;
    return true;
}

void Engine::mla_attention(u32 kv_slot, u32 pos, const Layer& L) {
    const u32 nope = cfg_.head_k - cfg_.n_rot, hk = cfg_.head_k, hvv = cfg_.head_v, kr = cfg_.n_rot, kl = cfg_.kv_lora;
    // Wkv_b is [ne0=kv_lora, ne1=kvb_cols] (row-major: out*kv_lora + r).
    const u64 wkv_b_row = type_row_bytes(L.wkv_b.t, kl);  // bytes for one out-row (kv_lora elems)
    const u8* wb = (const u8*)L.wkv_b.p;
    const u32 n = pos + 1;
    const f32 scale = cfg_.mla_kq_scale > 0.0f ? cfg_.mla_kq_scale : 1.0f / std::sqrt((f32)hk);
    f32* tmp = mla_wb_;  // [max(nope,hvv) * kl] dequant scratch
    for (u32 h = 0; h < cfg_.n_head; ++h) {
        const f32* qh = q_ + (u64)h * hk;
        const f32* q_nope = qh;
        const f32* q_pe = qh + nope;
        f32* qabs = mla_qabs_ + (u64)h * kl;
        f32* acc = mla_acc_ + (u64)h * kl;
        f32* sc = mla_scores_;  // serial: single buffer
        // q_absorbed[r] = sum_d Wkv_b_k[h][d][r] * q_nope[d]; dequant the nope k-rows.
        for (u32 d = 0; d < nope; ++d) {
            const u8* wrow = wb + (u64)(h * (nope + hvv) + d) * wkv_b_row;
            kern::dequant_row(L.wkv_b.t, wrow, tmp + (u64)d * kl, kl);
        }
        for (u32 r = 0; r < kl; ++r) {
            f32 s = 0.0f;
            for (u32 d = 0; d < nope; ++d) s += tmp[(u64)d * kl + r] * q_nope[d];
            qabs[r] = s;
        }
        for (u32 t = 0; t < n; ++t) {
            const f32* ct = mla_cache_ + ((u64)kv_slot * n_ctx_ + t) * (kl + kr);
            sc[t] = (kern::dot_f32(qabs, ct, kl) + kern::dot_f32(q_pe, ct + kl, kr)) * scale;
        }
        kern::softmax_inplace(sc, n);
        for (u32 r = 0; r < kl; ++r) acc[r] = 0.0f;
        for (u32 t = 0; t < n; ++t) {
            const f32 p = sc[t];
            const f32* ct = mla_cache_ + ((u64)kv_slot * n_ctx_ + t) * (kl + kr);
            for (u32 r = 0; r < kl; ++r) acc[r] += p * ct[r];
        }
        // out[h][d_v] = sum_r acc[r] * Wkv_b_v[h][d_v][r]; dequant the hvv v-rows.
        for (u32 d = 0; d < hvv; ++d) {
            const u8* wrow = wb + (u64)(h * (nope + hvv) + nope + d) * wkv_b_row;
            kern::dequant_row(L.wkv_b.t, wrow, tmp + (u64)d * kl, kl);
        }
        f32* oh = attn_ + (u64)h * hvv;
        for (u32 d = 0; d < hvv; ++d) {
            const f32* wv = tmp + (u64)d * kl;
            oh[d] = kern::dot_f32(acc, wv, kl);
        }
    }
}

bool Engine::forward_qwen4exp(u32 token, u32 pos) {
    (void)token;
    (void)pos;
    std::fprintf(stderr,
                 "moksha: qwen4exp forward is not implemented "
                 "(needs Qwen Sparse Attention, Gated Residual, n-gram PLE)\n");
    return false;
}

// qwen35 helpers ----------------------------------------------------------------
// Partial RoPE over the first n_rot dims (NeoX half-split, matching Qwen3.5's
// rotate_half). For text the three mrope sections share one position, so the
// section recomposition reduces to this standard rotation.
static void qwen35_rope_partial(f32* v, u32 n_head, u32 head_dim, u32 n_rot, u32 pos,
                                f32 theta) {
    const u32 half = n_rot / 2;
    for (u32 h = 0; h < n_head; ++h) {
        f32* p = v + static_cast<u64>(h) * head_dim;
        for (u32 i = 0; i < half; ++i) {
            const f32 inv = std::pow(theta, -2.0f * f32(i) / f32(n_rot));
            const f32 ang = f32(pos) * inv;
            const f32 c = std::cos(ang), s = std::sin(ang);
            const f32 a = p[i], b = p[i + half];
            p[i] = a * c - b * s;
            p[i + half] = a * s + b * c;
        }
    }
}

static void qwen35_l2norm(f32* v, u32 n, f32 eps) {
    f32 ss = 0.0f;
    for (u32 i = 0; i < n; ++i) ss += v[i] * v[i];
    const f32 inv = 1.0f / std::sqrt(ss + eps);
    for (u32 i = 0; i < n; ++i) v[i] *= inv;
}

// Gated full-attention layer (every full_attn_interval-th block).
void Engine::qwen35_full_attn(u32 l, u32 kv_slot, u32 pos) {
    Layer& L = layers_[l];
    const u32 hd = cfg_.n_head_dim;
    const u32 nh = cfg_.n_head, nkv = cfg_.n_head_kv;
    const u32 qdim = nh * hd;
    TraceLayer* trace = trace_on() && l < DeepTrace::kLayers ? &trace_stage(prefilling_).layer[l] : nullptr;
    if (trace) ++trace->full_calls;
    f64 phase_t = trace ? now_s() : 0.0;
    if (has_hadamard_) fwht_transform(xb_, cfg_.n_embd);
    // Fused Q+gate projection, interleaved per head: [q0|g0|q1|g1|...].
    gemv(L.wq.t, L.wq.p, xb_, qg_full_, 2u * qdim, cfg_.n_embd);
    for (u32 h = 0; h < nh; ++h) {
        const f32* qh = qg_full_ + static_cast<u64>(h) * 2u * hd;   // query
        f32* dst = q_ + static_cast<u64>(h) * hd;
        kern::vec_copy(dst, qh, hd);
        if (L.q_norm) kern::rmsnorm(dst, dst, L.q_norm, hd, cfg_.rms_eps);
    }
    if (trace) { trace->full_qg += now_s() - phase_t; phase_t = now_s(); }
    gemv(L.wk.t, L.wk.p, xb_, k_, nkv * hd, cfg_.n_embd);
    if (L.k_norm) {
        for (u32 h = 0; h < nkv; ++h)
            kern::rmsnorm(k_ + static_cast<u64>(h) * hd, k_ + static_cast<u64>(h) * hd, L.k_norm,
                          hd, cfg_.rms_eps);
    }
    gemv(L.wv.t, L.wv.p, xb_, v_, nkv * hd, cfg_.n_embd);
    if (trace) { trace->full_kv += now_s() - phase_t; phase_t = now_s(); }
    qwen35_rope_partial(q_, nh, hd, cfg_.n_rot, pos, cfg_.rope_theta);
    qwen35_rope_partial(k_, nkv, hd, cfg_.n_rot, pos, cfg_.rope_theta);
    kv_.store(kv_slot, pos, k_, v_);
    if (trace) { trace->full_rope_store += now_s() - phase_t; phase_t = now_s(); }
    attention(kv_slot, pos, nullptr);
    if (trace) { trace->full_attn += now_s() - phase_t; phase_t = now_s(); }
    // sigmoid gate, interleaved per head (gate follows each query head).
    for (u32 h = 0; h < nh; ++h) {
        const f32* g = qg_full_ + static_cast<u64>(h) * 2u * hd + hd;
        f32* o = attn_ + static_cast<u64>(h) * hd;
        for (u32 i = 0; i < hd; ++i) o[i] /= (1.0f + std::exp(-g[i]));
    }
    if (has_hadamard_ && L.wo.p) {
        const u32 qdim2 = nh * hd;
        fwht_transform(attn_, qdim2);  // folded attn_output input
    }
    if (trace) { trace->full_gate += now_s() - phase_t; phase_t = now_s(); }
    gemv(L.wo.t, L.wo.p, attn_, proj_, cfg_.n_embd, qdim);
    if (trace) trace->full_wo += now_s() - phase_t;
}

// Gated DeltaNet (linear attention) layer.
void Engine::qwen35_linear(u32 l) {
    Layer& L = layers_[l];
    const u32 hd = cfg_.ssm_d_state;           // head_k == head_v
    const u32 nk = cfg_.ssm_n_group;           // k-heads
    const u32 nv = cfg_.ssm_dt_rank;           // v-heads
    const u32 key_dim = nk * hd;
    const u32 value_dim = cfg_.ssm_d_inner;
    const u32 conv_dim = 2u * key_dim + value_dim;
    TraceLayer* trace = trace_on() && l < DeepTrace::kLayers ? &trace_stage(prefilling_).layer[l] : nullptr;
    if (trace) ++trace->linear_calls;
    f64 phase_t = trace ? now_s() : 0.0;

    // ssm_beta/ssm_alpha are plain F32 projections and are not folded, so they
    // read the primal residual before xb_ is rotated for the folded qkv/gate.
    gemv(L.ssm_beta.t, L.ssm_beta.p, xb_, ssm_beta_, nv, cfg_.n_embd);
    gemv(L.ssm_alpha.t, L.ssm_alpha.p, xb_, ssm_alpha_, nv, cfg_.n_embd);
    if (trace) { trace->linear_aux += now_s() - phase_t; phase_t = now_s(); }
    if (has_hadamard_) fwht_transform(xb_, cfg_.n_embd);  // folded attn_qkv/gate input
    gemv(L.wqkv.t, L.wqkv.p, xb_, ssm_qkv_, conv_dim, cfg_.n_embd);      // raw qkv
    gemv(L.wqkv_gate.t, L.wqkv_gate.p, xb_, ssm_z_, value_dim, cfg_.n_embd);
    if (trace) { trace->linear_proj += now_s() - phase_t; phase_t = now_s(); }
    qwen35_linear_post(l);
}

// qwen35 recurrent tail tasks. Each v-head owns a disjoint slice of the state
// (ssm_state_[l][h]) and of ssm_o_[h], and reads only its own beta/decay and the
// shared q/k/v rows. Fanning the per-head loops over the pool therefore cannot
// change one value: each head keeps the exact summation order it had serially,
// only the heads now run side by side.
struct Q35DeltaCtx {
    f32* state = nullptr;  // [nv * hd * hd] this layer's state, head-major
    const f32* q = nullptr;
    const f32* k = nullptr;
    const f32* v = nullptr;
    const f32* g = nullptr;     // [nv] log-decay
    const f32* beta = nullptr;  // [nv] sigmoid(beta)
    f32* o = nullptr;           // [value_dim]
    u32 nk = 0, hd = 0;
    f32 scale = 1.0f;
};

void q35_delta_task(void* raw, u32 h, u32) {
    Q35DeltaCtx* c = static_cast<Q35DeltaCtx*>(raw);
    const u32 hd = c->hd;
    const u32 kh = h % c->nk;
    const f32* qh = c->q + static_cast<u64>(kh) * hd;
    const f32* khv = c->k + static_cast<u64>(kh) * hd;
    const f32* vh = c->v + static_cast<u64>(h) * hd;
    f32* M = c->state + static_cast<u64>(h) * hd * hd;
    const f32 eg = std::exp(c->g[h]);
    const f32 beta = c->beta[h];
    f32* oh = c->o + static_cast<u64>(h) * hd;
    // One pass per state row: decay it, take the error, apply the outer update,
    // then project it with q while it is still hot. This is the same arithmetic
    // in the same order per element as three separate sweeps (decay all rows,
    // update all rows, project all rows), so the numbers do not move; it only
    // cuts the state traffic from three sweeps to one read plus one write.
    for (u32 j = 0; j < hd; ++j) {
        f32* row = M + static_cast<u64>(j) * hd;
        for (u32 i = 0; i < hd; ++i) row[i] *= eg;  // S *= exp(g)
        const f32 sum = kern::dot_f32(row, khv, hd);
        const f32 e = (vh[j] - sum) * beta;
        for (u32 i = 0; i < hd; ++i) row[i] += e * khv[i];
        oh[j] = c->scale * kern::dot_f32(row, qh, hd);
    }
}

// Causal depthwise conv over [history | current] plus SiLU, one contiguous
// channel range per task. Channels are independent (each reads its own tap
// column of the history and writes its own conv output), so this is also
// bit-identical to the serial channel loop.
struct Q35ConvCtx {
    f32* out = nullptr;        // [conv_dim] conv output, SiLU applied
    const f32* in = nullptr;   // [conv_dim] raw qkv for this token
    const f32* cs = nullptr;   // [(dconv-1) * conv_dim] history
    const f32* w = nullptr;    // [conv_dim * dconv]
    u32 conv_dim = 0, dconv = 0, chunk = 0;
};

void q35_conv_task(void* raw, u32 idx, u32) {
    Q35ConvCtx* c = static_cast<Q35ConvCtx*>(raw);
    const u32 conv_dim = c->conv_dim, dconv = c->dconv;
    const u32 c0 = idx * c->chunk;
    const u32 c1 = std::min(conv_dim, c0 + c->chunk);
    for (u32 ch = c0; ch < c1; ++ch) {
        f32 acc = 0.0f;
        for (u32 j = 0; j < dconv - 1; ++j) acc += c->cs[j * conv_dim + ch] * c->w[ch * dconv + j];
        acc += c->in[ch] * c->w[ch * dconv + (dconv - 1)];
        c->out[ch] = acc / (1.0f + std::exp(-acc));  // SiLU
    }
}

struct Q35GateCtx {
    f32* o = nullptr;           // [value_dim] in place
    const f32* z = nullptr;     // [value_dim] gate
    const f32* norm = nullptr;  // ssm_norm
    u32 hd = 0;
    f32 eps = 0.0f;
};

void q35_gate_task(void* raw, u32 h, u32) {
    Q35GateCtx* c = static_cast<Q35GateCtx*>(raw);
    const u32 hd = c->hd;
    f32* oh = c->o + static_cast<u64>(h) * hd;
    kern::rmsnorm(oh, oh, c->norm, hd, c->eps);
    const f32* zh = c->z + static_cast<u64>(h) * hd;
    for (u32 i = 0; i < hd; ++i) oh[i] *= zh[i] / (1.0f + std::exp(-zh[i]));
}

// Continue a Qwen3.5 recurrent layer after beta/alpha/qkv/z projections are
// ready in the engine scratch. Prefill batches those projections, then invokes
// this stateful tail token-by-token in causal order.
void Engine::qwen35_linear_post(u32 l) {
    Layer& L = layers_[l];
    const u32 hd = cfg_.ssm_d_state;
    const u32 nk = cfg_.ssm_n_group;
    const u32 nv = cfg_.ssm_dt_rank;
    const u32 key_dim = nk * hd;
    const u32 value_dim = cfg_.ssm_d_inner;
    const u32 conv_dim = 2u * key_dim + value_dim;
    const u32 dconv = cfg_.ssm_d_conv;
    const f32 eps = cfg_.rms_eps;
    TraceLayer* trace = trace_on() && l < DeepTrace::kLayers ? &trace_stage(prefilling_).layer[l] : nullptr;
    f64 phase_t = trace ? now_s() : 0.0;
    for (u32 h = 0; h < nv; ++h) {
        const f32 b = ssm_beta_[h];
        ssm_beta_[h] = 1.0f / (1.0f + std::exp(-b));                      // sigmoid(beta)
        const f32 a = ssm_alpha_[h] + L.ssm_dt[h];
        const f32 sp = (a > 20.0f) ? a : std::log1p(std::exp(a));         // softplus
        ssm_g_[h] = sp * L.ssm_a[h];                                      // log-decay (<= 0)
    }

    // Causal depthwise conv over [history | current], then SiLU. qg_full_ is the
    // conv-output buffer (size conv_dim); ssm_qkv_ stays raw for the history.
    f32* cs = conv_state_ + static_cast<u64>(l) * (dconv - 1) * conv_dim;
    const f32* w = static_cast<const f32*>(L.ssm_conv1d.p);               // w[c*dconv + tap]
    Q35ConvCtx cc;
    cc.out = qg_full_;
    cc.in = ssm_qkv_;
    cc.cs = cs;
    cc.w = w;
    cc.conv_dim = conv_dim;
    cc.dconv = dconv;
    cc.chunk = std::max<u32>(1, conv_dim / (pool_.size() * 4));
    pool_.run(q35_conv_task, &cc, (conv_dim + cc.chunk - 1) / cc.chunk);
    dump_node(pos_, l, "qkv", ssm_qkv_, conv_dim);
    dump_node(pos_, l, "conv", qg_full_, conv_dim);
    for (u32 j = 0; j + 1 < dconv - 1; ++j)
        std::memmove(cs + j * conv_dim, cs + (j + 1) * conv_dim,
                     static_cast<size_t>(conv_dim) * sizeof(f32));
    std::memcpy(cs + (dconv - 2) * conv_dim, ssm_qkv_,
                static_cast<size_t>(conv_dim) * sizeof(f32));

    f32* q = qg_full_;
    f32* k = qg_full_ + key_dim;
    f32* v = qg_full_ + 2u * key_dim;
    for (u32 h = 0; h < nk; ++h) {                                        // L2 norm q,k per k-head
        qwen35_l2norm(q + static_cast<u64>(h) * hd, hd, eps);
        qwen35_l2norm(k + static_cast<u64>(h) * hd, hd, eps);
    }
    if (trace) { trace->linear_conv += now_s() - phase_t; phase_t = now_s(); }

    // Gated delta rule per v-head. State S is stored transposed: M[j*hd+i]=S[i][j].
    // V heads are tiled (v-head h uses k-head h % nk) to match the GGUF layout.
    const f32 scale = 1.0f / std::sqrt(static_cast<f32>(hd));
    Q35DeltaCtx dc;
    dc.state = ssm_state_ + static_cast<u64>(l) * nv * hd * hd;
    dc.q = q;
    dc.k = k;
    dc.v = v;
    dc.g = ssm_g_;
    dc.beta = ssm_beta_;
    dc.o = ssm_o_;
    dc.nk = nk;
    dc.hd = hd;
    dc.scale = scale;
    pool_.run(q35_delta_task, &dc, nv);
    if (trace) { trace->linear_state += now_s() - phase_t; phase_t = now_s(); }

    // Gated RMSNorm: normalize per v-head with ssm_norm, multiply by SiLU(z).
    dump_node(pos_, l, "ssm_gate_in", ssm_o_, value_dim);
    Q35GateCtx gc;
    gc.o = ssm_o_;
    gc.z = ssm_z_;
    gc.norm = L.ssm_norm;
    gc.hd = hd;
    gc.eps = eps;
    pool_.run(q35_gate_task, &gc, nv);
    dump_node(pos_, l, "ssm_raw", ssm_o_, value_dim);
    if (cfg_.gdn_v_grouped) gdn_group_permute(ssm_o_, value_dim);
    if (has_hadamard_) {
        fwht_transform(ssm_o_, value_dim);  // folded ssm_out input
    }
    gemv(L.ssm_out.t, L.ssm_out.p, ssm_o_, proj_, cfg_.n_embd, value_dim);
    if (trace) trace->linear_out += now_s() - phase_t;
}

// prism.hadamard: blockwise normalized Walsh-Hadamard + explicit sign flips on
// a folded weight's input activation (Bonsai). The sign block is selected by
// the weight's input width, matching llama.cpp's per-tensor lookup.
u32 Engine::hadamard_sign_offset(u32 width) const {
    for (u32 i = 0; i < hadamard_n_sign_widths_; ++i)
        if (hadamard_sign_widths_[i] == width) return hadamard_sign_offsets_[i];
    return 0;
}

void Engine::fwht_transform(f32* x, u32 n) {
    if (!has_hadamard_) return;
    if (hadamard_signs_) {
        const f32* s = hadamard_signs_ + hadamard_sign_offset(n);
        for (u32 i = 0; i < n; ++i) x[i] *= s[i];  // D: explicit sign flips, then H
    }
    const u32 B = hadamard_block_;
    const f32 norm = 1.0f / std::sqrt(static_cast<f32>(B));
    for (u32 base = 0; base < n; base += B) {
        for (u32 h = 1; h < B; h <<= 1) {
            for (u32 i = 0; i < B; i += (h << 1)) {
                for (u32 j = 0; j < h; ++j) {
                    const f32 a = x[base + i + j], b = x[base + i + j + h];
                    x[base + i + j] = a + b;
                    x[base + i + j + h] = a - b;
                }
            }
        }
        for (u32 i = 0; i < B; ++i) x[base + i] *= norm;
    }
}

// Inverse of fwht_transform (H then D) — restores the primal basis.
void Engine::fwht_inverse(f32* x, u32 n) {
    if (!has_hadamard_) return;
    const u32 B = hadamard_block_;
    const f32 norm = 1.0f / std::sqrt(static_cast<f32>(B));
    for (u32 base = 0; base < n; base += B) {
        for (u32 h = 1; h < B; h <<= 1) {
            for (u32 i = 0; i < B; i += (h << 1)) {
                for (u32 j = 0; j < h; ++j) {
                    const f32 a = x[base + i + j], b = x[base + i + j + h];
                    x[base + i + j] = a + b;
                    x[base + i + j + h] = a - b;
                }
            }
        }
        for (u32 i = 0; i < B; ++i) x[base + i] *= norm;
    }
    if (hadamard_signs_) {
        const f32* s = hadamard_signs_ + hadamard_sign_offset(n);
        for (u32 i = 0; i < n; ++i) x[i] *= s[i];  // D (inverse of D-then-H)
    }
}

bool Engine::forward_qwen35(u32 token, u32 pos) {
    if (token >= cfg_.n_vocab || pos >= n_ctx_) return false;
    const f64 embed_t = trace_on() ? now_s() : 0.0;
    const u8* row =
        static_cast<const u8*>(tok_embd_.p) + static_cast<u64>(token) * tok_embd_.row_bytes();
    kern::dequant_row(tok_embd_.t, row, x_, cfg_.n_embd);
    if (cfg_.granite_embed_scale != 1.0f) kern::vec_scale(x_, cfg_.granite_embed_scale, cfg_.n_embd);
    if (has_hadamard_) fwht_inverse(x_, cfg_.n_embd);  // tied embedding: restore primal basis
    if (trace_on()) { trace_stage(prefilling_).embedding += now_s() - embed_t; ++trace_stage(prefilling_).embedded_tokens; }
    dump_node(pos, 0, "embd", x_, cfg_.n_embd);

    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        Layer& L = layers_[l];
        TraceLayer* trace = trace_on() && l < DeepTrace::kLayers ? &trace_stage(prefilling_).layer[l] : nullptr;
        f64 phase_t = trace ? now_s() : 0.0;
        kern::rmsnorm(xb_, x_, L.attn_norm, cfg_.n_embd, cfg_.rms_eps);
        if (trace) { trace->norm += now_s() - phase_t; phase_t = now_s(); }
        dump_node(pos, l, "attn_norm", xb_, cfg_.n_embd);
        if (((l + 1) % cfg_.full_attn_interval) != 0)
            qwen35_linear(l);
        else
            qwen35_full_attn(l, l, pos);
        if (trace) phase_t = now_s();
        dump_node(pos, l, "attn_out", proj_, cfg_.n_embd);
        residual_add(proj_, cfg_.n_embd);
        if (trace) { trace->residual += now_s() - phase_t; phase_t = now_s(); }
        dump_node(pos, l, "attn_res", x_, cfg_.n_embd);
        kern::rmsnorm(xb_, x_, L.ffn_norm, cfg_.n_embd, cfg_.rms_eps);
        if (trace) { trace->norm += now_s() - phase_t; phase_t = now_s(); }
        dump_node(pos, l, "ffn_norm", xb_, cfg_.n_embd);
        if (has_hadamard_) fwht_transform(xb_, cfg_.n_embd);
        if (trace) { trace->rotation += now_s() - phase_t; phase_t = now_s(); }
        if (!moe(l, xb_)) return false;   // dense SwiGLU FFN
        dump_node(pos, l, "l_out", x_, cfg_.n_embd);
    }

    const f64 final_t = trace_on() ? now_s() : 0.0;
    kern::rmsnorm(xb_, x_, out_norm_, cfg_.n_embd, cfg_.rms_eps);
    dump_node(pos, 0xFFFFFFFFu, "out_norm", xb_, cfg_.n_embd);
    if (trace_on()) trace_stage(prefilling_).final_norm += now_s() - final_t;
    if (has_hadamard_) fwht_transform(xb_, cfg_.n_embd);  // folded output head: rotate
    if (want_logits_) {
        const f64 head_t = trace_on() ? now_s() : 0.0;
        const f64 _th0 = prof_on() ? now_s() : 0.0;
        gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, cfg_.n_embd);
        logit_scale_apply();
        if (prof_on()) g_prof.b_head += now_s() - _th0;
        if (trace_on()) { trace_stage(prefilling_).output_head += now_s() - head_t; ++trace_stage(prefilling_).output_calls; }
    }
    ++stats_.tokens;
    ++pos_;
    return true;
}

// nemotron_h Mamba2 (selective scan) layer.
void Engine::mamba2_layer(u32 l) {
    Layer& L = layers_[l];
    const u32 d_inner = cfg_.ssm_d_inner;
    const u32 n_group = cfg_.ssm_n_group;
    const u32 d_state = cfg_.ssm_d_state;
    const u32 n_head = cfg_.ssm_dt_rank;
    const u32 head_v = d_inner / n_head;
    const u32 conv_dim = d_inner + 2u * n_group * d_state;
    const u32 dconv = cfg_.ssm_d_conv;
    const u32 group_size = d_inner / n_group;

    gemv(L.ssm_in.t, L.ssm_in.p, xb_, nm_zxBCdt_, 2u * d_inner + 2u * n_group * d_state + n_head, cfg_.n_embd);
    f32* z = nm_zxBCdt_;
    f32* xBC = nm_zxBCdt_ + d_inner;
    f32* dt = nm_zxBCdt_ + d_inner + conv_dim;

    // causal depthwise conv1d over xBC + bias + SiLU
    f32* cs = nm_conv_state_ + (u64)l * (dconv - 1) * conv_dim;
    const f32* w = static_cast<const f32*>(L.ssm_conv1d.p);  // w[c*dconv + tap]
    for (u32 c = 0; c < conv_dim; ++c) {
        f32 acc = L.ssm_conv1d_b ? L.ssm_conv1d_b[c] : 0.0f;
        for (u32 j = 0; j < dconv - 1; ++j) acc += cs[j * conv_dim + c] * w[c * dconv + j];
        acc += xBC[c] * w[c * dconv + (dconv - 1)];
        nm_conv_[c] = acc / (1.0f + std::exp(-acc));  // SiLU
    }
    for (u32 j = 0; j + 1 < dconv - 1; ++j)
        std::memmove(cs + j * conv_dim, cs + (j + 1) * conv_dim, (size_t)conv_dim * sizeof(f32));
    std::memcpy(cs + (dconv - 2) * conv_dim, xBC, (size_t)conv_dim * sizeof(f32));

    f32* x = nm_conv_;
    f32* B = nm_conv_ + d_inner;
    f32* C = nm_conv_ + d_inner + n_group * d_state;
    for (u32 h = 0; h < n_head; ++h) dt[h] += L.ssm_dt[h];

    // selective scan
    f32* S = nm_state_ + (u64)l * n_head * d_state * head_v;
    f32* y = nm_y_;
    const u32 vper = n_head / n_group;
    for (u32 h = 0; h < n_head; ++h) {
        const f32 a = dt[h];
        const f32 dt_soft = (a > 20.0f) ? a : std::log1p(std::exp(a));
        const f32 dA = std::exp(dt_soft * L.ssm_a[h]);
        const u32 g = h / vper;
        f32* Sh = S + (u64)h * d_state * head_v;
        for (u32 j = 0; j < head_v; ++j) {
            const f32 x_dt = x[h * head_v + j] * dt_soft;
            f32 sum = 0.0f;
            for (u32 i = 0; i < d_state; ++i) {
                Sh[i * head_v + j] = dA * Sh[i * head_v + j] + B[g * d_state + i] * x_dt;
                sum += Sh[i * head_v + j] * C[g * d_state + i];
            }
            y[h * head_v + j] = sum + x[h * head_v + j] * L.ssm_d[h];
        }
    }
    // SiLU(z) gate
    for (u32 i = 0; i < d_inner; ++i) y[i] *= z[i] / (1.0f + std::exp(-z[i]));
    // grouped RMS norm
    for (u32 g = 0; g < n_group; ++g)
        kern::rmsnorm(y + (u64)g * group_size, y + (u64)g * group_size,
                      L.ssm_norm + (u64)g * group_size, group_size, cfg_.rms_eps);
    gemv(L.ssm_out.t, L.ssm_out.p, y, proj_, cfg_.n_embd, d_inner);
}

bool Engine::forward_nemotron_h(u32 token, u32 pos) {
    if (token >= cfg_.n_vocab || pos >= n_ctx_) return false;
    const u8* row = static_cast<const u8*>(tok_embd_.p) + (u64)token * tok_embd_.row_bytes();
    embed_row(token, x_);
    const u32 hd = cfg_.n_head_dim;

    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        Layer& L = layers_[l];
        kern::rmsnorm(xb_, x_, L.attn_norm, cfg_.n_embd, cfg_.rms_eps);
        char nm[64];
        std::snprintf(nm, sizeof(nm), "blk.%u.ssm_in.weight", l);
        if (gguf_.tensor(nm)) {
            mamba2_layer(l);
            residual_add(proj_, cfg_.n_embd);
        } else if (L.wq.p) {
            // standard GQA attention
            gemv(L.wq.t, L.wq.p, xb_, q_, cfg_.n_head * hd, cfg_.n_embd);
            gemv(L.wk.t, L.wk.p, xb_, k_, cfg_.n_head_kv * hd, cfg_.n_embd);
            gemv(L.wv.t, L.wv.p, xb_, v_, cfg_.n_head_kv * hd, cfg_.n_embd);
            kern::rope_inplace(q_, k_, cfg_.n_head, cfg_.n_head_kv, hd, pos, cfg_.rope_theta,
                               cfg_.rope_norm);
            kv_.store(l, pos, k_, v_);
            attention(l, pos, nullptr);
            gemv(L.wo.t, L.wo.p, attn_, proj_, cfg_.n_embd, cfg_.n_head * hd);
            residual_add(proj_, cfg_.n_embd);
        } else {
            if (!moe(l, xb_)) return false;  // dense FFN
        }
    }
    kern::rmsnorm(xb_, x_, out_norm_, cfg_.n_embd, cfg_.rms_eps);
    if (want_logits_) gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, cfg_.n_embd);
        logit_scale_apply();
    ++stats_.tokens;
    ++pos_;
    return true;
}

void Engine::attention_gemma4(u32 kv_slot, u32 pos, u32 hd, u32 nkv, u32 swa) {
    AttnCtx c;
    c.q = q_;
    c.kv = &kv_;
    c.kv_slot = kv_slot;
    c.out = attn_;
    c.scores = scores_;
    c.kbuf = kbuf_;
    c.vbuf = vbuf_;
    c.n_head = cfg_.n_head;
    c.n_head_kv = nkv;
    c.hd = hd;
    c.n_ctx = n_ctx_;
    c.pos = pos;
    c.swa = swa;
    c.sinks = nullptr;
    c.scale = 1.0f;  // Gemma 4 uses self.scaling = 1.0
    pool_.run(attn_task, &c, cfg_.n_head);
}

void Engine::rope_gemma4(f32* v, u32 n_head, u32 hd, u32 pos, u32 l) {
    const bool swa = cfg_.layer_is_swa[l];
    const u32 n_rot = swa ? cfg_.n_rot_swa : cfg_.n_rot;
    const f32 theta = swa ? cfg_.rope_theta_swa : cfg_.rope_theta;
    const u32 half = n_rot / 2;
    for (u32 h = 0; h < n_head; ++h) {
        f32* p = v + static_cast<u64>(h) * hd;
        for (u32 i = 0; i < half; ++i) {
            f32 inv = std::pow(theta, -2.0f * f32(i) / f32(n_rot));
            if (!swa && g_rope_freqs_) inv /= g_rope_freqs_[i];
            const f32 ang = f32(pos) * inv;
            const f32 c = std::cos(ang), s = std::sin(ang);
            const f32 a = p[i], b = p[i + half];
            p[i] = a * c - b * s;
            p[i + half] = a * s + b * c;
        }
    }
}

// Gemma 4 dense forward (E4B/E2B; MoE layers are rejected at load).
bool Engine::forward_gemma4(u32 token, u32 pos) {
    if (token >= cfg_.n_vocab || pos >= n_ctx_) return false;
    const u32 n_embd = cfg_.n_embd;
    const u32 pl = cfg_.n_embd_per_layer;
    const u32 ple_w = pl * cfg_.n_layer;

    auto gelu = [](f32 x) {
        const f32 k = 0.7978845608028654f;  // sqrt(2/pi)
        return 0.5f * x * (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
    };
    auto rms_now = [](f32* p, u32 n, f32 eps) {
        f32 ss = 0.0f;
        for (u32 i = 0; i < n; ++i) ss += p[i] * p[i];
        const f32 inv = 1.0f / std::sqrt(ss / static_cast<f32>(n) + eps);
        for (u32 i = 0; i < n; ++i) p[i] *= inv;
    };

    // Scaled token embedding (Gemma multiplies by sqrt(n_embd)).
    const u8* row =
        static_cast<const u8*>(tok_embd_.p) + static_cast<u64>(token) * tok_embd_.row_bytes();
    kern::dequant_row(tok_embd_.t, row, x_, n_embd);
    const f32 emb_scale = std::sqrt(static_cast<f32>(n_embd));
    for (u32 i = 0; i < n_embd; ++i) x_[i] *= emb_scale;

    // Per-layer embeddings (PLE): project the input, norm each layer slice, add
    // the token's per-layer embedding. Matches project_per_layer_inputs().
    if (pl) {
        const u8* prow = static_cast<const u8*>(g_ple_tok_embd_.p) +
                         static_cast<u64>(token) * g_ple_tok_embd_.row_bytes();
        kern::dequant_row(g_ple_tok_embd_.t, prow, g_ple_tok_, ple_w);
        gemv(g_ple_model_proj_.t, g_ple_model_proj_.p, x_, g_ple_proj_, ple_w, n_embd);
        const f32 eps2 = cfg_.rms_eps * static_cast<f32>(n_embd);
        const f32 pn_scale = 1.0f / std::sqrt(2.0f);
        const f32 tok_scale = std::sqrt(static_cast<f32>(pl)) / std::sqrt(2.0f);
        for (u32 l = 0; l < cfg_.n_layer; ++l) {
            f32* p = g_ple_proj_ + static_cast<u64>(l) * pl;
            rms_now(p, pl, eps2);
            for (u32 i = 0; i < pl; ++i) {
                g_ple_[(static_cast<u64>(l) * pl) + i] =
                    p[i] * g_ple_proj_norm_[i] * pn_scale +
                    g_ple_tok_[(static_cast<u64>(l) * pl) + i] * tok_scale;
            }
        }
    }

    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        Layer& L = layers_[l];
        const u32 hd = cfg_.layer_head_dim[l];
        const u32 nkv = cfg_.layer_n_head_kv[l];
        const u32 q_dim = cfg_.n_head * hd;
        const u32 kv_dim = nkv * hd;
        const u32 slot = l;  // gemma4 runs one pass (loops_ == 1)

        kern::rmsnorm(xb_, x_, L.attn_norm, n_embd, cfg_.rms_eps);
        if (L.wqkv.ok()) {
            gemv(L.wqkv.t, L.wqkv.p, xb_, g_qkv_, q_dim + 2u * kv_dim, n_embd);
            std::memcpy(q_, g_qkv_, static_cast<u64>(q_dim) * sizeof(f32));
            std::memcpy(k_, g_qkv_ + q_dim, static_cast<u64>(kv_dim) * sizeof(f32));
            std::memcpy(v_, g_qkv_ + q_dim + kv_dim, static_cast<u64>(kv_dim) * sizeof(f32));
        } else {
            gemv(L.wq.t, L.wq.p, xb_, q_, q_dim, n_embd);
            if (cfg_.layer_has_kv[l]) {
                gemv(L.wk.t, L.wk.p, xb_, k_, kv_dim, n_embd);
                gemv(L.wv.t, L.wv.p, xb_, v_, kv_dim, n_embd);
            }
        }
        for (u32 h = 0; h < cfg_.n_head; ++h)
            kern::rmsnorm(q_ + static_cast<u64>(h) * hd, q_ + static_cast<u64>(h) * hd,
                          L.q_norm, hd, cfg_.rms_eps);
        rope_gemma4(q_, cfg_.n_head, hd, pos, l);

        if (cfg_.layer_has_kv[l]) {
            for (u32 h = 0; h < nkv; ++h) {
                f32* kh = k_ + static_cast<u64>(h) * hd;
                f32* vh = v_ + static_cast<u64>(h) * hd;
                kern::rmsnorm(kh, kh, L.k_norm, hd, cfg_.rms_eps);
                rms_now(vh, hd, cfg_.rms_eps);
            }
            rope_gemma4(k_, nkv, hd, pos, l);
            kv_.store(slot, pos, k_, v_);
        }
        const u32 kv_slot = cfg_.layer_has_kv[l] ? slot : cfg_.layer_kv_source[l];
        attention_gemma4(kv_slot, pos, hd, nkv, cfg_.layer_is_swa[l] ? cfg_.n_swa : 0);

        gemv(L.wo.t, L.wo.p, attn_, proj_, n_embd, q_dim);
        kern::rmsnorm(proj_, proj_, L.attn_post_norm, n_embd, cfg_.rms_eps);
        residual_add(proj_, n_embd);

        if (L.gate_inp.ok()) {
            if (!gemma4_moe(l, x_, down_)) return false;
        } else {
            const u32 ff = L.ffn_up.rows;
            kern::rmsnorm(xb_, x_, L.ffn_norm, n_embd, cfg_.rms_eps);
            gemv(L.ffn_gate.t, L.ffn_gate.p, xb_, gu_, ff, n_embd);
            gemv(L.ffn_up.t, L.ffn_up.p, xb_, uu_, ff, n_embd);
            for (u32 i = 0; i < ff; ++i) act_[i] = gelu(gu_[i]) * uu_[i];
            gemv(L.ffn_down.t, L.ffn_down.p, act_, down_, n_embd, ff);
        }
        kern::rmsnorm(down_, down_, L.ffn_post_norm, n_embd, cfg_.rms_eps);
        residual_add(down_, n_embd);

        if (pl) {
            std::memcpy(g_pe_in_, x_, static_cast<u64>(n_embd) * sizeof(f32));
            gemv(L.g_inp_gate.t, L.g_inp_gate.p, x_, g_ple_proj_, pl, n_embd);
            for (u32 i = 0; i < pl; ++i) g_ple_proj_[i] = gelu(g_ple_proj_[i]);
            const f32* pl_layer = g_ple_ + static_cast<u64>(l) * pl;
            for (u32 i = 0; i < pl; ++i) g_ple_proj_[i] *= pl_layer[i];
            gemv(L.g_proj.t, L.g_proj.p, g_ple_proj_, down_, n_embd, pl);
            kern::rmsnorm(down_, down_, L.g_post_norm, n_embd, cfg_.rms_eps);
            for (u32 i = 0; i < n_embd; ++i) x_[i] = g_pe_in_[i] + down_[i];
        }
        if (L.out_scale != 1.0f) {
            for (u32 i = 0; i < n_embd; ++i) x_[i] *= L.out_scale;
        }
    }

    kern::rmsnorm(xb_, x_, out_norm_, n_embd, cfg_.rms_eps);
    if (want_logits_) gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, n_embd);
    if (cfg_.final_logit_softcapping > 0.0f && want_logits_) {
        const f32 cap = cfg_.final_logit_softcapping;
        for (u32 i = 0; i < cfg_.n_vocab; ++i)
            logits_[i] = cap * std::tanh(logits_[i] / cap);
    }
    ++stats_.tokens;
    ++pos_;
    return true;
}

// gemma4 MoE layer: shared GeGLU expert + routed experts (SOFTMAX gating).
bool Engine::gemma4_moe(u32 l, const f32* attn_out, f32* out) {
    Layer& L = layers_[l];
    const u32 n_embd = cfg_.n_embd;
    const f32 eps = cfg_.rms_eps;
    auto gelu = [](f32 x) {
        const f32 k = 0.7978845608028654f;  // sqrt(2/pi)
        return 0.5f * x * (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
    };

    // Shared expert: ffn_norm -> GeGLU -> post_ffw_norm_1.
    const u32 ff = L.ffn_up.rows;
    kern::rmsnorm(xb_, attn_out, L.ffn_norm, n_embd, eps);
    gemv(L.ffn_gate.t, L.ffn_gate.p, xb_, gu_, ff, n_embd);
    gemv(L.ffn_up.t, L.ffn_up.p, xb_, uu_, ff, n_embd);
    for (u32 i = 0; i < ff; ++i) act_[i] = gelu(gu_[i]) * uu_[i];
    gemv(L.ffn_down.t, L.ffn_down.p, act_, out, n_embd, ff);
    kern::rmsnorm(out, out, L.ffn_post_norm_1, n_embd, eps);

    // Router input: rms(attn_out) * (1/sqrt(n_embd)) * gate_inp_scale.
    f32 ss = 0.0f;
    for (u32 i = 0; i < n_embd; ++i) ss += attn_out[i] * attn_out[i];
    const f32 inv = 1.0f / std::sqrt(ss / static_cast<f32>(n_embd) + eps);
    const f32 rscale = inv / std::sqrt(static_cast<f32>(n_embd));
    for (u32 i = 0; i < n_embd; ++i)
        g_tmp_[i] = attn_out[i] * rscale * L.gate_inp_scale[i];
    gemv(L.gate_inp.t, L.gate_inp.p, g_tmp_, router_, cfg_.n_expert, n_embd);
    kern::softmax_inplace(router_, cfg_.n_expert);

    u32 k = cfg_.n_expert_used ? cfg_.n_expert_used : 1;
    if (k > cfg_.n_expert) k = cfg_.n_expert;
    std::memset(used_, 0, cfg_.n_expert);
    u32 sel[kMaxRoute];
    f32 w[kMaxRoute];
    for (u32 i = 0; i < k; ++i) {
        f32 best = -1.0f;
        u32 best_id = cfg_.n_expert;
        for (u32 e = 0; e < cfg_.n_expert; ++e) {
            if (used_[e]) continue;
            if (router_[e] > best) {
                best = router_[e];
                best_id = e;
            }
        }
        if (best_id >= cfg_.n_expert) best_id = 0;
        used_[best_id] = 1;
        sel[i] = best_id;
        w[i] = best;
    }
    f32 sum = 0.0f;
    for (u32 i = 0; i < k; ++i) sum += w[i];
    if (sum > 0.0f) {
        for (u32 i = 0; i < k; ++i) w[i] /= sum;
    }

    // Routed experts: fused gate_up [2*ff, n_embd] + down [n_embd, ff],
    // streamed through the physical store (resident mmap or paged slots).
    const u32 e_ff = static_cast<u32>(L.gate_up_exps->ne[1] / 2);
    const TensorType tg = L.gate_up_exps->type;
    const TensorType td = L.down_exps->type;
    std::memset(moe_out_, 0, static_cast<u64>(n_embd) * sizeof(f32));
    kern::rmsnorm(xb_, attn_out, L.ffn_pre_norm_2, n_embd, eps);
    for (u32 i = 0; i < k; ++i) {
        const u32 e = sel[i];
        const u8* wg = store_.acquire(l, e, 0);
        const u8* wu = store_.acquire(l, e, 1);
        const u8* wd = store_.acquire(l, e, 2);
        if (!wg || !wu || !wd) return false;
        gemv(tg, wg, xb_, gu_, e_ff, n_embd);
        gemv(tg, wu, xb_, uu_, e_ff, n_embd);
        for (u32 j = 0; j < e_ff; ++j) act_[j] = gelu(gu_[j]) * uu_[j];
        gemv(td, wd, act_, down_, n_embd, e_ff);
        const f32 ww = w[i];
        for (u32 d = 0; d < n_embd; ++d) moe_out_[d] += ww * down_[d];
    }
    kern::rmsnorm(moe_out_, moe_out_, L.ffn_post_norm_2, n_embd, eps);
    kern::vec_add(out, moe_out_, n_embd);

    // Sidecar (Kraken) popularity: warm the next layer's hot experts.
    if (sidecar_n_ && l + 1 < cfg_.n_layer) {
        const u32 hn = sidecar_n_;
        store_.hint(l, sidecar_hot_ + static_cast<u64>(l) * hn, hn);
        store_.prefetch(l + 1, sidecar_hot_ + static_cast<u64>(l + 1) * hn, hn, &pool_);
    }
    return true;
}

// ---------------------------------------------------------------------------
// inkling2_loop (Inkling-2-Mini)
//
// One token is 48 applications of 24 layers of weights: layers before
// loop.start once, the loop's layers loop.count times, the layers after it
// once. Every application has its own keys, values and short-convolution
// states, which is why the KV slot is the application index. The residual
// stream is a stack: a layer whose index starts a block pushes its input and
// passes its attention output on alone, and both the attention inputs and the
// FFN input are a block-mix softmax over [stack..., row] rather than the row
// itself. A pass after the first restarts from the prelude state and mixes the
// previous pass in through four message gates.
// ---------------------------------------------------------------------------

// Each application's short convolution history: 4 convolutions (k, v, the
// attention output, the FFN output) of taps-1 rows over n_embd channels.
namespace {
inline u64 ink_hist_stride(const ModelConfig& cfg, u64 app, u32 which) {
    const u64 rows = cfg.ink_conv_taps > 0 ? cfg.ink_conv_taps - 1 : 0;
    return (((app * 4) + which) * rows) * cfg.n_embd;
}
}  // namespace

bool Engine::resolve_inkling_tensors(char* err, u64 err_len) {
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "engine: %s", msg);
        return false;
    };
    auto bind = [&](const GgufTensor* t, Mat& m, u32 cols, u32 rows, const char* what) -> bool {
        if (!t) {
            if (err && err_len) std::snprintf(err, err_len, "engine: missing %s", what);
            return false;
        }
        const u64 got_rows = t->n_dims >= 2 ? t->ne[1] : 1;
        if (t->n_dims < 1 || t->ne[0] != cols || got_rows != rows) {
            if (err && err_len) {
                std::snprintf(err, err_len, "engine: %s shape mismatch (got %llux%llu)", what,
                              static_cast<unsigned long long>(t->ne[0]),
                              static_cast<unsigned long long>(t->ne[1]));
            }
            return false;
        }
        m.p = t->data;
        m.t = t->type;
        m.cols = cols;
        m.rows = rows;
        return true;
    };

    const u32 n = cfg_.n_embd, heads = cfg_.n_head, dim = cfg_.n_head_dim;
    const u32 kvh = cfg_.n_head_kv, kvd = kvh * dim;
    const u32 qdim = heads * dim;

    const GgufTensor* te = gguf_.tensor("token_embd.weight");
    if (!te || te->ne[0] != n) return fail("missing token_embd.weight");
    tok_embd_ = Mat{te->data, te->type, static_cast<u32>(te->ne[1]), n};
    const GgufTensor* ow = gguf_.tensor("output.weight");
    if (!ow || ow->ne[0] != n || ow->ne[1] != cfg_.n_vocab)
        return fail("output.weight shape mismatch");
    out_w_ = Mat{ow->data, ow->type, static_cast<u32>(ow->ne[1]), n};
    out_tied_ = false;
    if (!bind(gguf_.tensor("token_embd_norm.weight"), ink_tok_norm_, n, 1, "token_embd_norm"))
        return false;
    vector_from_tensor(gguf_.tensor("output_norm.weight"), out_norm_, n);
    if (!out_norm_) return fail("missing output_norm.weight");
    if (!bind(gguf_.tensor("output_res_query.weight"), ink_out_res_query_, n, 1, "output_res_query"))
        return false;

    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        Layer& L = layers_[l];
        char nm[160];
        const bool sliding = cfg_.layer_sliding[l] != 0;
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_norm.weight", l);
        vector_from_tensor(gguf_.tensor(nm), L.ffn_norm, n);
        if (!L.ffn_norm) return fail("missing ffn_norm");
        if (sliding) {
            std::snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", l);
            vector_from_tensor(gguf_.tensor(nm), L.attn_norm, n);
            if (!L.attn_norm) return fail("missing attn_norm");
        } else {
            std::snprintf(nm, sizeof(nm), "blk.%u.attn_q_inp_norm.weight", l);
            vector_from_tensor(gguf_.tensor(nm), L.attn_q_inp_norm, n);
            std::snprintf(nm, sizeof(nm), "blk.%u.attn_k_inp_norm.weight", l);
            vector_from_tensor(gguf_.tensor(nm), L.attn_k_inp_norm, n);
            std::snprintf(nm, sizeof(nm), "blk.%u.attn_v_inp_norm.weight", l);
            vector_from_tensor(gguf_.tensor(nm), L.attn_v_inp_norm, n);
            if (!L.attn_q_inp_norm || !L.attn_k_inp_norm || !L.attn_v_inp_norm)
                return fail("missing full-layer input norms");
        }

        std::snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", l);
        if (!bind(gguf_.tensor(nm), L.wq, n, qdim, "attn_q")) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", l);
        if (!bind(gguf_.tensor(nm), L.wk, n, kvd, "attn_k")) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", l);
        if (!bind(gguf_.tensor(nm), L.wv, n, kvd, "attn_v")) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", l);
        if (!bind(gguf_.tensor(nm), L.wo, qdim, n, "attn_output")) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_q_clip.weight", l);
        if (!bind(gguf_.tensor(nm), L.attn_q_clip, dim, heads, "attn_q_clip")) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_rel.weight", l);
        if (!bind(gguf_.tensor(nm), L.attn_rel, n, heads * cfg_.ink_rel_len, "attn_rel"))
            return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_rel_clip.weight", l);
        if (!bind(gguf_.tensor(nm), L.attn_rel_clip, cfg_.ink_rel_len, heads, "attn_rel_clip"))
            return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_rel_bias.weight", l);
        vector_from_tensor(gguf_.tensor(nm), L.attn_rel_bias, cfg_.ink_rel_len * cfg_.ink_rel_extent);
        if (!L.attn_rel_bias) return fail("missing attn_rel_bias");
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_sink_proj.weight", l);
        if (!bind(gguf_.tensor(nm), L.attn_sink_proj, n, heads, "attn_sink_proj")) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_gate.weight", l);
        if (!bind(gguf_.tensor(nm), L.attn_gate, n, qdim, "attn_gate")) return false;

        std::snprintf(nm, sizeof(nm), "blk.%u.attn_k_conv.weight", l);
        L.attn_k_conv = gguf_.tensor(nm);
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_v_conv.weight", l);
        L.attn_v_conv = gguf_.tensor(nm);
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_post_conv.weight", l);
        L.attn_post_conv = gguf_.tensor(nm);
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_post_conv.weight", l);
        L.ffn_post_conv = gguf_.tensor(nm);
        if (!L.attn_k_conv || !L.attn_v_conv || !L.attn_post_conv || !L.ffn_post_conv)
            return fail("missing short-convolution taps");
        for (const GgufTensor* c : {L.attn_k_conv, L.attn_v_conv}) {
            // The forward reads the taps as fp32 rows: any other type would be
            // reinterpreted as garbage.
            if (!c || c->n_dims != 2 || c->ne[0] != cfg_.ink_conv_taps || c->ne[1] != kvd ||
                c->type != TensorType::F32)
                return fail("attention short-convolution shape/type mismatch");
        }
        for (const GgufTensor* c : {L.attn_post_conv, L.ffn_post_conv}) {
            if (!c || c->n_dims != 2 || c->ne[0] != cfg_.ink_conv_taps || c->ne[1] != n ||
                c->type != TensorType::F32)
                return fail("output short-convolution shape/type mismatch");
        }
        if (!sliding) {
            std::snprintf(nm, sizeof(nm), "blk.%u.attn_k_conv_proj.weight", l);
            if (!bind(gguf_.tensor(nm), L.attn_k_conv_proj, n, kvh * cfg_.ink_conv_taps,
                      "attn_k_conv_proj"))
                return false;
            std::snprintf(nm, sizeof(nm), "blk.%u.attn_v_conv_proj.weight", l);
            if (!bind(gguf_.tensor(nm), L.attn_v_conv_proj, n, kvh * cfg_.ink_conv_taps,
                      "attn_v_conv_proj"))
                return false;
        }

        // Block mixes. Layer 0 has no stack to mix, so it carries no query; a
        // sliding layer mixes once for q, k and v, a full one once per input.
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_res_query.weight", l);
        if (const GgufTensor* q = gguf_.tensor(nm)) {
            const u32 nq = static_cast<u32>(q->n_dims >= 2 ? q->ne[1] : 1);
            if (nq != (sliding ? 1u : 3u)) return fail("attn_res_query row count mismatch");
            if (!bind(q, L.attn_res_query, n, nq, "attn_res_query")) return false;
        }
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_res_query.weight", l);
        if (!bind(gguf_.tensor(nm), L.ffn_res_query, n, 1, "ffn_res_query")) return false;

        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp.weight", l);
        if (!bind(gguf_.tensor(nm), L.gate_inp, n, cfg_.n_expert, "ffn_gate_inp")) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.exp_probs_b.bias", l);
        vector_from_tensor(gguf_.tensor(nm), L.exp_probs_b, cfg_.n_expert);
        if (!L.exp_probs_b) return fail("missing exp_probs_b");
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_up_exps.weight", l);
        L.gate_up_exps = gguf_.tensor(nm);
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.weight", l);
        L.down_exps = gguf_.tensor(nm);
        if (!L.gate_up_exps || !L.down_exps) return fail("missing fused expert tensors");
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_up_exps.scale", l);
        vector_from_tensor(gguf_.tensor(nm), L.gate_up_scale, cfg_.n_expert);
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.scale", l);
        vector_from_tensor(gguf_.tensor(nm), L.down_scale, cfg_.n_expert);

        if (l >= cfg_.ink_loop_start && l < cfg_.ink_loop_end) {
            std::snprintf(nm, sizeof(nm), "blk.%u.loop_msg_query.weight", l);
            if (!bind(gguf_.tensor(nm), L.loop_msg_query, n, 4, "loop_msg_query")) return false;
            static const char* kCtrl[4] = {"q", "k", "v", "ffn"};
            for (u32 j = 0; j < 4; ++j) {
                std::snprintf(nm, sizeof(nm), "blk.%u.loop_%s_ctrl_down.weight", l, kCtrl[j]);
                if (!bind(gguf_.tensor(nm), L.loop_ctrl_down[j], 2u * n, cfg_.ink_gate_rank,
                          "loop_ctrl_down"))
                    return false;
                std::snprintf(nm, sizeof(nm), "blk.%u.loop_%s_ctrl_forget.weight", l, kCtrl[j]);
                if (!bind(gguf_.tensor(nm), L.loop_ctrl_forget[j], cfg_.ink_gate_rank, n,
                          "loop_ctrl_forget"))
                    return false;
                std::snprintf(nm, sizeof(nm), "blk.%u.loop_%s_ctrl_gain.weight", l, kCtrl[j]);
                if (!bind(gguf_.tensor(nm), L.loop_ctrl_gain[j], cfg_.ink_gate_rank, n,
                          "loop_ctrl_gain"))
                    return false;
            }
        }
    }
    return true;
}

// softmax over [states..., current] of query . norm(state) / sqrt(n); the mix
// carries nq rows (3 for a full layer's q/k/v, 4 for the loop's messages).
void Engine::inkling_mix(const f32* const* states, u32 ns, const f32* current, const Mat& query,
                         u32 nq, f32* out) {
    const u32 n = cfg_.n_embd;
    const u32 total = ns + 1;
    if (total > kMaxInkStates + 1 || nq == 0) return;
    const f32* v[kMaxInkStates + 1];
    f32 inv[kMaxInkStates + 1];
    for (u32 j = 0; j < ns; ++j) v[j] = states[j];
    v[ns] = current;
    const f32 scale = 1.0f / std::sqrt(static_cast<f32>(n));
    for (u32 j = 0; j < total; ++j) {
        f32 ss = 0.0f;
        for (u32 i = 0; i < n; ++i) ss += v[j][i] * v[j][i];
        inv[j] = 1.0f / std::sqrt(ss / static_cast<f32>(n) + 1e-6f);
    }
    const f32* qp = static_cast<const f32*>(query.p);
    for (u32 q = 0; q < nq; ++q) {
        const f32* qr = qp + static_cast<u64>(q) * n;
        f32 score[kMaxInkStates + 1];
        f32 best = -3.4e38f;
        for (u32 j = 0; j < total; ++j) {
            f32 d = 0.0f;
            for (u32 i = 0; i < n; ++i) d += v[j][i] * qr[i];
            score[j] = d * inv[j] * scale;
            if (score[j] > best) best = score[j];
        }
        f32 sum = 0.0f;
        for (u32 j = 0; j < total; ++j) {
            score[j] = std::exp(score[j] - best);
            sum += score[j];
        }
        f32* o = out + static_cast<u64>(q) * n;
        std::memset(o, 0, static_cast<u64>(n) * sizeof(f32));
        for (u32 j = 0; j < total; ++j) {
            const f32 w = score[j] / sum * inv[j];
            for (u32 i = 0; i < n; ++i) o[i] += w * v[j][i];
        }
    }
}

// (1 - tanh(forget(g))) x + tanh(gain(g)) message, with
// g = down(concat(norm(x), norm(message))). Safe when out == x: the norms and
// the projections all read before the final write.
void Engine::inkling_message_gate(const f32* x, const f32* message, const Mat& down,
                                  const Mat& forget, const Mat& gain, f32* out) {
    const u32 n = cfg_.n_embd;
    const u32 r = down.rows;
    f32 ss = 0.0f, sm = 0.0f;
    for (u32 i = 0; i < n; ++i) {
        ss += x[i] * x[i];
        sm += message[i] * message[i];
    }
    const f32 ix = 1.0f / std::sqrt(ss / static_cast<f32>(n) + cfg_.rms_eps);
    const f32 im = 1.0f / std::sqrt(sm / static_cast<f32>(n) + cfg_.rms_eps);
    for (u32 i = 0; i < n; ++i) {
        ink_tmp_[i] = x[i] * ix;
        ink_tmp_[n + i] = message[i] * im;
    }
    gemv(down.t, down.p, ink_tmp_, ink_guc_, r, 2u * n);
    gemv(forget.t, forget.p, ink_guc_, ink_tmp_, n, r);
    gemv(gain.t, gain.p, ink_guc_, ink_tmp_ + n, n, r);
    for (u32 i = 0; i < n; ++i) {
        const f32 f = std::tanh(ink_tmp_[i]);
        const f32 g = std::tanh(ink_tmp_[n + i]);
        out[i] = (1.0f - f) * x[i] + g * message[i];
    }
}

// Short convolution: the taps' sum plus the row, over sqrt(taps + 1) (over
// sqrt(2 taps + 1) when the layer adds the projected taps a full layer's k and
// v carry). `dynamic` holds groups * taps per-row taps, by backward distance.
void Engine::inkling_conv(u32 app, u32 which, const f32* x, u32 channels, const GgufTensor* taps,
                          const f32* dynamic, u32 groups, f32* out) {
    const u32 width = cfg_.ink_conv_taps;
    const u32 hist = width - 1;
    f32* h = ink_hist_ + ink_hist_stride(cfg_, app, which);
    const f32* tw = reinterpret_cast<const f32*>(taps->data);
    const u32 group = groups ? channels / groups : channels;
    const f32 denom = std::sqrt(static_cast<f32>(dynamic ? 2 * width + 1 : width + 1));
    for (u32 c = 0; c < channels; ++c) out[c] = x[c];
    for (u32 lag = 0; lag < width; ++lag) {
        const f32* src = lag == 0 ? x : h + static_cast<u64>(hist - lag) * cfg_.n_embd;
        for (u32 c = 0; c < channels; ++c) {
            f32 t = tw[static_cast<u64>(c) * width + (width - 1 - lag)];
            if (dynamic) t += dynamic[(c / group) * width + lag];
            out[c] += t * src[c];
        }
    }
    for (u32 c = 0; c < channels; ++c) out[c] /= denom;
    if (hist) {
        if (hist > 1) std::memmove(h, h + cfg_.n_embd, static_cast<u64>(hist - 1) * cfg_.n_embd * sizeof(f32));
        std::memcpy(h + static_cast<u64>(hist - 1) * cfg_.n_embd, x,
                    static_cast<u64>(channels) * sizeof(f32));
    }
}

void Engine::inkling_attention(u32 app, u32 pos, u32 window, const f32* q, const f32* rel,
                               const f32* sinks, f32* ctx) {
    const u32 heads = cfg_.n_head, kvh = cfg_.n_head_kv, dim = cfg_.n_head_dim;
    const u32 group = heads / kvh;
    const u32 rel_len = cfg_.ink_rel_len, extent = cfg_.ink_rel_extent;
    const u32 first = window && pos + 1 > window ? pos + 1 - window : 0;
    const u32 nkey = pos + 1 - first;
    const f32 scale = 1.0f / std::sqrt(static_cast<f32>(dim));
    parallel_tokens_impl(
        [&](u32 h) {
            const u32 kv = h / group;
            const f32* qh = q + static_cast<u64>(h) * dim;
            const f32* rh = rel + static_cast<u64>(h) * rel_len;
            f32* kb = ink_kbuf_ + static_cast<u64>(h) * dim;
            f32* vb = ink_vbuf_ + static_cast<u64>(h) * dim;
            f32* sc = ink_scores_ + static_cast<u64>(h) * n_ctx_;
            f32 best = -3.4e38f;
            for (u32 j = 0; j < nkey; ++j) {
                const u32 p = first + j;
                kv_.load_k(app, p, kv, kb);
                f32 s = 0.0f;
                for (u32 d = 0; d < dim; ++d) s += qh[d] * kb[d];
                s *= scale;
                const u32 dist = pos - p;
                if (dist < extent) {
                    const f32* row = ink_rel_bias_ + static_cast<u64>(dist) * rel_len;
                    f32 b = 0.0f;
                    for (u32 t = 0; t < rel_len; ++t) b += rh[t] * row[t];
                    s += b;
                }
                sc[j] = s;
                if (s > best) best = s;
            }
            if (sinks[h] > best) best = sinks[h];
            f32 total = std::exp(sinks[h] - best);
            for (u32 j = 0; j < nkey; ++j) {
                sc[j] = std::exp(sc[j] - best);
                total += sc[j];
            }
            f32* o = ctx + static_cast<u64>(h) * dim;
            std::memset(o, 0, static_cast<u64>(dim) * sizeof(f32));
            for (u32 j = 0; j < nkey; ++j) {
                const f32 w = sc[j] / total;
                kv_.load_v(app, first + j, kv, vb);
                for (u32 d = 0; d < dim; ++d) o[d] += w * vb[d];
            }
        },
        heads, pool_);
}

void Engine::inkling_moe(u32 l, const f32* x, f32* out) {
    Layer& L = layers_[l];
    const u32 n = cfg_.n_embd, ne = cfg_.n_expert;
    // Component attribution: every one of the 48 applications pays for a
    // router, eight experts' gate/up, their SITU and their down. Without these
    // rows the whole architecture traces as "unclassified" and "is the MoE or
    // the attention the problem" is unanswerable.
    TraceLayer* tr =
        trace_on() && l < DeepTrace::kLayers ? &trace_stage(prefilling_).layer[l] : nullptr;
    const f64 t_route = tr ? now_s() : 0.0;
    gemv(L.gate_inp.t, L.gate_inp.p, x, router_, ne, n);
    for (u32 e = 0; e < ne; ++e) router_[e] = 1.0f / (1.0f + std::exp(-router_[e]));
    u32 k = cfg_.n_expert_used;
    if (k > ne) k = ne;
    if (k > kMaxRoute) return;
    std::memset(used_, 0, ne);
    u32 sel[kMaxRoute];
    f32 w[kMaxRoute];
    for (u32 i = 0; i < k; ++i) {
        f32 best = -3.4e38f;
        u32 best_id = ne;
        for (u32 e = 0; e < ne; ++e) {
            if (used_[e]) continue;
            const f32 s = router_[e] + L.exp_probs_b[e];
            if (s > best) {
                best = s;
                best_id = e;
            }
        }
        if (best_id >= ne) best_id = 0;
        used_[best_id] = 1;
        sel[i] = best_id;
        w[i] = router_[best_id];
    }
    f32 sum = 0.0f;
    for (u32 i = 0; i < k; ++i) sum += w[i];
    for (u32 i = 0; i < k; ++i) w[i] = w[i] / (sum + 1e-20f) * cfg_.ink_route_scale;

    // Routing diagnostic (MOKSHA_ROUTE_LOG=path): one line per
    // (position, layer, application) with the selected expert ids. Decode is
    // single-threaded here, so a plain static FILE* is enough. Nothing in the
    // forward pass reads this.
    {
        static std::FILE* route_log = nullptr;
        static bool tried = false;
        if (!tried) {
            tried = true;
            if (const char* path = std::getenv("MOKSHA_ROUTE_LOG")) route_log = std::fopen(path, "wb");
        }
        if (route_log) {
            std::fprintf(route_log, "%u %u %u", moe_pos_, l, moe_app_);
            for (u32 i = 0; i < k; ++i) std::fprintf(route_log, " %u", sel[i]);
            std::fputc('\n', route_log);
        }
    }

    if (!expert_hits_.empty()) {
        for (u32 i = 0; i < k; ++i)
            ++expert_hits_[static_cast<u64>(l) * cfg_.n_expert + sel[i]];
    }

    if (tr) tr->linear_aux += now_s() - t_route;
    const u32 e_ff = static_cast<u32>(L.gate_up_exps->ne[1] / 2);
    // Baked runs execute the resident Q4_0/Q8_0 copy of every slab instead of the
    // checkpoint's IQ2_S/Q2_0 bytes.
    const bool baked = bake_.active();
    const TensorType tg = baked ? bake_.type() : L.gate_up_exps->type;
    const TensorType td = baked ? bake_.type() : L.down_exps->type;
    std::memset(out, 0, static_cast<u64>(n) * sizeof(f32));
    if (tr) ++tr->ffn_calls;
    for (u32 i = 0; i < k; ++i) {
        const u32 e = sel[i];
        const u8* wg = baked ? bake_.part(l, e, 0) : store_.acquire(l, e, 0);
        const u8* wu = baked ? bake_.part(l, e, 1) : store_.acquire(l, e, 1);
        const u8* wd = baked ? bake_.part(l, e, 2) : store_.acquire(l, e, 2);
        if (!wg || !wu || !wd) return;
        const f32 sg = L.gate_up_scale ? L.gate_up_scale[e] : 1.0f;
        const f32 sd = L.down_scale ? L.down_scale[e] : 1.0f;
        const f64 t_gu = tr ? now_s() : 0.0;
        gemv(tg, wg, x, gu_, e_ff, n);
        gemv(tg, wu, x, uu_, e_ff, n);
        const f64 t_act = tr ? now_s() : 0.0;
        // SITU (two tanh and an exp per element) was 12% of decode as one scalar
        // loop, so the element range is shared out across the pool. Small slabs
        // dispatch fewer tasks than threads rather than paying hand-off cost.
        SituJob sj;
        sj.out = act_;
        sj.g = gu_;
        sj.u = uu_;
        sj.n = e_ff;
        sj.scale = sg;
        sj.gate_beta = cfg_.ink_gate_beta;
        sj.up_beta = cfg_.ink_up_beta;
        const u32 want = std::min<u32>(pool_.size(), std::max<u32>(1, e_ff / 64));
        sj.chunk = (e_ff + want - 1) / want;
        const u32 situ_tasks = (e_ff + sj.chunk - 1) / sj.chunk;
        pool_.run(situ_task, &sj, situ_tasks);
        const f64 t_down = tr ? now_s() : 0.0;
        gemv(td, wd, act_, down_, n, e_ff);
        const f32 ww = w[i] * sd;
        for (u32 d = 0; d < n; ++d) out[d] += ww * down_[d];
        if (tr) {
            tr->ffn_gateup += t_act - t_gu;
            tr->ffn_act += t_down - t_act;
            tr->ffn_down += now_s() - t_down;
        }
    }
}

bool Engine::inkling_apply(u32 l, u32 app, u32 pos, const f32* messages) {
    Layer& L = layers_[l];
    moe_pos_ = pos;  // routing diagnostic only
    moe_app_ = app;
    const u32 n = cfg_.n_embd, heads = cfg_.n_head, dim = cfg_.n_head_dim;
    const u32 kvh = cfg_.n_head_kv, kvd = kvh * dim, qdim = heads * dim;
    const u32 rel_len = cfg_.ink_rel_len;
    const bool sliding = cfg_.layer_sliding[l] != 0;
    TraceLayer* tr =
        trace_on() && l < DeepTrace::kLayers ? &trace_stage(prefilling_).layer[l] : nullptr;
    const f64 t_proj = tr ? now_s() : 0.0;

    std::memcpy(ink_in_, x_, static_cast<u64>(n) * sizeof(f32));
    std::memcpy(ink_in_ + n, x_, static_cast<u64>(n) * sizeof(f32));
    std::memcpy(ink_in_ + 2u * n, x_, static_cast<u64>(n) * sizeof(f32));
    ink_rel_bias_ = L.attn_rel_bias;
    if (L.attn_res_query.p) {
        const f32* st[kMaxInkStates];
        const u32 ns = ink_stack_n_;
        for (u32 i = 0; i < ns; ++i) st[i] = ink_stack_ + static_cast<u64>(i) * n;
        inkling_mix(st, ns, x_, L.attn_res_query, L.attn_res_query.rows, ink_mix_);
        if (sliding) {
            // One mix serves q, k and v; each gets its own copy to gate.
            for (u32 j = 0; j < 3; ++j)
                std::memcpy(ink_in_ + static_cast<u64>(j) * n, ink_mix_, static_cast<u64>(n) * sizeof(f32));
        } else {
            std::memcpy(ink_in_, ink_mix_, static_cast<u64>(3) * n * sizeof(f32));
        }
    }
    if (messages) {
        for (u32 j = 0; j < 3; ++j)
            inkling_message_gate(ink_in_ + static_cast<u64>(j) * n,
                                 messages + static_cast<u64>(j) * n, L.loop_ctrl_down[j],
                                 L.loop_ctrl_forget[j], L.loop_ctrl_gain[j],
                                 ink_in_ + static_cast<u64>(j) * n);
    }
    if (sliding) {
        for (u32 j = 0; j < 3; ++j)
            kern::rmsnorm(ink_in_ + static_cast<u64>(j) * n, ink_in_ + static_cast<u64>(j) * n,
                          L.attn_norm, n, cfg_.rms_eps);
    } else {
        kern::rmsnorm(ink_in_, ink_in_, L.attn_q_inp_norm, n, cfg_.rms_eps);
        kern::rmsnorm(ink_in_ + n, ink_in_ + n, L.attn_k_inp_norm, n, cfg_.rms_eps);
        kern::rmsnorm(ink_in_ + 2u * n, ink_in_ + 2u * n, L.attn_v_inp_norm, n, cfg_.rms_eps);
    }

    // q: per-head/channel scale, L2 clip per head, then the full layer's
    // position factor.
    gemv(L.wq.t, L.wq.p, ink_in_, q_, qdim, n);
    {
        const f32* qc = static_cast<const f32*>(L.attn_q_clip.p);
        for (u32 h = 0; h < heads; ++h) {
            f32* qh = q_ + static_cast<u64>(h) * dim;
            const f32* c = qc + static_cast<u64>(h) * dim;
            f32 ss = 0.0f;
            for (u32 d = 0; d < dim; ++d) {
                qh[d] *= c[d];
                ss += qh[d] * qh[d];
            }
            const f32 nrm = std::sqrt(ss);
            const f32 f = std::min(1.0f, cfg_.ink_qk_clip / (nrm + 1e-6f));
            if (f < 1.0f)
                for (u32 d = 0; d < dim; ++d) qh[d] *= f;
        }
    }
    gemv(L.attn_rel.t, L.attn_rel.p, ink_in_, ink_rel_, heads * rel_len, n);
    {
        const f32* rc = static_cast<const f32*>(L.attn_rel_clip.p);
        for (u32 h = 0; h < heads; ++h) {
            f32* rh = ink_rel_ + static_cast<u64>(h) * rel_len;
            const f32* c = rc + static_cast<u64>(h) * rel_len;
            f32 ss = 0.0f;
            for (u32 t = 0; t < rel_len; ++t) {
                rh[t] *= c[t];
                ss += rh[t] * rh[t];
            }
            const f32 nrm = std::sqrt(ss);
            const f32 f = std::min(1.0f, cfg_.ink_rel_clip / (nrm + 1e-6f));
            if (f < 1.0f)
                for (u32 t = 0; t < rel_len; ++t) rh[t] *= f;
        }
    }
    gemv(L.attn_sink_proj.t, L.attn_sink_proj.p, ink_in_, ink_sink_, heads, n);
    if (!sliding && cfg_.ink_log_floor) {
        const f32 ratio = static_cast<f32>(pos + 1) / static_cast<f32>(cfg_.ink_log_floor);
        const f32 f = 1.0f + cfg_.ink_log_alpha * std::log(ratio > 1.0f ? ratio : 1.0f);
        for (u32 i = 0; i < qdim; ++i) q_[i] *= f;
        for (u32 i = 0; i < heads * rel_len; ++i) ink_rel_[i] *= f;
    }

    // k and v: project, short-convolve (a full layer adds projected taps), then
    // L2-clip k and RMS-normalise v without a weight.
    gemv(L.wk.t, L.wk.p, ink_in_ + n, k_, kvd, n);
    gemv(L.wv.t, L.wv.p, ink_in_ + 2u * n, v_, kvd, n);
    if (!sliding) {
        gemv(L.attn_k_conv_proj.t, L.attn_k_conv_proj.p, ink_in_ + n, ink_msgs_,
             kvh * cfg_.ink_conv_taps, n);
        inkling_conv(app, 0, k_, kvd, L.attn_k_conv, ink_msgs_, kvh, attn_);
        gemv(L.attn_v_conv_proj.t, L.attn_v_conv_proj.p, ink_in_ + 2u * n, ink_msgs_,
             kvh * cfg_.ink_conv_taps, n);
        inkling_conv(app, 1, v_, kvd, L.attn_v_conv, ink_msgs_, kvh, proj_);
    } else {
        inkling_conv(app, 0, k_, kvd, L.attn_k_conv, nullptr, 0, attn_);
        inkling_conv(app, 1, v_, kvd, L.attn_v_conv, nullptr, 0, proj_);
    }
    for (u32 h = 0; h < kvh; ++h) {
        f32* kh = attn_ + static_cast<u64>(h) * dim;
        f32 ss = 0.0f;
        for (u32 d = 0; d < dim; ++d) ss += kh[d] * kh[d];
        const f32 nrm = std::sqrt(ss);
        const f32 f = std::min(1.0f, cfg_.ink_qk_clip / (nrm + 1e-6f));
        for (u32 d = 0; d < dim; ++d) k_[static_cast<u64>(h) * dim + d] = kh[d] * f;
        f32* vh = proj_ + static_cast<u64>(h) * dim;
        f32 sv = 0.0f;
        for (u32 d = 0; d < dim; ++d) sv += vh[d] * vh[d];
        const f32 iv = 1.0f / std::sqrt(sv / static_cast<f32>(dim) + cfg_.rms_eps);
        for (u32 d = 0; d < dim; ++d) v_[static_cast<u64>(h) * dim + d] = vh[d] * iv;
    }
    kv_.store(app, pos, k_, v_);
    if (tr) {
        tr->linear_proj += now_s() - t_proj;
        ++tr->linear_calls;
    }

    const f64 t_attn = tr ? now_s() : 0.0;
    inkling_attention(app, pos, sliding ? cfg_.n_swa : 0, q_, ink_rel_, ink_sink_, ink_ctx_);
    if (tr) {
        tr->full_attn += now_s() - t_attn;
        ++tr->full_calls;
    }
    const f64 t_out = tr ? now_s() : 0.0;
    gemv(L.attn_gate.t, L.attn_gate.p, ink_in_, ink_gate_, qdim, n);
    for (u32 i = 0; i < qdim; ++i)
        ink_ctx_[i] *= 1.0f / (1.0f + std::exp(-ink_gate_[i]));
    gemv(L.wo.t, L.wo.p, ink_ctx_, proj_, n, qdim);
    inkling_conv(app, 2, proj_, n, L.attn_post_conv, nullptr, 0, ink_mix_);
    if (tr) tr->linear_out += now_s() - t_out;

    // A layer starting a block pushes its input and passes its attention output
    // on alone; any other adds it to the input.
    if (l % cfg_.ink_block == 0) {
        if (ink_stack_n_ < kMaxInkStates) {
            std::memcpy(ink_stack_ + static_cast<u64>(ink_stack_n_) * n, x_,
                        static_cast<u64>(n) * sizeof(f32));
            ++ink_stack_n_;
        }
    } else {
        for (u32 i = 0; i < n; ++i) ink_mix_[i] += x_[i];
    }

    {
        const f64 t_prep = tr ? now_s() : 0.0;
        const f32* st[kMaxInkStates];
        const u32 ns = ink_stack_n_;
        for (u32 i = 0; i < ns; ++i) st[i] = ink_stack_ + static_cast<u64>(i) * n;
        f32* ffn_in = ink_in_;
        inkling_mix(st, ns, ink_mix_, L.ffn_res_query, 1, ffn_in);
        if (messages)
            inkling_message_gate(ffn_in, messages + static_cast<u64>(3) * n, L.loop_ctrl_down[3],
                                 L.loop_ctrl_forget[3], L.loop_ctrl_gain[3], ffn_in);
        f32* normed = ink_in_ + n;
        kern::rmsnorm(normed, ffn_in, L.ffn_norm, n, cfg_.rms_eps);
        if (tr) tr->norm += now_s() - t_prep;
        // inkling_moe credits its own gate/up, activation and down rows; this
        // timer covers only the post-conv and the residual add around it.
        inkling_moe(l, normed, moe_out_);
        const f64 t_post = tr ? now_s() : 0.0;
        inkling_conv(app, 3, moe_out_, n, L.ffn_post_conv, nullptr, 0, down_);
        for (u32 i = 0; i < n; ++i) x_[i] = ink_mix_[i] + down_[i];
        if (tr) tr->residual += now_s() - t_post;
    }
    return true;
}

bool Engine::attach_drafter(const char* path, char* err, u64 err_len) {
    if (!drafter_.load(path, err, err_len)) return false;
    const Dflash::Params& dp = drafter_.params();
    const u32 real = cfg_.n_vocab_real ? cfg_.n_vocab_real : cfg_.n_vocab;
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "drafter: %s", msg);
        drafter_.reset();
        return false;
    };
    if (dp.n_embd != cfg_.n_embd) return fail("draft width differs from the target's");
    if (dp.n_vocab != real) return fail("draft vocabulary differs from the target's");
    Dflash::Source src;
    src.embd = tok_embd_.p;
    src.embd_type = tok_embd_.t;
    src.embd_cols = tok_embd_.cols;
    src.head = out_w_.p;
    src.head_type = out_w_.t;
    src.head_rows = real;
    src.head_cols = out_w_.cols;
    src.gemm = [](void* ctx, TensorType t, const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                  u32 nt) { static_cast<Engine*>(ctx)->gemm_for_drafter(t, w, x, y, rows, cols, nt); };
    src.gemm_ctx = this;
    src.pool = &pool_;
    drafter_.share(src);
    // Tap indices are 1-based target *application* indices; one that names the
    // last application is the goal's final normed row instead of a residual.
    drafter_.shape_taps(kv_slots_);
    if (!drafter_.reserve(n_ctx_, err, err_len)) return fail("cannot reserve the draft context");
    tapv_.assign(static_cast<u64>(std::max<u32>(dp.n_taps, 1)) * cfg_.n_embd, 0.0f);
    return true;
}

u32 Engine::draft_propose(u32 anchor, u32* out) {
    if (!drafter_.loaded()) return 0;
    return drafter_.propose(anchor, out);
}

bool Engine::forward_inkling(u32 token, u32 pos) {
    if (token >= cfg_.n_vocab) return false;
    if (pos >= n_ctx_) return false;
    const u32 n = cfg_.n_embd;
    const u32 start = cfg_.ink_loop_start, end = cfg_.ink_loop_end, passes = cfg_.ink_passes;

    const u8* row = static_cast<const u8*>(tok_embd_.p) +
                    static_cast<u64>(token) * tok_embd_.row_bytes();
    kern::dequant_row(tok_embd_.t, row, x_, n);
    kern::rmsnorm(x_, x_, static_cast<const f32*>(ink_tok_norm_.p), n, cfg_.rms_eps);

    ink_stack_n_ = 0;
    u32 app = 0;
    // Drafter tap capture: the residual after application `done` is the feature
    // row the draft's context mixes. Copying one row per tap costs 36 kB/token.
    auto grab_taps = [&](u32 done) {
        if (!drafter_.loaded() || tapv_.empty()) return;
        const Dflash::Params& dp = drafter_.params();
        for (u32 t = 0; t < dp.n_taps; ++t)
            if (!dp.tap_final[t] && dp.tap[t] == done + 1)
                std::memcpy(tapv_.data() + static_cast<u64>(t) * n, x_,
                            static_cast<u64>(n) * sizeof(f32));
    };
    for (u32 l = 0; l < start; ++l) {
        if (!inkling_apply(l, app, pos, nullptr)) return false;
        grab_taps(app++);
    }
    std::memcpy(ink_hold_, x_, static_cast<u64>(n) * sizeof(f32));
    const u32 pre_n = ink_stack_n_;
    std::memcpy(ink_pre_, ink_stack_, static_cast<u64>(pre_n) * n * sizeof(f32));

    u32 bank_n = 0;
    for (u32 p = 0; p < passes; ++p) {
        if (p) {
            // The previous pass's bank: its block states after the loop's first
            // (the prelude's output is the same every pass) and its output row.
            bank_n = ink_stack_n_ > pre_n + 1 ? ink_stack_n_ - (pre_n + 1) : 0;
            if (bank_n > kMaxInkStates) bank_n = kMaxInkStates;
            std::memcpy(ink_bank_, ink_stack_ + static_cast<u64>(pre_n + 1) * n,
                        static_cast<u64>(bank_n) * n * sizeof(f32));
            std::memcpy(ink_prev_, x_, static_cast<u64>(n) * sizeof(f32));
            std::memcpy(x_, ink_hold_, static_cast<u64>(n) * sizeof(f32));
            std::memcpy(ink_stack_, ink_pre_, static_cast<u64>(pre_n) * n * sizeof(f32));
            ink_stack_n_ = pre_n;
        }
        for (u32 l = start; l < end; ++l) {
            const f32* msgs = nullptr;
            if (p) {
                // The messages mix the bank's block states with the previous
                // pass's output row; the row being fed here is not a state.
                const f32* st[kMaxInkStates];
                for (u32 i = 0; i < bank_n; ++i) st[i] = ink_bank_ + static_cast<u64>(i) * n;
                inkling_mix(st, bank_n, ink_prev_, layers_[l].loop_msg_query, 4, ink_msgs_);
                msgs = ink_msgs_;
            }
            if (!inkling_apply(l, app, pos, msgs)) return false;
            grab_taps(app++);
        }
    }
    for (u32 l = end; l < cfg_.n_layer; ++l) {
        if (!inkling_apply(l, app, pos, nullptr)) return false;
        grab_taps(app++);
    }

    {
        const f32* st[kMaxInkStates];
        const u32 ns = ink_stack_n_;
        for (u32 i = 0; i < ns; ++i) st[i] = ink_stack_ + static_cast<u64>(i) * n;
        inkling_mix(st, ns, x_, ink_out_res_query_, 1, xb_);
    }
    kern::rmsnorm(xb_, xb_, out_norm_, n, cfg_.rms_eps);
    if (drafter_.loaded() && !tapv_.empty()) {
        // A tap that names the final application is the goal's normed output.
        const Dflash::Params& dp = drafter_.params();
        for (u32 t = 0; t < dp.n_taps; ++t)
            if (dp.tap_final[t])
                std::memcpy(tapv_.data() + static_cast<u64>(t) * n, xb_, static_cast<u64>(n) * sizeof(f32));
        drafter_.push(tapv_.data());
    }
    if (want_logits_) {
        const u32 real = cfg_.n_vocab_real ? cfg_.n_vocab_real : cfg_.n_vocab;
        gemv(out_w_.t, out_w_.p, xb_, logits_, real, n);
        const f32 cap = cfg_.final_logit_softcapping;
        for (u32 i = 0; i < real; ++i) {
            if (cap > 0.0f) logits_[i] = cap * std::tanh(logits_[i] / cap);
        }
        // The padded rows past the real vocabulary are never logits: a sampler
        // that saw them could emit a token the model cannot produce.
        for (u32 i = real; i < cfg_.n_vocab; ++i) logits_[i] = -3.4e38f;
    }
    ++stats_.tokens;
    ++pos_;
    return true;
}

// Batched dense FFN: X[nt x n_embd] -> swiglu -> down -> X. Mirrors the dense
// branch of moe() but token-major. Returns false for non-dense layers.
bool Engine::forward_batch_dense_ffn(const Layer& L, u32 layer, u32 nt, u32 pos0,
                                     f32* rows, bool exact) {
    const u32 ff = L.ffn_up.rows;
    const f64 _tg0 = prof_on() ? now_s() : 0.0;
    // Batched gate/up GEMM: bgu_[t] = Wgate * bxb_[t], buu_[t] = Wup * bxb_[t].
    gemm(L.ffn_up.t, L.ffn_up.p, bxb_, buu_, ff, cfg_.n_embd, nt, exact);
    if (L.ffn_gate.p)
        gemm(L.ffn_gate.t, L.ffn_gate.p, bxb_, bgu_, ff, cfg_.n_embd, nt, exact);
    if (prof_on()) g_prof.b_gemm += now_s() - _tg0;
    parallel_tokens_impl([&](u32 t) {
        f32* gu = bgu_ + static_cast<u64>(t) * ff;
        f32* uu = buu_ + static_cast<u64>(t) * ff;
        f32* act = bact_ + static_cast<u64>(t) * ff;
        if (L.ffn_gate.p) {
            kern::swiglu(act, gu, uu, ff);
        } else {
            for (u32 i = 0; i < ff; ++i) { const f32 v = uu[i]; act[i] = v > 0.0f ? v * v : 0.0f; }
        }
        if (L.ffn_sub_norm) kern::rmsnorm(act, act, L.ffn_sub_norm, ff, cfg_.rms_eps);
        if (has_hadamard_) fwht_transform(act, ff);
    }, nt, pool_);
    // Batched down GEMM.
    const f64 _td0 = prof_on() ? now_s() : 0.0;
    gemm(L.ffn_down.t, L.ffn_down.p, bact_, bdown_, cfg_.n_embd, ff, nt, exact);
    if (prof_on()) g_prof.b_gemm += now_s() - _td0;
    for (u32 t = 0; t < nt; ++t) {
        probe_dense_down(layer, pos0 + t, L.ffn_down.t, L.ffn_down.p,
                         bact_ + static_cast<u64>(t) * ff,
                         bdown_ + static_cast<u64>(t) * cfg_.n_embd,
                         cfg_.n_embd, ff);
    }
    for (u32 t = 0; t < nt; ++t) {
        f32* d = bdown_ + static_cast<u64>(t) * cfg_.n_embd;
        f32* xt = rows + static_cast<u64>(t) * cfg_.n_embd;
        residual_add_to(xt, d, cfg_.n_embd);
    }
    return true;
}

// Batched attention for nt tokens at pos0..pos0+nt-1. K/V already stored.
// ONE pool_.run over nt*n_head tasks: the token group is spread across all
// threads (16x work), instead of nt serial runs that only split the heads.
void Engine::attention_batch(u32 kv_slot, u32 pos0, u32 nt, const f32* sinks) {
    BatchAttnCtx c;
    c.bq = bq_;
    c.battn = battn_;
    c.kv = &kv_;
    c.kv_slot = kv_slot;
    c.pos0 = pos0;
    c.nt = nt;
    c.scores = bscores_;
    c.kbuf = kbuf_;
    c.vbuf = vbuf_;
    c.sinks = sinks;
    c.n_head = cfg_.n_head;
    c.n_head_kv = cfg_.n_head_kv;
    c.hd = cfg_.n_head_dim;
    c.n_ctx = n_ctx_;
    c.swa = cfg_.n_swa;
    // Same scale rule as the per-token path: a family that carries its own
    // attention scale (granite: 1/64) must get it here too, or prefill and
    // decode run different attention temperatures.
    c.scale = cfg_.granite_attn_scale > 0.0f
                  ? cfg_.granite_attn_scale
                  : 1.0f / std::sqrt(static_cast<f32>(cfg_.n_head_dim));
    c.q_dim = q_dim_;
    const u32 nkv = cfg_.n_head_kv ? cfg_.n_head_kv : cfg_.n_head;
    const bool attn_prof = std::getenv("MOKSHA_ATTN_PROF") != nullptr;
    const double attn_t0 = attn_prof ? now_s() : 0.0;
    // Long prompts take the blocked kernel: one task per (query block, kv head)
    // keeps each K/V row in cache for the whole block instead of re-reading it
    // for every token.
    const u32 rep = nkv ? cfg_.n_head / nkv : 1;
    if (nt >= 32 && cfg_.n_head_dim <= 256 && rep >= 1) {
        BlockAttnCtx bc;
        bc.bq = bq_;
        bc.battn = battn_;
        bc.kv = &kv_;
        bc.kv_slot = kv_slot;
        bc.pos0 = pos0;
        bc.nt = nt;
        bc.blk = std::max(1u, 32u / (rep ? rep : 1));
        bc.kc = 64;
        bc.sinks = sinks;
        bc.n_head = cfg_.n_head;
        bc.n_head_kv = cfg_.n_head_kv;
        bc.hd = cfg_.n_head_dim;
        bc.n_ctx = n_ctx_;
        bc.swa = cfg_.n_swa;
        bc.q_dim = q_dim_;
        bc.scale = cfg_.granite_attn_scale > 0.0f
                        ? cfg_.granite_attn_scale
                        : 1.0f / std::sqrt(static_cast<f32>(cfg_.n_head_dim));
        const u32 blocks = (nt + bc.blk - 1) / bc.blk;
        pool_.run(attn_block_task, &bc, blocks * nkv);
        if (attn_prof) { g_attn_prof.t_pre += now_s() - attn_t0; ++g_attn_prof.n_pre; }
        return;
    }
    pool_.run(attn_batch_task, &c, nt * nkv);
    if (attn_prof) { g_attn_prof.t_pre += now_s() - attn_t0; ++g_attn_prof.n_pre; }
}

// Qwen3.5 has recurrent DeltaNet layers, so attention state must advance in
// token order. Keep that stateful portion sequential per layer, but gather the
// layer's residuals and run its large dense SwiGLU FFN as batched GEMMs. This
// reuses each PTQ1 weight block across two prompt tokens and cuts prefill weight
// traffic substantially without changing recurrent-state semantics.
bool Engine::forward_qwen35_batch(const u32* ids, u32 nt, u32 pos0) {
    if (nt == 0 || nt > prefill_batch_max_ ||
        pos0 + nt > n_ctx_ || !bx_ || !bxb_ || !bgu_ || !buu_ || !bact_ || !bdown_ ||
        cfg_.ssm_dt_rank > q_dim_ || cfg_.ssm_dt_rank > kv_dim_)
        return false;
    const f64 embed_t = trace_on() ? now_s() : 0.0;
    for (u32 t = 0; t < nt; ++t) {
        if (ids[t] >= cfg_.n_vocab) return false;
        const u8* row = static_cast<const u8*>(tok_embd_.p) +
                        static_cast<u64>(ids[t]) * tok_embd_.row_bytes();
        f32* xt = bx_ + static_cast<u64>(t) * cfg_.n_embd;
        embed_row(ids[t], xt);
        if (has_hadamard_) fwht_inverse(xt, cfg_.n_embd);
        dump_node(pos0 + t, 0, "embd", xt, cfg_.n_embd);
    }
    if (trace_on()) {
        trace_stage(prefilling_).embedding += now_s() - embed_t;
        trace_stage(prefilling_).embedded_tokens += nt;
    }

    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        Layer& L = layers_[l];
        TraceLayer* trace = trace_on() && l < DeepTrace::kLayers ? &trace_stage(prefilling_).layer[l] : nullptr;
        if (trace) trace->ffn_calls += nt;
        if (l + 1 < cfg_.n_layer) prefetch_layer(l + 1);
        const bool recurrent = ((l + 1) % cfg_.full_attn_interval) != 0;
        if (recurrent) {
            // The recurrent tail is causal, but its input projections are not:
            // batch both PTQ1 matrices across the prompt before advancing state.
            if (trace) trace->linear_calls += nt;
            f64 proj_t = 0.0;
            for (u32 t = 0; t < nt; ++t) {
                f32* xt = bx_ + static_cast<u64>(t) * cfg_.n_embd;
                std::memcpy(x_, xt, static_cast<size_t>(cfg_.n_embd) * sizeof(f32));
                f64 phase_t = trace ? now_s() : 0.0;
                kern::rmsnorm(xb_, x_, L.attn_norm, cfg_.n_embd, cfg_.rms_eps);
                if (trace) { trace->norm += now_s() - phase_t; phase_t = now_s(); }
                gemv(L.ssm_beta.t, L.ssm_beta.p, xb_, ssm_beta_, cfg_.ssm_dt_rank, cfg_.n_embd);
                gemv(L.ssm_alpha.t, L.ssm_alpha.p, xb_, ssm_alpha_, cfg_.ssm_dt_rank, cfg_.n_embd);
                if (trace) trace->linear_aux += now_s() - phase_t;
                std::memcpy(bq_ + static_cast<u64>(t) * q_dim_, ssm_beta_,
                            static_cast<size_t>(cfg_.ssm_dt_rank) * sizeof(f32));
                std::memcpy(bk_ + static_cast<u64>(t) * kv_dim_, ssm_alpha_,
                            static_cast<size_t>(cfg_.ssm_dt_rank) * sizeof(f32));
                dump_node(pos0 + t, l, "attn_norm", xb_, cfg_.n_embd);
                const f64 rotation_t = trace ? now_s() : 0.0;
                if (has_hadamard_) fwht_transform(xb_, cfg_.n_embd);
                if (trace) trace->rotation += now_s() - rotation_t;
                std::memcpy(bxb_ + static_cast<u64>(t) * cfg_.n_embd, xb_,
                            static_cast<size_t>(cfg_.n_embd) * sizeof(f32));
            }
            const u32 conv_dim = 2u * cfg_.ssm_n_group * cfg_.ssm_d_state + cfg_.ssm_d_inner;
            if (trace) proj_t = now_s();
            gemm(L.wqkv.t, L.wqkv.p, bxb_, bgu_, conv_dim, cfg_.n_embd, nt);
            gemm(L.wqkv_gate.t, L.wqkv_gate.p, bxb_, buu_, cfg_.ssm_d_inner,
                 cfg_.n_embd, nt);
            if (trace) trace->linear_proj += now_s() - proj_t;

            for (u32 t = 0; t < nt; ++t) {
                f32* xt = bx_ + static_cast<u64>(t) * cfg_.n_embd;
                std::memcpy(x_, xt, static_cast<size_t>(cfg_.n_embd) * sizeof(f32));
                std::memcpy(ssm_beta_, bq_ + static_cast<u64>(t) * q_dim_,
                            static_cast<size_t>(cfg_.ssm_dt_rank) * sizeof(f32));
                std::memcpy(ssm_alpha_, bk_ + static_cast<u64>(t) * kv_dim_,
                            static_cast<size_t>(cfg_.ssm_dt_rank) * sizeof(f32));
                std::memcpy(ssm_qkv_, bgu_ + static_cast<u64>(t) * conv_dim,
                            static_cast<size_t>(conv_dim) * sizeof(f32));
                std::memcpy(ssm_z_, buu_ + static_cast<u64>(t) * cfg_.ssm_d_inner,
                            static_cast<size_t>(cfg_.ssm_d_inner) * sizeof(f32));
                qwen35_linear_post(l);
                dump_node(pos0 + t, l, "attn_out", proj_, cfg_.n_embd);
                const f64 residual_t = trace ? now_s() : 0.0;
                residual_add(proj_, cfg_.n_embd);
                if (trace) trace->residual += now_s() - residual_t;
                dump_node(pos0 + t, l, "attn_res", x_, cfg_.n_embd);
                std::memcpy(xt, x_, static_cast<size_t>(cfg_.n_embd) * sizeof(f32));
                f32* ffn_in = bxb_ + static_cast<u64>(t) * cfg_.n_embd;
                f64 phase_t = trace ? now_s() : 0.0;
                kern::rmsnorm(ffn_in, x_, L.ffn_norm, cfg_.n_embd, cfg_.rms_eps);
                if (trace) { trace->norm += now_s() - phase_t; phase_t = now_s(); }
                dump_node(pos0 + t, l, "ffn_norm", ffn_in, cfg_.n_embd);
                if (has_hadamard_) fwht_transform(ffn_in, cfg_.n_embd);
                if (trace) trace->rotation += now_s() - phase_t;
            }
        } else {
            // Full-attention layers require K/V to be stored and consumed in
            // sequence order; keep these few layers on the single-token path.
            for (u32 t = 0; t < nt; ++t) {
                f32* xt = bx_ + static_cast<u64>(t) * cfg_.n_embd;
                std::memcpy(x_, xt, static_cast<size_t>(cfg_.n_embd) * sizeof(f32));
                f64 phase_t = trace ? now_s() : 0.0;
                kern::rmsnorm(xb_, x_, L.attn_norm, cfg_.n_embd, cfg_.rms_eps);
                if (trace) { trace->norm += now_s() - phase_t; phase_t = now_s(); }
                dump_node(pos0 + t, l, "attn_norm", xb_, cfg_.n_embd);
                qwen35_full_attn(l, l, pos0 + t);
                if (trace) phase_t = now_s();
                dump_node(pos0 + t, l, "attn_out", proj_, cfg_.n_embd);
                residual_add(proj_, cfg_.n_embd);
                if (trace) { trace->residual += now_s() - phase_t; phase_t = now_s(); }
                dump_node(pos0 + t, l, "attn_res", x_, cfg_.n_embd);
                std::memcpy(xt, x_, static_cast<size_t>(cfg_.n_embd) * sizeof(f32));
                f32* ffn_in = bxb_ + static_cast<u64>(t) * cfg_.n_embd;
                kern::rmsnorm(ffn_in, x_, L.ffn_norm, cfg_.n_embd, cfg_.rms_eps);
                if (trace) { trace->norm += now_s() - phase_t; phase_t = now_s(); }
                dump_node(pos0 + t, l, "ffn_norm", ffn_in, cfg_.n_embd);
                if (has_hadamard_) fwht_transform(ffn_in, cfg_.n_embd);
                if (trace) trace->rotation += now_s() - phase_t;
            }
        }

        if (cfg_.n_expert != 0) {
            // The expert step is bound by the weight stream, so the chunk runs it
            // expert-major: moe_batch() reads each expert's gate/up once for the
            // tokens that picked it. It declines anything it cannot reproduce
            // exactly, and then the per-token loop below runs instead. That loop
            // can still stage the chunk's experts (residency only) when asked.
            const f64 moe_t = trace ? now_s() : 0.0;
            if (moe_batch(l, nt)) {
                if (trace) trace->ffn_gateup += now_s() - moe_t;
                continue;
            }
            stage_chunk_experts(l, bxb_, nt);
            for (u32 t = 0; t < nt; ++t) {
                f32* xt = bx_ + static_cast<u64>(t) * cfg_.n_embd;
                std::memcpy(x_, xt, static_cast<size_t>(cfg_.n_embd) * sizeof(f32));
                if (!moe(l, bxb_ + static_cast<u64>(t) * cfg_.n_embd)) return false;
                dump_node(pos0 + t, l, "l_out", x_, cfg_.n_embd);
                std::memcpy(xt, x_, static_cast<size_t>(cfg_.n_embd) * sizeof(f32));
            }
            release_chunk_experts(l);
            if (trace) trace->ffn_gateup += now_s() - moe_t;
            continue;
        }

        const u32 ff = L.ffn_up.rows;
        f64 ffn_t = trace ? now_s() : 0.0;
        gemm(L.ffn_up.t, L.ffn_up.p, bxb_, buu_, ff, cfg_.n_embd, nt);
        if (L.ffn_gate.p)
            gemm(L.ffn_gate.t, L.ffn_gate.p, bxb_, bgu_, ff, cfg_.n_embd, nt);
        if (trace) { trace->ffn_gateup += now_s() - ffn_t; ffn_t = now_s(); }
        for (u32 t = 0; t < nt; ++t) {
            f32* act = bact_ + static_cast<u64>(t) * ff;
            f32* up = buu_ + static_cast<u64>(t) * ff;
            if (L.ffn_gate.p) {
                kern::swiglu(act, bgu_ + static_cast<u64>(t) * ff, up, ff);
            } else {
                for (u32 i = 0; i < ff; ++i) {
                    const f32 v = up[i];
                    act[i] = v > 0.0f ? v * v : 0.0f;
                }
            }
            if (L.ffn_sub_norm) kern::rmsnorm(act, act, L.ffn_sub_norm, ff, cfg_.rms_eps);
            if (has_hadamard_) fwht_transform(act, ff);
        }
        if (trace) { trace->ffn_act += now_s() - ffn_t; ffn_t = now_s(); }
        gemm(L.ffn_down.t, L.ffn_down.p, bact_, bdown_, cfg_.n_embd, ff, nt);
        if (trace) { trace->ffn_down += now_s() - ffn_t; ffn_t = now_s(); }
        for (u32 t = 0; t < nt; ++t) {
            f32* down = bdown_ + static_cast<u64>(t) * cfg_.n_embd;
            f32* xt = bx_ + static_cast<u64>(t) * cfg_.n_embd;
            probe_dense_down(l, pos0 + t, L.ffn_down.t, L.ffn_down.p,
                             bact_ + static_cast<u64>(t) * ff, down, cfg_.n_embd, ff);
            const f64 residual_t = trace ? now_s() : 0.0;
            residual_add_to(xt, down, cfg_.n_embd);
            if (trace) trace->residual += now_s() - residual_t;
        }
    }

    const u32 last = nt - 1;
    std::memcpy(x_, bx_ + static_cast<u64>(last) * cfg_.n_embd,
                static_cast<size_t>(cfg_.n_embd) * sizeof(f32));
    const f64 final_t = trace_on() ? now_s() : 0.0;
    kern::rmsnorm(xb_, x_, out_norm_, cfg_.n_embd, cfg_.rms_eps);
    dump_node(pos0 + last, 0xFFFFFFFFu, "out_norm", xb_, cfg_.n_embd);
    if (trace_on()) trace_stage(prefilling_).final_norm += now_s() - final_t;
    if (has_hadamard_ && out_tied_) fwht_transform(xb_, cfg_.n_embd);
    if (want_logits_) {
        const f64 head_t = trace_on() ? now_s() : 0.0;
        gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, cfg_.n_embd);
        logit_scale_apply();
        if (trace_on()) { trace_stage(prefilling_).output_head += now_s() - head_t; ++trace_stage(prefilling_).output_calls; }
    }
    stats_.tokens += nt;
    pos_ += nt;
    return true;
}

// One layer of a batched prefill chunk, over the `nt` activation rows that start at
// `rows`. `rows` is the residual stream for the chunk, not a fixed buffer: the same
// code serves the per-chunk prefill today and a layer-major pass later, where the
// whole prompt's rows live in one array.
bool Engine::run_layer_chunk(u32 l, u32 kv_slot, f32* rows, u32 nt, u32 pos0, bool exact,
                             f32* ffn_out) {
    const u32 hd = cfg_.n_head_dim;
    Layer& L = layers_[l];
    if (l + 1 < cfg_.n_layer) prefetch_layer(l + 1);  // stream next layer's weights
    // Norm + batched QKV (one GEMM over all nt tokens per projection).
    const f64 _tn0 = prof_on() ? now_s() : 0.0;
    parallel_tokens_impl([&](u32 t) {
        const f32* xt = rows + static_cast<u64>(t) * cfg_.n_embd;
        f32* xb = bxb_ + static_cast<u64>(t) * cfg_.n_embd;
        kern::rmsnorm(xb, xt, L.attn_norm, cfg_.n_embd, cfg_.rms_eps);
    }, nt, pool_);
    if (prof_on()) g_prof.b_norm += now_s() - _tn0;
    const f64 _tg0 = prof_on() ? now_s() : 0.0;
    gemm(L.wq.t, L.wq.p, bxb_, bq_, q_dim_, cfg_.n_embd, nt, exact);
    gemm(L.wk.t, L.wk.p, bxb_, bk_, kv_dim_, cfg_.n_embd, nt, exact);
    gemm(L.wv.t, L.wv.p, bxb_, bv_, kv_dim_, cfg_.n_embd, nt, exact);
    if (prof_on()) g_prof.b_gemm += now_s() - _tg0;
    const f64 _tt0 = prof_on() ? now_s() : 0.0;
    parallel_tokens_impl([&](u32 t) {
        f32* q = bq_ + static_cast<u64>(t) * q_dim_;
        f32* k = bk_ + static_cast<u64>(t) * kv_dim_;
        f32* v = bv_ + static_cast<u64>(t) * kv_dim_;
        if (L.bq) kern::vec_add(q, L.bq, q_dim_);
        if (L.bk) kern::vec_add(k, L.bk, kv_dim_);
        if (L.bv) kern::vec_add(v, L.bv, kv_dim_);
        if (L.q_norm)
            for (u32 h = 0; h < cfg_.n_head; ++h)
                kern::rmsnorm(q + static_cast<u64>(h) * hd, q + static_cast<u64>(h) * hd,
                              L.q_norm, hd, cfg_.rms_eps);
        if (L.k_norm)
            for (u32 h = 0; h < cfg_.n_head_kv; ++h)
                kern::rmsnorm(k + static_cast<u64>(h) * hd, k + static_cast<u64>(h) * hd,
                              L.k_norm, hd, cfg_.rms_eps);
        const u32 pos = pos0 + t;
        if (cfg_.rope_attn_mscale != 1.0f)
            kern::rope_inplace_yarn(q, k, cfg_.n_head, cfg_.n_head_kv, hd, pos,
                                    cfg_.rope_theta, cfg_.rope_yarn_freq_scale,
                                    cfg_.rope_yarn_corr0, cfg_.rope_yarn_corr1,
                                    cfg_.rope_yarn_ext_factor, cfg_.rope_attn_mscale);
        else
            kern::rope_inplace(q, k, cfg_.n_head, cfg_.n_head_kv, hd, pos, cfg_.rope_theta,
                               cfg_.rope_norm);
        kv_.store(kv_slot, pos, k, v);
    }, nt, pool_);
    if (prof_on()) g_prof.b_tok += now_s() - _tt0;
    const f64 _ta0 = prof_on() ? now_s() : 0.0;
    attention_batch(kv_slot, pos0, nt, L.attn_sinks);
    if (prof_on()) g_prof.b_attn += now_s() - _ta0;
    const f64 _tw0 = prof_on() ? now_s() : 0.0;
    gemm(L.wo.t, L.wo.p, battn_, bproj_, cfg_.n_embd, q_dim_, nt, exact);
    if (prof_on()) g_prof.b_wo += now_s() - _tw0;
    parallel_tokens_impl([&](u32 t) {
        f32* at = battn_ + static_cast<u64>(t) * q_dim_;
        if (L.attn_sub_norm) kern::rmsnorm(at, at, L.attn_sub_norm, q_dim_, cfg_.rms_eps);
        f32* p = bproj_ + static_cast<u64>(t) * cfg_.n_embd;
        if (L.bo) kern::vec_add(p, L.bo, cfg_.n_embd);
        f32* xt = rows + static_cast<u64>(t) * cfg_.n_embd;
        residual_add_to(xt, p, cfg_.n_embd);
        f32* ffn = (ffn_out ? ffn_out : bxb_) + static_cast<u64>(t) * cfg_.n_embd;
        kern::rmsnorm(ffn, xt, L.ffn_norm, cfg_.n_embd, cfg_.rms_eps);
    }, nt, pool_);
    // A routed layer stops here, and the caller runs one expert pass over the
    // whole layer. The dense FFN below reads its input straight from bxb_, so a
    // routed layer must not reach it.
    if (cfg_.n_expert && !L.has_dense_ffn) return false;
    return forward_batch_dense_ffn(L, l, nt, pos0, rows, exact);
}

// Batched prefill for the standard dense decoder. Processes nt tokens together:
// batched QKV/wo GEMM, per-token rope+store, batched attention, dense FFN.
// Returns false for archs/layers without a batch path (caller falls back).
bool Engine::forward_batch(const u32* ids, u32 nt, u32 pos0) {
    if (cfg_.is_qwen4exp) return false;  // no batch path yet
    if (cfg_.is_qwen35) return forward_qwen35_batch(ids, nt, pos0);
    // inkling2_loop applies 48 layer-passes per token over a stateful block
    // stack, so there is no batched path: prefill falls back to per token.
    if (cfg_.is_mla || cfg_.is_gemma4 || cfg_.is_nemotron_h || cfg_.is_inkling)
        return false;  // no batch path yet
    if (nt == 0 || nt > prefill_batch_max_ || pos0 + nt > n_ctx_) return false;

    // Token embeddings.
    for (u32 t = 0; t < nt; ++t) {
        const u8* row = static_cast<const u8*>(tok_embd_.p) +
                        static_cast<u64>(ids[t]) * tok_embd_.row_bytes();
        embed_row(ids[t], x_ + static_cast<u64>(t) * cfg_.n_embd);
    }

    auto run_layer = [&](u32 l, u32 kv_slot) -> bool {
        return run_layer_chunk(l, kv_slot, x_, nt, pos0);
    };

    const u32 span = loop_end_ - loop_begin_;
    for (u32 l = 0; l < loop_begin_; ++l)
        if (!run_layer(l, l)) return false;
    for (u32 r = 0; r < loops_; ++r)
        for (u32 i = 0; i < span; ++i)
            if (!run_layer(loop_begin_ + i, loop_begin_ + i * loops_ + r)) return false;
    for (u32 l = loop_end_; l < cfg_.n_layer; ++l)
        if (!run_layer(l, loop_begin_ + span * loops_ + (l - loop_end_))) return false;

    // Final norm + logits for the last token only.
    const u32 last = nt - 1;
    f32* xt = x_ + static_cast<u64>(last) * cfg_.n_embd;
    kern::rmsnorm(bxb_ + static_cast<u64>(last) * cfg_.n_embd, xt, out_norm_, cfg_.n_embd,
                  cfg_.rms_eps);
    if (want_logits_)
        gemv(out_w_.t, out_w_.p, bxb_ + static_cast<u64>(last) * cfg_.n_embd, logits_,
             cfg_.n_vocab, cfg_.n_embd);
    stats_.tokens += nt;
    pos_ += nt;
    return true;
}

// Whether the layer-major prefill can run this prompt. The check is separate from
// the run so a decline is reported once, with its reason, and the caller can take
// the chunked path. Every item here is something moe_layer_major() or the chunked
// layer body cannot reproduce bit for bit.
bool Engine::prefill_layered_eligible(u32 n, const char** why) const {
    auto no = [&](const char* m) {
        if (why) *why = m;
        return false;
    };
    if (cfg_.n_expert == 0) return no("dense model");
    if (n < 2) return no("prompt shorter than 2 tokens");
    if (loops_ != 1) return no("looped span");
    if (cfg_.is_mla || cfg_.is_gemma4 || cfg_.is_nemotron_h || cfg_.is_inkling ||
        cfg_.is_qwen4exp)
        return no("arch has no batch path");
    if (cfg_.is_qwen35) return no("qwen35 has its own recurrent batch path");
    if (has_hadamard_) return no("hadamard rotation");
    if (bake_.active()) return no("baked experts");
    if (!dump_path_.empty()) return no("layer dump active");
    if (cfg_.expert_gating == 3) return no("softmax-weight gating");
    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        const Layer& L = layers_[l];
        if (L.has_dense_ffn) continue;
        if (L.gate_exps_bias.p || L.up_exps_bias.p || L.down_exps_bias.p)
            return no("per-expert bias");
    }
    // The pass stages three f32 row buffers for the whole prompt: the residual
    // rows, that layer's ffn inputs, and the routed contribution (lm_contrib_).
    // The cap is what is actually left in the budget after the load spent it on
    // the dense mapping, the KV ring and the expert ring, capped at 512 MiB. Using
    // budget/4 instead would let a pinned ring leave no room for the staging and
    // still run, which is how a 16 GiB box goes over its own budget.
    const u64 row = static_cast<u64>(cfg_.n_embd) * sizeof(f32) * 3;
    const u64 spent = stats_.dense_bytes + stats_.kv_bytes + stats_.arena_bytes;
    const u64 headroom = stats_.budget_bytes > spent ? stats_.budget_bytes - spent : 0;
    const u64 cap = std::min<u64>(512ull << 20, headroom);
    if (static_cast<u64>(n) * row > cap)
        return no("prompt staging over the RAM budget left after the rings");
    return true;
}

// Layer-major prefill. The layer loop is outside and the chunk loop inside, so
// every chunk of a layer runs before the next layer starts. Chunks keep position
// order, so a chunk's attention reads the keys the earlier chunks of this layer
// wrote. The attention + norm part is run_layer_chunk()'s; it writes each chunk's
// ffn inputs into that chunk's slice of lay_in_ and stops at a routed layer. When
// the layer's every chunk has run, one moe_layer_major() pass covers the whole
// prompt, so an expert is read once per layer and not once per chunk. A last chunk
// of one token is fine now: the pass needs two tokens in total, not per chunk.
bool Engine::prefill_layered(const u32* ids, u32 n, char* err, u64 err_len) {
    const u32 eN = cfg_.n_embd;
    const u32 B = prefill_batch_max_;
    // The rows are only needed for this pass. Swap them out instead of clearing,
    // so the capacity goes back too and a long prompt does not hold its staging
    // buffer through decode.
    auto release_rows = [&]() {
        std::vector<f32>().swap(lay_rows_);
        std::vector<f32>().swap(lay_in_);
    };
    auto fail = [&](const char* msg) {
        release_rows();
        if (err && err_len) std::snprintf(err, err_len, "engine: %s", msg);
        return false;
    };
    lay_rows_.assign(static_cast<u64>(n) * eN, 0.0f);
    lay_in_.assign(static_cast<u64>(n) * eN, 0.0f);
    for (u32 t = 0; t < n; ++t) {
        const u8* row = static_cast<const u8*>(tok_embd_.p) +
                        static_cast<u64>(ids[t]) * tok_embd_.row_bytes();
        embed_row(ids[t], lay_rows_.data() + static_cast<u64>(t) * eN);
    }
    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        const bool routed = !layers_[l].has_dense_ffn;
        for (u32 done = 0; done < n;) {
            const u32 nt = std::min<u32>(B, n - done);
            f32* rows = lay_rows_.data() + static_cast<u64>(done) * eN;
            // A routed layer stages its ffn inputs into this chunk's slice; a dense
            // layer's FFN reads bxb_ directly, so it takes no outside base.
            f32* ffin = routed ? lay_in_.data() + static_cast<u64>(done) * eN : nullptr;
            // exact = one gemv per token, so every number matches the per-token path.
            const bool dense_done = run_layer_chunk(l, l, rows, nt, pos_ + done, true, ffin);
            if (!routed) {
                if (!dense_done) return fail("a dense layer did not finish");
            } else if (dense_done) {
                return fail("a routed layer ran a dense FFN");
            }
            done += nt;
        }
        // One expert pass for the layer, over every token of the prompt. This is
        // the read the chunked loop cannot share: the ring may evict an expert
        // between chunks, but not inside one pass.
        if (routed) {
            const char* why = nullptr;
            if (!moe_layer_major(l, n, &why, lay_rows_.data(), lay_in_.data())) {
                if (err && err_len) {
                    std::snprintf(err, err_len, "engine: layered prefill, layer %u: %s", l,
                                  why ? why : "expert step declined");
                }
                release_rows();
                return false;
            }
        }
    }
    // Row 0 of bxb_, not row n-1: bxb_ holds one chunk, and the prompt can be
    // longer than that.
    const u32 last = n - 1;
    kern::rmsnorm(bxb_, lay_rows_.data() + static_cast<u64>(last) * eN, out_norm_, eN,
                  cfg_.rms_eps);
    if (want_logits_) gemv(out_w_.t, out_w_.p, bxb_, logits_, cfg_.n_vocab, eN);
    release_rows();
    ++lay_runs_;
    stats_.tokens += n;
    pos_ += n;
    return true;
}

bool Engine::forward(u32 token, u32 pos) {
    if (cfg_.is_mla) return forward_mla(token, pos);
    if (cfg_.is_gemma4) return forward_gemma4(token, pos);
    if (cfg_.is_inkling) return forward_inkling(token, pos);
    // Before qwen35: a qwen4exp model sets is_qwen35 for its metadata, but its
    // blocks normalise through hc_attn_norm/hc_ffn_norm, so the qwen35 forward
    // would read unbound tensors.
    if (cfg_.is_qwen4exp) return forward_qwen4exp(token, pos);
    if (cfg_.is_qwen35) return forward_qwen35(token, pos);
    if (cfg_.is_nemotron_h) return forward_nemotron_h(token, pos);
    if (token >= cfg_.n_vocab) return false;
    if (pos >= n_ctx_) return false;
    const u32 hd = cfg_.n_head_dim;

    const u8* row =
        static_cast<const u8*>(tok_embd_.p) + static_cast<u64>(token) * tok_embd_.row_bytes();
    embed_row(token, x_);

    // One layer pass. `kv_slot` picks the KV row: a looped span keeps one row
    // per (layer, pass), so a repeated layer attends to the keys that pass
    // wrote instead of overwriting them at the same position.
    auto run_layer = [&](u32 l, u32 kv_slot) -> bool {
        Layer& L = layers_[l];
        kern::rmsnorm(xb_, x_, L.attn_norm, cfg_.n_embd, cfg_.rms_eps);

        gemv(L.wq.t, L.wq.p, xb_, q_, q_dim_, cfg_.n_embd);
        gemv(L.wk.t, L.wk.p, xb_, k_, kv_dim_, cfg_.n_embd);
        gemv(L.wv.t, L.wv.p, xb_, v_, kv_dim_, cfg_.n_embd);
        if (L.bq) kern::vec_add(q_, L.bq, q_dim_);
        if (L.bk) kern::vec_add(k_, L.bk, kv_dim_);
        if (L.bv) kern::vec_add(v_, L.bv, kv_dim_);
        if (L.q_norm) {
            for (u32 h = 0; h < cfg_.n_head; ++h) {
                kern::rmsnorm(q_ + static_cast<u64>(h) * hd, q_ + static_cast<u64>(h) * hd,
                              L.q_norm, hd, cfg_.rms_eps);
            }
        }
        if (L.k_norm) {
            for (u32 h = 0; h < cfg_.n_head_kv; ++h) {
                kern::rmsnorm(k_ + static_cast<u64>(h) * hd, k_ + static_cast<u64>(h) * hd,
                              L.k_norm, hd, cfg_.rms_eps);
            }
        }

        if (cfg_.rope_attn_mscale != 1.0f)  // gpt-oss YaRN (mscale + NTK-by-parts ramp)
            kern::rope_inplace_yarn(q_, k_, cfg_.n_head, cfg_.n_head_kv, hd, pos,
                                    cfg_.rope_theta, cfg_.rope_yarn_freq_scale,
                                    cfg_.rope_yarn_corr0, cfg_.rope_yarn_corr1,
                                    cfg_.rope_yarn_ext_factor, cfg_.rope_attn_mscale);
        else
            kern::rope_inplace(q_, k_, cfg_.n_head, cfg_.n_head_kv, hd, pos,
                               cfg_.rope_theta, cfg_.rope_norm);

        kv_.store(kv_slot, pos, k_, v_);
        attention(kv_slot, pos, L.attn_sinks);
        if (L.attn_sub_norm)
            kern::rmsnorm(attn_, attn_, L.attn_sub_norm, q_dim_, cfg_.rms_eps);
        gemv(L.wo.t, L.wo.p, attn_, proj_, cfg_.n_embd, q_dim_);
        if (L.bo) kern::vec_add(proj_, L.bo, cfg_.n_embd);  // gpt-oss attn_output bias
        residual_add(proj_, cfg_.n_embd);

        kern::rmsnorm(xb_, x_, L.ffn_norm, cfg_.n_embd, cfg_.rms_eps);
        return moe(l, xb_);
    };

    const u32 span = loop_end_ - loop_begin_;
    for (u32 l = 0; l < loop_begin_; ++l) {
        if (!run_layer(l, l)) return false;
    }
    for (u32 r = 0; r < loops_; ++r) {
        for (u32 i = 0; i < span; ++i) {
            if (!run_layer(loop_begin_ + i, loop_begin_ + i * loops_ + r)) return false;
        }
    }
    for (u32 l = loop_end_; l < cfg_.n_layer; ++l) {
        if (!run_layer(l, loop_begin_ + span * loops_ + (l - loop_end_))) return false;
    }

    kern::rmsnorm(xb_, x_, out_norm_, cfg_.n_embd, cfg_.rms_eps);
    if (want_logits_) gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, cfg_.n_embd);
        logit_scale_apply();
    ++stats_.tokens;
    ++pos_;
    return true;
}

bool Engine::eval(u32 token, u32 pos) {
    if (!ready_) return false;
    if (pos != pos_) {
        // Positions must be fed monotonically; accept explicit pos only if it
        // matches the internal cursor (prevents silent KV corruption).
        return false;
    }
    const f64 t0 = now_s();
    decoding_ = true;
    const bool ok = forward(token, pos);
    const f64 elapsed = now_s() - t0;
    stats_.decode_s += elapsed;
    if (trace_on()) trace_stage(false).wall_s += elapsed;
    return ok;
}

bool Engine::prefill(const u32* ids, u32 n, char* err, u64 err_len) {
    if (!ready_) {
        if (err && err_len) std::snprintf(err, err_len, "engine: not loaded");
        return false;
    }
    if (!ids || n == 0) {
        if (err && err_len) std::snprintf(err, err_len, "engine: empty prompt");
        return false;
    }
    if (pos_ + n > n_ctx_) {
        if (err && err_len) {
            std::snprintf(err, err_len, "engine: prompt (%u) exceeds context (%u at pos %u)", n,
                          n_ctx_, pos_);
        }
        return false;
    }
    const f64 t0 = now_s();
    prefilling_ = true;
    auto finish = [&]() {
        prefilling_ = false;
        want_logits_ = true;  // generation reads logits again
        // Settle the prompt's experts into the ring once (the "10 second" step):
        // decode then round-robins resident experts and only the cold tail hits disk.
        if (opts_.warm) warm_experts();
        const f64 elapsed = now_s() - t0;
        stats_.prefill_s += elapsed;
        g_prof.pre_wall += elapsed;
        if (trace_on()) trace_stage(true).wall_s += elapsed;
        telemetry().event("prefill", "tokens", static_cast<f64>(n));
        return true;
    };
    // Layer-major prefill, the default after gate 3 (MOKSHA_PREFILL_LAYER=0 keeps
    // the chunked path). It declines what it cannot reproduce exactly and the
    // chunked path below then runs, so it can only change the traffic, never the
    // logits.
    {
        const char* lp = std::getenv("MOKSHA_PREFILL_LAYER");
        if (!lp || *lp == 0 || std::strcmp(lp, "0") != 0) {
            const char* why = nullptr;
            if (prefill_layered_eligible(n, &why)) {
                if (!prefill_layered(ids, n, err, err_len)) {
                    prefilling_ = false;
                    return false;
                }
                return finish();
            }
            std::fprintf(stderr, "moksha: layered prefill declined: %s; using chunked prefill\n",
                         why);
        }
    }
    // Batched prefill: process the prompt in chunks of prefill_batch_max_. Each
    // chunk runs forward_batch() (batched QKV/wo GEMM + batched attention + dense
    // FFN). Only the final chunk needs logits. If the arch has no batch path,
    // forward_batch() returns false and we fall back to the per-token loop.
    u32 done = 0;
    bool batched = true;
    while (done < n) {
        const u32 nt = std::min<u32>(prefill_batch_max_, n - done);
        want_logits_ = (done + nt == n);
        if (!forward_batch(ids + done, nt, pos_)) { batched = false; break; }
        done += nt;
    }
    if (!batched) {
        // Fallback: per-token (also covers archs without a batch path).
        want_logits_ = true;
        for (u32 i = 0; i < n; ++i) {
            want_logits_ = (i + 1 == n);
            if (!forward(ids[i], pos_)) {
                if (err && err_len) std::snprintf(err, err_len, "engine: eval failed");
                return false;
            }
        }
    }
    return finish();
}

// Layer-dump probe: statistics of one activation node, so a layer can be
// compared against llama.cpp's llama-eval-callback. Layer kNoLayer is the final
// norm and the head, which sit outside any block. Read-only: it cannot change a
// result, and it is off unless MOKSHA_LAYER_DUMP names a file.
void Engine::dump_node(u32 pos, u32 layer, const char* node, const f32* v, u32 n) const {
    if (dump_path_.empty() || !v || n == 0) return;
    const bool final = layer == 0xFFFFFFFFu;
    if (pos >= dump_pos_ || (!final && layer >= dump_layers_)) return;
    f64 mean = 0.0, sq = 0.0;
    f32 lo = v[0], hi = v[0];
    for (u32 i = 0; i < n; ++i) {
        const f64 x = v[i];
        mean += x;
        sq += x * x;
        if (v[i] < lo) lo = v[i];
        if (v[i] > hi) hi = v[i];
    }
    mean /= n;
    sq /= n;
    const f64 sd = std::sqrt(std::max<f64>(0.0, sq - mean * mean));
    std::FILE* f = std::fopen(dump_path_.c_str(), "a");
    if (!f) return;
    // The first and last three values are there to catch a wrong element order,
    // which a sum cannot see: a permuted vector has the same sum.
    const u32 e = n > 3 ? n - 3 : 0;
    std::fprintf(f,
                 "pos %u L %d %-9s n %u mean %.6f std %.6f min %.6f max %.6f | %+.6f %+.6f "
                 "%+.6f ... %+.6f %+.6f %+.6f\n",
                 pos, final ? -1 : static_cast<int>(layer), node, n, mean, sd, static_cast<f64>(lo),
                 static_cast<f64>(hi), static_cast<f64>(v[0]), static_cast<f64>(v[1]),
                 static_cast<f64>(v[2]), static_cast<f64>(v[e]), static_cast<f64>(v[e + 1]),
                 static_cast<f64>(v[e + 2]));
    std::fclose(f);
}

// Expert-residence diagnostics (see engine.h). Both are cache-only: they change
// which slots hold what, never what a forward pass computes.
void Engine::apply_expert_pins() {
    // A CLI spec wins; the environment is the fallback so MOKSHA_EXPERT_PIN
    // keeps working for scripts that already use it.
    const std::string spec =
        !expert_pin_spec_.empty()
            ? expert_pin_spec_
            : std::string(std::getenv("MOKSHA_EXPERT_PIN") ? std::getenv("MOKSHA_EXPERT_PIN") : "");
    if (spec.empty() || cfg_.n_expert == 0) return;
    if (!store_.paged() || store_.zero_copy() || store_.slot_count() == 0) {
        std::fprintf(stderr,
                     "pins: no slot ring in this mode (resident load), nothing pinned -- add "
                     "--paged or --ram-gb N\n");
        return;
    }
    std::string path(spec);
    u32 want = 8;
    const size_t colon = path.rfind(':');
    if (colon != std::string::npos) {
        want = static_cast<u32>(std::atoi(path.c_str() + colon + 1));
        path.resize(colon);
    }
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) {
        std::fprintf(stderr, "pins: cannot read %s\n", path.c_str());
        return;
    }
    const u32 ne = cfg_.n_expert;
    std::vector<u32> counts(static_cast<u64>(cfg_.n_layer) * ne, 0);
    char line[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        unsigned l = 0, e = 0;
        unsigned long long c = 0;
        if (std::sscanf(line, "%u %u %llu", &l, &e, &c) == 3 && l < cfg_.n_layer && e < ne)
            counts[static_cast<u64>(l) * ne + e] = static_cast<u32>(c);
    }
    std::fclose(f);
    // A looped model runs its span more than once, so the experts a span layer
    // chose on the first pass are the best guess for its later passes: pin the
    // span only and leave the single-pass layers to turn the ring over.
    const bool looped = loops_ > 1 && loop_end_ > loop_begin_;
    const u32 first = looped ? loop_begin_ : 0u;
    const u32 last = looped ? std::min(loop_end_, cfg_.n_layer) : cfg_.n_layer;
    // Never take more than 85% of the ring: the rest must turn over, or every
    // allocation is a protected eviction and the keep list buys nothing.
    const u64 room = static_cast<u64>(store_.slot_count()) * 85 / 100;
    const u32 per_layer = static_cast<u32>(
        std::max<u64>(1, std::min<u64>(want, room / std::max<u32>(1, last - first))));
    u32 pinned = 0;
    std::vector<u32> ids;
    std::vector<std::pair<u32, u32>> order;
    for (u32 l = first; l < last; ++l) {
        const u32* row = counts.data() + static_cast<u64>(l) * ne;
        order.clear();
        for (u32 e = 0; e < ne; ++e)
            if (row[e]) order.emplace_back(row[e], e);
        if (order.empty()) continue;
        const size_t take = std::min<size_t>(per_layer, order.size());
        std::partial_sort(order.begin(), order.begin() + take, order.end(),
                          [](const std::pair<u32, u32>& a, const std::pair<u32, u32>& b) {
                              return a.first > b.first;
                          });
        ids.clear();
        for (size_t i = 0; i < take; ++i) ids.push_back(order[i].second);
        store_.prefetch(l, ids.data(), static_cast<u32>(ids.size()), &pool_);
        for (u32 e : ids) {
            store_.set_keep(l, e, true);
            ++pinned;
        }
    }
    std::fprintf(stderr,
                 "pins: %u experts kept resident (%u per layer, layers %u..%u%s) in a %u-slot ring\n",
                 pinned, per_layer, first, last - 1, looped ? ", looped span" : "",
                 store_.slot_count());
}

void Engine::dump_expert_counts() const {
    const std::string path_s =
        !expert_count_path_.empty()
            ? expert_count_path_
            : std::string(std::getenv("MOKSHA_EXPERT_COUNT") ? std::getenv("MOKSHA_EXPERT_COUNT")
                                                              : "");
    const char* path = path_s.c_str();
    if (path_s.empty() || expert_hits_.empty() || cfg_.n_expert == 0) return;
    std::FILE* f = std::fopen(path, "w");
    if (!f) {
        std::fprintf(stderr, "counts: cannot write %s\n", path);
        return;
    }
    std::fprintf(f, "# layer expert selections\n");
    u64 total = 0;
    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        for (u32 e = 0; e < cfg_.n_expert; ++e) {
            const u32 c = expert_hits_[static_cast<u64>(l) * cfg_.n_expert + e];
            if (!c) continue;
            std::fprintf(f, "%u %u %u\n", l, e, c);
            total += c;
        }
    }
    std::fclose(f);
    std::fprintf(stderr, "counts: %llu selections -> %s\n", static_cast<unsigned long long>(total),
                 path);
}

// Post-prefill expert warm-up. Loads every expert the prompt selected into free
// slots (parallel, via the store's prefetch), so the hot set is resident before
// the first decode token. Cache-only: it changes slot population, never results.
void Engine::warm_experts() {
    if (!warm_map_ || !store_.paged() || store_.zero_copy()) return;
    const f64 t0 = now_s();
    u32* list = arena_.alloc_array<u32>(cfg_.n_expert);
    if (!list) return;
    for (u32 l = 0; l < cfg_.n_layer; ++l) {
        const u8* wm = warm_map_ + static_cast<u64>(l) * cfg_.n_expert;
        u32 n = 0;
        for (u32 e = 0; e < cfg_.n_expert; ++e)
            if (wm[e]) list[n++] = e;
        if (n) store_.prefetch(l, list, n, &pool_);
    }
    warm_s_ = now_s() - t0;
    const f64 gib = 1024.0 * 1024.0 * 1024.0;
    std::fprintf(stderr,
                 "[warm] experts=%u (%.2f GiB) settle=%.2fs | resident=%.2f GiB slots=%u\n",
                 warm_count_, static_cast<f64>(warm_count_) * store_.slot_bytes() / gib, warm_s_,
                 static_cast<f64>(store_.resident_bytes()) / gib, store_.slot_count());
}

void Engine::reset() {
    pos_ = 0;
    pred_n_ = 0;
    kv_.reset();
    logical_.reset();
    // The hybrid recurrent state is part of where the sequence is, not of the
    // weights: the convolution window and the delta-rule matrices carry the last
    // pass's tokens. A fresh engine starts them at zero, so reset() must put them
    // back to zero too, or the next turn in the same process starts from the
    // previous turn's state and the first prefill is the only honest one.
    if (conv_state_ && conv_state_bytes_) std::memset(conv_state_, 0, conv_state_bytes_);
    if (ssm_state_ && ssm_state_bytes_) std::memset(ssm_state_, 0, ssm_state_bytes_);
    if (nm_state_ && nm_state_bytes_) std::memset(nm_state_, 0, nm_state_bytes_);
    if (nm_conv_state_ && nm_conv_state_bytes_)
        std::memset(nm_conv_state_, 0, nm_conv_state_bytes_);
    // inkling2_loop keeps the last taps-1 rows of four short convolutions per
    // application in ink_hist_. That is the same kind of state as the window
    // above: a fresh engine starts it at zero, so a turn after reset() must too.
    // tests/test_cli_turns found this one: turn two kept turn one's rows and
    // answered from them (same prompt, different logits).
    if (ink_hist_ && ink_hist_bytes_) std::memset(ink_hist_, 0, ink_hist_bytes_);
    // The drafter's context rows are keyed to the KV positions it fed, so they
    // have to go with the cache or its proposals would sit at stale positions.
    drafter_.clear_context();
    if (warm_map_) {
        std::memset(warm_map_, 0, static_cast<u64>(cfg_.n_layer) * cfg_.n_expert);
        warm_count_ = 0;
        warm_s_ = 0;
    }
}

u32 Engine::last_routes(u32 layer, const u32** routes) const {
    if (!route_lists_ || layer >= cfg_.n_layer) {
        if (routes) *routes = nullptr;
        return 0;
    }
    if (routes) *routes = route_lists_[layer];
    return route_counts_ ? route_counts_[layer] : 0;
}

u32 Engine::n_route(u32 layer) const { return last_routes(layer, nullptr); }

}  // namespace moksha
