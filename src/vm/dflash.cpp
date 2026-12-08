// MOKSHA — DSpark / DFlash block drafter: load, context fill, block forward,
// Markov head. The layout is documented in dflash.h; the reference is
// llama.cpp's src/models/dflash.cpp and src/models/dspark.cpp.
#include "vm/dflash.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "core/threadpool.h"
#include "kernels/kernels.h"

namespace moksha {
namespace {

// Attention is dispatched one task per (block row, head): each task writes only
// its own slice of att_ and reads the layer's context rows read-only.
struct AttnJob {
    Dflash* self;
    u32 l, pos0, total, n_head, stride;
    f32* scores;
};

// A row-split GEMV: rows are contiguous, so each task streams its own slice of
// the weight matrix and writes its own slice of `y`.
struct GemvRowsJob {
    const void* w = nullptr;
    TensorType t = TensorType::Unknown;
    const f32* x = nullptr;
    f32* y = nullptr;
    u32 rows = 0, cols = 0, chunk = 0;
};

void gemv_rows_task(void* raw, u32 idx, u32) {
    const GemvRowsJob* j = static_cast<const GemvRowsJob*>(raw);
    const u32 r0 = idx * j->chunk;
    if (r0 >= j->rows) return;
    const u32 rn = std::min(j->chunk, j->rows - r0);
    kern::matvec(j->t,
                 static_cast<const u8*>(j->w) + static_cast<u64>(r0) * type_row_bytes(j->t, j->cols),
                 j->x, j->y + r0, rn, j->cols);
}

template <class ClockPoint>
f64 secs(ClockPoint a, ClockPoint b) {
    return std::chrono::duration<f64>(b - a).count();
}

u32 kv_u32(const GgufKv* kv) {
    if (!kv) return 0;
    switch (kv->value.type) {
        case GGUF_INT8:
        case GGUF_INT16:
        case GGUF_INT32:
        case GGUF_INT64: return static_cast<u32>(kv->value.i);
        default: return static_cast<u32>(kv->value.u);
    }
}

f32 kv_f32(const GgufKv* kv, f32 def) {
    if (!kv) return def;
    if (kv->value.type == GGUF_FLOAT32 || kv->value.type == GGUF_FLOAT64)
        return static_cast<f32>(kv->value.f);
    return static_cast<f32>(kv_u32(kv));
}

// Element i of an integer/BOOL metadata array (0 when absent or short).
u32 kv_arr_u32(const GgufKv* kv, u32 i) {
    if (!kv || !kv->value.arr_data || i >= kv->value.arr_count) return 0;
    switch (kv->value.arr_type) {
        case GGUF_BOOL:
        case GGUF_UINT8: return static_cast<const u8*>(kv->value.arr_data)[i];
        case GGUF_UINT32: return static_cast<const u32*>(kv->value.arr_data)[i];
        case GGUF_INT32: return static_cast<u32>(static_cast<const i32*>(kv->value.arr_data)[i]);
        default: return 0;
    }
}

}  // namespace

bool Dflash::bind(W& w, const char* name, u32 cols, u32 rows, char* err, u64 err_len) {
    const GgufTensor* t = file_.tensor(name);
    if (!t) {
        if (err && err_len) std::snprintf(err, err_len, "dflash: missing tensor %s", name);
        return false;
    }
    if ((cols && t->ne[0] != cols) || (rows && t->ne[1] != rows)) {
        if (err && err_len)
            std::snprintf(err, err_len, "dflash: %s is %llux%llu, expected %ux%u", name,
                          static_cast<unsigned long long>(t->ne[0]),
                          static_cast<unsigned long long>(t->ne[1]), cols, rows);
        return false;
    }
    w.p = t->data;
    w.t = t->type;
    w.cols = cols ? cols : static_cast<u32>(t->ne[0]);
    w.rows = rows ? rows : static_cast<u32>(t->ne[1]);
    return true;
}

bool Dflash::bind_vec(W& w, const char* name, u32 n, char* err, u64 err_len) {
    if (!bind(w, name, n, 1, err, err_len)) return false;
    if (w.t != TensorType::F32) {
        if (err && err_len) std::snprintf(err, err_len, "dflash: %s must be F32", name);
        return false;
    }
    w.rows = 1;
    return true;
}

bool Dflash::load(const char* path, char* err, u64 err_len) {
    reset();
    if (!meta_.init(64ull << 20)) {
        if (err && err_len) std::snprintf(err, err_len, "dflash: cannot reserve metadata arena");
        return false;
    }
    if (!file_.open(path, meta_, err, err_len)) return false;

    GgufString arch{};
    file_.get_str("general.architecture", &arch);
    if (arch.view() != "dflash") {
        if (err && err_len)
            std::snprintf(err, err_len, "dflash: architecture is '%.*s'", static_cast<int>(arch.len),
                          arch.data ? arch.data : "");
        return false;
    }

    p_ = Params{};
    p_.n_layer = kv_u32(file_.kv("dflash.block_count"));
    p_.n_embd = kv_u32(file_.kv("dflash.embedding_length"));
    p_.n_ff = kv_u32(file_.kv("dflash.feed_forward_length"));
    p_.n_head = kv_u32(file_.kv("dflash.attention.head_count"));
    p_.n_head_kv = kv_u32(file_.kv("dflash.attention.head_count_kv"));
    p_.head_dim = kv_u32(file_.kv("dflash.attention.key_length"));
    p_.n_swa = kv_u32(file_.kv("dflash.attention.sliding_window"));
    p_.block_size = kv_u32(file_.kv("dflash.block_size"));
    p_.n_vocab = kv_u32(file_.kv("dflash.vocab_size"));
    p_.rope_base = kv_f32(file_.kv("dflash.rope.freq_base"), 10000.0f);
    p_.eps = kv_f32(file_.kv("dflash.attention.layer_norm_rms_epsilon"), 1e-6f);
    p_.softcap = kv_f32(file_.kv("dflash.final_logit_softcapping"), 0.0f);
    p_.from_anchor = kv_u32(file_.kv("dflash.sample_from_anchor")) != 0;

    const u32 n_rot = kv_u32(file_.kv("dflash.rope.dimension_count"));
    if (p_.n_layer == 0 || p_.n_layer > kMaxLayers || p_.n_embd == 0 || p_.n_head == 0 ||
        p_.n_head_kv == 0 || p_.head_dim == 0 || p_.block_size < 2 || p_.block_size > 32 ||
        (n_rot != 0 && n_rot != p_.head_dim)) {
        if (err && err_len) std::snprintf(err, err_len, "dflash: implausible block drafter geometry");
        return false;
    }

    // Target taps, and the per-layer sliding-window pattern.
    const GgufKv* taps = file_.kv("dflash.target_layers");
    if (!taps || taps->value.type != GGUF_ARRAY || taps->value.arr_count == 0 ||
        taps->value.arr_count > kMaxTaps) {
        if (err && err_len) std::snprintf(err, err_len, "dflash: missing dflash.target_layers");
        return false;
    }
    p_.n_taps = static_cast<u32>(taps->value.arr_count);
    for (u32 i = 0; i < p_.n_taps; ++i) p_.tap[i] = kv_arr_u32(taps, i);
    const GgufKv* pat = file_.kv("dflash.attention.sliding_window_pattern");
    if (pat && pat->value.type != GGUF_ARRAY) {
        const bool all = kv_u32(pat) != 0 || pat->value.b;
        for (u32 i = 0; i < p_.n_layer; ++i) p_.sliding[i] = all;
    } else {
        for (u32 i = 0; pat && i < p_.n_layer; ++i) p_.sliding[i] = kv_arr_u32(pat, i) != 0;
    }

    const u32 n = p_.n_embd, qdim = p_.n_head * p_.head_dim;
    const u32 kvw = p_.n_head_kv * p_.head_dim;
    char nm[96];
    for (u32 l = 0; l < p_.n_layer; ++l) {
        LayerW& L = l_[l];
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", l);
        if (!bind_vec(L.attn_norm, nm, n, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_norm.weight", l);
        if (!bind_vec(L.ffn_norm, nm, n, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", l);
        if (!bind(L.wq, nm, n, qdim, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", l);
        if (!bind(L.wk, nm, n, kvw, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", l);
        if (!bind(L.wv, nm, n, kvw, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", l);
        if (!bind(L.wo, nm, qdim, n, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate.weight", l);
        if (!bind(L.gate, nm, n, p_.n_ff, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_up.weight", l);
        if (!bind(L.up, nm, n, p_.n_ff, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", l);
        if (!bind(L.down, nm, p_.n_ff, n, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", l);
        if (!bind_vec(L.q_norm, nm, p_.head_dim, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", l);
        if (!bind_vec(L.k_norm, nm, p_.head_dim, err, err_len)) return false;
        // Per-layer context K/V (this variant has no shared encoder fc).
        std::snprintf(nm, sizeof(nm), "blk.%u.ctx_mix.weight", l);
        if (!bind_vec(L.ctx_mix, nm, p_.n_taps, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.ctx_norm.weight", l);
        if (!bind_vec(L.ctx_norm, nm, n, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_k_ctx.weight", l);
        if (!bind(L.wk_ctx, nm, n, kvw, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_v_ctx.weight", l);
        if (!bind(L.wv_ctx, nm, n, kvw, err, err_len)) return false;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_k_ctx_norm.weight", l);
        if (!bind_vec(L.k_ctx_norm, nm, p_.head_dim, err, err_len)) return false;
    }

    if (!bind(mask_embd_, "mask_embd.weight", n, p_.block_size - 1, err, err_len)) return false;
    if (!bind_vec(out_norm_, "output_norm.weight", n, err, err_len)) return false;
    // Optional: the anchor row is rms_norm-ed with the target's embedding norm.
    if (file_.tensor("token_embd_norm.weight") &&
        !bind_vec(tok_norm_, "token_embd_norm.weight", n, err, err_len))
        return false;

    // Markov head (DSpark): the rank comes from markov_w1, whose rows are the
    // vocabulary the bias is added to.
    if (!file_.tensor("markov_w1.weight")) {
        if (err && err_len) std::snprintf(err, err_len, "dflash: missing markov_w1.weight");
        return false;
    }
    if (!bind(markov_w1_, "markov_w1.weight", 0, 0, err, err_len)) return false;
    const u32 rank = markov_w1_.cols;
    if (!bind(markov_w2_, "markov_w2.weight", rank, 0, err, err_len)) return false;
    if (!bind_vec(markov_w2_bias_, "markov_w2.bias", markov_w2_.rows, err, err_len)) return false;
    if (!bind_vec(ctx_mix_all_, "markov_ctx_mix.weight", p_.n_taps, err, err_len)) return false;
    if (!bind_vec(ctx_norm_all_, "markov_ctx_norm.weight", n, err, err_len)) return false;
    if (!bind(joint_proj_, "joint_proj.weight", 2 * rank + 2 * n, 3 * rank, err, err_len))
        return false;
    if (!bind_vec(joint_bias_, "joint_proj.bias", 3 * rank, err, err_len)) return false;
    p_.n_vocab = markov_w1_.rows;

    ready_ = true;
    return true;
}

void Dflash::reset() {
    ready_ = false;
    file_.close();
    meta_.release();
    for (u32 l = 0; l < kMaxLayers; ++l) {
        ctx_k_[l].clear();
        ctx_v_[l].clear();
    }
    x_.clear();
    mix_.clear();
    hn_.clear();
    hb_.clear();
    q_.clear();
    k_.clear();
    v_.clear();
    att_.clear();
    o_.clear();
    gate_.clear();
    up_.clear();
    base_.clear();
    markov_state_.clear();
    markov_prev_.clear();
    joint_in_.clear();
    joint_out_.clear();
    bias_v_.clear();
    mw2_q8_.clear();
    mw2_q8_ready_ = false;
    pack_s_ = 0.0;
    inv_freq_.clear();
    rope_c_.clear();
    rope_s_.clear();
    attn_scores_.clear();
    attn_stride_ = 0;
    f_ctx_.clear();
    cap_ctx_ = 0;
    n_ctx_rows_ = 0;
    p_ = Params{};
    src_ = Source{};
    prof_ = Prof{};
    last_s_ = 0.0;
}

void Dflash::shape_taps(u32 total_apps) {
    for (u32 t = 0; t < p_.n_taps; ++t) p_.tap_final[t] = p_.tap[t] >= total_apps;
}

bool Dflash::reserve(u32 max_ctx, char* err, u64 err_len) {
    if (!ready_) return false;
    const u32 n = p_.n_embd, rows = p_.block_size;
    const u32 qdim = p_.n_head * p_.head_dim, kvw = p_.n_head_kv * p_.head_dim;
    cap_ctx_ = max_ctx ? max_ctx : 1;
    for (u32 l = 0; l < p_.n_layer; ++l) {
        ctx_k_[l].assign(static_cast<u64>(cap_ctx_) * kvw, 0.0f);
        ctx_v_[l].assign(static_cast<u64>(cap_ctx_) * kvw, 0.0f);
    }
    x_.assign(static_cast<u64>(rows) * n, 0.0f);
    hn_.assign(static_cast<u64>(rows) * n, 0.0f);
    hb_.assign(static_cast<u64>(rows) * n, 0.0f);
    mix_.assign(n, 0.0f);
    q_.assign(static_cast<u64>(rows) * qdim, 0.0f);
    k_.assign(static_cast<u64>(rows) * kvw, 0.0f);
    v_.assign(static_cast<u64>(rows) * kvw, 0.0f);
    att_.assign(static_cast<u64>(rows) * qdim, 0.0f);
    o_.assign(static_cast<u64>(rows) * n, 0.0f);
    gate_.assign(static_cast<u64>(rows) * p_.n_ff, 0.0f);
    up_.assign(static_cast<u64>(rows) * p_.n_ff, 0.0f);
    base_.assign(static_cast<u64>(rows) * p_.n_vocab, 0.0f);
    const u32 rank = markov_w1_.cols;
    markov_state_.assign(rank, 0.0f);
    markov_prev_.assign(rank, 0.0f);
    joint_in_.assign(static_cast<u64>(2) * rank + 2ull * n, 0.0f);
    joint_out_.assign(static_cast<u64>(3) * rank, 0.0f);
    bias_v_.assign(p_.n_vocab, 0.0f);
    f_ctx_.assign(n, 0.0f);
    pack_markov_w2();
    // One cos/sin table serves every head, and a query can see the whole cache
    // plus its own block.
    const u32 half = p_.head_dim / 2;
    inv_freq_.assign(half, 0.0f);
    for (u32 i = 0; i < half; ++i)
        inv_freq_[i] = std::pow(p_.rope_base, -2.0f * static_cast<f32>(i) / static_cast<f32>(p_.head_dim));
    rope_c_.assign(half, 0.0f);
    rope_s_.assign(half, 0.0f);
    // One score buffer per (row, head) task, each as long as a full window.
    attn_stride_ = cap_ctx_ + rows;
    attn_scores_.assign(static_cast<u64>(rows) * p_.n_head * attn_stride_, 0.0f);
    if (base_.size() != static_cast<u64>(rows) * p_.n_vocab) {
        if (err && err_len) std::snprintf(err, err_len, "dflash: out of memory for the block");
        return false;
    }
    n_ctx_rows_ = 0;
    return true;
}

void Dflash::mv(const W& w, const f32* x, f32* y) const {
    kern::matvec(w.t, w.p, x, y, w.rows, w.cols);
}

void Dflash::mm(const W& w, const f32* x, f32* y, u32 nt) const {
    const auto t0 = std::chrono::steady_clock::now();
    if (src_.gemm && nt > 1) {
        src_.gemm(src_.gemm_ctx, w.t, w.p, x, y, w.rows, w.cols, nt);
    } else {
        for (u32 i = 0; i < nt; ++i)
            mv(w, x + static_cast<u64>(i) * w.cols, y + static_cast<u64>(i) * w.rows);
    }
    prof_.proj_s += secs(t0, std::chrono::steady_clock::now());
    prof_.proj_bytes += static_cast<u64>(w.rows) * type_row_bytes(w.t, w.cols);
}

// Row-split GEMV over the target's pool. Each output row is produced by exactly
// one task in the serial order, so the result is bit-identical either way; only
// the dispatch exists to use more than one core.
void Dflash::mv_rows(const W& w, const f32* x, f32* y) const {
    const u32 threads = src_.pool ? src_.pool->size() : 1;
    const u64 work = static_cast<u64>(w.rows) * w.cols;
    if (threads <= 1 || work < (1ull << 17)) {
        mv(w, x, y);
        return;
    }
    const u32 want = std::min<u32>(threads * 4, std::max<u32>(1, static_cast<u32>(work >> 15)));
    GemvRowsJob job;
    job.w = w.p;
    job.t = w.t;
    job.x = x;
    job.y = y;
    job.rows = w.rows;
    job.cols = w.cols;
    job.chunk = std::max<u32>(1, (w.rows + want - 1) / want);
    run_tasks(gemv_rows_task, &job, (w.rows + job.chunk - 1) / job.chunk);
}

// One block row and one head over the visible window. Everything written here
// is private to this (row, head): no reduction, so scheduling cannot change it.
void Dflash::attn_head(u32 l, u32 r, u32 h, u32 pos0, u32 total, f32* scores) {
    const u32 hd = p_.head_dim, nkv = p_.n_head_kv;
    const u32 qdim = p_.n_head * hd, kvw = nkv * hd;
    const u32 qpos = pos0 + r;
    u32 j0 = 0, j1 = total;
    if (p_.sliding[l] && p_.n_swa) {
        j0 = qpos + 1 > p_.n_swa ? qpos + 1 - p_.n_swa : 0;
        j1 = std::min(total, qpos + p_.n_swa);
    }
    const u32 nj = j1 - j0;
    const u32 kvh = h * nkv / p_.n_head;
    const f32 scale = 1.0f / std::sqrt(static_cast<f32>(hd));
    const f32* qh = q_.data() + static_cast<u64>(r) * qdim + static_cast<u64>(h) * hd;
    const f32* ck = ctx_k_[l].data();
    const f32* cv = ctx_v_[l].data();
    for (u32 j = 0; j < nj; ++j) {
        const u32 kk = j0 + j;
        const f32* kj = kk < pos0
                            ? ck + static_cast<u64>(kk) * kvw + static_cast<u64>(kvh) * hd
                            : k_.data() + static_cast<u64>(kk - pos0) * kvw +
                                  static_cast<u64>(kvh) * hd;
        scores[j] = kern::dot_f32(qh, kj, hd) * scale;
    }
    kern::softmax_inplace(scores, nj);
    f32* dst = att_.data() + static_cast<u64>(r) * qdim + static_cast<u64>(h) * hd;
    std::memset(dst, 0, static_cast<u64>(hd) * sizeof(f32));
    for (u32 j = 0; j < nj; ++j) {
        const f32 wgt = scores[j];
        if (wgt == 0.0f) continue;
        const u32 kk = j0 + j;
        const f32* vj = kk < pos0
                            ? cv + static_cast<u64>(kk) * kvw + static_cast<u64>(kvh) * hd
                            : v_.data() + static_cast<u64>(kk - pos0) * kvw +
                                  static_cast<u64>(kvh) * hd;
        for (u32 d = 0; d < hd; ++d) dst[d] += wgt * vj[d];
    }
}

void Dflash::attn_task(void* raw, u32 idx, u32) {
    const AttnJob* j = static_cast<const AttnJob*>(raw);
    j->self->attn_head(j->l, idx / j->n_head, idx % j->n_head, j->pos0, j->total,
                       j->scores + static_cast<u64>(idx) * j->stride);
}

// Rotate-half (ggml NEOX order): pairs (i, i + head_dim/2). Measured far better
// than interleaved on this drafter (36% vs 25% of drafted tokens accepted).
void Dflash::rope(f32* v, u32 heads, u32 pos) const {
    const u32 hd = p_.head_dim, half = hd / 2;
    for (u32 i = 0; i < half; ++i) {
        const f32 ang = static_cast<f32>(pos) * inv_freq_[i];
        rope_c_[i] = std::cos(ang);
        rope_s_[i] = std::sin(ang);
    }
    for (u32 h = 0; h < heads; ++h) {
        f32* x = v + static_cast<u64>(h) * hd;
        for (u32 i = 0; i < half; ++i) {
            const f32 a = x[i], b = x[i + half];
            x[i] = a * rope_c_[i] - b * rope_s_[i];
            x[i + half] = a * rope_s_[i] + b * rope_c_[i];
        }
    }
}

void Dflash::head_norm(f32* v, u32 heads, const f32* wgt) const {
    const u32 hd = p_.head_dim;
    for (u32 h = 0; h < heads; ++h) kern::rmsnorm(v + static_cast<u64>(h) * hd, v + static_cast<u64>(h) * hd, wgt, hd, p_.eps);
}

void Dflash::push(const f32* taps) {
    if (!ready_ || n_ctx_rows_ >= cap_ctx_ || !taps) return;
    const u32 n = p_.n_embd, kvw = p_.n_head_kv * p_.head_dim;
    const u32 row = n_ctx_rows_;
    for (u32 l = 0; l < p_.n_layer; ++l) {
        const LayerW& L = l_[l];
        const f32* w = static_cast<const f32*>(L.ctx_mix.p);
        for (u32 e = 0; e < n; ++e) {
            f32 acc = 0.0f;
            for (u32 t = 0; t < p_.n_taps; ++t) acc += w[t] * taps[static_cast<u64>(t) * n + e];
            mix_[e] = acc;
        }
        kern::rmsnorm(mix_.data(), mix_.data(), static_cast<const f32*>(L.ctx_norm.p), n, p_.eps);
        mv(L.wk_ctx, mix_.data(), k_.data());
        mv(L.wv_ctx, mix_.data(), v_.data());
        head_norm(k_.data(), p_.n_head_kv, static_cast<const f32*>(L.k_ctx_norm.p));
        rope(k_.data(), p_.n_head_kv, row);
        std::memcpy(ctx_k_[l].data() + static_cast<u64>(row) * kvw, k_.data(),
                    static_cast<u64>(kvw) * sizeof(f32));
        std::memcpy(ctx_v_[l].data() + static_cast<u64>(row) * kvw, v_.data(),
                    static_cast<u64>(kvw) * sizeof(f32));
    }
    // The Markov head reads the same mix of the last committed token.
    const f32* w = static_cast<const f32*>(ctx_mix_all_.p);
    for (u32 e = 0; e < n; ++e) {
        f32 acc = 0.0f;
        for (u32 t = 0; t < p_.n_taps; ++t) acc += w[t] * taps[static_cast<u64>(t) * n + e];
        f_ctx_[e] = acc;
    }
    kern::rmsnorm(f_ctx_.data(), f_ctx_.data(), static_cast<const f32*>(ctx_norm_all_.p), n, p_.eps);
    ++n_ctx_rows_;
}

// markov_w2 is the drafter's only large weight (256 x 200058) and the Markov
// chain reads all of it once per slot, seven times per block, through
// kern::matvec. Re-packing it into Q8_0 in RAM — dequantize a row, quantize it
// back, exactly like `--bake` — halves the bytes and runs the same int-dot GEMV
// the target's own Q8_0 tensors use. The GGUF is never touched and nothing runs
// in f32; the stored weights stay quantized, just in a cheaper layout.
void Dflash::pack_markov_w2() {
    mw2_q8_.clear();
    mw2_q8_ready_ = false;
    pack_s_ = 0.0;
    const u32 rank = markov_w2_.cols, nv = markov_w2_.rows;
    if (!markov_w2_.p || nv == 0 || rank == 0 || rank % QK != 0) return;
    if (markov_w2_.t == TensorType::Q8_0) return;  // already in the target layout
    const auto t0 = std::chrono::steady_clock::now();
    const u64 srb = type_row_bytes(markov_w2_.t, rank);
    const u64 drb = type_row_bytes(TensorType::Q8_0, rank);
    std::vector<f32> row(rank, 0.0f);
    try {
        mw2_q8_.assign(static_cast<size_t>(nv * drb), 0);
    } catch (...) {
        return;  // no room: keep streaming the source, the draft is unchanged
    }
    u8* dst = mw2_q8_.data();
    for (u32 r = 0; r < nv; ++r) {
        kern::dequant_row(markov_w2_.t, static_cast<const u8*>(markov_w2_.p) + r * srb, row.data(),
                          rank);
        kern::quantize_q8_0_row(row.data(), reinterpret_cast<block_q8_0*>(dst + r * drb), rank);
    }
    mw2_q8_ready_ = true;
    pack_s_ = secs(t0, std::chrono::steady_clock::now());
}

// Block rows: the anchor embedding (optionally embedding-normed) then the
// learned mask rows, slot k > 0 using mask row k - 1.
void Dflash::build_block(u32 anchor) {
    const u32 n = p_.n_embd, rows = p_.block_size;
    for (u32 r = 0; r < rows; ++r) {
        f32* xr = x_.data() + static_cast<u64>(r) * n;
        const bool anchor_row = r == 0;
        const void* src = anchor_row ? src_.embd : mask_embd_.p;
        const TensorType t = anchor_row ? src_.embd_type : mask_embd_.t;
        const u64 idx = anchor_row ? anchor : r - 1;
        kern::dequant_row(t, static_cast<const u8*>(src) + idx * type_row_bytes(t, n), xr, n);
        if (anchor_row && tok_norm_.p)
            kern::rmsnorm(xr, xr, static_cast<const f32*>(tok_norm_.p), n, p_.eps);
    }
}

void Dflash::run_layer(u32 l, u32 pos0) {
    const LayerW& L = l_[l];
    const u32 n = p_.n_embd, rows = p_.block_size;
    const u32 hd = p_.head_dim, nkv = p_.n_head_kv;
    const u32 qdim = p_.n_head * hd, kvw = nkv * hd;
    const u32 total = pos0 + rows;

    // Every projection is one pass over the weights for all block rows.
    for (u32 r = 0; r < rows; ++r)
        kern::rmsnorm(hb_.data() + static_cast<u64>(r) * n, x_.data() + static_cast<u64>(r) * n,
                      static_cast<const f32*>(L.attn_norm.p), n, p_.eps);
    mm(L.wq, hb_.data(), q_.data(), rows);
    mm(L.wk, hb_.data(), k_.data(), rows);
    mm(L.wv, hb_.data(), v_.data(), rows);
    for (u32 r = 0; r < rows; ++r) {
        head_norm(q_.data() + static_cast<u64>(r) * qdim, p_.n_head, static_cast<const f32*>(L.q_norm.p));
        rope(q_.data() + static_cast<u64>(r) * qdim, p_.n_head, pos0 + r);
        head_norm(k_.data() + static_cast<u64>(r) * kvw, nkv, static_cast<const f32*>(L.k_norm.p));
        rope(k_.data() + static_cast<u64>(r) * kvw, nkv, pos0 + r);
    }

    // Non-causal attention over [context, block]; sliding layers keep a
    // symmetric window around the query, so a block row sees up to block_size-1
    // positions more recent than the anchor. Upstream instead shares the
    // anchor's mask row across the block (`block_uniform`); measured past the
    // window both are equal within noise and this one is not worse, so the
    // fresher per-query window is kept (numbers in the README). One task per
    // (row, head): with a full window this is the block's largest cost.
    AttnJob aj;
    aj.self = this;
    aj.l = l;
    aj.pos0 = pos0;
    aj.total = total;
    aj.n_head = p_.n_head;
    aj.stride = attn_stride_;
    aj.scores = attn_scores_.data();
    const auto t_att = std::chrono::steady_clock::now();
    run_tasks(&Dflash::attn_task, &aj, rows * p_.n_head);
    prof_.attn_s += secs(t_att, std::chrono::steady_clock::now());
    mm(L.wo, att_.data(), o_.data(), rows);
    for (u64 i = 0; i < static_cast<u64>(rows) * n; ++i) x_[i] += o_[i];

    for (u32 r = 0; r < rows; ++r)
        kern::rmsnorm(hb_.data() + static_cast<u64>(r) * n, x_.data() + static_cast<u64>(r) * n,
                      static_cast<const f32*>(L.ffn_norm.p), n, p_.eps);
    mm(L.gate, hb_.data(), gate_.data(), rows);
    mm(L.up, hb_.data(), up_.data(), rows);
    for (u64 i = 0; i < static_cast<u64>(rows) * p_.n_ff; ++i) {
        const f32 g = gate_[i];
        gate_[i] = (g / (1.0f + std::exp(-g))) * up_[i];
    }
    mm(L.down, gate_.data(), o_.data(), rows);
    for (u64 i = 0; i < static_cast<u64>(rows) * n; ++i) x_[i] += o_[i];
}

// Final norm per row, then the target's LM head in one pass for all slots.
void Dflash::head_logits() {
    const u32 n = p_.n_embd, rows = p_.block_size, nv = src_.head_rows;
    for (u32 r = 0; r < rows; ++r)
        kern::rmsnorm(hn_.data() + static_cast<u64>(r) * n, x_.data() + static_cast<u64>(r) * n,
                      static_cast<const f32*>(out_norm_.p), n, p_.eps);
    if (src_.gemm && rows > 1) {
        src_.gemm(src_.gemm_ctx, src_.head_type, src_.head, hn_.data(), base_.data(), nv, n, rows);
        return;
    }
    const W head{src_.head, src_.head_type, nv, n};
    for (u32 r = 0; r < rows; ++r)
        mv(head, hn_.data() + static_cast<u64>(r) * n, base_.data() + static_cast<u64>(r) * nv);
}

// Greedy Markov chain over the block: each slot's argmax becomes the next
// slot's `prev`. Rejected candidates are never evaluated, so this only has to be
// as good as the target's own argmax.
u32 Dflash::markov(u32 anchor, u32* out) {
    const u32 n = p_.n_embd, rows = p_.block_size, nv = src_.head_rows;
    const u32 rank = markov_w1_.cols;
    const f32* jb = static_cast<const f32*>(joint_bias_.p);
    const f32* wb = static_cast<const f32*>(markov_w2_bias_.p);
    W w2 = markov_w2_;
    if (mw2_q8_ready_) {
        w2.p = mw2_q8_.data();
        w2.t = TensorType::Q8_0;
    }
    std::fill(markov_state_.begin(), markov_state_.end(), 0.0f);
    u32 prev = anchor, written = 0;
    for (u32 i = p_.from_anchor ? 0 : 1; i < rows; ++i) {
        const u8* w1 = static_cast<const u8*>(markov_w1_.p) +
                       static_cast<u64>(prev) * type_row_bytes(markov_w1_.t, rank);
        kern::dequant_row(markov_w1_.t, w1, markov_prev_.data(), rank);
        f32* in = joint_in_.data();
        std::memcpy(in, markov_state_.data(), static_cast<u64>(rank) * sizeof(f32));
        std::memcpy(in + rank, markov_prev_.data(), static_cast<u64>(rank) * sizeof(f32));
        std::memcpy(in + 2ull * rank, hn_.data() + static_cast<u64>(i) * n,
                    static_cast<u64>(n) * sizeof(f32));
        std::memcpy(in + 2ull * rank + n, f_ctx_.data(), static_cast<u64>(n) * sizeof(f32));
        mv_rows(joint_proj_, in, joint_out_.data());
        for (u32 e = 0; e < 3 * rank; ++e) joint_out_[e] += jb[e];
        for (u32 e = 0; e < rank; ++e) {
            const f32 g = 1.0f / (1.0f + std::exp(-joint_out_[e]));
            const f32 c = std::tanh(joint_out_[rank + e]);
            markov_state_[e] = c + g * (markov_state_[e] - c);
            markov_prev_[e] = std::tanh(joint_out_[2ull * rank + e]);
        }
        mv_rows(w2, markov_prev_.data(), bias_v_.data());
        // The checkpoint's softcap (30 * tanh(x/30)) is strictly monotone, and a
        // proposal is only ever its argmax, so applying it per vocabulary entry
        // (~200k tanh calls per slot) cannot change a single token. Upstream
        // keeps it because it samples from these logits.
        const f32* b = base_.data() + static_cast<u64>(i) * nv;
        u32 best = 0;
        f32 best_v = -3.4e38f;
        for (u32 v = 0; v < nv; ++v) {
            const f32 s = b[v] + bias_v_[v] + wb[v];
            if (s > best_v) {
                best_v = s;
                best = v;
            }
        }
        out[written++] = best;
        prev = best;
    }
    return written;
}

u32 Dflash::propose(u32 anchor, u32* out) {
    if (!ready_ || !shared() || n_ctx_rows_ < 1 || !out) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    const u32 pos0 = n_ctx_rows_;  // the block starts one past the last committed token
    build_block(anchor);
    for (u32 l = 0; l < p_.n_layer; ++l) run_layer(l, pos0);
    const auto t1 = std::chrono::steady_clock::now();
    head_logits();
    const auto t2 = std::chrono::steady_clock::now();
    const u32 n_out = markov(anchor, out);
    const auto t3 = std::chrono::steady_clock::now();
    prof_.block_s += secs(t0, t1);
    prof_.head_s += secs(t1, t2);
    prof_.markov_s += secs(t2, t3);
    last_s_ = secs(t0, t3);
    return n_out;
}

}  // namespace moksha
