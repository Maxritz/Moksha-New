// MOKSHA — DSpark / DFlash block drafter implementation.
#include "vm/dflash.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "kernels/kernels.h"

namespace moksha {
namespace {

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

// Rotate-half rope (ggml NEOX order): pairs (i, i + head_dim/2).
void rope_row(f32* v, u32 heads, u32 hd, u32 pos, f32 theta) {
    const u32 half = hd / 2;
    for (u32 h = 0; h < heads; ++h) {
        f32* x = v + static_cast<u64>(h) * hd;
        for (u32 i = 0; i < half; ++i) {
            const f32 ang = static_cast<f32>(pos) * std::pow(theta, -2.0f * static_cast<f32>(i) / static_cast<f32>(hd));
            const f32 c = std::cos(ang), s = std::sin(ang);
            const f32 a = x[i], b = x[i + half];
            x[i] = a * c - b * s;
            x[i + half] = a * s + b * c;
        }
    }
}

// Interleaved rope (ggml NORM order): pairs (2i, 2i + 1).
void rope_row_norm(f32* v, u32 heads, u32 hd, u32 pos, f32 theta) {
    for (u32 h = 0; h < heads; ++h) {
        f32* x = v + static_cast<u64>(h) * hd;
        for (u32 i = 0; i < hd / 2; ++i) {
            const f32 ang = static_cast<f32>(pos) * std::pow(theta, -2.0f * static_cast<f32>(i) / static_cast<f32>(hd));
            const f32 c = std::cos(ang), s = std::sin(ang);
            const f32 a = x[2 * i], b = x[2 * i + 1];
            x[2 * i] = a * c - b * s;
            x[2 * i + 1] = a * s + b * c;
        }
    }
}

// Rotate-half measures far better than interleaved on the Inkling 2 DSpark
// drafter (75% vs 10% slot acceptance on code); MOKSHA_DFLASH_ROPE=norm keeps
// the interleaved ggml default available for comparison.
// MOKSHA_DFLASH_NOBATCH=1 restores one GEMV per block row / head slot, which is
// what the drafter did before the batched passes (A/B for measurement).
bool batch_on() {
    static const bool off = std::getenv("MOKSHA_DFLASH_NOBATCH") &&
                            std::strcmp(std::getenv("MOKSHA_DFLASH_NOBATCH"), "1") == 0;
    return !off;
}

// MOKSHA_DFLASH_TOKNORM=0 skips the anchor's embedding norm (upstream applies
// it inside build_dspark_inp_block); kept switchable to measure its effect.
bool anchor_norm_on() {
    static const bool off = std::getenv("MOKSHA_DFLASH_TOKNORM") &&
                            std::strcmp(std::getenv("MOKSHA_DFLASH_TOKNORM"), "0") == 0;
    return !off;
}

bool rope_is_neox() {
    static const bool norm = std::getenv("MOKSHA_DFLASH_ROPE") &&
                             std::strcmp(std::getenv("MOKSHA_DFLASH_ROPE"), "norm") == 0;
    return !norm;
}

}  // namespace

bool Dflash::bind(W& w, const char* name, u32 cols, u32 rows, char* err, u64 err_len) {
    const GgufTensor* t = file_.tensor(name);
    if (!t) {
        if (err && err_len) std::snprintf(err, err_len, "dflash: missing tensor %s", name);
        return false;
    }
    if (t->ne[0] != cols || (rows && t->ne[1] != rows)) {
        if (err && err_len)
            std::snprintf(err, err_len, "dflash: %s is %llux%llu, expected %ux%u", name,
                          static_cast<unsigned long long>(t->ne[0]),
                          static_cast<unsigned long long>(t->ne[1]), cols, rows);
        return false;
    }
    w.p = t->data;
    w.t = t->type;
    w.cols = cols;
    w.rows = rows ? rows : static_cast<u32>(t->ne[1]);
    return true;
}

bool Dflash::bind_vec(W& w, const char* name, u32 n, char* err, u64 err_len) {
    if (!bind(w, name, n, 1, err, err_len)) return false;
    if (w.t != TensorType::F32 || !w.p) {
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
    p_.n_rot = kv_u32(file_.kv("dflash.rope.dimension_count"));
    p_.n_swa = kv_u32(file_.kv("dflash.attention.sliding_window"));
    p_.block_size = kv_u32(file_.kv("dflash.block_size"));
    p_.n_vocab = kv_u32(file_.kv("dflash.vocab_size"));
    p_.rope_base = kv_f32(file_.kv("dflash.rope.freq_base"), 10000.0f);
    p_.eps = kv_f32(file_.kv("dflash.attention.layer_norm_rms_epsilon"), 1e-6f);
    p_.softcap = kv_f32(file_.kv("dflash.final_logit_softcapping"), 0.0f);
    p_.from_anchor = kv_u32(file_.kv("dflash.sample_from_anchor")) != 0;
    if (const GgufKv* m = file_.kv("tokenizer.ggml.mask_token_id")) p_.mask_token = kv_u32(m);

    if (p_.n_layer == 0 || p_.n_layer > 16 || p_.n_embd == 0 || p_.n_head == 0 ||
        p_.n_head_kv == 0 || p_.head_dim == 0 || p_.block_size < 2 || p_.block_size > 32) {
        if (err && err_len) std::snprintf(err, err_len, "dflash: implausible block drafter geometry");
        return false;
    }
    if (p_.n_rot == 0) p_.n_rot = p_.head_dim;

    // Target taps and the per-layer sliding-window pattern.
    const GgufKv* taps = file_.kv("dflash.target_layers");
    if (!taps || taps->value.type != GGUF_ARRAY || taps->value.arr_count == 0 ||
        taps->value.arr_count > kMaxTaps) {
        if (err && err_len) std::snprintf(err, err_len, "dflash: missing dflash.target_layers");
        return false;
    }
    p_.n_taps = static_cast<u32>(taps->value.arr_count);
    for (u32 i = 0; i < p_.n_taps; ++i)
        p_.tap[i] = (taps->value.arr_type == GGUF_INT32)
                        ? static_cast<u32>(static_cast<const i32*>(taps->value.arr_data)[i])
                        : static_cast<const u32*>(taps->value.arr_data)[i];
    if (const GgufKv* pat = file_.kv("dflash.attention.sliding_window_pattern")) {
        for (u32 i = 0; i < p_.n_layer; ++i) {
            if (pat->value.type != GGUF_ARRAY) {
                p_.sliding[i] = pat->value.b || kv_u32(pat) != 0;
                continue;
            }
            switch (pat->value.arr_type) {
                case GGUF_BOOL:
                case GGUF_UINT8:
                    p_.sliding[i] = i < pat->value.arr_count &&
                                    static_cast<const u8*>(pat->value.arr_data)[i] != 0;
                    break;
                case GGUF_UINT32:
                    p_.sliding[i] = i < pat->value.arr_count &&
                                    static_cast<const u32*>(pat->value.arr_data)[i] != 0;
                    break;
                case GGUF_INT32:
                    p_.sliding[i] = i < pat->value.arr_count &&
                                    static_cast<const i32*>(pat->value.arr_data)[i] != 0;
                    break;
                default: break;
            }
        }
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
    // optional: the anchor row is rms_norm-ed with the target's embedding norm
    if (file_.tensor("token_embd_norm.weight") &&
        !bind_vec(tok_norm_, "token_embd_norm.weight", n, err, err_len))
        return false;
    if (!bind_vec(out_norm_, "output_norm.weight", n, err, err_len)) return false;

    // Markov head (DSpark). The RNN form needs joint_proj; the plain form does not.
    const GgufTensor* mw1 = file_.tensor("markov_w1.weight");
    if (!mw1) {
        if (err && err_len) std::snprintf(err, err_len, "dflash: missing markov_w1.weight");
        return false;
    }
    const u32 rank = static_cast<u32>(mw1->ne[0]);
    if (!bind(markov_w1_, "markov_w1.weight", rank, 0, err, err_len)) return false;
    if (!bind(markov_w2_, "markov_w2.weight", rank, 0, err, err_len)) return false;
    if (!bind_vec(markov_w2_bias_, "markov_w2.bias", static_cast<u32>(markov_w2_.rows), err, err_len))
        return false;
    if (!bind_vec(ctx_mix_all_, "markov_ctx_mix.weight", p_.n_taps, err, err_len)) return false;
    if (!bind_vec(ctx_norm_all_, "markov_ctx_norm.weight", n, err, err_len)) return false;
    if (!bind(joint_proj_, "joint_proj.weight", rank * 2 + 2 * n, 3 * rank, err, err_len)) return false;
    if (!bind_vec(joint_bias_, "joint_proj.bias", 3 * rank, err, err_len)) return false;
    p_.n_vocab = static_cast<u32>(markov_w1_.rows);

    ready_ = true;
    return true;
}

void Dflash::reset() {
    ready_ = false;
    file_.close();
    meta_.release();
    for (u32 l = 0; l < 16; ++l) {
        ctx_k_[l].clear();
        ctx_v_[l].clear();
    }
    x_.clear();
    h_.clear();
    q_.clear();
    k_.clear();
    v_.clear();
    hb_.clear();
    att_.clear();
    o_.clear();
    gate_.clear();
    up_.clear();
    base_.clear();
    hn_.clear();
    markov_state_.clear();
    markov_prev_.clear();
    joint_in_.clear();
    joint_out_.clear();
    bias_v_.clear();
    f_ctx_.clear();
    cap_ctx_ = 0;
    n_ctx_rows_ = 0;
    p_ = Params{};
}

void Dflash::shape_taps(u32 total_apps) {
    for (u32 t = 0; t < p_.n_taps; ++t) p_.tap_final[t] = p_.tap[t] >= total_apps;
}

bool Dflash::reserve(u32 max_ctx, char* err, u64 err_len) {
    if (!ready_) return false;
    const u32 n = p_.n_embd, qdim = p_.n_head * p_.head_dim;
    const u32 kvw = p_.n_head_kv * p_.head_dim;
    const u32 rows = p_.block_size;
    cap_ctx_ = max_ctx ? max_ctx : 1;
    for (u32 l = 0; l < p_.n_layer; ++l) {
        ctx_k_[l].assign(static_cast<u64>(cap_ctx_) * kvw, 0.0f);
        ctx_v_[l].assign(static_cast<u64>(cap_ctx_) * kvw, 0.0f);
    }
    x_.assign(static_cast<u64>(rows) * n, 0.0f);
    hn_.assign(static_cast<u64>(rows) * n, 0.0f);
    h_.assign(n, 0.0f);
    q_.assign(static_cast<u64>(rows) * qdim, 0.0f);
    k_.assign(static_cast<u64>(rows) * kvw, 0.0f);
    v_.assign(static_cast<u64>(rows) * kvw, 0.0f);
    hb_.assign(static_cast<u64>(rows) * n, 0.0f);
    att_.assign(static_cast<u64>(rows) * qdim, 0.0f);
    o_.assign(static_cast<u64>(rows) * n, 0.0f);
    gate_.assign(static_cast<u64>(rows) * p_.n_ff, 0.0f);
    up_.assign(static_cast<u64>(rows) * p_.n_ff, 0.0f);
    base_.assign(static_cast<u64>(rows) * p_.n_vocab, 0.0f);
    const u32 rank = static_cast<u32>(markov_w1_.cols);
    markov_state_.assign(rank, 0.0f);
    markov_prev_.assign(rank, 0.0f);
    joint_in_.assign(static_cast<u64>(2) * rank + 2ull * n, 0.0f);
    joint_out_.assign(static_cast<u64>(3) * rank, 0.0f);
    bias_v_.assign(p_.n_vocab, 0.0f);
    f_ctx_.assign(n, 0.0f);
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
    if (src_.gemm && nt > 1 && batch_on()) {
        src_.gemm(src_.gemm_ctx, w.t, w.p, x, y, w.rows, w.cols, nt);
        return;
    }
    for (u32 i = 0; i < nt; ++i)
        mv(w, x + static_cast<u64>(i) * w.cols, y + static_cast<u64>(i) * w.rows);
}

void Dflash::rope(f32* v, u32 heads, u32 pos) const {
    if (rope_is_neox())
        rope_row(v, heads, p_.head_dim, pos, p_.rope_base);
    else
        rope_row_norm(v, heads, p_.head_dim, pos, p_.rope_base);
}

void Dflash::head_norm(f32* v, u32 heads, const f32* wgt) const {
    for (u32 h = 0; h < heads; ++h)
        kern::rmsnorm(v + static_cast<u64>(h) * p_.head_dim, v + static_cast<u64>(h) * p_.head_dim, wgt,
                      p_.head_dim, p_.eps);
}

void Dflash::push(const f32* taps) {
    if (!ready_ || n_ctx_rows_ >= cap_ctx_ || !taps) return;
    const u32 n = p_.n_embd;
    const u32 kvw = p_.n_head_kv * p_.head_dim;
    const u32 row = n_ctx_rows_;
    for (u32 l = 0; l < p_.n_layer; ++l) {
        const LayerW& L = l_[l];
        const f32* mix = static_cast<const f32*>(L.ctx_mix.p);
        for (u32 e = 0; e < n; ++e) {
            f32 acc = 0.0f;
            for (u32 t = 0; t < p_.n_taps; ++t) acc += mix[t] * taps[static_cast<u64>(t) * n + e];
            h_[e] = acc;
        }
        kern::rmsnorm(h_.data(), h_.data(), static_cast<const f32*>(L.ctx_norm.p), n, p_.eps);
        mv(L.wk_ctx, h_.data(), k_.data());
        mv(L.wv_ctx, h_.data(), v_.data());
        head_norm(k_.data(), p_.n_head_kv, static_cast<const f32*>(L.k_ctx_norm.p));
        rope(k_.data(), p_.n_head_kv, row);
        std::memcpy(ctx_k_[l].data() + static_cast<u64>(row) * kvw, k_.data(),
                    static_cast<u64>(kvw) * sizeof(f32));
        std::memcpy(ctx_v_[l].data() + static_cast<u64>(row) * kvw, v_.data(),
                    static_cast<u64>(kvw) * sizeof(f32));
    }
    // Markov context row for this position.
    const f32* mmix = static_cast<const f32*>(ctx_mix_all_.p);
    for (u32 e = 0; e < n; ++e) {
        f32 acc = 0.0f;
        for (u32 t = 0; t < p_.n_taps; ++t) acc += mmix[t] * taps[static_cast<u64>(t) * n + e];
        f_ctx_[e] = acc;
    }
    kern::rmsnorm(f_ctx_.data(), f_ctx_.data(), static_cast<const f32*>(ctx_norm_all_.p), n, p_.eps);
    ++n_ctx_rows_;
}

u32 Dflash::propose(u32 anchor, u32* out) {
    if (!ready_ || !shared() || n_ctx_rows_ < 1 || !out) return 0;
    const auto t_begin = std::chrono::steady_clock::now();
    const u32 n = p_.n_embd, rows = p_.block_size;
    const u32 nkv = p_.n_head_kv, hd = p_.head_dim;
    const u32 qdim = p_.n_head * hd, kvw = nkv * hd;
    // The block sits one past the last committed token: row r is at position
    // n_ctx_rows_ + r, and the anchor's own context row stays in the cache.
    const u32 count = n_ctx_rows_;
    const u32 total = count + rows;
    const f32 scale = 1.0f / std::sqrt(static_cast<f32>(hd));

    const auto tp0 = std::chrono::steady_clock::now();
    const auto secs = [](auto a, auto b) {
        return std::chrono::duration<f64>(b - a).count();
    };
    // Block rows: the anchor embedding followed by the learned mask rows.
    for (u32 r = 0; r < rows; ++r) {
        f32* xr = x_.data() + static_cast<u64>(r) * n;
        if (r == 0) {
            const u64 rb = type_row_bytes(src_.embd_type, n);
            kern::dequant_row(src_.embd_type, static_cast<const u8*>(src_.embd) + static_cast<u64>(anchor) * rb,
                              xr, n);
            if (tok_norm_.p && anchor_norm_on())
                kern::rmsnorm(xr, xr, static_cast<const f32*>(tok_norm_.p), n, p_.eps);
        } else {
            // slot r uses mask row r - 1 (stored BF16/F32, never assumed f32)
            const u64 rb = type_row_bytes(mask_embd_.t, n);
            kern::dequant_row(mask_embd_.t,
                              static_cast<const u8*>(mask_embd_.p) + static_cast<u64>(r - 1) * rb, xr,
                              n);
        }
    }

    std::vector<f32> scores(total);
    for (u32 l = 0; l < p_.n_layer; ++l) {
        const LayerW& L = l_[l];
        // One pass per projection for the whole block: every row shares the weights.
        for (u32 r = 0; r < rows; ++r)
            kern::rmsnorm(hb_.data() + static_cast<u64>(r) * n, x_.data() + static_cast<u64>(r) * n,
                          static_cast<const f32*>(L.attn_norm.p), n, p_.eps);
        mm(L.wq, hb_.data(), q_.data(), rows);
        mm(L.wk, hb_.data(), k_.data(), rows);
        mm(L.wv, hb_.data(), v_.data(), rows);
        for (u32 r = 0; r < rows; ++r) {
            head_norm(q_.data() + static_cast<u64>(r) * qdim, p_.n_head,
                      static_cast<const f32*>(L.q_norm.p));
            rope(q_.data() + static_cast<u64>(r) * qdim, p_.n_head, count + r);
            head_norm(k_.data() + static_cast<u64>(r) * kvw, nkv, static_cast<const f32*>(L.k_norm.p));
            rope(k_.data() + static_cast<u64>(r) * kvw, nkv, count + r);
        }
        // Non-causal attention over [context, block]; sliding layers keep
        // |q - k| < n_swa.
        const f32* ck = ctx_k_[l].data();
        const f32* cv = ctx_v_[l].data();
        for (u32 r = 0; r < rows; ++r) {
            const u32 qpos = count + r;
            for (u32 h = 0; h < p_.n_head; ++h) {
                const u32 kvh = h * nkv / p_.n_head;
                const f32* qh = q_.data() + static_cast<u64>(r) * qdim + static_cast<u64>(h) * hd;
                for (u32 j = 0; j < total; ++j) {
                    bool vis = true;
                    if (p_.sliding[l] && p_.n_swa) {
                        const i64 d = static_cast<i64>(qpos) - static_cast<i64>(j);
                        vis = d < static_cast<i64>(p_.n_swa) && -d < static_cast<i64>(p_.n_swa);
                    }
                    if (!vis) {
                        scores[j] = -1e30f;
                        continue;
                    }
                    const f32* kj = (j < count)
                                        ? ck + static_cast<u64>(j) * kvw + static_cast<u64>(kvh) * hd
                                        : k_.data() + static_cast<u64>(j - count) * kvw +
                                              static_cast<u64>(kvh) * hd;
                    f32 acc = 0.0f;
                    for (u32 d = 0; d < hd; ++d) acc += qh[d] * kj[d];
                    scores[j] = acc * scale;
                }
                kern::softmax_inplace(scores.data(), total);
                f32* oh = att_.data() + static_cast<u64>(r) * qdim + static_cast<u64>(h) * hd;
                std::memset(oh, 0, static_cast<u64>(hd) * sizeof(f32));
                for (u32 j = 0; j < total; ++j) {
                    const f32 w = scores[j];
                    if (w == 0.0f) continue;
                    const f32* vj = (j < count)
                                        ? cv + static_cast<u64>(j) * kvw + static_cast<u64>(kvh) * hd
                                        : v_.data() + static_cast<u64>(j - count) * kvw +
                                              static_cast<u64>(kvh) * hd;
                    for (u32 d = 0; d < hd; ++d) oh[d] += w * vj[d];
                }
            }
        }
        mm(L.wo, att_.data(), o_.data(), rows);
        for (u64 i = 0; i < static_cast<u64>(rows) * n; ++i) x_[i] += o_[i];
        // SwiGLU FFN, batched the same way.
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

    const auto tp1 = std::chrono::steady_clock::now();
    prof_.block_s += secs(tp0, tp1);
    // Final norm + the target's LM head, one row per block slot.
    W headw;
    headw.p = src_.head;
    headw.t = src_.head_type;
    headw.cols = src_.head_cols;
    headw.rows = src_.head_rows;
    const u32 nv = src_.head_rows;
    for (u32 r = 0; r < rows; ++r) {
        f32* hn = hn_.data() + static_cast<u64>(r) * n;
        kern::rmsnorm(hn, x_.data() + static_cast<u64>(r) * n, static_cast<const f32*>(out_norm_.p), n, p_.eps);
    }
    if (src_.gemm && rows > 1 && batch_on()) {
        // One pass over the head for every slot: the head is 460M weights, so a
        // serial GEMV per slot paid for it seven times.
        src_.gemm(src_.gemm_ctx, src_.head_type, src_.head, hn_.data(), base_.data(), nv, n, rows);
    } else {
        for (u32 r = 0; r < rows; ++r)
            mv(headw, hn_.data() + static_cast<u64>(r) * n, base_.data() + static_cast<u64>(r) * nv);
    }

    const auto tp2 = std::chrono::steady_clock::now();
    prof_.head_s += secs(tp1, tp2);
    // Semi-autoregressive Markov head.
    const u32 rank = static_cast<u32>(markov_w1_.cols);
    std::fill(markov_state_.begin(), markov_state_.end(), 0.0f);
    u32 prev = anchor;
    const u32 first = p_.from_anchor ? 0 : 1;
    u32 written = 0;
    const f32 cap = p_.softcap;
    for (u32 i = first; i < rows; ++i) {
        const u8* w1row = static_cast<const u8*>(markov_w1_.p) +
                          static_cast<u64>(prev) * type_row_bytes(markov_w1_.t, rank);
        kern::dequant_row(markov_w1_.t, w1row, markov_prev_.data(), rank);
        std::memcpy(joint_in_.data(), markov_state_.data(), static_cast<u64>(rank) * sizeof(f32));
        std::memcpy(joint_in_.data() + rank, markov_prev_.data(), static_cast<u64>(rank) * sizeof(f32));
        std::memcpy(joint_in_.data() + 2ull * rank, hn_.data() + static_cast<u64>(i) * n,
                    static_cast<u64>(n) * sizeof(f32));
        std::memcpy(joint_in_.data() + 2ull * rank + n, f_ctx_.data(),
                    static_cast<u64>(n) * sizeof(f32));
        mv(joint_proj_, joint_in_.data(), joint_out_.data());
        const f32* jb = static_cast<const f32*>(joint_bias_.p);
        for (u32 e = 0; e < 3 * rank; ++e) joint_out_[e] += jb[e];
        for (u32 e = 0; e < rank; ++e) {
            const f32 g = 1.0f / (1.0f + std::exp(-joint_out_[e]));
            const f32 cnd = std::tanh(joint_out_[rank + e]);
            markov_state_[e] = cnd + g * (markov_state_[e] - cnd);
        }
        for (u32 e = 0; e < rank; ++e) markov_prev_[e] = std::tanh(joint_out_[2ull * rank + e]);
        mv(markov_w2_, markov_prev_.data(), bias_v_.data());
        const f32* wb = static_cast<const f32*>(markov_w2_bias_.p);
        const f32* b = base_.data() + static_cast<u64>(i) * nv;
        u32 best = 0;
        f32 best_v = -3.4e38f;
        for (u32 v = 0; v < nv; ++v) {
            f32 s = b[v] + bias_v_[v] + wb[v];
            if (cap > 0.0f) s = cap * std::tanh(s / cap);
            if (s > best_v) {
                best_v = s;
                best = v;
            }
        }
        out[written++] = best;
        prev = best;
    }
    const auto tp3 = std::chrono::steady_clock::now();
    prof_.markov_s += secs(tp2, tp3);
    prof_.total_s += secs(tp0, tp3);
    last_s_ = std::chrono::duration<f64>(std::chrono::steady_clock::now() - t_begin).count();
    return written;
}

}  // namespace moksha
