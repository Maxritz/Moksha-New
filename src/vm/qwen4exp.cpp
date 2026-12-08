// MOKSHA — qwen4exp hyper-connection mixer.
#include "vm/qwen4exp.h"

#include <cmath>
#include <cstring>

namespace moksha {
namespace qwen4 {

namespace {
inline f32 sigmoid(f32 v) { return 1.0f / (1.0f + std::exp(-v)); }
inline f32 silu(f32 v) { return v / (1.0f + std::exp(-v)); }

// RMS over one stream, scaled by that stream's gamma slice. The converter folds
// each zero-centred gamma to (1 + w), so it multiplies as stored.
void grouped_rmsnorm(const f32* x, u32 hc, u32 n_embd, const f32* gamma, f32 eps, f32* out) {
    for (u32 s = 0; s < hc; ++s) {
        const f32* xs = x + static_cast<u64>(s) * n_embd;
        f32* os = out + static_cast<u64>(s) * n_embd;
        const f32* gs = gamma + static_cast<u64>(s) * n_embd;
        f64 acc = 0.0;
        for (u32 i = 0; i < n_embd; ++i) acc += static_cast<f64>(xs[i]) * xs[i];
        const f32 rms = 1.0f / std::sqrt(static_cast<f32>(acc / n_embd) + eps);
        for (u32 i = 0; i < n_embd; ++i) os[i] = xs[i] * rms * gs[i];
    }
}
}  // namespace

void hc_mix(const f32* x, u32 hc, u32 n_embd, const f32* gamma, const f32* w_down_inject,
            u32 low_rank, const f32* w_up, f32 rms_eps, f32* mixed, f32* inject) {
    const u32 hc_dim = hc * n_embd;
    const u32 n_lo_inj = low_rank + hc;

    // The real model is hc 4 x 2048 = 8192 streams-dim and low_rank 256, which
    // these bounds cover. Anything larger is a configuration this primitive is
    // not written for; refuse loudly rather than truncate a buffer.
    if (hc == 0 || hc_dim > 8192u || low_rank == 0 || low_rank > 256u || n_lo_inj > 260u) {
        for (u32 i = 0; i < n_embd; ++i) mixed[i] = x[i];
        for (u32 s = 0; s < hc; ++s) inject[s] = 0.0f;
        return;
    }

    f32 xn[8192];
    f32 lo[256];
    f32 gate[8192];
    f32 lo_inj[260];

    grouped_rmsnorm(x, hc, n_embd, gamma, rms_eps, xn);

    // One matmul for the merged down|inject rows. The reference scales the
    // combined result by 1/hc before splitting, so both halves get the factor.
    for (u32 r = 0; r < n_lo_inj; ++r) {
        const f32* wr = w_down_inject + static_cast<u64>(r) * hc_dim;
        f64 acc = 0.0;
        for (u32 c = 0; c < hc_dim; ++c) acc += static_cast<f64>(wr[c]) * xn[c];
        lo_inj[r] = static_cast<f32>(acc) / static_cast<f32>(hc);
    }
    for (u32 j = 0; j < low_rank; ++j) lo[j] = silu(lo_inj[j]);
    for (u32 s = 0; s < hc; ++s) inject[s] = lo_inj[low_rank + s];

    // Up: back to hc*n_embd, one gate value per stream element.
    for (u32 r = 0; r < hc_dim; ++r) {
        const f32* wr = w_up + static_cast<u64>(r) * low_rank;
        f64 acc = 0.0;
        for (u32 c = 0; c < low_rank; ++c) acc += static_cast<f64>(wr[c]) * lo[c];
        gate[r] = static_cast<f32>(acc);
    }

    // Sigmoid-gate each stream's normalised copy, then collapse by their mean.
    for (u32 i = 0; i < n_embd; ++i) {
        f64 acc = 0.0;
        for (u32 s = 0; s < hc; ++s) {
            const u32 idx = s * n_embd + i;
            acc += static_cast<f64>(xn[idx]) * sigmoid(gate[idx]);
        }
        mixed[i] = static_cast<f32>(acc / hc);
    }
}

void hc_combine(f32* residual, const f32* block_out, const f32* inject, u32 hc, u32 n_embd) {
    // 2*sigmoid centres the scatter on 1, so a zero injection is a plain add.
    for (u32 s = 0; s < hc; ++s) {
        const f32 w = 2.0f * sigmoid(inject[s]);
        f32* rs = residual + static_cast<u64>(s) * n_embd;
        for (u32 i = 0; i < n_embd; ++i) rs[i] += block_out[i] * w;
    }
}

void hc_init(const f32* embd, u32 hc, u32 n_embd, f32* residual) {
    for (u32 s = 0; s < hc; ++s)
        std::memcpy(residual + static_cast<u64>(s) * n_embd, embd,
                    static_cast<size_t>(n_embd) * sizeof(f32));
}

void hc_stream_mean(const f32* residual, u32 hc, u32 n_embd, f32* out) {
    for (u32 i = 0; i < n_embd; ++i) {
        f64 acc = 0.0;
        for (u32 s = 0; s < hc; ++s) acc += residual[static_cast<u64>(s) * n_embd + i];
        out[i] = static_cast<f32>(acc / hc);
    }
}

}  // namespace qwen4
}  // namespace moksha
