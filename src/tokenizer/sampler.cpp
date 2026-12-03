// MOKSHA — sampler implementation.
#include "tokenizer/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace moksha {

void Sampler::init(const SamplerConfig& cfg) {
    cfg_ = cfg;
    rng_ = cfg.seed ? cfg.seed : 0x9E3779B97F4A7C15ull;
}

u64 Sampler::next_u64() {
    // xorshift64*
    u64 x = rng_;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_ = x;
    return x * 0x2545F4914F6CDD1Dull;
}

u32 Sampler::pick(const f32* logits, u32 n) {
    if (n == 0) return 0;
    if (cfg_.greedy || cfg_.temp <= 0.0f) {
        u32 best = 0;
        for (u32 i = 1; i < n; ++i) {
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }

    idx_.resize(n);
    prob_.resize(n);
    const f32 inv_t = 1.0f / cfg_.temp;
    f32 mx = logits[0];
    for (u32 i = 1; i < n; ++i) mx = logits[i] > mx ? logits[i] : mx;
    f64 sum = 0.0;
    for (u32 i = 0; i < n; ++i) {
        const f32 p = std::exp((logits[i] - mx) * inv_t);
        prob_[i] = p;
        sum += p;
        idx_[i] = i;
    }
    if (!(sum > 0.0)) return 0;
    const f32 inv_sum = static_cast<f32>(1.0 / sum);
    for (u32 i = 0; i < n; ++i) prob_[i] *= inv_sum;

    const u32 k = std::min<u32>(cfg_.top_k ? cfg_.top_k : n, n);
    if (k < n) {
        std::partial_sort(idx_.begin(), idx_.begin() + k, idx_.end(),
                          [this](u32 a, u32 b) { return prob_[a] > prob_[b]; });
        idx_.resize(k);
    } else {
        std::sort(idx_.begin(), idx_.end(), [this](u32 a, u32 b) {
            return prob_[a] > prob_[b];
        });
    }

    const f32 max_p = prob_[idx_[0]];
    f32 cum = 0.0f;
    u32 keep = 0;
    for (u32 i = 0; i < idx_.size(); ++i) {
        const f32 p = prob_[idx_[i]];
        if (cfg_.min_p > 0.0f && p < max_p * cfg_.min_p) break;
        cum += p;
        ++keep;
        if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f && cum >= cfg_.top_p) break;
    }
    if (keep == 0) keep = 1;

    f32 total = 0.0f;
    for (u32 i = 0; i < keep; ++i) total += prob_[idx_[i]];
    if (!(total > 0.0f)) return idx_[0];
    const f64 r = static_cast<f64>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    f32 acc = 0.0f;
    const f32 target = static_cast<f32>(r) * total;
    for (u32 i = 0; i < keep; ++i) {
        acc += prob_[idx_[i]];
        if (acc >= target) return idx_[i];
    }
    return idx_[keep - 1];
}

}  // namespace moksha
