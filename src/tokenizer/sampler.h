// MOKSHA — deterministic sampler (greedy, top-k, top-p, min-p, seeded).
#ifndef MOKSHA_TOKENIZER_SAMPLER_H
#define MOKSHA_TOKENIZER_SAMPLER_H

#include <vector>

#include "core/types.h"

namespace moksha {

struct SamplerConfig {
    f32 temp = 0.8f;
    u32 top_k = 40;
    f32 top_p = 0.95f;
    f32 min_p = 0.0f;
    u64 seed = 0x9E3779B97F4A7C15ull;
    bool greedy = false;
};

class Sampler {
  public:
    void init(const SamplerConfig& cfg);
    void set_config(const SamplerConfig& cfg) { cfg_ = cfg; }
    const SamplerConfig& config() const { return cfg_; }
    void reseed(u64 seed) { rng_ = seed ? seed : 0x9E3779B97F4A7C15ull; }
    // Sizes the selection buffers up front (normally to the model vocab) so that
    // pick() does not allocate per token.
    void reserve(u32 n) {
        idx_.reserve(n);
        prob_.reserve(n);
    }

    // Picks one token id from logits without modifying them.
    u32 pick(const f32* logits, u32 n);
    u64 next_u64();

  private:
    SamplerConfig cfg_{};
    u64 rng_ = 0x9E3779B97F4A7C15ull;
    std::vector<u32> idx_;
    std::vector<f32> prob_;
};

}  // namespace moksha

#endif  // MOKSHA_TOKENIZER_SAMPLER_H
