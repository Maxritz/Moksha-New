// MOKSHA — Logical Cache L.
//
// L is pure mathematics: it decides *which* experts a token needs and in which
// canonical order, independent of what happens to be resident. This is what
// makes paged runs bit-identical to resident runs (Gate B): physical residency
// can never influence routing or reduction order.
#ifndef MOKSHA_MOE_LOGICAL_CACHE_H
#define MOKSHA_MOE_LOGICAL_CACHE_H

#include "core/arena.h"
#include "gguf/arch_registry.h"

namespace moksha {

class LogicalCache {
  public:
    bool init(const ModelConfig& cfg, Arena& arena, char* err, u64 err_len);
    void reset();

    // Records the routing decision of one layer for one token.
    void record(u32 layer, const u32* experts, u32 n);
    // Fate lookahead: ranks candidate experts for the next layer from the
    // co-selection history of the experts just chosen.
    u32 predict(u32 layer, u32* out, u32 cap) const;

    // Canonical ascending-expert-id order (INV-7).
    static void order_ascending(u32* ids, f32* weights, u32 n);

    bool enabled() const { return co_ != nullptr; }
    u64 records() const { return records_; }
    u64 tokens() const { return tokens_; }
    void begin_token() { ++tokens_; }

  private:
    u32 n_expert_ = 0;
    u32 top_k_ = 0;
    u16* co_ = nullptr;        // n_expert^2 co-selection counts
    u8* recent_ = nullptr;     // membership flags of the last selection
    u32* recent_ids_ = nullptr;
    u32 n_recent_ = 0;
    mutable f32* scratch_ = nullptr;
    u64 records_ = 0;
    u64 tokens_ = 0;
};

}  // namespace moksha

#endif  // MOKSHA_MOE_LOGICAL_CACHE_H
