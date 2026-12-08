// MOKSHA — Physical Store P.
//
// Regime A (zero-copy): expert slabs stay in the read-only mapping and are
// warmed with page-cache advice. Regime B (paged): a bounded slot arena holds
// copies fetched with positioned reads, so a model far larger than RAM still
// runs. Victim choice is pluggable: `Lfu` (default) ranks every live slot by
// LFU-with-aging; `NextUse` first refuses the slots that hold experts the
// current layer needs or the Fate predictor expects, then ranks the rest the
// same way. On both real checkpoints the two now pick the same victim within a
// handful of evictions (per-slot aging), so `NextUse` is opt-in and only a
// 1.7% win on the synthetic 32-expert pool.
#ifndef MOKSHA_MOE_PHYSICAL_STORE_H
#define MOKSHA_MOE_PHYSICAL_STORE_H

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "core/arena.h"
#include "core/threadpool.h"
#include "moe/expert_index.h"

namespace moksha {

// Victim selection when every slot is live. `Lfu` ranks every live slot by LFU
// with aging and ignores hints; `NextUse` first skips slots whose expert is in
// the hint set for the layer being executed (see hint()) and only then ranks the
// survivors by LFU. `Lfu` is the default: the hint fires on most evictions but
// cannot protect the slots a later token will reuse, and with per-slot aging the
// oldest-stamp tie-break already prefers those fresh slots, so both rules choose
// the same victim on the two real checkpoints; `NextUse` is a 1.7% win only on
// the synthetic 32-expert pool (README).
enum class EvictPolicy : u8 { Lfu = 0, NextUse = 1 };

struct StoreConfig {
    bool paged = false;   // false = all-tensors-resident (mmap) mode
    bool zero_copy = true;
    u32 n_slots = 0;
    EvictPolicy evict = EvictPolicy::Lfu;
};

struct StoreStats {
    std::atomic<u64> hits{0};
    std::atomic<u64> misses{0};
    std::atomic<u64> loads{0};
    std::atomic<u64> bytes_read{0};
    std::atomic<u64> evictions{0};
    std::atomic<u64> prefetched{0};
    // Evictions where every live slot was inside the next-use hint set, so the
    // rule had no candidate and gave ground to LFU. This is a saturation counter,
    // not a usage counter: with a top-8 hint and an 8..32-slot ring it stays 0
    // even though the rule skips slots on ~87% of evictions (README).
    std::atomic<u64> protected_evictions{0};
};

class PhysicalStore {
  public:
    PhysicalStore() = default;
    PhysicalStore(const PhysicalStore&) = delete;
    PhysicalStore& operator=(const PhysicalStore&) = delete;
    ~PhysicalStore();

    bool init(const GgufFile& g, const ExpertIndex& idx, Arena& arena, const StoreConfig& cfg,
              char* err, u64 err_len);
    void reset();

    // Returns a pointer to this expert's part payload, loading it if needed.
    const u8* acquire(u32 layer, u32 expert, u32 part);
    // Pin/unpin a resident expert's slot so it is never chosen as an eviction
    // victim. Used by the fused expert GEMV, which holds all k experts at once.
    void pin(u32 layer, u32 expert);
    void unpin(u32 layer, u32 expert);
    // Warms the given experts for a layer, reading across `pool` workers.
    // Synchronous: the caller waits for the bytes.
    void prefetch(u32 layer, const u32* experts, u32 n, ThreadPool* pool);
    // Warms a layer off the critical path: the extents are read into a scratch
    // buffer by a dedicated I/O thread, which populates the OS file cache while
    // the caller computes the current layer. Advisory and cache-only -- it never
    // allocates, evicts or aliases a slot, so it cannot change a result. If a
    // read does not finish first the miss simply costs what it costs today.
    // Copy mode only; resident/zero-copy modes warm through page advice instead.
    void warm_async(u32 layer, const u32* experts, u32 n);
    u64 warm_bytes() const { return warm_bytes_.load(); }
    // Declares the experts layer `layer` is about to need. Calls for the same
    // layer accumulate; a new layer replaces the set. Advisory and cache-only:
    // it can change which slots are evicted, never what a forward pass computes.
    void hint(u32 layer, const u32* experts, u32 n);

    StoreStats& stats() { return stats_; }
    const StoreStats& stats() const { return stats_; }
    bool paged() const { return cfg_.paged; }
    bool zero_copy() const { return cfg_.zero_copy; }
    u32 slot_count() const { return cfg_.n_slots; }
    EvictPolicy eviction() const { return cfg_.evict; }
    u32 resident() const { return resident_; }
    u64 slot_bytes() const { return slot_bytes_; }
    u64 resident_bytes() const { return static_cast<u64>(resident_) * slot_bytes_; }
    bool has_expert(u32 layer, u32 expert) const;

  private:
    struct Slot {
        u32 layer = 0;
        u32 expert = 0;
        u32 lfu = 0;      // hits, as of `stamp`; decayed lazily by slot_score()
        u64 stamp = 0;    // eviction clock value when `lfu` was last materialised
        bool valid = false;
        bool pinned = false;  // held by the fused GEMV; never an eviction victim
        u8* mem = nullptr;
    };

    i64 find_slot(u32 layer, u32 expert) const;
    // Direct-mapped (layer,expert) -> slot+1 index (0 = empty). O(1) lookup,
    // ~2 bytes/expert; replaces the old O(n_slots) linear scan.
    u16* slot_table_ = nullptr;   // n_layer * n_expert
    // Frequency score as of the current eviction clock: `lfu` halved once per
    // kLfuHalfLife evictions since `stamp`. Never mutates the slot.
    u32 slot_score(const Slot& s) const;
    u32 alloc_slot(u32 layer, u32 expert);
    u32 pick_victim();
    void release_slot(u32 slot);
    u64 load_into(u8* dst, u32 layer, u32 expert, int fd);
    u8* slot_part(u32 slot, u32 part) const;

    const ExpertIndex* idx_ = nullptr;
    int fd_ = -1;
    StoreConfig cfg_{};
    Slot* slots_ = nullptr;
    u32 resident_ = 0;
    u64 stamp_ = 0;   // eviction clock; one tick per eviction, drives LFU aging
    u8* hint_ = nullptr;      // one byte per expert id; only in copy mode
    u32 hint_layer_ = 0;
    bool hint_set_ = false;
    u64 max_part_bytes_ = 0;
    u64 slot_bytes_ = 0;
    u64 part_off_[kExpertParts] = {0, 0, 0};
    StoreStats stats_{};

    // Async warm worker (see warm_async). One request in flight is enough: the
    // next layer can only be predicted once per layer, and a newer prediction
    // supersedes an older one that has not started yet.
    void io_loop();
    std::thread io_;
    std::mutex io_mu_;
    std::condition_variable io_cv_;
    bool io_quit_ = false;
    bool io_have_ = false;
    u32 io_layer_ = 0;
    u32 io_n_ = 0;
    u32 io_experts_[16] = {};
    std::vector<u8> io_buf_;
    std::atomic<u64> warm_bytes_{0};
};

}  // namespace moksha

#endif  // MOKSHA_MOE_PHYSICAL_STORE_H
