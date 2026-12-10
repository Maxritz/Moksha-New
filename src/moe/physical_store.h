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
#include <vector>
#include <cstdint>

#include "core/arena.h"
#include "core/threadpool.h"
#include "moe/expert_index.h"

namespace moksha {

// Victim selection when every slot is live. `Lfu` ranks every live slot by LFU
// with aging and ignores hints; `NextUse` first skips slots whose expert is in
// the hint set for the layer being executed (see hint()) and only then ranks the
// survivors by LFU; `LeastStale` ignores frequency and the hint and evicts the
// slot whose expert was touched longest ago, so a slot read once and never again
// leaves before a slot that is still in use. `Lfu` is the default: the hint fires
// on most evictions but cannot protect the slots a later token will reuse, and
// with per-slot aging the oldest-stamp tie-break already prefers those fresh
// slots, so `Lfu` and `NextUse` choose the same victim on the two real
// checkpoints; `NextUse` is a 1.7% win only on the synthetic 32-expert pool, and
// `LeastStale` is measured against both in README.
enum class EvictPolicy : u8 { Lfu = 0, NextUse = 1, LeastStale = 2 };

struct StoreConfig {
    bool paged = false;   // false = all-tensors-resident (mmap) mode
    bool zero_copy = true;
    u32 n_slots = 0;
    EvictPolicy evict = EvictPolicy::Lfu;
    // Open the file with no page-cache buffering and read sector-aligned spans
    // through a staging buffer. A measurement switch: it can only change which
    // bytes come from where, never the bytes themselves. Needs paged + copy.
    bool direct = false;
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
    // The pool that carries a chunked expert copy. Without it a miss is one
    // serial read per part, as before.
    void attach_pool(ThreadPool* pool) { pool_ = pool; }

    // Returns a pointer to this expert's part payload, loading it if needed.
    const u8* acquire(u32 layer, u32 expert, u32 part);
    // Pin/unpin a resident expert's slot so it is never chosen as an eviction
    // victim. Used by the fused expert GEMV, which holds all k experts at once.
    void pin(u32 layer, u32 expert);
    void unpin(u32 layer, u32 expert);
    // Permanent residence for a (layer,expert): a kept expert is never chosen as
    // an eviction victim for the whole run. Separate from pin()/unpin(), which the
    // fused GEMV holds for one layer, so an unpin cannot drop a keep.
    void set_keep(u32 layer, u32 expert, bool on);
    // Warms the given experts for a layer, reading across `pool` workers.
    // Synchronous: the caller waits for the bytes.
    void prefetch(u32 layer, const u32* experts, u32 n, ThreadPool* pool);
    // One call that the no-cache path needs: read `len` bytes at `off` through an
    // aligned staging buffer. Returns the bytes delivered, or -1.
    i64 read_aligned(u8* dst, u64 len, u64 off);
    // Declares the experts layer `layer` is about to need. Calls for the same
    // layer accumulate; a new layer replaces the set. Advisory and cache-only:
    // it can change which slots are evicted, never what a forward pass computes.
    void hint(u32 layer, const u32* experts, u32 n);

    StoreStats& stats() { return stats_; }
    const StoreStats& stats() const { return stats_; }
    bool paged() const { return cfg_.paged; }
    bool zero_copy() const { return cfg_.zero_copy; }
    bool direct() const { return cfg_.direct; }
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
        u64 last = 0;     // touch clock value at the last hit or fill (LeastStale)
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
    // `async` selects the read entry point for the handle: the overlapped twin
    // goes through pread_exact_async (one event per read), the CRT handle keeps
    // pread_exact, where an event would buy nothing. Both write the same bytes to
    // the same place.
    u64 load_into(u8* dst, u32 layer, u32 expert, int fd, bool async = false);
    // Same bytes, read as 128 KiB chunks across the pool on the overlapped
    // handle. False means "not loaded": the caller falls back to load_into().
    bool load_chunked(u8* dst, u32 layer, u32 expert);
    u8* slot_part(u32 slot, u32 part) const;

    const ExpertIndex* idx_ = nullptr;
    int fd_ = -1;
    int fd_async_ = -1;      // FILE_FLAG_OVERLAPPED twin of fd_, for chunked copies
    int fd_direct_ = -1;     // no-page-cache twin, for cfg_.direct
    u64 direct_span_ = 0;    // largest aligned span one no-cache read needs
    ThreadPool* pool_ = nullptr;
    StoreConfig cfg_{};
    Slot* slots_ = nullptr;
    u32 resident_ = 0;
    u64 stamp_ = 0;   // eviction clock; one tick per eviction, drives LFU aging
    u64 touch_ = 0;   // touch clock; one tick per hit or fill, drives LeastStale
    std::vector<u8> keep_;    // n_layer * n_expert; 1 = never evict (empty = off)
    u8* hint_ = nullptr;      // one byte per expert id; only in copy mode
    u32 hint_layer_ = 0;
    bool hint_set_ = false;
    u64 max_part_bytes_ = 0;
    u64 slot_bytes_ = 0;
    u64 part_off_[kExpertParts] = {0, 0, 0};
    StoreStats stats_{};
};

}  // namespace moksha

#endif  // MOKSHA_MOE_PHYSICAL_STORE_H
