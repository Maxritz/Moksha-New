// MOKSHA — Physical Store implementation.
#include "moe/physical_store.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "pal/pal.h"

namespace moksha {
namespace {

constexpr u64 kAlign = 64;

// A slot's frequency score loses one bit per kLfuHalfLife evictions since it was
// last materialised. Decay is per slot and lazy (slot_score), not a halving pass
// over every counter on every eviction: with hundreds of evictions per token on a
// real MoE, the global halving pushed every counter to 0 within a few evictions
// and the "LFU" ranking degenerated to slot order.
constexpr u64 kLfuHalfLife = 4096;

u64 align_up(u64 v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct LoadCtx {
    PhysicalStore* store = nullptr;
    struct Item {
        u32 slot;
        u32 layer;
        u32 expert;
    } items[512];
    u32 n = 0;
    int fd = -1;
    bool async = false;
    std::atomic<u64> total{0};
};

// One expert copy split into fixed chunks, one pool task each, read at the same
// time on the overlapped handle. 128 KiB is the size measured on this box: at
// that size 16 threads copy an expert in 207 us against 301 us for one thread
// doing the whole 2 MB (1.45x).
constexpr u64 kIoChunkSize = 128 * 1024;
constexpr u32 kMaxChunks = 256;  // an expert of 32 MiB; larger falls back to serial

struct ChunkLoad {
    int fd = -1;
    u8* dst = nullptr;
    struct Chunk {
        u64 file_off;
        u64 dst_off;
        u32 len;
    } chunks[kMaxChunks];
    u32 n = 0;
    std::atomic<u32> failed{0};
};

void chunk_read(void* raw, u32 index, u32) {
    ChunkLoad* c = static_cast<ChunkLoad*>(raw);
    const ChunkLoad::Chunk& ch = c->chunks[index];
    const i64 got = pal::pread_exact_async(c->fd, c->dst + ch.dst_off, ch.len, ch.file_off);
    if (got != static_cast<i64>(ch.len)) c->failed.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

bool PhysicalStore::init(const GgufFile& g, const ExpertIndex& idx, Arena& arena,
                         const StoreConfig& cfg, char* err, u64 err_len) {
    if (err && err_len) err[0] = 0;
    fd_async_ = -1;
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "expert-store: %s", msg);
        return false;
    };
    idx_ = &idx;
    fd_ = g.fd();
    cfg_ = cfg;

    // Largest single expert part across the model sets the slot layout. Fused
    // gate_up tensors split into two half-slabs, so use the extents, not the
    // whole-tensor expert_stride.
    max_part_bytes_ = 0;
    for (u32 l = 0; l < idx.n_layer(); ++l) {
        for (u32 p = 0; p < kExpertParts; ++p) {
            const u64 b = idx.extent(l, 0, p).bytes;
            if (b > max_part_bytes_) max_part_bytes_ = b;
        }
    }
    if (max_part_bytes_ == 0) return fail("no expert payloads indexed");
    for (u32 p = 0; p < kExpertParts; ++p) {
        part_off_[p] = static_cast<u64>(p) * align_up(max_part_bytes_);
    }
    slot_bytes_ = align_up(max_part_bytes_) * kExpertParts;

    if (!cfg_.paged) {
        // Resident mode always executes over the mapping, so a copy request has
        // no meaning there: refuse it instead of silently ignoring zero_copy.
        if (!cfg_.zero_copy) return fail("copy mode requires paged streaming");
        return true;
    }
    if (cfg_.n_slots == 0) {
        const u64 avail = pal::mem_available_bytes();
        const u64 budget = avail / 10;
        const u64 slots = slot_bytes_ ? budget / slot_bytes_ : 0;
        cfg_.n_slots = static_cast<u32>(slots > 4096 ? 4096 : (slots < 4 ? 4 : slots));
    }
    if (cfg_.n_slots > 65536) return fail("slot count too large");

    slots_ = arena.alloc_array<Slot>(cfg_.n_slots);
    if (!slots_) return fail("out of arena for slot table");
    for (u32 i = 0; i < cfg_.n_slots; ++i) slots_[i] = Slot{};
    // Direct-mapped (layer,expert) -> slot+1 index. u16 caps at 65535 slots.
    if (cfg_.n_slots > 65535) return fail("slot count too large for index");
    slot_table_ = static_cast<u16*>(arena.alloc0(static_cast<u64>(idx.n_layer()) * idx.n_expert() *
                                                     sizeof(u16),
                                                 64));
    if (!slot_table_) return fail("out of arena for slot index");

    if (!cfg_.zero_copy) {
        const u64 bytes = static_cast<u64>(cfg_.n_slots) * slot_bytes_;
        u8* base = static_cast<u8*>(arena.alloc0(bytes, 64));
        if (!base) return fail("out of arena for expert slots");
        for (u32 i = 0; i < cfg_.n_slots; ++i) {
            slots_[i].mem = base + static_cast<u64>(i) * slot_bytes_;
        }
        // Next-use protection needs one flag per expert id, not per slot.
        hint_ = static_cast<u8*>(arena.alloc0(idx.n_expert(), 64));
        if (!hint_) return fail("out of arena for the next-use hint table");
        // A failed open is not fatal: the copy path then stays serial.
        fd_async_ = pal::open_ro_async(g.path());
        if (cfg_.direct) {
            // A no-cache read needs its own handle: the flag is per handle, and
            // the cache-manager handle above must keep its old behaviour.
            fd_direct_ = pal::open_ro_direct(g.path());
            if (fd_direct_ < 0) return fail("direct reads: the file cannot be opened uncached");
            // The staging buffer is per thread, not per pool worker: a worker
            // index is not unique across nested pool runs, and a shared buffer
            // showed up as a wrong logit in testing.
            direct_span_ = align_up(max_part_bytes_) + pal::direct_align() * 2;
        }
    }
    return true;
}

i64 PhysicalStore::read_aligned(u8* dst, u64 len, u64 off) {
    if (fd_direct_ < 0 || direct_span_ == 0 || !dst || len == 0) return -1;
    const u64 A = pal::direct_align();
    const u64 first = off & ~(A - 1);
    const u64 last = (off + len + A - 1) & ~(A - 1);
    const u64 span = last - first;
    if (span > direct_span_) return -1;
    // One buffer per thread: no pool worker shares it with another.
    thread_local std::vector<u8> tls;
    if (tls.size() < span + A) tls.resize(static_cast<size_t>(span + A));
    const uintptr_t base = reinterpret_cast<uintptr_t>(tls.data());
    const uintptr_t pad = (A - (base % A)) % A;
    u8* buf = reinterpret_cast<u8*>(base + pad);
    const i64 got = pal::pread_exact_async(fd_direct_, buf, span, first);
    if (got != static_cast<i64>(span)) return -1;
    std::memcpy(dst, buf + (off - first), static_cast<size_t>(len));
    return static_cast<i64>(len);
}

PhysicalStore::~PhysicalStore() {
    if (fd_async_ >= 0) pal::close_fd(fd_async_);
    if (fd_direct_ >= 0) pal::close_fd(fd_direct_);
}

void PhysicalStore::reset() {
    if (slots_) {
        for (u32 i = 0; i < cfg_.n_slots; ++i) slots_[i] = Slot{};
    }
    resident_ = 0;
    stamp_ = 0;
    hint_layer_ = 0;
    hint_set_ = false;
    if (slot_table_ && idx_)
        std::memset(slot_table_, 0,
                    static_cast<u64>(idx_->n_layer()) * idx_->n_expert() * sizeof(u16));
    if (hint_) std::memset(hint_, 0, idx_->n_expert());
    stats_.hits.store(0);
    stats_.misses.store(0);
    stats_.loads.store(0);
    stats_.bytes_read.store(0);
    stats_.evictions.store(0);
    stats_.prefetched.store(0);
    stats_.protected_evictions.store(0);
}

bool PhysicalStore::has_expert(u32 layer, u32 expert) const {
    return find_slot(layer, expert) >= 0;
}

i64 PhysicalStore::find_slot(u32 layer, u32 expert) const {
    if (!slot_table_) return -1;
    const u16 v = slot_table_[static_cast<u64>(layer) * idx_->n_expert() + expert];
    return v ? static_cast<i64>(v - 1) : -1;
}

void PhysicalStore::release_slot(u32 slot) {
    if (!slots_ || slot >= cfg_.n_slots) return;
    if (slots_[slot].valid) {
        if (slot_table_)
            slot_table_[static_cast<u64>(slots_[slot].layer) * idx_->n_expert() +
                        slots_[slot].expert] = 0;
        if (resident_ > 0) --resident_;
    }
    slots_[slot].valid = false;
    slots_[slot].pinned = false;
}

void PhysicalStore::pin(u32 layer, u32 expert) {
    const i64 s = find_slot(layer, expert);
    if (s >= 0) slots_[s].pinned = true;
}

void PhysicalStore::unpin(u32 layer, u32 expert) {
    const i64 s = find_slot(layer, expert);
    if (s >= 0) slots_[s].pinned = false;
}

void PhysicalStore::set_keep(u32 layer, u32 expert, bool on) {
    if (!idx_) return;
    if (layer >= idx_->n_layer() || expert >= idx_->n_expert()) return;
    const u64 n = static_cast<u64>(idx_->n_layer()) * idx_->n_expert();
    if (on && keep_.empty()) keep_.assign(n, 0);
    if (keep_.empty()) return;
    keep_[static_cast<u64>(layer) * idx_->n_expert() + expert] = on ? 1 : 0;
}

void PhysicalStore::hint(u32 layer, const u32* experts, u32 n) {
    // Regime A has no slots to protect, and a zero-copy run never evicts.
    if (!hint_ || !cfg_.paged || cfg_.zero_copy || !experts || !n) return;
    if (!hint_set_ || hint_layer_ != layer) {
        std::memset(hint_, 0, idx_->n_expert());
        hint_layer_ = layer;
        hint_set_ = true;
    }
    for (u32 i = 0; i < n; ++i) {
        if (experts[i] < idx_->n_expert()) hint_[experts[i]] = 1;
    }
}

u32 PhysicalStore::slot_score(const Slot& s) const {
    const u64 age = stamp_ > s.stamp ? stamp_ - s.stamp : 0;
    const u64 halves = age / kLfuHalfLife;
    return halves >= 31 ? 0 : s.lfu >> halves;
}

// Victim among live slots. Next-use treats "needed by the layer being executed"
// as the nearest possible next use and skips those slots while any other slot
// is a candidate; every remaining slot has an unknown next use, so LFU with
// per-slot aging orders them exactly as plain LFU does. This is not Belady (a
// single stream has no future tokens), and it can only move cache state, never
// outputs. It is opt-in: on the two real files both rules now choose the same
// victim (README).
u32 PhysicalStore::pick_victim() {
    u32 victim = cfg_.n_slots;
    u32 best = ~0u;
    u64 best_stamp = ~0ull;
    // Lowest score wins; among equal scores the slot touched longest ago goes
    // first, so a ring of never-reused slots is not drained in index order.
    auto consider = [&](u32 i) {
        const u32 score = slot_score(slots_[i]);
        if (score < best || (score == best && slots_[i].stamp < best_stamp)) {
            best = score;
            best_stamp = slots_[i].stamp;
            victim = i;
        }
    };
    auto kept = [&](u32 i) {
        return !keep_.empty() &&
               keep_[static_cast<u64>(slots_[i].layer) * idx_->n_expert() + slots_[i].expert];
    };
    // Least-stale: the slot whose expert was touched longest ago goes first. No
    // score and no hint, so a slot that was read once and never asked for again
    // leaves before one that is still being hit, however often that one was hit a
    // long time ago. Falls through to plain LFU if every live slot is pinned.
    if (cfg_.evict == EvictPolicy::LeastStale) {
        u32 ls = cfg_.n_slots;
        u64 oldest = ~0ull;
        for (u32 i = 0; i < cfg_.n_slots; ++i) {
            if (!slots_[i].valid) continue;
            if (slots_[i].pinned || kept(i)) continue;
            if (slots_[i].last < oldest) {
                oldest = slots_[i].last;
                ls = i;
            }
        }
        if (ls < cfg_.n_slots) return ls;
    }
    if (cfg_.evict == EvictPolicy::NextUse && hint_ && hint_set_) {
        for (u32 i = 0; i < cfg_.n_slots; ++i) {
            if (!slots_[i].valid) continue;
            if (slots_[i].pinned || kept(i)) continue;
            if (slots_[i].layer == hint_layer_ && hint_[slots_[i].expert]) continue;
            consider(i);
        }
        if (victim < cfg_.n_slots) return victim;
        // Every slot is protected: the hint is wider than the ring, so the rule
        // has no candidate and must give ground to plain LFU.
        stats_.protected_evictions.fetch_add(1);
        victim = cfg_.n_slots;
        best = ~0u;
        best_stamp = ~0ull;
    }
    for (u32 i = 0; i < cfg_.n_slots; ++i) {
        if (!slots_[i].valid) continue;
        if (slots_[i].pinned || kept(i)) continue;
        consider(i);
    }
    return victim < cfg_.n_slots ? victim : 0;
}

u32 PhysicalStore::alloc_slot(u32 layer, u32 expert) {
    if (!slots_ || cfg_.n_slots == 0) return 0;
    u32 victim = cfg_.n_slots;
    for (u32 i = 0; i < cfg_.n_slots; ++i) {
        if (!slots_[i].valid) {
            victim = i;
            ++resident_;
            break;
        }
    }
    if (victim >= cfg_.n_slots) {
        victim = pick_victim();
        stats_.evictions.fetch_add(1);
        ++stamp_;  // one tick of aging for every live slot, applied lazily
    }
    // Drop the victim's previous (layer,expert) index entry, if any.
    if (slot_table_ && slots_[victim].valid)
        slot_table_[static_cast<u64>(slots_[victim].layer) * idx_->n_expert() +
                    slots_[victim].expert] = 0;
    slots_[victim].layer = layer;
    slots_[victim].expert = expert;
    slots_[victim].lfu = 1;
    slots_[victim].stamp = stamp_;
    slots_[victim].last = ++touch_;
    slots_[victim].valid = true;
    if (slot_table_) slot_table_[static_cast<u64>(layer) * idx_->n_expert() + expert] = victim + 1;
    return victim;
}

u8* PhysicalStore::slot_part(u32 slot, u32 part) const {
    if (!slots_ || slot >= cfg_.n_slots || !slots_[slot].mem) return nullptr;
    return slots_[slot].mem + part_off_[part];
}

bool PhysicalStore::load_chunked(u8* dst, u32 layer, u32 expert) {
    // A chunked read would land on unaligned offsets, which the no-cache handle
    // refuses; load_into() reads one aligned span per part instead.
    if (cfg_.direct) return false;
    if (!dst || fd_async_ < 0 || !pool_ || pool_->size() <= 1) return false;
    ChunkLoad c;
    c.fd = fd_async_;
    c.dst = dst;
    for (u32 p = 0; p < kExpertParts; ++p) {
        const ExpertExtent& e = idx_->extent(layer, expert, p);
        u64 done = 0;
        while (done < e.bytes) {
            if (c.n == kMaxChunks) return false;  // too fragmented: let the caller read it serially
            const u64 len = std::min<u64>(kIoChunkSize, e.bytes - done);
            c.chunks[c.n++] = ChunkLoad::Chunk{e.file_off + done, part_off_[p] + done,
                                               static_cast<u32>(len)};
            done += len;
        }
    }
    if (c.n == 0) return true;
    // Nested inside a pool task this runs inline, which is correct but serial;
    // the engine calls acquire() from the thread that drives the layer.
    pool_->run(chunk_read, &c, c.n);
    return c.failed.load(std::memory_order_relaxed) == 0;
}

u64 PhysicalStore::load_into(u8* dst, u32 layer, u32 expert, int fd, bool async) {
    if (!dst) return 0;
    u64 got_total = 0;
    for (u32 p = 0; p < kExpertParts; ++p) {
        const ExpertExtent& e = idx_->extent(layer, expert, p);
        const i64 got = cfg_.direct
                            ? read_aligned(dst + part_off_[p], e.bytes, e.file_off)
                            : (async ? pal::pread_exact_async(fd, dst + part_off_[p], e.bytes, e.file_off)
                                     : pal::pread_exact(fd, dst + part_off_[p], e.bytes, e.file_off));
        if (got < 0 || static_cast<u64>(got) != e.bytes) return got_total;
        got_total += e.bytes;
    }
    return got_total;
}

const u8* PhysicalStore::acquire(u32 layer, u32 expert, u32 part) {
    if (layer >= idx_->n_layer() || expert >= idx_->n_expert() || part >= kExpertParts) {
        return nullptr;
    }
    const ExpertExtent& e = idx_->extent(layer, expert, part);
    if (!cfg_.paged || cfg_.zero_copy) {
        // Regime A: execute directly over the mapped GGUF pages.
        pal::advise_willneed_map(const_cast<u8*>(e.map_ptr), e.bytes);
        stats_.loads.fetch_add(1);
        return e.map_ptr;
    }
    i64 s = find_slot(layer, expert);
    if (s >= 0) {
        stats_.hits.fetch_add(1);
        Slot& slot = slots_[s];
        slot.lfu = slot_score(slot) + 1;
        slot.stamp = stamp_;
        slot.last = ++touch_;
        return slot_part(static_cast<u32>(s), part);
    }
    stats_.misses.fetch_add(1);
    const u32 slot = alloc_slot(layer, expert);
    u8* dst = slot_part(slot, 0);
    const u64 want = idx_->expert_bytes(layer, expert);
    // Chunked across the pool first; the serial read is the fallback, and it
    // overwrites every byte of the slot so a torn chunked attempt cannot leak.
    const int rfd = cfg_.direct ? fd_direct_ : fd_;
    const bool rasync = cfg_.direct;  // the no-cache handle is overlapped
    bool ok = dst && load_chunked(dst, layer, expert);
    if (!ok && dst) ok = load_into(dst, layer, expert, rfd, rasync) == want;
    if (!ok) {
        // Never expose a partially loaded slot: fall back to the mapping.
        release_slot(slot);
        stats_.loads.fetch_add(1);
        return e.map_ptr;
    }
    stats_.loads.fetch_add(1);
    stats_.bytes_read.fetch_add(want);
    return slot_part(slot, part);
}

void PhysicalStore::prefetch(u32 layer, const u32* experts, u32 n, ThreadPool* pool) {
    if (!n || layer >= idx_->n_layer()) return;
    if (!cfg_.paged) {
        for (u32 i = 0; i < n; ++i) {
            for (u32 p = 0; p < kExpertParts; ++p) {
                const ExpertExtent& e = idx_->extent(layer, experts[i], p);
                pal::advise_willneed(fd_, e.file_off, e.bytes);
            }
        }
        stats_.prefetched.fetch_add(n);
        return;
    }
    if (cfg_.zero_copy) {
        for (u32 i = 0; i < n; ++i) {
            for (u32 p = 0; p < kExpertParts; ++p) {
                const ExpertExtent& e = idx_->extent(layer, experts[i], p);
                pal::advise_willneed_map(const_cast<u8*>(e.map_ptr), e.bytes);
            }
        }
        stats_.prefetched.fetch_add(n);
        return;
    }

    // Prefetch only into free slots: never evict a live expert for a guess, and
    // never let two items of one batch alias the same slot (parallel loads).
    const u32 free_slots = cfg_.n_slots - resident_;
    if (free_slots == 0) return;

    LoadCtx ctx;
    ctx.store = this;
    // One task per expert across the pool. On Windows the CRT handle serialises
    // those reads, so use the overlapped twin when init() managed to open it;
    // without it the reads still happen, just one at a time.
    ctx.fd = cfg_.direct ? fd_direct_ : (fd_async_ >= 0 ? fd_async_ : fd_);
    ctx.async = cfg_.direct || fd_async_ >= 0;
    const u32 limit = std::min<u32>(n, std::min<u32>(free_slots, 512));
    for (u32 i = 0; i < limit; ++i) {
        const u32 expert = experts[i];
        if (expert >= idx_->n_expert() || has_expert(layer, expert)) continue;
        bool dup = false;
        for (u32 k = 0; k < ctx.n; ++k) {
            if (ctx.items[k].expert == expert) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        const u32 slot = alloc_slot(layer, expert);
        ctx.items[ctx.n++] = LoadCtx::Item{slot, layer, expert};
    }
    if (ctx.n == 0) return;

    auto task = [](void* raw, u32 index, u32) {
        LoadCtx* c = static_cast<LoadCtx*>(raw);
        const LoadCtx::Item& it = c->items[index];
        u8* dst = c->store->slot_part(it.slot, 0);
        const u64 got = c->store->load_into(dst, it.layer, it.expert, c->fd, c->async);
        if (got != c->store->idx_->expert_bytes(it.layer, it.expert)) {
            c->store->release_slot(it.slot);
            return;
        }
        c->total.fetch_add(got, std::memory_order_relaxed);
    };
    if (pool) {
        pool->run(task, &ctx, ctx.n);
    } else {
        for (u32 i = 0; i < ctx.n; ++i) task(&ctx, i, 0);
    }
    stats_.bytes_read.fetch_add(ctx.total.load());
    stats_.prefetched.fetch_add(ctx.n);
}

}  // namespace moksha
