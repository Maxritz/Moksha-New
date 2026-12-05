// MOKSHA — Logical Cache implementation.
#include "moe/logical_cache.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace moksha {

// Cap the per-layer co-selection table at ~16 MiB; beyond that fall back to a
// single shared table so huge (layer x expert^2) models stay bounded.
static constexpr u64 kPerLayerCapBytes = 16ull << 20;

bool LogicalCache::init(const ModelConfig& cfg, Arena& arena, char* err, u64 err_len) {
    if (err && err_len) err[0] = 0;
    n_expert_ = cfg.n_expert;
    top_k_ = cfg.n_expert_used;
    n_layer_ = cfg.n_layer;
    if (n_expert_ == 0) return false;
    if (n_expert_ > 4096) {
        if (err && err_len) std::snprintf(err, err_len, "logical-cache: expert count too large");
        return false;
    }
    const u64 n2 = static_cast<u64>(n_expert_) * n_expert_;
    const u64 per_layer_bytes = n2 * sizeof(u16);
    per_layer_ = n_layer_ > 0 && per_layer_bytes * n_layer_ <= kPerLayerCapBytes;
    layer_stride_ = per_layer_ ? n2 : 0;
    const u64 tables = per_layer_ ? static_cast<u64>(n_layer_) : 1;
    co_ = static_cast<u16*>(arena.alloc0(tables * per_layer_bytes, 64));
    recent_ = static_cast<u8*>(arena.alloc0(n_expert_, 64));
    recent_ids_ = arena.alloc_array<u32>(top_k_ ? top_k_ : 1);
    scratch_ = static_cast<f32*>(arena.alloc0(static_cast<u64>(n_expert_) * sizeof(f32), 64));
    if (!co_ || !recent_ || !recent_ids_ || !scratch_) {
        if (err && err_len) std::snprintf(err, err_len, "logical-cache: out of arena");
        return false;
    }
    return true;
}

void LogicalCache::reset() {
    const u64 tables = per_layer_ ? static_cast<u64>(n_layer_) : 1;
    const u64 n2 = static_cast<u64>(n_expert_) * n_expert_;
    if (co_) std::memset(co_, 0, tables * n2 * sizeof(u16));
    if (recent_) std::memset(recent_, 0, n_expert_);
    n_recent_ = 0;
    records_ = 0;
    tokens_ = 0;
}

void LogicalCache::record(u32 layer, const u32* experts, u32 n) {
    if (!co_ || !experts) return;
    u16* c = layer_co(layer);
    for (u32 i = 0; i < n_recent_; ++i) recent_[recent_ids_[i]] = 0;
    n_recent_ = std::min(n, top_k_);
    for (u32 i = 0; i < n_recent_; ++i) {
        recent_ids_[i] = experts[i];
        recent_[experts[i]] = 1;
    }
    for (u32 i = 0; i < n; ++i) {
        for (u32 j = i + 1; j < n; ++j) {
            ++c[static_cast<u64>(experts[i]) * n_expert_ + experts[j]];
            ++c[static_cast<u64>(experts[j]) * n_expert_ + experts[i]];
        }
        ++c[static_cast<u64>(experts[i]) * n_expert_ + experts[i]];
    }
    ++records_;
    if (records_ % 65536 == 0) {
        const u64 n2 = static_cast<u64>(n_expert_) * n_expert_;
        const u64 tables = per_layer_ ? static_cast<u64>(n_layer_) : 1;
        for (u64 t = 0; t < tables; ++t)
            for (u64 i = 0; i < n2; ++i) co_[t * n2 + i] = static_cast<u16>(co_[t * n2 + i] / 2);
    }
}

u32 LogicalCache::predict(u32 layer, u32* out, u32 cap) const {
    if (!co_ || !out || cap == 0) return 0;
    if (n_recent_ == 0) return 0;
    const u16* c = layer_co(layer);
    for (u32 col = 0; col < n_expert_; ++col) {
        f32 s = 0.0f;
        for (u32 i = 0; i < n_recent_; ++i) {
            s += static_cast<f32>(c[static_cast<u64>(recent_ids_[i]) * n_expert_ + col]);
        }
        scratch_[col] = s;
    }
    // Deterministic descending order, ties broken by lower expert id.
    u32 written = 0;
    const u32 total = std::min(cap, n_expert_);
    for (u32 k = 0; k < total; ++k) {
        f32 best = -1.0f;
        u32 best_id = n_expert_;
        for (u32 col = 0; col < n_expert_; ++col) {
            if (scratch_[col] > best) {
                best = scratch_[col];
                best_id = col;
            }
        }
        if (best <= 0.0f) break;
        out[written++] = best_id;
        scratch_[best_id] = -1.0f;
    }
    return written;
}

void LogicalCache::order_ascending(u32* ids, f32* weights, u32 n) {
    for (u32 i = 1; i < n; ++i) {
        const u32 id = ids[i];
        const f32 w = weights[i];
        u32 j = i;
        while (j > 0 && ids[j - 1] > id) {
            ids[j] = ids[j - 1];
            weights[j] = weights[j - 1];
            --j;
        }
        ids[j] = id;
        weights[j] = w;
    }
}

}  // namespace moksha