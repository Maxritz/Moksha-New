// MOKSHA — KV cache implementation.
#include "kv/kv_cache.h"

#include <cstdio>
#include <cstring>

namespace moksha {

bool KvCache::init(Arena& arena, u32 n_layer, u32 n_ctx, u32 n_head_kv, u32 head_dim,
                   char* err, u64 err_len) {
    if (err && err_len) err[0] = 0;
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "kv-cache: %s", msg);
        return false;
    };
    if (!n_layer || !n_ctx || !n_head_kv || !head_dim) return fail("invalid dimensions");
    n_layer_ = n_layer;
    n_ctx_ = n_ctx;
    n_head_kv_ = n_head_kv;
    head_dim_ = head_dim;
    stride_ = n_head_kv * head_dim;
    bytes_ = static_cast<u64>(n_layer_) * n_ctx_ * stride_ * sizeof(f32);
    k_ = static_cast<f32*>(arena.alloc(bytes_, 64));
    v_ = static_cast<f32*>(arena.alloc(bytes_, 64));
    if (!k_ || !v_) return fail("out of arena");
    std::memset(k_, 0, bytes_);
    std::memset(v_, 0, bytes_);
    return true;
}

void KvCache::reset() {
    if (k_) std::memset(k_, 0, bytes_);
    if (v_) std::memset(v_, 0, bytes_);
}

}  // namespace moksha
