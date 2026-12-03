// MOKSHA — KV cache: fixed ring per layer, GQA-aware, arena allocated.
//
// This is the uncompressed FP32 KV path. The Turbo3/Roto4 compressed demotion
// (docs) is not implemented yet; the API leaves room for it.
#ifndef MOKSHA_KV_KV_CACHE_H
#define MOKSHA_KV_KV_CACHE_H

#include "core/arena.h"

namespace moksha {

class KvCache {
  public:
    bool init(Arena& arena, u32 n_layer, u32 n_ctx, u32 n_head_kv, u32 head_dim,
              char* err, u64 err_len);
    void reset();

    f32* k(u32 layer, u32 pos) {
        return k_ + (static_cast<u64>(layer) * n_ctx_ + pos) * stride_;
    }
    f32* v(u32 layer, u32 pos) {
        return v_ + (static_cast<u64>(layer) * n_ctx_ + pos) * stride_;
    }
    const f32* k(u32 layer, u32 pos) const {
        return k_ + (static_cast<u64>(layer) * n_ctx_ + pos) * stride_;
    }
    const f32* v(u32 layer, u32 pos) const {
        return v_ + (static_cast<u64>(layer) * n_ctx_ + pos) * stride_;
    }

    u32 n_ctx() const { return n_ctx_; }
    u32 stride() const { return stride_; }
    u64 bytes() const { return bytes_; }

  private:
    f32* k_ = nullptr;
    f32* v_ = nullptr;
    u32 n_layer_ = 0;
    u32 n_ctx_ = 0;
    u32 n_head_kv_ = 0;
    u32 head_dim_ = 0;
    u32 stride_ = 0;
    u64 bytes_ = 0;
};

}  // namespace moksha

#endif  // MOKSHA_KV_KV_CACHE_H
