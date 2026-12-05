// MOKSHA — KV cache: fixed ring per layer, GQA-aware, arena allocated.
//
// Two storage modes:
//   * FP32 (default): k_/v_ are plain float rings.
//   * Q4_0 compressed (`--kvq4`): each 32-element (head-dim) block of K and V is
//     stored as a classic block_q4_0 (f16 scale + 16 nibbles = 18 B / 32 dims),
//     i.e. 7.1x smaller than FP32. Blocks are dequantized on read inside the
//     attention loop. Compression is a pure function of the stored values, so a
//     compressed run is bit-identical to another compressed run regardless of
//     expert paging (Gate B holds); a separate gate bounds the FP32-vs-compressed
//     logit drift.
#ifndef MOKSHA_KV_KV_CACHE_H
#define MOKSHA_KV_KV_CACHE_H

#include "core/arena.h"
#include "core/types.h"

namespace moksha {

class KvCache {
  public:
    // compressed=true selects the Q4_0 ring. head_dim must be a multiple of QK.
    bool init(Arena& arena, u32 n_layer, u32 n_ctx, u32 n_head_kv, u32 head_dim,
              bool compressed, char* err, u64 err_len);
    void reset();

    // FP32 accessors (valid only in uncompressed mode; nullptr otherwise).
    f32* k(u32 layer, u32 pos) {
        return k_ ? k_ + (static_cast<u64>(layer) * n_ctx_ + pos) * stride_ : nullptr;
    }
    f32* v(u32 layer, u32 pos) {
        return v_ ? v_ + (static_cast<u64>(layer) * n_ctx_ + pos) * stride_ : nullptr;
    }
    const f32* k(u32 layer, u32 pos) const {
        return k_ ? k_ + (static_cast<u64>(layer) * n_ctx_ + pos) * stride_ : nullptr;
    }
    const f32* v(u32 layer, u32 pos) const {
        return v_ ? v_ + (static_cast<u64>(layer) * n_ctx_ + pos) * stride_ : nullptr;
    }

    // Store one position's K/V (all kv heads) from the contiguous q/k/v buffers.
    void store(u32 layer, u32 pos, const f32* krow, const f32* vrow);
    // Load one head's K (or V) at (layer,pos) into out[head_dim]. Works in both
    // modes: memcpy in FP32, block dequant in compressed.
    void load_k(u32 layer, u32 pos, u32 head, f32* out) const;
    void load_v(u32 layer, u32 pos, u32 head, f32* out) const;

    u32 n_ctx() const { return n_ctx_; }
    u32 stride() const { return stride_; }
    u64 bytes() const { return bytes_; }
    bool compressed() const { return compressed_; }

  private:
    const u8* block_k(u32 layer, u32 pos, u32 head) const;
    const u8* block_v(u32 layer, u32 pos, u32 head) const;

    f32* k_ = nullptr;
    f32* v_ = nullptr;
    u8* kq_ = nullptr;   // compressed K ring (block_q4_0 per head-dim block)
    u8* vq_ = nullptr;   // compressed V ring
    u32 n_layer_ = 0;
    u32 n_ctx_ = 0;
    u32 n_head_kv_ = 0;
    u32 head_dim_ = 0;
    u32 stride_ = 0;     // fp32 stride (kv_dim)
    u32 blocks_ = 0;     // head_dim / QK
    u64 bytes_ = 0;      // total for one of k_/v_ (fp32) or kq_/vq_ (compressed)
    bool compressed_ = false;
};

}  // namespace moksha

#endif  // MOKSHA_KV_KV_CACHE_H