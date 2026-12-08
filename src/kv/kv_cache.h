// MOKSHA — KV cache: fixed ring per slot, GQA-aware, arena allocated.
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
//
// Geometry is per slot, not global: Gemma 4 mixes sliding-window layers (small
// head_dim) with full-attention layers (large head_dim) and lets later layers
// reuse an earlier layer's KV, so each slot carries its own n_head_kv/head_dim.
#ifndef MOKSHA_KV_KV_CACHE_H
#define MOKSHA_KV_KV_CACHE_H

#include "core/arena.h"
#include "core/types.h"

namespace moksha {

class KvCache {
  public:
    // n_head_kv/head_dim/window are per slot (length n_slots). head_dim must be
    // a multiple of QK when compressed. A non-zero window makes the slot a ring
    // of that many positions: position p lives at p % window, because nothing
    // ever reads further back than the window.
    bool init(Arena& arena, u32 n_slots, u32 n_ctx, const u32* n_head_kv,
              const u32* head_dim, const u32* window, bool compressed, char* err,
              u64 err_len);

    // Positions the slot can hold: the window when it has one, else the context.
    u32 positions(u32 slot) const { return npos_ ? npos_[slot] : n_ctx_; }
    u32 slot_pos(u32 slot, u32 pos) const {
        const u32 np = positions(slot);
        return np ? pos % np : pos;
    }
    void reset();

    // FP32 accessors (valid only in uncompressed mode; nullptr otherwise).
    f32* k(u32 slot, u32 pos) {
        return k_ ? k_ + off_[slot] + static_cast<u64>(slot_pos(slot, pos)) * kvdim_[slot]
                  : nullptr;
    }
    f32* v(u32 slot, u32 pos) {
        return v_ ? v_ + off_[slot] + static_cast<u64>(slot_pos(slot, pos)) * kvdim_[slot]
                  : nullptr;
    }
    const f32* k(u32 slot, u32 pos) const {
        return k_ ? k_ + off_[slot] + static_cast<u64>(slot_pos(slot, pos)) * kvdim_[slot]
                  : nullptr;
    }
    const f32* v(u32 slot, u32 pos) const {
        return v_ ? v_ + off_[slot] + static_cast<u64>(slot_pos(slot, pos)) * kvdim_[slot]
                  : nullptr;
    }

    // Store one position's K/V (all kv heads) from the contiguous q/k/v buffers.
    void store(u32 slot, u32 pos, const f32* krow, const f32* vrow);
    // Load one head's K (or V) at (slot,pos) into out[head_dim]. Works in both
    // modes: memcpy in FP32, block dequant in compressed.
    void load_k(u32 slot, u32 pos, u32 head, f32* out) const;
    void load_v(u32 slot, u32 pos, u32 head, f32* out) const;

    u32 n_ctx() const { return n_ctx_; }
    u32 n_slots() const { return n_slots_; }
    u32 head_dim(u32 slot) const { return hd_[slot]; }
    u32 n_head_kv(u32 slot) const { return nkv_[slot]; }
    u32 kv_dim(u32 slot) const { return kvdim_[slot]; }
    u64 bytes() const { return bytes_; }
    bool compressed() const { return compressed_; }

  private:
    const u8* block_k(u32 slot, u32 pos, u32 head) const;
    const u8* block_v(u32 slot, u32 pos, u32 head) const;

    f32* k_ = nullptr;
    f32* v_ = nullptr;
    u8* kq_ = nullptr;   // compressed K ring (block_q4_0 per head-dim block)
    u8* vq_ = nullptr;   // compressed V ring
    u32* nkv_ = nullptr;   // [n_slots] kv heads
    u32* hd_ = nullptr;    // [n_slots] head dim
    u32* kvdim_ = nullptr; // [n_slots] nkv * hd
    u32* blocks_ = nullptr;// [n_slots] hd / QK
    u32* npos_ = nullptr;  // [n_slots] positions held (window, or n_ctx)
    u64* off_ = nullptr;   // [n_slots] fp32 element offset of the slot
    u64* offb_ = nullptr;  // [n_slots] compressed block offset of the slot
    u32 n_slots_ = 0;
    u32 n_ctx_ = 0;
    u64 bytes_ = 0;      // total for one of k_/v_ (fp32) or kq_/vq_ (compressed)
    bool compressed_ = false;
};

}  // namespace moksha

#endif  // MOKSHA_KV_KV_CACHE_H