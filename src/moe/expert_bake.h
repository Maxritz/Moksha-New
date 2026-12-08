// MOKSHA — load-time expert bake.
//
// The routed-expert slabs are the only weights a decode token reads in bulk
// (Inkling-2 Mini: 1841 GEMV calls / token, ~1.4 MiB each). In the checkpoint
// they are IQ2_S / Q2_0, and those kernels spend their time on grid lookups and
// sign reconstruction rather than on multiply-adds: the int-dot GEMV for the
// legacy formats measured 2.2 GB/s against 8.7 GB/s for Q8_0 at the same shape.
//
// `--bake 4|8` re-packs every expert slab once at load: dequantize a row, then
// quantize it into Q4_0 (4.5 bpw) or Q8_0 (8.5 bpw) in RAM. Decode then runs
// the Q4_0/Q8_0 int-dot GEMV over resident memory instead of the exotic format
// over the mapping. Nothing executes in f32 and no checkpoint is written — the
// bake is a re-pack, so the token still runs over quantized weights.
//
// Cost: elements * dst_bpw / 8 bytes of RAM plus one conversion pass at load.
// A bake that does not fit in available RAM is refused with both numbers rather
// than silently falling back, because a half-baked store would still produce
// plausible tokens.
#ifndef MOKSHA_MOE_EXPERT_BAKE_H
#define MOKSHA_MOE_EXPERT_BAKE_H

#include "core/arena.h"
#include "core/threadpool.h"
#include "moe/expert_index.h"

namespace moksha {

class ExpertBake {
  public:
    ExpertBake() = default;
    ExpertBake(const ExpertBake&) = delete;
    ExpertBake& operator=(const ExpertBake&) = delete;
    ~ExpertBake() { reset(); }

    // dst_bits: 4 -> Q4_0, 8 -> Q8_0. Every routed expert slab in `idx` is
    // re-quantized into a resident buffer, in parallel across `pool`.
    bool init(const ExpertIndex& idx, u32 dst_bits, ThreadPool* pool, char* err, u64 err_len);
    void reset();

    bool active() const { return base_ != nullptr; }
    TensorType type() const { return type_; }
    u64 bytes() const { return bytes_; }
    f64 seconds() const { return seconds_; }
    u64 layer_bytes(u32 layer) const {
        return (layer_stride_ && layer < n_layer_) ? layer_stride_[layer] : 0;
    }

    // Expert `expert`'s part `part` (0 gate, 1 up, 2 down) of `layer`. Null for
    // a dense layer (no expert slab) so a caller can never read a neighbour's
    // bytes across a zero-length slot.
    const u8* part(u32 layer, u32 expert, u32 part) const {
        if (!base_ || layer >= n_layer_ || part >= kExpertParts) return nullptr;
        if (expert >= n_expert_ || layer_stride_[layer] == 0) return nullptr;
        return base_ + layer_off_[layer] + static_cast<u64>(expert) * layer_stride_[layer] +
               part_off_[static_cast<u64>(layer) * kExpertParts + part];
    }

  private:
    Arena arena_;
    u8* base_ = nullptr;
    TensorType type_ = TensorType::Q4_0;
    u64 bytes_ = 0;
    f64 seconds_ = 0.0;
    u32 n_layer_ = 0;
    u32 n_expert_ = 0;
    u64* layer_off_ = nullptr;     // n_layer: byte offset of the layer's first expert
    u64* layer_stride_ = nullptr;  // n_layer: bytes per expert (gate + up + down)
    u64* part_off_ = nullptr;      // n_layer * kExpertParts: part offset inside an expert
};

}  // namespace moksha

#endif  // MOKSHA_MOE_EXPERT_BAKE_H
